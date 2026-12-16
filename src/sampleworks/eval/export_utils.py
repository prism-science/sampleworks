"""Write the export of an analysis job, following ``scripts/eval/DATA_CONTRACT.md``.

An export is a folder with one table per metric, the shared tables that the metric rows point
to by ID, and ``manifest.json``. An analysis script uses this module in three steps:

1. Describe what was scored. Build a ``Selection`` and a ``Reference`` from file paths, and
   put their ``selection_id`` and ``reference_id`` into the metric rows.
2. Collect the rows of each metric in a ``MetricTable``, with a ``MetricStatus`` in each row.
3. Call ``write_export``, which does the rest in this order:

   - adds ``evaluation_id`` to the metric rows,
   - keeps the rows of the trial tables that belong to the scored trials,
   - builds the ``selections``, ``references``, ``evaluations`` and ``files`` tables,
   - builds ``reference_occupancy`` when the job has references,
   - writes every table with ``write_table``, then ``manifest.json``,
   - checks the export against the contract.

``write_table`` picks the file format from the table name: JSON Lines for ``trials``,
``evaluations`` and ``references``, and CSV for every other table.
"""

import functools
import hashlib
import json
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd
from biotite.structure import AtomArray
from loguru import logger

from sampleworks.eval.grid_search_eval_utils import translate_selection
from sampleworks.eval.occupancy_utils import altloc_occupancies
from sampleworks.utils.atom_array_utils import load_structure_with_altlocs


CONTRACT_VERSION = 1
# Export tables written as JSON Lines; every other export table is CSV.
JSONL_TABLES = frozenset({"trials", "evaluations", "references"})
# The ID column of each shared table. A column of this name in any other table points to it,
# and so does each of ``_FILE_ID_COLUMNS`` for ``files``.
_ID_COLUMNS = {
    "trials": "trial_id",
    "trial_outputs": "output_id",
    "selections": "selection_id",
    "references": "reference_id",
    "evaluations": "evaluation_id",
    "files": "file_id",
}
_OPTIONAL_TABLES = ("selections", "references")
# Columns of any table that hold IDs of the ``files`` table. ``experiment_file_ids`` is a list.
_FILE_ID_COLUMNS = ("file_id", "checkpoint_file_id", "structure_file_id", "experiment_file_ids")
_CSV_COLUMNS = {
    "trial_inputs": ("trial_id", "file_id", "role"),
    "trial_outputs": ("output_id", "trial_id", "ensemble_members", "file_id"),
    "selections": (
        "selection_id",
        "file_id",
        "selection_text",
        "numbering",
        "altloc_ids",
    ),
    "files": ("file_id", "path"),
}

Rows = Sequence[Mapping[str, object]]


class MetricStatus(StrEnum):
    """Outcome of one measurement, written in the ``status`` column of a metric table.

    ``SUCCESS`` means that the value columns hold the result. ``ERROR`` means that the script
    raised an error. ``UNDEFINED`` means that the metric does not exist for this input.
    ``SKIPPED`` means that a required input was missing, so the measurement was not attempted.
    """

    SUCCESS = "success"
    ERROR = "error"
    UNDEFINED = "undefined"
    SKIPPED = "skipped"


def _is_missing(value: object) -> bool:
    """Return whether a value is missing in an export table, which is ``None`` or NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def _csv_cell(value: object) -> str:
    """Format one value as a cell of a CSV export table.

    Parameters
    ----------
    value
        Value of one column in one row.

    Returns
    -------
    str
        An empty cell for a missing value, JSON text for a list, dictionary or boolean,
        and the value's own text otherwise.
    """
    if _is_missing(value):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, sort_keys=True, allow_nan=False)
    return str(value)


def write_table(export_dir: Path, table: str, rows: Rows, columns: Sequence[str] = ()) -> Path:
    """Write one table of an export in the format that the data contract sets for it.

    ``trials``, ``evaluations`` and ``references`` are written as JSON Lines: one JSON object
    per row with sorted keys, where a missing value is left out of the line. Every other
    table is written as CSV, where a list or dictionary is one cell of JSON text and a
    missing value is an empty cell.

    Parameters
    ----------
    export_dir
        Export folder, which must exist.
    table
        Table name, which is also the file name without its extension.
    rows
        One mapping from column name to value per row. ``None`` and NaN are missing values.
    columns
        Columns of a CSV table, written first and in this order even when no row has them.
        Any other column of ``rows`` follows them. A JSON Lines table has no fixed columns,
        so this is not used for one.

    Returns
    -------
    Path
        The file that was written.
    """
    if table in JSONL_TABLES:
        path = export_dir / f"{table}.jsonl"
        lines = [
            json.dumps(
                {column: value for column, value in row.items() if not _is_missing(value)},
                sort_keys=True,
                allow_nan=False,
            )
            for row in rows
        ]
        path.write_text("".join(f"{line}\n" for line in lines))
        return path
    path = export_dir / f"{table}.csv"
    header = list(dict.fromkeys([*columns, *(column for row in rows for column in row)]))
    # object dtype keeps an integer column as integers when some of its rows are missing
    cells = pd.DataFrame(list(rows), columns=pd.Index(header), dtype=object).map(_csv_cell)
    cells.to_csv(path, index=False)
    return path


@functools.cache
def file_id(path: Path) -> str:
    """Return the ID of a file in an export, which is the MD5 of the file's bytes.

    A reference map is large and is used by many trials. The result is cached so that each
    file is read once per process.

    Parameters
    ----------
    path
        File to hash.

    Returns
    -------
    str
        Hexadecimal MD5 digest.
    """
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def _hash_id(*described: object) -> str:
    """Return a row ID: the MD5 of the JSON text of the things that the row describes."""
    return hashlib.md5(json.dumps(described, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Selection:
    """A selection of a structure file, which is one row of the ``selections`` table.

    Attributes
    ----------
    structure
        Structure file that the selection is made on.
    selection_text
        The selection, in the atomworks syntax.
    numbering
        Chain and residue numbering that the selection uses, such as ``"author"``.
    altloc_ids
        Labels of the alternate conformations (altlocs) in the selection.
    """

    structure: Path
    selection_text: str
    numbering: str
    altloc_ids: Sequence[str] = ()

    @property
    def selection_id(self) -> str:
        """ID of the selection: a hash of the structure's file ID and the selection text."""
        return _hash_id(file_id(self.structure), self.selection_text)

    @property
    def row(self) -> dict[str, object]:
        """The selection as a row of the ``selections`` table."""
        return {
            "selection_id": self.selection_id,
            "file_id": file_id(self.structure),
            "selection_text": self.selection_text,
            "numbering": self.numbering,
            "altloc_ids": list(self.altloc_ids),
        }


@dataclass(frozen=True)
class Reference:
    """The data a metric is computed against, which is one row of the ``references`` table.

    Attributes
    ----------
    structure
        Reference structure, or ``None`` when the reference is experimental data alone.
    experiment_files
        Experimental data files, such as a map or structure factors.
    settings
        Options used to prepare the reference, such as a map's resolution. For a synthetic
        map, ``settings["occupancies"]`` maps each altloc label to its generation occupancy.
    """

    structure: Path | None
    experiment_files: Sequence[Path] = ()
    settings: Mapping[str, object] = field(default_factory=dict)

    @property
    def paths(self) -> list[Path]:
        """Every file of the reference."""
        return [*self.experiment_files, *([self.structure] if self.structure else [])]

    @property
    def reference_id(self) -> str:
        """ID of the reference: a hash of its file IDs and its settings."""
        return str(self.row["reference_id"])

    @property
    def row(self) -> dict[str, object]:
        """The reference as a row of the ``references`` table."""
        described = {
            "experiment_file_ids": sorted(file_id(path) for path in self.experiment_files),
            "structure_file_id": file_id(self.structure) if self.structure else None,
            "settings": dict(self.settings),
        }
        return {"reference_id": _hash_id(*described.values()), **described}


@dataclass(frozen=True)
class MetricTable:
    """One metric table of an export.

    Attributes
    ----------
    name
        Table name.
    version
        Version of the table's definition.
    ids
        Columns that identify a row. ``write_export`` adds ``evaluation_id`` in front of them.
    values
        Type of each value column, such as ``{"rscc": "float64"}``.
    rows
        One mapping from column name to value per row.
    has_status
        False for the bond outlier tables, which have no ``status`` and ``reason``.
    """

    name: str
    version: int
    ids: Sequence[str]
    values: Mapping[str, str]
    rows: Rows
    has_status: bool = True

    @property
    def columns(self) -> list[str]:
        """Columns of the table, in the order they are written."""
        status = ["status", "reason"] if self.has_status else []
        return [*self.ids, *status, *self.values]


@functools.lru_cache(maxsize=1)
def _reference_atoms(structure: Path) -> AtomArray:
    """Load a reference structure with its alternate conformations (altlocs) and occupancies.

    ``reference_occupancy`` reads one structure for each of its selections in turn. The last
    structure is kept so that it is parsed once and not once per selection.

    Parameters
    ----------
    structure
        Reference structure file.

    Returns
    -------
    AtomArray
        Atoms of the structure in author numbering.
    """
    return load_structure_with_altlocs(structure)


def _reference_occupancy_rows(
    reference: Reference, selection: Selection
) -> list[dict[str, object]]:
    """Build the ``reference_occupancy`` rows of one reference and selection.

    A synthetic map has the occupancies it was generated with in its settings. For
    experimental data the occupancies are read from the reference structure.

    Parameters
    ----------
    reference
        Reference that a metric was computed against.
    selection
        Selection that the metric was computed on.

    Returns
    -------
    list[dict[str, object]]
        One row per altloc, or a single row with status ``skipped`` or ``error`` when the
        occupancies cannot be read.
    """
    row = {"reference_id": reference.reference_id, "selection_id": selection.selection_id}
    occupancies = reference.settings.get("occupancies")
    if not isinstance(occupancies, Mapping):
        if reference.structure is None:
            reason = "the reference has no structure"
            return [{**row, "status": MetricStatus.SKIPPED, "reason": reason}]
        try:
            atoms = _reference_atoms(reference.structure)
            selected = atoms.mask(translate_selection(selection.selection_text))
            occupancies = altloc_occupancies(atoms[selected])
        # We don't want an unreadable reference to stop the job from writing its other tables.
        except Exception as error:
            return [{**row, "status": MetricStatus.ERROR, "reason": str(error)}]
    return [
        {**row, "altloc_id": altloc_id, "status": MetricStatus.SUCCESS, "occupancy": occupancy}
        for altloc_id, occupancy in occupancies.items()
    ]


def _reference_occupancy_table(
    metric_rows: Rows, selections: Sequence[Selection], references: Sequence[Reference]
) -> MetricTable:
    """Build ``reference_occupancy`` for each reference and selection that a metric row pairs.

    Parameters
    ----------
    metric_rows
        Rows of every metric table of the export.
    selections
        Selections of the export.
    references
        References of the export.

    Returns
    -------
    MetricTable
        The ``reference_occupancy`` table.
    """
    selection_by_id = {selection.selection_id: selection for selection in selections}
    reference_by_id = {reference.reference_id: reference for reference in references}
    pairs = sorted(
        {
            (str(row["reference_id"]), str(row["selection_id"]))
            for row in metric_rows
            if row.get("reference_id") in reference_by_id
            and row.get("selection_id") in selection_by_id
        }
    )
    rows = [
        occupancy_row
        for reference_id, selection_id in pairs
        for occupancy_row in _reference_occupancy_rows(
            reference_by_id[reference_id], selection_by_id[selection_id]
        )
    ]
    return MetricTable(
        name="reference_occupancy",
        version=1,
        ids=("reference_id", "selection_id", "altloc_id"),
        values={"occupancy": "float64 or JSON dictionary"},
        rows=rows,
    )


def _ids_in_columns(row: Mapping[str, object], columns: Sequence[str]) -> set[object]:
    """Collect the IDs that one row holds in the given columns.

    Parameters
    ----------
    row
        Row of any export table.
    columns
        ID columns to read. A column may hold one ID or a list of IDs.

    Returns
    -------
    set[object]
        Every ID in those columns. A missing value or a column that the row lacks adds none.
    """
    values = [row[column] for column in columns if not _is_missing(row.get(column))]
    return {id_ for value in values for id_ in (value if isinstance(value, list) else [value])}


def _scored_trial_tables(
    trial_tables: Mapping[str, Rows], output_ids: Collection[object]
) -> dict[str, list[Mapping[str, object]]]:
    """Keep the rows of the trial tables that belong to the scored refined CIFs.

    Parameters
    ----------
    trial_tables
        The ``trials``, ``trial_inputs``, ``trial_outputs`` and ``files`` tables of a grid
        search, as recorded in its ``results.json``.
    output_ids
        ``output_id`` of every refined CIF that a metric row points to.

    Returns
    -------
    dict[str, list[Mapping[str, object]]]
        The same four tables, with only the rows of the trials that were scored.
    """
    outputs = [
        row for row in trial_tables.get("trial_outputs", ()) if row["output_id"] in output_ids
    ]
    trial_ids = {row["trial_id"] for row in outputs}
    trials = [row for row in trial_tables.get("trials", ()) if row["trial_id"] in trial_ids]
    inputs = [row for row in trial_tables.get("trial_inputs", ()) if row["trial_id"] in trial_ids]
    file_ids = {
        file_id
        for row in [*outputs, *inputs, *trials]
        for file_id in _ids_in_columns(row, _FILE_ID_COLUMNS)
    }
    file_rows = [row for row in trial_tables.get("files", ()) if row["file_id"] in file_ids]
    return {"trials": trials, "trial_inputs": inputs, "trial_outputs": outputs, "files": file_rows}


def _dangling_id_problems(tables: Mapping[str, Rows]) -> list[str]:
    """Find ID values that do not match a row in the shared table they name.

    Parameters
    ----------
    tables
        Every table of the export, by name.

    Returns
    -------
    list[str]
        One message per table and ID column with such values.
    """
    problems = []
    for shared_table, id_column in _ID_COLUMNS.items():
        known_ids = {row.get(id_column) for row in tables.get(shared_table, ())}
        pointing_columns = _FILE_ID_COLUMNS if shared_table == "files" else (id_column,)
        for name, rows in tables.items():
            for column in pointing_columns:
                dangling = [
                    number
                    for number, row in enumerate(rows)
                    if _ids_in_columns(row, (column,)) - known_ids
                ]
                if dangling:
                    problems.append(
                        f"{name}: {column} does not match a row in {shared_table} "
                        f"({len(dangling)} rows, first at {dangling[:5]})"
                    )
    return problems


def _metric_table_problems(metric: MetricTable) -> list[str]:
    """Find the places where one metric table breaks the rules for metric tables.

    Parameters
    ----------
    metric
        Metric table with its rows.

    Returns
    -------
    list[str]
        One message per problem: an empty ID in a row whose status is ``success``, a status
        that the contract does not list, or a value in a row whose status is not ``success``.
    """
    statuses = [str(status) for status in MetricStatus]
    table = pd.DataFrame(list(metric.rows), columns=pd.Index(metric.columns), dtype=object)
    # the bond outlier tables have no status, and every row of them is a result
    status = table["status"] if metric.has_status else pd.Series("success", index=table.index)
    succeeded = status == MetricStatus.SUCCESS
    wrong_rows = {
        "an empty ID in a row whose status is success": succeeded
        & table[list(metric.ids)].isna().any(axis=1),
        f"status is not one of {statuses}": ~status.isin(statuses),
        "a value in a row whose status is not success": ~succeeded
        & table[list(metric.values)].notna().any(axis=1),
    }
    return [
        f"{metric.name}: {problem} ({wrong.sum()} rows, first at {table.index[wrong][:5].tolist()})"
        for problem, wrong in wrong_rows.items()
        if wrong.any()
    ]


def _write_manifest(
    export_dir: Path, job: str, version: int, tables: Sequence[str], metrics: Sequence[MetricTable]
) -> None:
    """Write ``manifest.json``, which lists an export's tables and defines its metric tables.

    Parameters
    ----------
    export_dir
        Export folder.
    job
        Name of the analysis job that wrote the export.
    version
        Version of the analysis job's script.
    tables
        Names of the tables in the export.
    metrics
        Definitions of the metric tables among them.
    """
    manifest = {
        "contract_version": CONTRACT_VERSION,
        "written_by": {
            "job": job,
            "version": version,
            "sampleworks_version": package_version("sampleworks"),
        },
        "tables": list(tables),
        "metrics": {
            metric.name: {
                "version": metric.version,
                "ids": list(metric.ids),
                "values": dict(metric.values),
            }
            for metric in metrics
        },
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def write_export(
    export_dir: Path,
    trial_tables: Mapping[str, Rows],
    *,
    job: str,
    version: int,
    settings: Mapping[str, object],
    metrics: Sequence[MetricTable],
    selections: Sequence[Selection] = (),
    references: Sequence[Reference] = (),
    strict: bool = False,
) -> Path:
    """Write the export of one analysis job: metric tables, shared tables and a manifest.

    The metric rows point to the shared tables by ID. The shared tables hold the trials that
    were scored, copied from ``trial_tables``, and the selections, references and evaluation
    that the job describes. A job with references also gets a ``reference_occupancy`` table.

    Parameters
    ----------
    export_dir
        Export folder. It is created if it does not exist.
    trial_tables
        The ``trials``, ``trial_inputs``, ``trial_outputs`` and ``files`` tables of the grid
        searches that were scored, as recorded in their ``results.json``.
    job
        Name of the analysis job, such as ``"rscc"``.
    version
        Version of the analysis job's script.
    settings
        Options that the analysis job was run with. They must be JSON values.
    metrics
        Metric tables of the job. ``evaluation_id`` is added to each of their rows.
    selections
        Selections that the metric rows point to with ``Selection.selection_id``.
    references
        References that the metric rows point to with ``Reference.reference_id``.
    strict
        If True, raise after writing when the export breaks the contract. If False, each
        problem is logged as a warning.

    Returns
    -------
    Path
        The export folder.

    Raises
    ------
    ValueError
        If ``strict`` is True and the export breaks the contract.
    """
    evaluation_id = _hash_id(job, version, settings)
    metrics = [
        replace(
            metric,
            ids=("evaluation_id", *metric.ids),
            rows=[{**row, "evaluation_id": evaluation_id} for row in metric.rows],
        )
        for metric in metrics
    ]
    metric_rows = [row for metric in metrics for row in metric.rows]
    if references:
        metrics.append(_reference_occupancy_table(metric_rows, selections, references))

    tables = _scored_trial_tables(trial_tables, {row.get("output_id") for row in metric_rows})
    described_paths = [selection.structure for selection in selections]
    described_paths += [path for reference in references for path in reference.paths]
    file_rows = {row["file_id"]: row for row in tables["files"]}
    file_rows |= {file_id(p): {"file_id": file_id(p), "path": str(p)} for p in described_paths}
    tables |= {
        "files": list(file_rows.values()),
        "selections": [selection.row for selection in selections],
        "references": [reference.row for reference in references],
        "evaluations": [
            {
                "evaluation_id": evaluation_id,
                "job": job,
                "version": version,
                "settings": dict(settings),
            }
        ],
    }
    # A job that uses no selections or no references does not write the empty table.
    tables = {name: rows for name, rows in tables.items() if rows or name not in _OPTIONAL_TABLES}
    tables |= {metric.name: list(metric.rows) for metric in metrics}
    columns = {**_CSV_COLUMNS, **{metric.name: metric.columns for metric in metrics}}

    export_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_table(export_dir, name, rows, columns.get(name, ()))
    _write_manifest(export_dir, job, version, list(tables), metrics)

    problems = _dangling_id_problems(tables)
    problems += [problem for metric in metrics for problem in _metric_table_problems(metric)]
    for problem in problems:
        logger.warning(f"Export {export_dir} breaks the data contract. {problem}")
    if strict and problems:
        raise ValueError(f"Export {export_dir} breaks the data contract: " + "; ".join(problems))
    return export_dir
