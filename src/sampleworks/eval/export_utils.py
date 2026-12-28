"""Write the tables of an export, following ``scripts/eval/DATA_CONTRACT.md``.

``write_table`` picks the file format from the table name: JSON Lines for ``trials``,
``evaluations`` and ``references``, and CSV for every other table.
"""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd


# Export tables written as JSON Lines; every other export table is CSV.
JSONL_TABLES = frozenset({"trials", "evaluations", "references"})

Rows = Sequence[Mapping[str, object]]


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
