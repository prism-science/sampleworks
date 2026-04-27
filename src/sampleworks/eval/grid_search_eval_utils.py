"""
Utilities for evaluating grid search results.
All eval scripts should use these methods to avoid any deviations.
"""

import argparse
import functools
import json
import re
import sys
import warnings
from collections.abc import Iterable, Mapping
from glob import glob
from importlib.resources import files
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from biotite.structure import AtomArray, AtomArrayStack
from loguru import logger

from sampleworks.eval.eval_dataclasses import ProteinConfig, Reference, Trial, TrialList
from sampleworks.utils.atom_array_utils import (
    BLANK_ALTLOC_IDS,
    map_altlocs_to_stack,
    model_conformer_ids,
)
from sampleworks.utils.guidance_constants import Losses
from sampleworks.utils.structure_utils import get_reference_atomarraystack
from sampleworks.utils.trial_tables import read_references


def resolve_cif_path(row: pd.Series, cif_root: Path | None) -> Path:
    """Resolve the CIF path in the ``structure`` field of a row.

    Parameters
    ----------
    row : pd.Series
        Row containing a ``structure`` field.
    cif_root : Path | None
        Root directory used to resolve a relative path that does not exist as given.

    Returns
    -------
    Path
        The resolved CIF path.

    Raises
    ------
    ValueError
        If the row has no ``structure``.
    """
    if not isinstance(row.get("structure"), str) or not row["structure"]:
        raise ValueError(f"Row has no 'structure': {row.to_dict()}")
    structure_path = Path(row["structure"])
    if structure_path.is_absolute() or structure_path.exists() or cif_root is None:
        return structure_path
    return cif_root / structure_path


class ReferenceConformers(NamedTuple):
    """The conformers of a reference structure, for one selection.

    Attributes
    ----------
    stack
        One member per conformer, each with the anchor atoms and the selection.
    conformer_ids
        The label of each member of ``stack``: the altloc ID for a single-model reference,
        and ``model_<i>`` for a multi-model ensemble.
    """

    stack: AtomArrayStack
    conformer_ids: list[str]


def build_reference_frames(
    reference: AtomArray | AtomArrayStack, selection: str
) -> ReferenceConformers:
    r"""Split a reference into one frame per conformer, keeping anchor atoms plus the selection.

    A frame is one member of the returned ``AtomArrayStack``. It holds one conformer of the
    reference, the same way that one model of a refined CIF holds one ensemble member.

    Anchors are the blank-altloc atoms, which every conformer shares. Each reference frame holds
    all anchor atoms plus that conformer's copy of the selection, so a prediction aligned to it is
    superimposed on the shared atoms and the segment of interest together. The selection or the
    segment of interest is expected to be on non-blank altloc atoms.

    Two reference layouts are supported:

    - A single-model reference with altlocs (e.g. a deposited structure) is split with
      ``map_altlocs_to_stack``, one frame per altloc in sorted altloc ID order.
      An example layout of the reference structure file is:
      MODEL 1: blank-altloc atoms -- altloc A atoms
                                 \__ altloc B atoms
    - A multi-model ensemble with altloc annotation. Each model should have blank altloc ID and
      one non-blank altloc ID, and each atom has the same altloc ID across the models.
      MODEL 1: blank-altloc atoms -- altloc X atoms (conformation A)
      MODEL 2: blank-altloc atoms -- altloc X atoms (conformation B)
      The main difference from the single-model reference is that the blank-altloc atoms in MODEL
      1 and 2 can have slightly different coordinates, as a result of energy relaxation of each
      conformations from PDBFixer.

    Parameters
    ----------
    reference
        Reference structure, as returned by ``get_reference_atomarraystack``.
    selection
        Atomworks-style selection of the scored region.

    Returns
    -------
    ReferenceConformers
        Reference stack with one frame per conformer, and the label of each frame.
    """
    if isinstance(reference, AtomArrayStack) and reference.stack_depth() > 1:
        anchors = np.isin(reference.altloc_id, list(BLANK_ALTLOC_IDS))
        selected = reference.mask(selection)
        if not selected.any():
            raise ValueError(f"No atoms in reference match selection '{selection}'")
        model_ids = model_conformer_ids(reference.stack_depth())
        return ReferenceConformers(reference[:, anchors | selected], model_ids)
    stack, annotations = map_altlocs_to_stack(
        reference, selection=selection, return_full_array=True
    )
    # annotations["altloc_id"] has shape (conformers, atoms). Each row holds blank labels
    # for the anchor atoms and the altloc ID of that conformer.
    altloc_ids = [
        next(label for label in labels if label not in BLANK_ALTLOC_IDS)
        for labels in annotations["altloc_id"].tolist()
    ]
    return ReferenceConformers(stack, altloc_ids)


# Cached because many trials are scored against the same reference structure.
@functools.cache
def load_reference_conformers(
    reference_structure_path: Path, selections: tuple[str, ...]
) -> dict[str, ReferenceConformers]:
    """Load a reference structure as a stack of its conformers, once for each selection.

    Parameters
    ----------
    reference_structure_path
        Structure file of the reference.
    selections
        Selections in the ``chain A and resi 10-20`` form.

    Returns
    -------
    dict[str, ReferenceConformers]
        For each selection, the stack from ``build_reference_frames`` and its labels. Each
        member of the stack is one conformer of the reference (one altloc, or one model of a
        multi-model reference). A selection is left out if its stack could not be built. The
        dictionary is empty if the file does not exist.
    """
    if not reference_structure_path.exists():
        logger.warning(f"Reference structure not found: {reference_structure_path}")
        return {}
    reference = get_reference_atomarraystack(reference_structure_path)
    reference_conformers = {}
    for selection in selections:
        try:
            reference_conformers[selection] = build_reference_frames(
                reference, translate_selection(selection)
            )
        except Exception as e:
            logger.error(
                f"Error building reference conformers from {reference_structure_path} "
                f"for selection '{selection}': {e}"
            )
    return reference_conformers


def translate_selection(selection: str) -> str:
    """Convert a pymol-style selection (``chain A and resi N-M``) to
    atomworks/pandas style (``chain_id == 'A' and res_id >= N and res_id <= M``).

    Selections that already use atomworks comparison operators are returned
    unchanged. This temporary until selections are unified on the
    atomworks style upstream.
    """
    if any(x in selection for x in ("==", ">", "<", "<=", ">=", " in ")):
        # assume this is already atomworks/pandas style and ignore.
        return selection

    warnings.warn(
        "DEPRECATED: translate_selection converts from some pymol-like selection strings to "
        "AtomWorks selection strings, but is not guaranteed to be correct for all cases.",
        DeprecationWarning,
        stacklevel=2,
    )

    pattern = re.compile(r"chain ([A-Z]) and resi (\d+)-(\d+)")
    match = pattern.search(selection)
    if match is None:
        raise RuntimeError(f"Failed to match selection string {selection}")
    new_selection = f"chain_id == '{match.group(1)}' "
    new_selection += f"and res_id >= {match.group(2)} and res_id <= {match.group(3)}"
    return new_selection


def load_references(references_path: Path) -> dict[str, Reference]:
    """Read the reference of each protein from a ``references.csv`` file.

    Parameters
    ----------
    references_path
        The file.

    Returns
    -------
    dict[str, Reference]
        The reference of each ``protein_name`` in the file. ``settings`` holds the
        ``resolution`` and the ``occupancies`` of the row, if it has them.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    if not references_path.exists():
        raise FileNotFoundError(
            f"No references file at {references_path}. The grid search writes it next to "
            "results.json. Pass another one with --references-csv."
        )
    references = {}
    for protein_name, row in read_references(references_path).items():
        settings = {}
        if row.get("resolution") is not None:
            settings["resolution"] = row["resolution"]
        if row.get("altloc_occupancies") is not None:
            settings["occupancies"] = row["altloc_occupancies"]
        references[protein_name] = Reference(
            structure=Path(row["structure"]) if row.get("structure") else None,
            experiment_files=tuple(Path(path) for path in row["experiment_files"]),
            settings=settings,
        )
    return references


def load_trials(results_paths: Iterable[Path], references_path: Path | None = None) -> TrialList:
    """Read the trials that have a refined CIF from ``results.json`` files.

    Each trial is given the reference of its ``protein_name``.

    Parameters
    ----------
    results_paths
        ``results.json`` files, one per grid search.
    references_path
        References file to use for every trial. By default, the trials of a ``results.json``
        use the ``references.csv`` in the same folder.

    Returns
    -------
    TrialList
        One trial per refined CIF. A failed trial has no refined CIF and is not returned.
    """
    trials = TrialList()
    for results_path in results_paths:
        results = json.loads(results_path.read_text())
        file_paths = {row["file_id"]: row["path"] for row in results["files"]}
        refined_cifs = {row["trial_id"]: row for row in results["trial_outputs"]}
        references = load_references(references_path or results_path.with_name("references.csv"))
        for row in results["trials"]:
            if row["trial_id"] not in refined_cifs:
                continue
            protein_name = row.get("protein_name", row["protein"])
            reference = references.get(protein_name, Reference(structure=None))
            refined_cif = refined_cifs[row["trial_id"]]
            trials.append(
                Trial(
                    trial_id=row["trial_id"],
                    output_id=refined_cif["output_id"],
                    protein=row["protein"],
                    protein_name=protein_name,
                    model=row["model_name"],
                    method=row.get("method"),
                    scaler=row["guidance_type"],
                    ensemble_size=row["ensemble_size"],
                    guidance_weight=row.get("guidance_weight"),
                    gd_steps=row.get("num_gd_steps"),
                    trial_dir=results_path.parent / row["output_dir"],
                    refined_cif_path=results_path.parent / file_paths[refined_cif["file_id"]],
                    ensemble_members=tuple(refined_cif["ensemble_members"]),
                    reference=reference,
                    loss_type=row.get("loss_type", Losses.REAL_SPACE_DENSITY.value),
                )
            )
        failed = len(results["trials"]) - len(refined_cifs)
        logger.info(
            f"{results_path}: {len(refined_cifs)} trials to evaluate, {failed} without output"
        )
    return trials


def parse_eval_args(description: str | None = None):
    """
    Return a common set of arguments for grid search evaluation scripts,
    with a custom description, which is passed to argparse.ArgumentParser.

    All eval scripts should use this same framework
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--results-json",
        nargs="+",
        required=True,
        help="results.json files of the grid searches to evaluate. A value can be a glob "
        "pattern, such as 'results/*/results.json'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory that the evaluation results are written to.",
    )
    parser.add_argument(
        "--references-csv",
        type=Path,
        default=None,
        help="File that lists the reference structure and experimental data files to score "
        "each protein against. Defaults to the references.csv next to each results.json.",
    )
    parser.add_argument(
        "--protein-configs-csv",
        type=Path,
        help="Path to the CSV file that lists the selections to evaluate for each protein, "
        "like ``${HOME}/configs.csv``. Defaults to sampleworks/data/protein_configs.csv",
        default=files("sampleworks.data") / "protein_configs.csv",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        help="Number of parallel jobs to run. -1 uses all CPUs.",
        default=16,
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if the export breaks the data contract, instead of logging a warning.",
    )
    parser.add_argument(
        "--selected-residues-only",
        action="store_true",
        help="Compute the refined structure's density from only the atoms in each "
        "selection (rather than the whole structure) before correlating, so RSCC "
        "reflects just the selected residues and not the surrounding structure.",
    )
    parser.add_argument(
        "--bond-tolerance",
        type=float,
        default=0.1,
        help="For bond_geometry_eval.py: a bond length, or the distance spanned by a bond "
        "angle, is an outlier when it is outside its RDKit bounds by more than this fraction.",
    )
    return parser.parse_args()


def protein_config_for(
    trial: Trial, protein_configs: Mapping[str, ProteinConfig]
) -> ProteinConfig | None:
    """Find the protein configuration of a trial ignoring the case (upper, lower) of the
    RCSB ID.

    Parameters
    ----------
    trial
        Trial to evaluate.
    protein_configs
        Protein configurations by protein, from ``ProteinConfig.from_csv``.

    Returns
    -------
    ProteinConfig | None
        The configuration, or ``None`` if the protein has none. A warning is logged then: the
        protein configurations list the proteins that the user wants evaluated.
    """
    for protein in (trial.protein, trial.protein.upper(), trial.protein.lower()):
        if protein in protein_configs:
            protein_config = protein_configs[protein]
            if protein_config.protein != protein:
                raise ValueError(
                    f"Protein name mismatch: expected {protein_config.protein}, got {protein}, "
                    "make sure you loaded your protein configs with ProteinConfig.from_csv()."
                )
            return protein_config
    logger.warning(f"Skipping protein with no configuration: {trial.protein}")
    return None


def results_json_paths(args: argparse.Namespace) -> list[Path]:
    """Return every ``results.json`` file that ``--results-json`` matches."""
    return sorted({Path(path) for pattern in args.results_json for path in glob(pattern)})


def load_trial_tables(results_paths: Iterable[Path]) -> dict[str, list[dict[str, Any]]]:
    """Read the trial tables of ``results.json`` files, for ``write_export``.

    Parameters
    ----------
    results_paths
        ``results.json`` files, one per grid search.

    Returns
    -------
    dict[str, list[dict[str, Any]]]
        The rows of ``trials``, ``trial_inputs``, ``trial_outputs`` and ``files`` of all the
        grid searches. A file path that is relative to its ``results.json`` is made absolute.
    """
    tables: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ("trials", "trial_inputs", "trial_outputs", "files")
    }
    for results_path in results_paths:
        results = json.loads(results_path.read_text())
        for name, rows in tables.items():
            rows += results[name]
        for row in results["files"]:
            row["path"] = str(results_path.parent / row["path"])
    return tables


def setup_evaluation_parameters(
    args: argparse.Namespace,
) -> tuple[TrialList, dict[str, ProteinConfig]]:
    """Read the trials and the protein configurations that an evaluation script works on.

    Parameters
    ----------
    args
        Arguments from ``parse_eval_args``. Side effect: ``args.output_dir`` is created.

    Returns
    -------
    tuple[TrialList, dict[str, ProteinConfig]]
        The trials of every ``results.json`` that ``--results-json`` matches, and the
        protein configurations by protein.
    """
    protein_configs = ProteinConfig.from_csv(args.protein_configs_csv)
    logger.info(f"Proteins configured: {list(protein_configs.keys())}")

    results_paths = results_json_paths(args)
    all_trials = load_trials(results_paths, args.references_csv)
    logger.info(f"Found {len(all_trials)} trials in {len(results_paths)} results.json files")

    if all_trials:
        all_trials.summarize()  # Prints some summary stats, e.g. number of unique proteins
    else:
        logger.error("No trials with a refined CIF were found. Exiting with status 1.")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    return all_trials, protein_configs
