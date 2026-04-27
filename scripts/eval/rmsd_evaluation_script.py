"""
# Min RMSD analysis for grid search results.

For each (trial, selection), compute the minimum
all-atom RMSD over the ensemble to each reference altloc.

Writes an export with the metric table ``min_altloc_rmsd`` under ``--output-dir``.
"""

import argparse

import numpy as np
from atomworks.io.transforms.atom_array import ensure_atom_array_stack
from atomworks.io.utils.io_utils import load_any
from biotite.structure import AtomArrayStack
from joblib import delayed, Parallel
from loguru import logger
from sampleworks.eval.export_utils import MetricStatus, MetricTable, write_export
from sampleworks.eval.grid_search_eval_utils import (
    load_trial_tables,
    parse_eval_args,
    results_json_paths,
    setup_evaluation_parameters,
    translate_selection,
)
from sampleworks.eval.loaders import (
    EvaluationSelection,
    load_evaluation_selections,
    load_evaluation_trials,
)
from sampleworks.metrics.rmsd import AllAtomRMSD
from sampleworks.utils.atom_array_utils import use_author_numbering


def compute_cross_segment_rmsds(
    ref_atom_array_stack: AtomArrayStack,
    pred_atom_array_stack: AtomArrayStack,
    selection: str,
) -> np.ndarray:
    """Compute segment RMSD matrix between reference altlocs and predicted models.

    For each pair ``(ref_altloc i, pred_model j)``, runs
    :meth:`AllAtomRMSD.compute` with ``superimpose=True`` and the given
    ``selection``. The returned value is the ``segment_rmsd`` for that pair,
    i.e. the all-atom RMSD restricted to atoms matching ``selection`` after a
    Kabsch superposition.

    Parameters
    ----------
    ref_atom_array_stack
        Reference AtomArrayStack, one frame per altloc.
    pred_atom_array_stack
        Predicted AtomArrayStack, one frame per ensemble member.
    selection
        Atomworks/pandas-style selection string (e.g.
        ``"chain_id == 'A' and res_id >= 326 and res_id <= 339"``) restricting
        which atoms contribute to the segment RMSD.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_altloc, n_member)`` of segment all-atom RMSDs.

    Notes
    -----
    The atom set used for segment RMSD is the maximal subset common to a single
    ``(ref_altloc, pred_member)`` pair. When altloc A and altloc B have
    different atom sets, the two rows of the returned matrix are computed over
    slightly different atom sets, so the ``min_rmsd`` to altloc A and the ``min_rmsd`` to
    altloc B are not necessarily directly comparable, though they should be comparable to
    others of the same altloc.
    """
    n_ref = ref_atom_array_stack.stack_depth()
    n_pred = pred_atom_array_stack.stack_depth()
    segment_rmsd_matrix = np.full((n_ref, n_pred), np.nan)

    rmsd_metric = AllAtomRMSD(superimpose=True)

    for i in range(n_ref):
        ref_single = ref_atom_array_stack[i]
        for j in range(n_pred):
            pred_single = pred_atom_array_stack[j]
            result = rmsd_metric.compute(pred_single, ref_single, selection=selection)
            segment_rmsd_matrix[i, j] = result["segment_rmsd"][0]

    return segment_rmsd_matrix


def unscored_rows(
    ids: dict[str, str | None],
    conformer_ids: list[str] | None,
    status: MetricStatus,
    reason: str,
) -> list[dict]:
    """Build the ``min_altloc_rmsd`` rows of a trial and selection that fail or skip.

    Parameters
    ----------
    ids
        ``output_id``, ``selection_id`` and ``reference_id`` of the rows.
    conformer_ids
        Labels of the reference conformers, or ``None`` if the reference could not be read.
    status
        ``error`` or ``skipped``.
    reason
        Why there is no value.

    Returns
    -------
    list[dict]
        One row per reference conformer (a single row with no ``altloc_id`` value if
        ``conformer_ids`` is ``None``).
    """
    return [
        {**ids, "altloc_id": altloc_id, "status": status, "reason": reason}
        for altloc_id in conformer_ids or [None]
    ]


def process_trial_with_selection(evaluation_selection: EvaluationSelection) -> list[dict]:
    """Compute ``min_rmsd`` to each reference conformer for one (trial, selection).

    Loads the trial's ``refined.cif`` as an AtomArrayStack of ensemble members
    and computes an ``n_altloc x n_member`` segment RMSD matrix against the reference
    conformers. ``min_rmsd`` is the per-altloc min over ensemble members.

    Parameters
    ----------
    evaluation_selection
        The trial, the selection and the reference conformers. The reference structure is
        loaded once and passed in here, since this method will run many times in parallel
        using the same structure.

    Returns
    -------
    list[dict]
        One row of the ``min_altloc_rmsd`` table per reference conformer. A row is
        ``undefined`` if no RMSD to its conformer exists for any ensemble member, and every
        row is ``error`` if the calculation fails.
    """
    trial, selection_string, ids = (
        evaluation_selection.trial,
        evaluation_selection.selection,
        evaluation_selection.ids,
    )
    reference_conformers, conformer_ids = evaluation_selection.reference_conformers
    logger.debug(f"Evaluating selection {selection_string} for {trial.protein_name}")
    try:
        predicted_atom_array_stack = ensure_atom_array_stack(
            use_author_numbering(
                load_any(trial.refined_cif_path, extra_fields=["auth_seq_id", "auth_asym_id"])
            )
        )
        segment_rmsd_matrix = compute_cross_segment_rmsds(
            reference_conformers,
            predicted_atom_array_stack,
            translate_selection(selection_string),
        )
    except Exception as e:
        logger.error(f"Error processing trial {trial.trial_dir}: {e}")
        return unscored_rows(ids, conformer_ids, MetricStatus.ERROR, str(e))

    rows = []
    for altloc_id, rmsds_to_altloc in zip(conformer_ids, segment_rmsd_matrix, strict=True):
        row = {**ids, "altloc_id": altloc_id}
        if np.isnan(rmsds_to_altloc).all():
            reason = "no RMSD to this altloc exists for any ensemble member"
            rows.append({**row, "status": MetricStatus.UNDEFINED, "reason": reason})
        else:
            min_rmsd = float(np.nanmin(rmsds_to_altloc))
            rows.append({**row, "status": MetricStatus.SUCCESS, "min_rmsd": min_rmsd})

    logger.info(f"Successfully processed {trial.protein_name} w/ selection {selection_string}")
    return rows


def main(args: argparse.Namespace):
    all_trials, protein_configs = setup_evaluation_parameters(args)

    evaluation_trials = load_evaluation_trials(all_trials, protein_configs)
    evaluation_selections, skipped_selections = load_evaluation_selections(evaluation_trials.trials)
    rows = [
        row
        for skipped in [*evaluation_trials.skipped, *skipped_selections]
        for row in unscored_rows(
            skipped.ids, skipped.altloc_ids, MetricStatus.SKIPPED, skipped.reason
        )
    ]

    logger.debug("Starting minimum-altloc-RMSD evaluation loop. This may take a while...")
    selection_rows = Parallel(n_jobs=args.n_jobs)(
        delayed(process_trial_with_selection)(evaluation_selection)
        for evaluation_selection in evaluation_selections
    )
    rows += [row for rows_of_selection in selection_rows for row in rows_of_selection]

    write_export(
        args.output_dir,
        load_trial_tables(results_json_paths(args)),
        job="rmsd",
        version=1,
        settings={},
        metrics=[
            MetricTable(
                name="min_altloc_rmsd",
                version=1,
                ids=("output_id", "selection_id", "altloc_id", "reference_id"),
                values={"min_rmsd": "float64"},
                rows=rows,
            )
        ],
        selections=evaluation_trials.selections,
        references=evaluation_trials.references,
        strict=args.strict,
    )


if __name__ == "__main__":
    args = parse_eval_args("Evaluate minimum altloc RMSD on grid search results.")
    main(args)
