"""
# RSCC Analysis for Grid Search Results
# ported to a Python script by Marcus Collins marcus.collins@astera.org, from a notebook file
# provided by karson.chrispens@ucsf.edu

This script calculates the Real Space Correlation Coefficient (RSCC) between computed maps
from refined structures and reference (ground truth) maps for all trials in the grid
search results.

## Workflow:
1. Scan the `grid_search_results` directory for completed trials
2. For each trial with a `refined.cif`, compute the electron density map (trials are grouped
   by ``(protein, occupancy_key)`` and processed in parallel, configure with ``--n-jobs``)
3. Compare against the corresponding base map and calculate RSCC
4. Aggregate and visualize results by ensemble size, guidance weight, and scaler type

Depending on the GPU, --n-jobs=8-16 work well, and groups are spread round-robin across all
visible GPUs. The results are written as an export (see ``scripts/eval/DATA_CONTRACT.md``): the
``rscc`` table has one row per refined CIF and selection. A row has the status
``error`` when an error is caught (group setup, trial parsing, or during per-selection RSCC
calculation), and its ``reason`` column holds the message. A CUDA RuntimeError mid-worker may
still cascade to other trials in that worker.
"""

import argparse
import copy
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from biotite.structure import AtomArray, AtomArrayStack

# Import local modules for density calculation
from joblib import delayed, Parallel
from loguru import logger
from sampleworks.eval.constants import DEFAULT_SELECTION_PADDING, DENSITY_MAP_SUFFIXES
from sampleworks.eval.eval_dataclasses import load_map, ProteinConfig, Reference, Trial
from sampleworks.eval.export_utils import (
    MetricStatus,
    MetricTable,
    Selection,
    write_export,
)
from sampleworks.eval.grid_search_eval_utils import (
    load_trial_tables,
    parse_eval_args,
    results_json_paths,
    setup_evaluation_parameters,
)
from sampleworks.eval.metrics import rscc
from sampleworks.utils.atom_array_utils import (
    apply_selection,
    filter_to_common_atoms,
    has_author_columns,
    parse_structure,
    remove_atoms_with_any_nan_coords,
    use_author_numbering,
)
from sampleworks.utils.density_utils import (
    build_density_transformer,
    run_density_transformer,
)
from sampleworks.utils.frame_transforms import (
    apply_forward_transform,
    weighted_rigid_align_differentiable,
)
from sampleworks.utils.framework_utils import match_batch
from sampleworks.utils.structure_utils import (
    get_asym_unit_from_structure,
    get_reference_structure_coords,
)
from sampleworks.utils.tracking import file_md5


def parse_on_author_numbering(path: str | Path) -> AtomArray | AtomArrayStack:
    """Parse a structure with guidance's options and number it by its author columns.

    Parameters
    ----------
    path : str | Path
        Path to a PDB or mmCIF structure file.

    Returns
    -------
    AtomArray | AtomArrayStack
        The asymmetric unit with ``res_id`` and ``chain_id`` on the author numbering
        (``use_author_numbering``). A PDB file has only that numbering and is returned as
        parsed.
    """
    if not has_author_columns(path):
        return get_asym_unit_from_structure(parse_structure(path))
    # atomworks' parse loads auth_seq_id by default, auth_asym_id only on request.
    structure = parse_structure(path, extra_fields=["auth_asym_id"])
    return use_author_numbering(get_asym_unit_from_structure(structure))


@dataclass
class RsccGroup:
    """Trials of one protein that are evaluated against the same density map of a reference.

    Attributes
    ----------
    protein
        Name of the protein in the protein configurations.
    density_map
        Density map of the reference, which RSCC is computed against.
    density_map_id
        ID of ``density_map`` in the ``files`` table of the export.
    n_density_maps
        Number of density maps of the reference.
    reference_id
        ID of the reference (the reference structure and its experimental data files) in
        the export.
    selection_coords
        By selection, the coordinates of the selected atoms in the reference structures of
        the protein. Shape ``(atoms, 3)``.
    selection_ids
        By selection, the ID of the selection in the export.
    trials
        The trials to evaluate.
    """

    protein: str
    density_map: Path
    density_map_id: str
    n_density_maps: int
    reference_id: str
    selection_coords: dict[str, np.ndarray]
    selection_ids: dict[str, str]
    trials: list[Trial] = field(default_factory=list)


def _unscored_row(
    trial: Trial,
    selection_id: str | None,
    reference_id: str | None,
    status: MetricStatus,
    reason: str,
) -> dict:
    """Build the ``rscc`` row of a measurement that has no RSCC value.

    ``selection_id`` and ``reference_id`` are ``None`` when the selection or the reference
    could not be described, because a file of the reference is missing.
    """
    return {
        "output_id": trial.output_id,
        "selection_id": selection_id,
        "reference_id": reference_id,
        "status": status,
        "reason": reason,
    }


def combine_density_map_rows(map_rows: dict[str, dict], n_density_maps: int) -> dict:
    """Combine the rows of one refined CIF and selection into one row of the ``rscc`` table.

    Parameters
    ----------
    map_rows
        The row from ``process_group`` for each density map, by the ID of the map in the
        ``files`` table.
    n_density_maps
        Number of density maps of the reference.

    Returns
    -------
    dict
        The row of the ``rscc`` table. ``rscc`` is a number if the reference has one density
        map, and otherwise a dictionary with the RSCC by density map ID. A density map whose
        calculation failed is left out. The row has the status ``error`` if every calculation
        failed.
    """
    first_row = next(iter(map_rows.values()))
    ids = {name: first_row[name] for name in ("output_id", "selection_id", "reference_id")}
    rscc_by_map = {
        density_map_id: row["rscc"]
        for density_map_id, row in map_rows.items()
        if row["status"] == MetricStatus.SUCCESS
    }
    if not rscc_by_map:
        reason = "; ".join(sorted({row["reason"] for row in map_rows.values()}))
        return {**ids, "status": MetricStatus.ERROR, "reason": reason}
    value = next(iter(rscc_by_map.values())) if n_density_maps == 1 else rscc_by_map
    return {**ids, "status": MetricStatus.SUCCESS, "rscc": value}


@dataclass
class RsccPlan:
    """The RSCC calculations of a run, and what the export says about its trials.

    Attributes
    ----------
    groups
        The trials to evaluate, grouped by protein, reference and density map.
    selections
        The selections of the export, by reference structure and selection text.
    references
        The references of the export, by ID.
    skipped_rows
        The ``rscc`` rows of the measurements that cannot be attempted.
    """

    groups: dict[tuple[str, str, str], RsccGroup] = field(default_factory=dict)
    selections: dict[tuple[Path, str], Selection] = field(default_factory=dict)
    references: dict[str, Reference] = field(default_factory=dict)
    skipped_rows: list[dict] = field(default_factory=list)


def plan_rscc(
    all_trials: Sequence[Trial],
    protein_configs: Mapping[str, ProteinConfig],
    ref_coords: Mapping[tuple[str, str], np.ndarray],
) -> RsccPlan:
    """Group the trials by the density map they are evaluated against.

    Parameters
    ----------
    all_trials
        The trials of the run.
    protein_configs
        Protein configurations by protein.
    ref_coords
        By protein and selection, the coordinates of the selected atoms in the reference
        structures of the protein. Shape ``(atoms, 3)``.

    Returns
    -------
    RsccPlan
        The groups to pass to ``process_group``, and a ``skipped`` row for each measurement
        that is missing a required input. Side effect: an error is logged for each trial
        that is skipped.
    """
    plan = RsccPlan()
    for trial in sorted(all_trials, key=lambda t: (t.protein, t.protein_name)):
        if trial.protein in protein_configs:
            protein = trial.protein
        elif trial.protein.upper() in protein_configs:
            protein = trial.protein.upper()
        else:
            logger.warning(f"Skipping protein with no configuration: {trial.protein}")
            continue
        reference_structure_path = trial.reference_structure_path
        if reference_structure_path is None or not reference_structure_path.exists():
            reason = f"no reference structure: {reference_structure_path}"
            logger.error(f"Skipping {trial.trial_dir}: {reason}")
            plan.skipped_rows.append(_unscored_row(trial, None, None, MetricStatus.SKIPPED, reason))
            continue
        configured_selections = protein_configs[protein].selection
        for selection in configured_selections:
            if (reference_structure_path, selection) not in plan.selections:
                plan.selections[(reference_structure_path, selection)] = Selection.of_structure(
                    reference_structure_path, selection
                )
        selection_ids = {
            selection: plan.selections[(reference_structure_path, selection)].selection_id
            for selection in configured_selections
        }
        missing_files = [str(path) for path in trial.experiment_files if not path.exists()]
        # The reference ids are file hashes, so every file of the reference is needed.
        reference_id = None if missing_files else trial.reference.reference_id
        density_maps = [
            path for path in trial.experiment_files if path.suffix in DENSITY_MAP_SUFFIXES
        ]
        if reference_id is not None:
            plan.references[reference_id] = trial.reference
        if reference_id is None or not density_maps:
            if reference_id is None:
                reason = f"experimental data file not found: {', '.join(missing_files)}"
            else:
                reason = "no density map is listed for the trial"
            logger.error(f"Skipping {trial.trial_dir}: {reason}")
            plan.skipped_rows += [
                _unscored_row(trial, selection_id, reference_id, MetricStatus.SKIPPED, reason)
                for selection_id in selection_ids.values()
            ]
            continue
        selection_coords = {
            selection: ref_coords[(protein, selection)]
            for selection in configured_selections
            if (protein, selection) in ref_coords
        }
        plan.skipped_rows += [
            _unscored_row(
                trial,
                selection_id,
                reference_id,
                MetricStatus.SKIPPED,
                "no coordinates were found for the selection in the reference structure",
            )
            for selection, selection_id in selection_ids.items()
            if selection not in selection_coords
        ]
        if not selection_coords:
            continue
        # Two copies of a map file have the same ID and are evaluated once.
        density_maps_by_id = {file_md5(density_map): density_map for density_map in density_maps}
        # A trial with several density maps is evaluated against each of them.
        for density_map_id, density_map in density_maps_by_id.items():
            group = plan.groups.setdefault(
                (protein, reference_id, density_map_id),
                RsccGroup(
                    protein,
                    density_map,
                    density_map_id,
                    len(density_maps_by_id),
                    reference_id,
                    selection_coords,
                    selection_ids,
                ),
            )
            group.trials.append(trial)
    return plan


def process_group(
    group: RsccGroup,
    protein_config: ProteinConfig,
    group_index: int,
    selected_residues_only: bool = False,
) -> list[dict]:
    """
    Process all trials of one protein that are evaluated against the same reference structure
    and density map (one row of ``references.csv``).

    Loads the base map, builds the transformer, and parses the reference
    structure exactly once. Returns one row per (trial, valid selection),
    with the status ``error`` and the message in ``reason`` on failure. ``main`` combines the
    rows from each density map in a given reference into one export row.

    Parameters
    ----------
    group : RsccGroup
        The trials to process, and the reference they are evaluated against.
    protein_config : ProteinConfig
        The protein configuration.
    group_index : int
        Position of this group in the dispatch order; used to round-robin the
        group onto one of the available GPUs.
    selected_residues_only : bool
        If True, compute each refined structure's density from only the atoms in
        that selection (rather than the whole structure) before extracting the
        region and correlating, so RSCC reflects just the selected residues. The
        density is then computed per selection instead of once per trial.

    Returns
    -------
    list[dict]
        One row per trial and selection, with the RSCC against the density map of the group.

    Raises
    ------
    ValueError
        If the base map cannot be loaded.
    """
    trials = group.trials
    protein = group.protein
    group_ref_coords = group.selection_coords
    base_map_path = group.density_map
    valid_selections = [s for s in protein_config.selection if s in group_ref_coords]
    rows: list[dict] = []

    def error_row(trial: Trial, selection: str, error: Exception) -> dict:
        selection_id = group.selection_ids[selection]
        return _unscored_row(
            trial, selection_id, group.reference_id, MetricStatus.ERROR, str(error)
        )

    # Spread groups across available GPUs round-robin (CPU fallback if none). Device count is
    # read in each worker so the parent never initializes CUDA before joblib forks.
    n_gpus = torch.cuda.device_count()
    device = torch.device(f"cuda:{group_index % n_gpus}") if n_gpus else torch.device("cpu")

    # Load base map + transformer + reference once for the whole group.
    try:
        # Load base map for canonical unit cell,
        # don't overwrite the base map with selection map--we'll use the full map later too.
        if trials[0].resolution is None:
            raise ValueError(f"No resolution is listed for the reference map of {protein}")
        base_xmap = load_map(base_map_path, trials[0].resolution)

        # The transformer is the differentiable forward model that turns atomic coordinates
        # into an electron-density map on this base map's grid, built once per group and reused.
        transformer, _ = build_density_transformer(base_xmap, em_mode=False, device=device)

        # Load the reference structure (used to align refined structures so the calculated
        # maps line up with the base map, for a correct RSCC calculation).
        ref_path = trials[0].reference_structure_path
        if ref_path is None:
            raise ValueError(f"No reference structure is listed for {trials[0].protein_name}")
        # parse_structure() returns only the first altloc. A multi-model ensemble reference
        # holds one conformer per model; keep the first, the same conformer.
        ref_atom_array = parse_on_author_numbering(ref_path)
        if isinstance(ref_atom_array, AtomArrayStack):
            ref_atom_array = ref_atom_array[:1]
        ref_atom_array = remove_atoms_with_any_nan_coords(ref_atom_array)
    except (FileNotFoundError, OSError, ValueError, RuntimeError, AttributeError, TypeError) as e:
        logger.error(f"ERROR setting up group {protein}/{trials[0].altloc_occupancies}: {e}")
        logger.error(f"  Traceback: {traceback.format_exc()}")
        for trial in trials:
            for selection in valid_selections:
                rows.append(error_row(trial, selection, e))
        return rows

    extracted_base_cache: dict[str, np.ndarray] = {}

    # parse refined, align, and compute density once per trial.
    for trial in trials:
        try:
            atom_array = parse_on_author_numbering(trial.refined_cif_path)
            if not hasattr(atom_array, "coord") or atom_array.coord is None:
                raise AttributeError("AtomArray | AtomArrayStack is missing coordinates")

            if not hasattr(atom_array, "b_factor"):
                logger.warning(
                    f"No b-factor array found in {trial.refined_cif_path}, setting to 20."
                )
                atom_array.set_annotation("b_factor", np.full(atom_array.coord.shape[-2], 20.0))

            atom_array = remove_atoms_with_any_nan_coords(atom_array)
            # Find the common atoms with non-nan coords between the reference
            # and the refined structure.
            ref_common, pred_common = filter_to_common_atoms(ref_atom_array, atom_array)

            # Align the refined structure to the reference
            # using weighted_rigid_align_differentiable.
            # Convert to torch tensors with batch dimension.
            ref_coords_torch = torch.from_numpy(ref_common.coord).float()  # [1, n_atoms, 3]
            pred_coords_torch = torch.from_numpy(pred_common.coord).float()  # [1, n_atoms, 3]
            ref_coords_torch = match_batch(ref_coords_torch, pred_coords_torch.shape[0])
            if (
                len(ref_coords_torch.shape) != 3
                or ref_coords_torch.shape[1] != pred_coords_torch.shape[1]
            ):
                logger.error(
                    f"Shape error: ref_coords_torch: {ref_coords_torch.shape}, "
                    f"pred_coords_torch: {pred_coords_torch.shape}"
                )
                raise ValueError("ref_coords_torch and pred_coords_torch must have the same shape")

            # Create uniform weights and mask for all common atoms
            n_atoms = ref_coords_torch.shape[1]
            weights = torch.ones(1, n_atoms)
            mask = torch.ones(1, n_atoms)

            # Align predicted to reference and get the transform
            _, transform = weighted_rigid_align_differentiable(
                true_coords=pred_coords_torch,  # coords to align
                pred_coords=ref_coords_torch,  # target coords
                weights=weights,
                mask=mask,
                return_transforms=True,
                allow_gradients=False,
            )

            # Apply the transform to the entire refined structure (atom_array)
            atom_array_coords_torch = torch.from_numpy(atom_array.coord)
            aligned_coords_torch = apply_forward_transform(
                atom_array_coords_torch, transform, rotation_only=False
            )
            atom_array.coord = aligned_coords_torch.numpy()

            # Compute density from the whole aligned refined structure, shared across all
            # selections. When selected_residues_only is set, this is deferred to the
            # per-selection loop below so each map contains only that selection's atoms.
            if not selected_residues_only:
                computed_density = run_density_transformer(transformer, atom_array)
                # Shallow-copy the base xmap so .array can be rebound without touching the cache.
                # XMap.extract_tight reads self.array live, so the two wrappers stay independent.
                computed_xmap = copy.copy(base_xmap)
                computed_xmap.array = computed_density.cpu().numpy()
                if computed_xmap.array.shape != base_xmap.array.shape:
                    raise ValueError(
                        f"density shape {computed_xmap.array.shape} does not match base map "
                        f"shape {base_xmap.array.shape}"
                    )
        except (
            FileNotFoundError,
            OSError,
            ValueError,
            RuntimeError,
            AttributeError,
            TypeError,
        ) as e:
            logger.error(f"ERROR processing trial {trial.trial_dir}: {e}")
            logger.error(f"  Traceback: {traceback.format_exc()}")
            for selection in valid_selections:
                rows.append(error_row(trial, selection, e))
            continue

        # Per selection, extract base region (cache) + computed region, compute RSCC
        for selection in valid_selections:
            # These are the coordinates of the selection in the reference (input) structure.
            # we will use them to limit the region that we extract from the target ("base") and
            # predicted map computed from the predicted ensemble of structures.
            sel_coords = group_ref_coords[selection]
            row: dict = {
                "output_id": trial.output_id,
                "selection_id": group.selection_ids[selection],
                "reference_id": group.reference_id,
            }
            try:
                extracted_base = extracted_base_cache.get(selection)
                if extracted_base is None:
                    # we limit the region of the map to a radius around the
                    # reference structure selection's atoms
                    _, extracted_base = base_xmap.extract_tight(
                        sel_coords, padding=DEFAULT_SELECTION_PADDING
                    )
                    if extracted_base is None or extracted_base.shape[0] == 0:
                        raise ValueError(f"Extracted base map empty for selection {selection}")
                    extracted_base_cache[selection] = extracted_base

                if selected_residues_only:
                    # In addition to extracting the part of the map around the target structure,
                    # we may also want to make sure we don't include density from parts of the
                    # predicted ensemble that are not part of the selection. This way, if other
                    # parts of the structure fit the target density, we don't inflate the RSCC.
                    selected_atoms = apply_selection(atom_array, selection)
                    selected_density = run_density_transformer(transformer, selected_atoms)
                    computed_xmap = copy.copy(base_xmap)
                    computed_xmap.array = selected_density.cpu().numpy()

                _, extracted_computed = computed_xmap.extract_tight(
                    sel_coords, padding=DEFAULT_SELECTION_PADDING
                )

                # Validate extraction
                if extracted_computed is None or extracted_computed.shape[0] == 0:
                    raise ValueError("Extracted computed map is empty")

                # Calculate RSCC on extracted regions
                row["rscc"] = rscc(extracted_base, extracted_computed)
                row["status"] = MetricStatus.SUCCESS
            except Exception as e:
                logger.error(f"ERROR processing {trial.trial_dir} selection {selection}: {e}")
                row = error_row(trial, selection, e)
            rows.append(row)

    return rows


def main(args: argparse.Namespace):
    all_trials, protein_configs = setup_evaluation_parameters(args)

    logger.info("Pre-loading reference structures for each protein for coordinate extraction")
    ref_coords: dict[tuple[str, str], np.ndarray] = {}
    for protein_key, protein_config in protein_configs.items():
        # NOTE THAT THIS will be by default include all altlocs, as we use them to create a mask
        # for where to judge the maps' correlation. The mask covers every reference structure
        # listed for the protein. All occupancies of a protein share one mask.
        reference_structure_paths = sorted(
            {
                trial.reference_structure_path
                for trial in all_trials
                if trial.reference_structure_path is not None
                and trial.protein.upper() == protein_key.upper()
            }
        )
        protein_ref_coords = get_reference_structure_coords(
            reference_structure_paths, protein_config.selection, protein_key
        )
        if protein_ref_coords is not None:
            for selection in protein_ref_coords.keys():
                ref_coords[(protein_key, selection)] = protein_ref_coords[selection]

    # Calculate RSCC for all trials
    logger.info("Calculating RSCC values for all trials...")
    logger.warning(
        "Note: RSCC is computed on the region around altloc residues (defined by selection)"
    )

    plan = plan_rscc(all_trials, protein_configs, ref_coords)
    group_results = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(process_group)(
            group,
            protein_configs[group.protein],
            group_index,
            selected_residues_only=args.selected_residues_only,
        )
        for group_index, group in enumerate(plan.groups.values())
    )
    # By refined CIF and selection: the row for each density map of the reference, by map ID.
    rows_by_density_map: dict[tuple[str, str], dict[str, dict]] = {}
    n_density_maps: dict[tuple[str, str], int] = {}
    for group, group_rows in zip(plan.groups.values(), group_results, strict=True):
        for row in group_rows:
            key = (row["output_id"], row["selection_id"])
            rows_by_density_map.setdefault(key, {})[group.density_map_id] = row
            n_density_maps[key] = group.n_density_maps
    rows = plan.skipped_rows + [
        combine_density_map_rows(map_rows, n_density_maps[key])
        for key, map_rows in rows_by_density_map.items()
    ]

    logger.info(f"\nCompleted RSCC calculation: {len(rows)} rows")
    write_export(
        args.output_dir,
        load_trial_tables(results_json_paths(args)),
        job="rscc",
        version=1,
        settings={
            "selected_residues_only": args.selected_residues_only,
            "selection_padding": DEFAULT_SELECTION_PADDING,
        },
        metrics=[
            MetricTable(
                name="rscc",
                version=1,
                ids=("output_id", "selection_id", "reference_id"),
                values={"rscc": "float64 or JSON dictionary"},
                rows=rows,
            )
        ],
        selections=list(plan.selections.values()),
        references=list(plan.references.values()),
        strict=args.strict,
    )

    if rows:
        results = pd.DataFrame(rows)
        logger.info(f"Rows by status:\n{results['status'].value_counts().to_string()}")
        if "rscc" in results:
            # A trial with several density maps has a dictionary, which is left out here.
            rscc_values = pd.to_numeric(results["rscc"].where(results["rscc"].map(np.isscalar)))
            logger.info(f"RSCC summary:\n{rscc_values.describe().round(4).to_string()}")


if __name__ == "__main__":
    args = parse_eval_args("Evaluate RSCC on grid search results.")
    main(args)
