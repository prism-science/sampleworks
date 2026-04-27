# NOTE: ty uses pyproject overrides (see [tool.ty.overrides] in pyproject.toml)
# for file-level suppression of optional attribute access diagnostics.
# We access a bunch of attributes from atoms in AtomArrays which by construction exist,
# but static analysis can't always prove that.
import argparse
import itertools
from collections.abc import Callable

import numpy as np
import pandas as pd
from atomworks.io.transforms.atom_array import ensure_atom_array_stack
from biotite.structure import AtomArray, index_distance
from biotite.structure.io.pdbx import CIFFile, get_structure
from loguru import logger
from peppr.bounds import get_distance_bounds
from sampleworks.eval.export_utils import MetricStatus, MetricTable, write_export
from sampleworks.eval.grid_search_eval_utils import (
    load_trial_tables,
    parse_eval_args,
    results_json_paths,
    setup_evaluation_parameters,
)
from scipy.special import comb
from tqdm import tqdm


# The following two methods, bond_length_violations and bond_angle_violations, are
# modified from https://github.com/aivant/peppr/blob/main/src/peppr/metric.py, MIT license
# at commit eae9c39
def bond_length_violations(pose: AtomArray, tolerance: float = 0.1) -> tuple[float, pd.DataFrame]:
    """
    Calculate the percentage of bonds that are outside acceptable ranges.

    Parameters
    ----------
    pose : AtomArray
        The structure to evaluate.
    tolerance : float, optional,
        relative tolerance for deviation from ideal values, by default 0.1

    Returns
    -------
    invalid fraction: float
        Percentage of bonds outside acceptable ranges (0.0 to 1.0).
    outlier_info : pd.DataFrame
        DataFrame containing information about the outliers, including atom indices and distances.
    """
    bounds = check_pose_and_get_bounds(pose)

    bond_indices = np.sort(pose.bonds.as_array()[:, :2], axis=1)
    if len(bond_indices) == 0:
        return np.nan, pd.DataFrame()

    bond_lengths = index_distance(pose, bond_indices)
    # The bounds matrix has the lower bounds in the lower triangle
    # and the upper bounds in the upper triangle
    lower_bounds = bounds[bond_indices[:, 1], bond_indices[:, 0]]
    upper_bounds = bounds[bond_indices[:, 0], bond_indices[:, 1]]
    invalid_mask = (bond_lengths < lower_bounds * (1 - tolerance)) | (
        bond_lengths > upper_bounds * (1 + tolerance)
    )

    outlier_info = []
    for bond, bond_length in zip(bond_indices[invalid_mask], bond_lengths[invalid_mask]):
        atom1 = pose[bond[0]]
        atom2 = pose[bond[1]]
        lower_bound = bounds[bond[1], bond[0]].item()
        upper_bound = bounds[bond[0], bond[1]].item()
        outlier_info.append(
            {
                "atom1_residue_id": atom1.res_id.item(),
                "atom1_residue_name": atom1.res_name.item(),
                "atom1_chain_id": atom1.chain_id.item(),
                "atom1_atom_id": atom1.atom_name.item(),
                "atom2_residue_id": atom2.res_id.item(),
                "atom2_residue_name": atom2.res_name.item(),
                "atom2_chain_id": atom2.chain_id.item(),
                "atom2_atom_id": atom2.atom_name.item(),
                "bond_length": bond_length.item(),
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
            }
        )

    # todo modify to return the actual list of violators

    invalid_fraction = float(
        np.count_nonzero(invalid_mask) / np.count_nonzero(np.isfinite(lower_bounds))
    )

    return invalid_fraction, pd.DataFrame(outlier_info)


def check_pose_and_get_bounds(pose: AtomArray):
    if pose.array_length() == 0:
        raise ValueError("The structure is empty.")

    if not pose.bonds:
        logger.error(
            "Models must have bonds, use "
            "`biotite.structure.io.pdbx.get_structure(..., include_bonds=True)`"
        )
        raise ValueError("The structure does not have bonds.")

    # this fetches values from RDKit, raises BadStructureError if the structure is bad
    bounds = get_distance_bounds(pose)
    return bounds


def bond_angle_violations(pose: AtomArray, tolerance: float = 0.1) -> tuple[float, pd.DataFrame]:
    """
    Calculate the percentage of bonds that are outside acceptable ranges.
    Note that the method is actually to compute distance violations between two
    most commonly unbonded atoms. That is, given an atom A which is bonded to two atoms B and C,
    the method computes the distance between B and C and compares it to the ideal distance between
    B and C. If the distance is outside the acceptable range, the angle is implicitly an outlier.
    However, as a result, we don't report the bond angle, and it is possible that one or both of the
    bond lengths is an outlier, without the angle itself being an outlier.

    Parameters
    ----------
    pose : AtomArray
        The structure to evaluate.
    tolerance : float, optional,
        relative tolerance for deviation from ideal values, by default 0.1

    Returns
    -------
    invalid_fraction : float
        the fraction of bond angles outside the acceptable range (0.0 to 1.0)
    outlier_info : pd.DataFrame
        DataFrame containing information about the outliers, including atom indices and distances.
    """
    bounds = check_pose_and_get_bounds(pose)

    # in bond_length_violations, bonds are fetched from the reference structure,
    # but we don't have one here.
    all_bonds, _ = pose.bonds.get_all_bonds()
    # For a bond angle 'ABC', this list contains the atom indices for 'A' and 'C'
    bond_indices = []
    center_indices = []
    for center_index, bonded_indices in enumerate(all_bonds):
        # Remove padding values
        bonded_indices = bonded_indices[bonded_indices != -1]
        bond_indices.extend(itertools.combinations(bonded_indices, 2))
        center_indices.extend([center_index] * int(comb(len(bonded_indices), 2, exact=True)))

    if len(bond_indices) == 0:
        return np.nan, pd.DataFrame()

    bond_indices = np.sort(bond_indices, axis=1)
    center_indices = np.array(center_indices)

    bond_lengths = index_distance(pose, bond_indices)
    # The bounds matrix has the lower bounds in the lower triangle
    # and the upper bounds in the upper triangle
    # NOTE that the bounds matrix is computed s.t. there are bounds even for non-bonded atoms
    # so what we're really doing is checking if the atom-atom distance spanned by two bonds
    # with one atom in common (the open end of the triangle) is within the bounds
    lower_bounds = bounds[bond_indices[:, 1], bond_indices[:, 0]]
    upper_bounds = bounds[bond_indices[:, 0], bond_indices[:, 1]]
    invalid_mask = (bond_lengths < lower_bounds * (1 - tolerance)) | (
        bond_lengths > upper_bounds * (1 + tolerance)
    )

    outlier_info = []
    for bond, bond_length, center_index in zip(
        bond_indices[invalid_mask], bond_lengths[invalid_mask], center_indices[invalid_mask]
    ):
        center_atom = pose[center_index]
        atom1 = pose[bond[0]]
        atom2 = pose[bond[1]]
        lower_bound = bounds[bond[1], bond[0]].item()
        upper_bound = bounds[bond[0], bond[1]].item()
        outlier_info.append(
            {
                "atom1_residue_id": atom1.res_id.item(),
                "atom1_residue_name": atom1.res_name.item(),
                "atom1_chain_id": atom1.chain_id.item(),
                "atom1_atom_id": atom1.atom_name.item(),
                "atom2_residue_id": atom2.res_id.item(),
                "atom2_residue_name": atom2.res_name.item(),
                "atom2_chain_id": atom2.chain_id.item(),
                "atom2_atom_id": atom2.atom_name.item(),
                "center_atom_residue_id": center_atom.res_id.item(),
                "center_atom_residue_name": center_atom.res_name.item(),
                "center_atom_chain_id": center_atom.chain_id.item(),
                "center_atom_atom_id": center_atom.atom_name.item(),
                "outer_atom_distance": bond_length.item(),
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
            }
        )

    invalid_fraction = float(
        np.count_nonzero(invalid_mask) / np.count_nonzero(np.isfinite(lower_bounds))
    )
    return invalid_fraction, pd.DataFrame(outlier_info)


def outlier_table(
    name: str, atoms: tuple[str, ...], distance_column: str, rows: list[dict]
) -> MetricTable:
    """Describe an outlier table of the export.

    Parameters
    ----------
    name
        Name of the table.
    atoms
        Column prefix of each atom of an outlier, such as ``atom1``. Each atom is identified
        by its chain, residue number, residue name and atom name.
    distance_column
        Column with the distance that is outside its bounds.
    rows
        One row per outlier.

    Returns
    -------
    MetricTable
        The table, without ``status`` and ``reason`` columns.
    """
    atom_columns = [
        f"{atom}_{column}"
        for atom in atoms
        for column in ("chain_id", "residue_id", "residue_name", "atom_id")
    ]
    return MetricTable(
        name=name,
        version=1,
        ids=("output_id", "ensemble_member", *atom_columns),
        values=dict.fromkeys((distance_column, "lower_bound", "upper_bound"), "float64"),
        rows=rows,
        has_status=False,
    )


def check_ensemble_member(
    check: Callable[[AtomArray, float], tuple[float, pd.DataFrame]],
    pose: AtomArray,
    ids: dict[str, object],
    tolerance: float,
) -> tuple[dict, list[dict]]:
    """Run one check on one ensemble member of a refined CIF.

    Parameters
    ----------
    check
        ``bond_length_violations`` or ``bond_angle_violations``.
    pose
        The ensemble member, with bonds.
    ids
        The ``output_id`` and ``ensemble_member`` of the rows.
    tolerance
        Relative tolerance for the deviation of a distance from its RDKit bounds.

    Returns
    -------
    tuple[dict, list[dict]]
        The row with the fraction of outliers, and one row per outlier. The first row has
        the status ``error`` if the check raises, and ``undefined`` if the ensemble member
        has nothing to check. There are no outlier rows then.
    """
    try:
        outlier_fraction, outliers = check(pose, tolerance)
    except Exception as error:
        return {**ids, "status": MetricStatus.ERROR, "reason": str(error)}, []
    if np.isnan(outlier_fraction):
        reason = "the ensemble member has no bonds or bond angles to check"
        return {**ids, "status": MetricStatus.UNDEFINED, "reason": reason}, []
    fraction_row = {**ids, "status": MetricStatus.SUCCESS, "outlier_fraction": outlier_fraction}
    return fraction_row, [{**ids, **outlier} for outlier in outliers.to_dict("records")]


def main(args: argparse.Namespace):
    # The unused variable is a list of ProteinConfigs, not used yet in this script
    all_trials, _ = setup_evaluation_parameters(args)

    # The check behind each of the tables ``bond_length`` and ``bond_angle``. The outliers
    # that a check finds are written to ``<table>_outliers``.
    checks = {"bond_length": bond_length_violations, "bond_angle": bond_angle_violations}
    rows: dict[str, list[dict]] = {
        name: [] for check in checks for name in (check, f"{check}_outliers")
    }
    # TODO parallelize this with joblib
    for trial in tqdm(all_trials):
        try:
            ciffile = CIFFile.read(trial.refined_cif_path)
            structures = ensure_atom_array_stack(get_structure(ciffile, include_bonds=True))
            # The model numbers of the CIF, which are expected to be in ascending order, as
            # sampleworks writes them. ``structures`` has the models in the order of the file.
            model_numbers = ciffile.block["atom_site"]["pdbx_PDB_model_num"].as_array(int)
            ensemble_members = list(zip(np.unique(model_numbers).tolist(), structures, strict=True))
        except Exception as error:
            logger.error(f"Cannot read {trial.refined_cif_path}: {error}")
            for name, ensemble_member in itertools.product(checks, trial.ensemble_members):
                rows[name].append(
                    {
                        "output_id": trial.output_id,
                        "ensemble_member": ensemble_member,
                        "status": MetricStatus.ERROR,
                        "reason": str(error),
                    }
                )
            continue
        for ensemble_member, pose in ensemble_members:
            ids = {"output_id": trial.output_id, "ensemble_member": ensemble_member}
            for name, check in checks.items():
                fraction_row, outlier_rows = check_ensemble_member(
                    check, pose, ids, args.bond_tolerance
                )
                rows[name].append(fraction_row)
                rows[f"{name}_outliers"] += outlier_rows

    fraction_tables = [
        MetricTable(
            name=name,
            version=1,
            ids=("output_id", "ensemble_member"),
            values={"outlier_fraction": "float64"},
            rows=rows[name],
        )
        for name in checks
    ]
    outlier_tables = [
        outlier_table(
            "bond_length_outliers", ("atom1", "atom2"), "bond_length", rows["bond_length_outliers"]
        ),
        outlier_table(
            "bond_angle_outliers",
            ("atom1", "atom2", "center_atom"),
            "outer_atom_distance",
            rows["bond_angle_outliers"],
        ),
    ]
    write_export(
        args.output_dir,
        load_trial_tables(results_json_paths(args)),
        job="bond_geometry",
        version=1,
        settings={"tolerance": args.bond_tolerance},
        metrics=[*fraction_tables, *outlier_tables],
        strict=args.strict,
    )


if __name__ == "__main__":
    eval_args = parse_eval_args(
        description="Evaluate bond angle and length outliers on grid search results."
    )
    main(eval_args)
