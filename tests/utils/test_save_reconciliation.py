"""Black-box tests for reconciled CIF output."""

import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from biotite.structure.io.pdbx import get_structure
from biotite.structure.io.pdbx.cif import CIFFile
from sampleworks.utils.atom_array_utils import load_structure_with_altlocs
from sampleworks.utils.atom_reconciler import AtomReconciler
from sampleworks.utils.guidance_script_arguments import GuidanceConfig
from sampleworks.utils.guidance_script_utils import relabel_model_residues, save_everything

from tests.utils.atom_array_builders import build_test_atom_array


def _guidance_config(output_dir: Path, guidance_type: str = "pure_guidance") -> GuidanceConfig:
    """Build a minimal guidance configuration for save tests.

    Parameters
    ----------
    output_dir
        Directory for serialized outputs.
    guidance_type
        Trajectory scaler identifier.

    Returns
    -------
    GuidanceConfig
        Save-compatible guidance configuration.
    """
    return GuidanceConfig(
        # Not a deposited structure id, so saving never fetches a reference CIF from RCSB.
        protein="example_run",  # placeholder field
        structure=Path("input.cif"),
        density=Path("density.ccp4"),
        model_name="boltz2",  # placeholder field
        guidance_type=guidance_type,
        log_path="test.log",
        output_dir=str(output_dir),
    )


def test_save_restores_input_numbering_and_keeps_model_only_atoms_in_residue(tmp_path: Path):
    """Model-only atoms (e.g. if we add OXT atoms) stay inside their residue even if they aren't at
    the end of the chain."""
    model = build_test_atom_array(
        chain_ids=["A", "A", "A", "A", "A", "A", "B", "B"],
        res_ids=[0, 0, 0, 1, 1, 1, 0, 0],
        atom_names=["N", "CA", "CB", "N", "CA", "OXT", "N", "CA"],
    )
    struct = build_test_atom_array(
        chain_ids=["X", "X", "X", "X", "Y", "Y"],
        res_ids=[365, 365, 366, 366, 20, 20],
        atom_names=["N", "CA", "N", "CA", "N", "CA"],
    )
    reconciler = AtomReconciler.from_arrays(model, struct)
    coords = torch.arange(24, dtype=torch.float32).reshape(1, 8, 3)

    save_everything(
        _guidance_config(tmp_path),
        losses=[],
        template_atom_array=relabel_model_residues(model, struct, reconciler),
        traj_denoised=[],
        traj_next_step=[],
        final_state=coords,
        deposit=None,
    )

    output_path = tmp_path / "refined.cif"
    output = load_structure_with_altlocs(output_path)
    block = CIFFile.read(str(output_path)).block
    atom_ids = block["atom_site"]["id"].as_array().tolist()
    assert output.chain_id.tolist() == ["X"] * 6 + ["Y"] * 2
    assert output.res_id.tolist() == [365, 365, 365, 366, 366, 366, 20, 20]
    assert output.atom_name.tolist() == ["N", "CA", "CB", "N", "CA", "OXT", "N", "CA"]
    assert len(set(atom_ids)) == len(atom_ids) == len(output)
    np.testing.assert_allclose(output.coord, coords[0].numpy())


def test_save_writes_modeled_met_and_input_b_factors_at_mse_position(tmp_path: Path):
    """A MET modeled for an input MSE is written as MET at the input's numbering.

    The loss scored sulfur, so the output says sulfur; matched atoms carry the input's
    B-factors, which are the ones the loss used.
    """
    model = build_test_atom_array(chain_ids=["A", "A"], res_ids=[0, 0], atom_names=["N", "SD"])
    model.res_name[:] = "MET"
    model.element[:] = ["N", "S"]
    unfiltered = build_test_atom_array(
        chain_ids=["B", "B", "B"],
        res_ids=[13, 13, 13],
        atom_names=["N", "SE", "O"],
    )
    unfiltered.res_name[:] = "MSE"
    unfiltered.element[:] = ["N", "Se", "O"]
    unfiltered.hetero[:] = True
    unfiltered.occupancy[:] = [1.0, 1.0, 0.0]
    unfiltered.b_factor[:] = [31.0, 32.0, 33.0]
    struct = unfiltered[unfiltered.occupancy > 0]
    reconciler = AtomReconciler.from_arrays(model, struct)
    coords = torch.tensor([[[1.0, 0.0, 0.0], [7.0, 8.0, 9.0]]])

    save_everything(
        _guidance_config(tmp_path),
        losses=[],
        template_atom_array=relabel_model_residues(model, struct, reconciler),
        traj_denoised=[],
        traj_next_step=[],
        final_state=coords,
        deposit=None,
    )

    output = load_structure_with_altlocs(tmp_path / "refined.cif")
    assert output.chain_id.tolist() == ["B", "B"]
    assert output.res_id.tolist() == [13, 13]
    assert output.res_name.tolist() == ["MET", "MET"]
    assert output.atom_name.tolist() == ["N", "SD"]
    assert output.element.tolist() == ["N", "S"]
    np.testing.assert_allclose(output.b_factor, [31.0, 32.0])
    np.testing.assert_allclose(output.coord, coords[0].numpy())


def test_relabel_fills_gaps_per_offset_and_keeps_model_only_chain():
    """Unmatched residues continue from the matched residue before them.
    A model chain absent from the input keeps the model's labels."""
    model = build_test_atom_array(
        chain_ids=["A"] * 12 + ["B"] * 4,
        res_ids=np.repeat([1, 2, 3, 4, 5, 6, 1, 2], 2).tolist(),
        atom_names=["N", "CA"] * 8,
        b_factor_value=20.0,
    )
    struct = build_test_atom_array(
        chain_ids=["X"] * 4,
        res_ids=[11, 11, 20, 20],
        atom_names=["N", "CA"] * 2,
        b_factor_value=50.0,
    )
    # Distinct sequences so the input chain pairs with A, not the equally long B.
    model.res_name[:] = np.repeat(["GLY", "SER", "TRP", "TYR", "CYS", "HIS", "MET", "MET"], 2)
    struct.res_name[:] = np.repeat(["SER", "TYR"], 2)
    # Model residues 2 and 4 in chain A are the matched ones.
    struct.set_annotation("seq_idx", np.array([1, 1, 3, 3]))

    relabeled = relabel_model_residues(model, struct, AtomReconciler.from_arrays(model, struct))

    assert relabeled.chain_id.tolist() == ["X"] * 12 + ["B"] * 4
    assert relabeled.res_id.tolist() == np.repeat([10, 11, 12, 20, 21, 22, 1, 2], 2).tolist()
    assert relabeled.atom_name.tolist() == model.atom_name.tolist()
    np.testing.assert_allclose(
        relabeled.b_factor, np.repeat([20.0, 50.0, 20.0, 50.0, 20.0, 20.0, 20.0, 20.0], 2)
    )


def test_relabel_numbers_by_the_model_when_gap_residues_reuse_an_input_label(caplog):
    """A gap residue numbered from its neighbor can end up with an existing label. The chain
    then takes the model's numbers, and we warn about it."""
    model = build_test_atom_array(
        chain_ids=["A"] * 3, res_ids=[1, 2, 3], atom_names=["CA"] * 3, b_factor_value=20.0
    )
    struct = build_test_atom_array(
        chain_ids=["X", "X"], res_ids=[11, 12], atom_names=["CA", "CA"], b_factor_value=50.0
    )
    # Model residues 1 and 3 are matched; the gap residue 2 follows residue 1 and would take 12.
    struct.set_annotation("seq_idx", np.array([0, 2]))

    with caplog.at_level(logging.WARNING):
        relabeled = relabel_model_residues(model, struct, AtomReconciler.from_arrays(model, struct))

    assert relabeled.chain_id.tolist() == ["X"] * 3
    assert relabeled.res_id.tolist() == [1, 2, 3]
    assert "repeats residue labels" in caplog.text


def test_relabel_numbers_residues_the_input_lacks_from_their_neighbors():
    """Termini and gap residues predicted under a sequence override get consecutive numbers."""
    model = build_test_atom_array(
        chain_ids=["A"] * 4, res_ids=[1, 2, 3, 4], atom_names=["CA"] * 4, b_factor_value=20.0
    )
    struct = build_test_atom_array(
        chain_ids=["X", "X"], res_ids=[11, 13], atom_names=["CA", "CA"], b_factor_value=50.0
    )
    # Positions in the override sequence, as apply_sequence_override annotates them.
    struct.set_annotation("seq_idx", np.array([1, 3]))

    relabeled = relabel_model_residues(model, struct, AtomReconciler.from_arrays(model, struct))

    assert relabeled.chain_id.tolist() == ["X"] * 4
    assert relabeled.res_id.tolist() == [10, 11, 12, 13]
    np.testing.assert_allclose(relabeled.b_factor, [20.0, 50.0, 20.0, 50.0])


def _read_all_models(path: Path) -> np.ndarray:
    """Read the coordinates of every model in a CIF file.

    Parameters
    ----------
    path
        CIF file to read.

    Returns
    -------
    np.ndarray
        Coordinates, shape ``(models, atoms, 3)``.
    """
    return get_structure(CIFFile.read(str(path)), model=None).coord


def _trajectory_step(step: int, ensemble_size: int, n_atoms: int) -> torch.Tensor:
    """Coordinates for one trajectory step, set to ``step + 0.25 * ensemble_member`` everywhere.

    Parameters
    ----------
    step
        Index of the diffusion step.
    ensemble_size
        Number of ensemble members.
    n_atoms
        Number of atoms per member.

    Returns
    -------
    torch.Tensor
        Coordinates, shape ``(ensemble_size, n_atoms, 3)``.
    """
    member_offsets = 0.25 * torch.arange(ensemble_size, dtype=torch.float32)
    return (step + member_offsets).reshape(ensemble_size, 1, 1).expand(ensemble_size, n_atoms, 3)


@pytest.mark.parametrize("guidance_type", ["pure_guidance", "fk_steering"])
def test_save_maps_each_final_and_trajectory_coordinate_set(tmp_path: Path, guidance_type: str):
    """Every ensemble member of the final state is saved, every tenth trajectory step is saved
    with its own coordinates, and FK steering saves its first particle.
    """
    n_steps, ensemble_size, n_atoms = 21, 3, 2
    model = build_test_atom_array(chain_ids=["A", "A"], res_ids=[0, 0], atom_names=["N", "CA"])
    struct = build_test_atom_array(chain_ids=["B", "B"], res_ids=[365, 365], atom_names=["N", "CA"])
    reconciler = AtomReconciler.from_arrays(model, struct)
    final_coords = -_trajectory_step(7, ensemble_size, n_atoms)  # (ensemble, atoms, 3)
    # Next-step coordinates are offset from denoised ones so the two trajectories differ.
    denoised = [_trajectory_step(i, ensemble_size, n_atoms) for i in range(n_steps)]
    next_step = [_trajectory_step(i, ensemble_size, n_atoms) + 1000.0 for i in range(n_steps)]
    if guidance_type == "fk_steering":
        # Two particles per step, (particles, ensemble, atoms, 3); only particle 0 is saved.
        denoised = [torch.stack([coords, coords + 500.0]) for coords in denoised]
        next_step = [torch.stack([coords, coords + 500.0]) for coords in next_step]

    save_everything(
        _guidance_config(tmp_path, guidance_type),
        losses=[None, 0.5],
        template_atom_array=relabel_model_residues(model, struct, reconciler),
        traj_denoised=denoised,
        traj_next_step=next_step,
        final_state=final_coords,
        deposit=None,
    )

    np.testing.assert_allclose(_read_all_models(tmp_path / "refined.cif"), final_coords.numpy())
    output = load_structure_with_altlocs(tmp_path / "refined.cif")
    assert output.chain_id.tolist() == ["B", "B"]
    assert output.res_id.tolist() == [365, 365]

    saved_steps = [0, 10, 20]
    for subdir, offset in [("denoised", 0.0), ("next_step", 1000.0)]:
        trajectory_dir = tmp_path / "trajectory" / subdir
        expected_names = {f"trajectory_{step}.cif" for step in saved_steps}
        assert {path.name for path in trajectory_dir.iterdir()} == expected_names
        for step in saved_steps:
            path = trajectory_dir / f"trajectory_{step}.cif"
            expected = _trajectory_step(step, ensemble_size, n_atoms) + offset
            np.testing.assert_allclose(_read_all_models(path), expected.numpy())
            assert load_structure_with_altlocs(path).res_id.tolist() == [365, 365]

    assert (tmp_path / "losses.txt").read_text() == "step,loss\n0,NA\n1,0.5\n"
