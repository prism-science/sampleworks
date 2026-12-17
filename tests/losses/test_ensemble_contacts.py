"""Behaviour of the ensemble-coupled flat-bottom distance-restraint loss."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray
from sampleworks.core.losses.ensemble_contacts import (
    build_ensemble_contacts_loss,
    EnsembleContactsLossFunction,
)
from sampleworks.core.losses.options import EnsembleContactsOptions
from sampleworks.core.losses.protocol import LossInputs


def poly_alanine(n_residues: int) -> AtomArray:
    """A chain of ``n_residues`` alanines; coordinates are set per test, not here."""
    atom_array = AtomArray(n_residues * 2)
    atom_array.coord = np.zeros((n_residues * 2, 3), dtype=np.float32)
    atom_array.chain_id = np.asarray(["A"] * (n_residues * 2))
    atom_array.res_id = np.asarray([r + 1 for r in range(n_residues) for _ in range(2)])
    atom_array.res_name = np.asarray(["ALA"] * (n_residues * 2))
    atom_array.atom_name = np.asarray(["CA", "CB"] * n_residues)
    atom_array.element = np.asarray(["C"] * (n_residues * 2))
    atom_array.hetero = np.zeros(n_residues * 2, dtype=bool)
    return atom_array


def loss_inputs_for(atom_array: AtomArray) -> LossInputs:
    """Minimal ``LossInputs`` carrying ``atom_array`` as the model topology."""
    n_atoms = atom_array.array_length()
    return LossInputs(
        elements=torch.zeros(1, n_atoms, dtype=torch.long),
        b_factors=torch.zeros(1, n_atoms),
        occupancies=torch.ones(1, n_atoms),
        input_coords=torch.as_tensor(atom_array.coord, dtype=torch.float32).unsqueeze(0),
        atom_array=atom_array,
    )


def write_restraints(tmp_path, restraints):
    """Write a restraints JSON and return its path."""
    path = tmp_path / "restraints.json"
    path.write_text(
        json.dumps({"atom_type": "CB", "index_base": 1, "restraints": list(restraints)})
    )
    return path


def score(loss: EnsembleContactsLossFunction, coords: torch.Tensor) -> float:
    """Evaluate ``loss`` on an ensemble of coordinates shaped (members, atoms, 3)."""
    n_members, n_atoms = coords.shape[0], coords.shape[1]
    return float(
        loss(
            coords,
            torch.zeros(n_members, n_atoms, dtype=torch.long),
            torch.zeros(n_members, n_atoms),
            torch.ones(n_members, n_atoms),
        )
    )


def cb_index(residue: int) -> int:
    """Atom index of residue ``residue``'s CB, counting residues from 1."""
    return (residue - 1) * 2 + 1


def ensemble_with_distances(n_residues: int, *member_distances) -> torch.Tensor:
    """Build an ensemble placing two restrained pairs at the distances given per member.

    Each member is described by ``(distance_1_2, distance_3_4)``: residues 1 and 2 are put
    that far apart along x, and residues 3 and 4 that far apart along y, well away from the
    first pair so the two restraints cannot interact.
    """
    members = []
    for first_gap, second_gap in member_distances:
        coords = np.zeros((n_residues * 2, 3), dtype=np.float32)
        coords[cb_index(1)] = (0.0, 0.0, 0.0)
        coords[cb_index(2)] = (first_gap, 0.0, 0.0)
        coords[cb_index(3)] = (0.0, 0.0, 100.0)
        coords[cb_index(4)] = (0.0, second_gap, 100.0)
        members.append(coords)
    return torch.as_tensor(np.stack(members), dtype=torch.float32)


@pytest.fixture
def two_exclusive_restraints(tmp_path):
    """Two restraints on disjoint residue pairs, each with an 5 A upper bound."""
    return write_restraints(
        tmp_path,
        [
            {"i": 1, "j": 2, "upper": 5.0, "weight": 1.0},
            {"i": 3, "j": 4, "upper": 5.0, "weight": 1.0},
        ],
    )


def prepared_loss(path, **kwargs) -> EnsembleContactsLossFunction:
    """An ``EnsembleContactsLossFunction`` prepared against a six-residue chain."""
    loss = EnsembleContactsLossFunction(path, **kwargs)
    loss.prepare(loss_inputs_for(poly_alanine(6)))
    return loss


def test_r6_rewards_splitting_the_ensemble_where_mean_does_not(two_exclusive_restraints):
    """Two restraints no one structure can meet are better met by two different members.

    This is the whole reason the loss exists. A split ensemble, where each member satisfies
    one restraint and violates the other, is scored better than a uniform ensemble under the
    r^-6 reduction. Averaging per-member scores cannot tell the two apart, because it only
    ever asks what each member does on its own.
    """
    split = ensemble_with_distances(6, (3.0, 20.0), (20.0, 3.0))
    uniform = ensemble_with_distances(6, (3.0, 20.0), (3.0, 20.0))

    r6 = prepared_loss(two_exclusive_restraints, reduction="r6")
    assert score(r6, split) < score(r6, uniform)

    averaged = prepared_loss(two_exclusive_restraints, reduction="mean")
    assert score(averaged, split) == pytest.approx(score(averaged, uniform))


def test_split_ensemble_scores_zero_under_r6(two_exclusive_restraints):
    """With one member inside each bound, the r^-6 distance is inside the bound too."""
    split = ensemble_with_distances(6, (3.0, 20.0), (20.0, 3.0))
    r6 = prepared_loss(two_exclusive_restraints, reduction="r6")
    assert score(r6, split) == pytest.approx(0.0, abs=1e-6)


def test_flat_bottom_is_exactly_zero_inside_the_bound(two_exclusive_restraints):
    """Distances anywhere inside the upper bound carry no penalty and no gradient."""
    r6 = prepared_loss(two_exclusive_restraints, reduction="r6")
    close = ensemble_with_distances(6, (1.0, 1.0))
    mid = ensemble_with_distances(6, (4.5, 4.5))
    assert score(r6, close) == pytest.approx(0.0, abs=1e-6)
    assert score(r6, mid) == pytest.approx(0.0, abs=1e-6)

    coords = ensemble_with_distances(6, (4.0, 4.0)).requires_grad_(True)
    n_members, n_atoms = coords.shape[0], coords.shape[1]
    r6(
        coords,
        torch.zeros(n_members, n_atoms, dtype=torch.long),
        torch.zeros(n_members, n_atoms),
        torch.ones(n_members, n_atoms),
    ).backward()
    assert torch.allclose(coords.grad, torch.zeros_like(coords.grad))


def test_violation_grows_with_distance_outside_the_bound(two_exclusive_restraints):
    """Outside the bound the penalty rises monotonically."""
    r6 = prepared_loss(two_exclusive_restraints, reduction="r6")
    scores = [score(r6, ensemble_with_distances(6, (gap, gap))) for gap in (6.0, 8.0, 12.0)]
    assert scores[0] < scores[1] < scores[2]


def test_gradient_reaches_the_restrained_atoms(two_exclusive_restraints):
    """A violated restraint pulls on both of its atoms and leaves others alone."""
    r6 = prepared_loss(two_exclusive_restraints, reduction="r6")
    coords = ensemble_with_distances(6, (20.0, 20.0)).requires_grad_(True)
    n_members, n_atoms = coords.shape[0], coords.shape[1]
    r6(
        coords,
        torch.zeros(n_members, n_atoms, dtype=torch.long),
        torch.zeros(n_members, n_atoms),
        torch.ones(n_members, n_atoms),
    ).backward()
    for residue in (1, 2, 3, 4):
        assert coords.grad[0, cb_index(residue)].abs().sum() > 0
    assert coords.grad[0, cb_index(5)].abs().sum() == pytest.approx(0.0)


def test_kth_reduction_holds_more_than_one_member_to_each_restraint(two_exclusive_restraints):
    """Requiring two members to satisfy a restraint rejects an ensemble where one does."""
    one_member_close = ensemble_with_distances(6, (3.0, 3.0), (20.0, 20.0))
    both_close = ensemble_with_distances(6, (3.0, 3.0), (3.0, 3.0))

    lenient = prepared_loss(two_exclusive_restraints, reduction="kth", min_satisfying_members=1)
    assert score(lenient, one_member_close) == pytest.approx(0.0, abs=1e-6)

    strict = prepared_loss(two_exclusive_restraints, reduction="kth", min_satisfying_members=2)
    assert score(strict, one_member_close) > 0.0
    assert score(strict, both_close) == pytest.approx(0.0, abs=1e-6)


def test_lower_bound_penalises_atoms_on_top_of_each_other(tmp_path):
    """A steric floor is the one bound that applies below the flat region."""
    path = write_restraints(tmp_path, [{"i": 1, "j": 2, "upper": 8.0, "weight": 1.0}])
    with_floor = prepared_loss(path, reduction="r6", lower_bound=3.0)
    assert score(with_floor, ensemble_with_distances(6, (0.5, 0.0))) > 0.0
    assert score(with_floor, ensemble_with_distances(6, (5.0, 0.0))) == pytest.approx(0.0, abs=1e-6)


def test_single_structure_is_treated_as_a_one_member_ensemble(two_exclusive_restraints):
    """Coordinates without a batch dimension score the same as a one-member ensemble."""
    r6 = prepared_loss(two_exclusive_restraints, reduction="r6")
    ensemble = ensemble_with_distances(6, (20.0, 20.0))
    assert score(r6, ensemble) == pytest.approx(score(r6, ensemble[0]))


def test_scoring_before_prepare_is_an_error(two_exclusive_restraints):
    """The restraints name residues, which mean nothing until a topology resolves them."""
    loss = EnsembleContactsLossFunction(two_exclusive_restraints)
    with pytest.raises(RuntimeError, match="prepare"):
        score(loss, ensemble_with_distances(6, (3.0, 3.0)))


def test_restraints_for_a_different_sequence_are_rejected(tmp_path):
    """Pair indices count along a chain, so a different chain length must not resolve."""
    path = tmp_path / "restraints.json"
    path.write_text(
        json.dumps(
            {
                "atom_type": "CB",
                "index_base": 1,
                "sequence": "AAAAAAAAAA",
                "restraints": [{"i": 1, "j": 2, "upper": 5.0, "weight": 1.0}],
            }
        )
    )
    loss = EnsembleContactsLossFunction(path)
    with pytest.raises(ValueError, match="10-residue chain"):
        loss.prepare(loss_inputs_for(poly_alanine(6)))


def test_builder_rejects_a_missing_restraints_path():
    """The loss cannot be built without the restraints it exists to apply."""
    with pytest.raises(ValueError, match="restraints-path"):
        build_ensemble_contacts_loss(EnsembleContactsOptions(), context=None)


def test_options_reject_an_unknown_reduction():
    """Only the reductions the loss implements are accepted."""
    with pytest.raises(ValueError, match="reduction"):
        EnsembleContactsOptions(restraints_path="x.json", reduction="median")
