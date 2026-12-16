"""Behaviour of the DCA / coevolutionary contact-restraint loss."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray

from sampleworks.core.losses.dca_contacts import (
    DCAContactsLossFunction,
    build_dca_contacts_loss,
)
from sampleworks.core.losses.options import DCAContactsOptions
from sampleworks.core.losses.protocol import LossInputs


def poly_alanine(n_residues: int, spacing: float = 4.0) -> AtomArray:
    """A chain of ``n_residues`` alanines whose CB atoms lie on a line, ``spacing`` apart."""
    atom_array = AtomArray(n_residues * 2)
    coords = np.zeros((n_residues * 2, 3), dtype=np.float32)
    chain_ids, res_ids, res_names, atom_names, elements = [], [], [], [], []
    for residue in range(n_residues):
        for offset, (name, element) in enumerate((("CA", "C"), ("CB", "C"))):
            index = residue * 2 + offset
            coords[index] = (residue * spacing, float(offset), 0.0)
            chain_ids.append("A")
            res_ids.append(residue + 1)
            res_names.append("ALA")
            atom_names.append(name)
            elements.append(element)
    atom_array.coord = coords
    atom_array.chain_id = np.asarray(chain_ids)
    atom_array.res_id = np.asarray(res_ids)
    atom_array.res_name = np.asarray(res_names)
    atom_array.atom_name = np.asarray(atom_names)
    atom_array.element = np.asarray(elements)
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


def write_restraints(tmp_path, attractive=(), repulsive=()):
    """Write a restraints JSON and return its path."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "contacts.json"
    path.write_text(
        json.dumps(
            {
                "atom_type": "CB",
                "index_base": 1,
                "attractive": list(attractive),
                "repulsive": list(repulsive),
            }
        )
    )
    return path


def score(loss: DCAContactsLossFunction, coords: torch.Tensor) -> float:
    """Evaluate ``loss`` on one set of coordinates."""
    n_atoms = coords.shape[1]
    return float(
        loss(
            coords,
            torch.zeros(1, n_atoms, dtype=torch.long),
            torch.zeros(1, n_atoms),
            torch.ones(1, n_atoms),
        )
    )


def prepared_loss(tmp_path, atom_array, **kwargs) -> DCAContactsLossFunction:
    """Build and prepare a loss over ``atom_array``."""
    loss = DCAContactsLossFunction(contacts_path=write_restraints(tmp_path, **kwargs))
    loss.prepare(loss_inputs_for(atom_array))
    return loss


def test_satisfied_restraint_costs_nothing(tmp_path):
    """A pair already inside its window contributes no penalty."""
    atom_array = poly_alanine(6, spacing=4.0)
    # Residues 1 and 2 have CB atoms 4.0 A apart, inside [3.2, 8.0].
    loss = prepared_loss(
        tmp_path, atom_array, attractive=[{"i": 1, "j": 2, "lower": 3.2, "upper": 8.0}]
    )
    coords = torch.as_tensor(atom_array.coord, dtype=torch.float32).unsqueeze(0)
    assert score(loss, coords) == pytest.approx(0.0, abs=1e-6)


def test_attractive_restraint_penalizes_distance_beyond_window(tmp_path):
    """A single pair held apart costs the squared overshoot, weights being normalized."""
    atom_array = poly_alanine(6, spacing=4.0)
    # Residues 1 and 4 are 12.0 A apart: 4.0 A beyond the 8.0 A upper bound.
    loss = prepared_loss(
        tmp_path, atom_array, attractive=[{"i": 1, "j": 4, "lower": 3.2, "upper": 8.0}]
    )
    coords = torch.as_tensor(atom_array.coord, dtype=torch.float32).unsqueeze(0)
    assert score(loss, coords) == pytest.approx(4.0**2, rel=1e-4)


def test_weights_are_normalized_across_restraints(tmp_path):
    """Two identical violations score the same as one: the loss is a weighted mean."""
    atom_array = poly_alanine(8, spacing=4.0)
    one = prepared_loss(
        tmp_path / "a",
        atom_array,
        attractive=[{"i": 1, "j": 4, "lower": 3.2, "upper": 8.0}],
    )
    two = prepared_loss(
        tmp_path / "b",
        atom_array,
        attractive=[
            {"i": 1, "j": 4, "lower": 3.2, "upper": 8.0},
            {"i": 5, "j": 8, "lower": 3.2, "upper": 8.0},
        ],
    )
    coords = torch.as_tensor(atom_array.coord, dtype=torch.float32).unsqueeze(0)
    assert score(two, coords) == pytest.approx(score(one, coords), rel=1e-4)


def test_repulsive_restraint_has_no_upper_bound(tmp_path):
    """A pair beyond a repulsive floor costs nothing however far apart it is."""
    atom_array = poly_alanine(10, spacing=4.0)
    # Residues 1 and 10 are 36 A apart, far beyond the 11.0 A floor.
    loss = prepared_loss(tmp_path, atom_array, repulsive=[{"i": 1, "j": 10, "lower": 11.0}])
    coords = torch.as_tensor(atom_array.coord, dtype=torch.float32).unsqueeze(0)
    assert score(loss, coords) == pytest.approx(0.0, abs=1e-6)


def test_repulsive_restraint_penalizes_contact(tmp_path):
    """A pair inside a repulsive floor costs the squared shortfall."""
    atom_array = poly_alanine(6, spacing=4.0)
    # Residues 1 and 3 are 8.0 A apart: 3.0 A inside the 11.0 A floor.
    loss = prepared_loss(tmp_path, atom_array, repulsive=[{"i": 1, "j": 3, "lower": 11.0}])
    coords = torch.as_tensor(atom_array.coord, dtype=torch.float32).unsqueeze(0)
    assert score(loss, coords) == pytest.approx(3.0**2, rel=1e-4)


def test_gradient_pulls_an_attractive_pair_together(tmp_path):
    """The gradient on a too-distant pair reduces their separation."""
    atom_array = poly_alanine(6, spacing=4.0)
    loss = prepared_loss(
        tmp_path, atom_array, attractive=[{"i": 1, "j": 4, "lower": 3.2, "upper": 8.0}]
    )
    coords = torch.as_tensor(atom_array.coord, dtype=torch.float32).unsqueeze(0)
    coords.requires_grad_(True)
    loss(
        coords,
        torch.zeros(1, 12, dtype=torch.long),
        torch.zeros(1, 12),
        torch.ones(1, 12),
    ).backward()

    stepped = (coords - 0.01 * coords.grad).detach()
    before = torch.linalg.vector_norm(coords[0, 1] - coords[0, 7]).item()
    after = torch.linalg.vector_norm(stepped[0, 1] - stepped[0, 7]).item()
    assert after < before


def test_restraints_for_another_sequence_are_rejected(tmp_path):
    """Mostly unresolvable positions raise rather than silently shrinking the set."""
    atom_array = poly_alanine(5)
    path = write_restraints(
        tmp_path,
        attractive=[
            {"i": 1, "j": 2, "lower": 3.2, "upper": 8.0},
            {"i": 1, "j": 40, "lower": 3.2, "upper": 8.0},
            {"i": 2, "j": 50, "lower": 3.2, "upper": 8.0},
            {"i": 3, "j": 60, "lower": 3.2, "upper": 8.0},
        ],
    )
    loss = DCAContactsLossFunction(contacts_path=path)
    with pytest.raises(ValueError, match="different sequence or chain"):
        loss.prepare(loss_inputs_for(atom_array))


def test_a_few_absent_residues_are_tolerated(tmp_path):
    """Dropping one pair of several is missing density, not a mismatched file."""
    atom_array = poly_alanine(12)
    loss = prepared_loss(
        tmp_path,
        atom_array,
        attractive=[
            {"i": 1, "j": 4, "lower": 3.2, "upper": 8.0},
            {"i": 2, "j": 5, "lower": 3.2, "upper": 8.0},
            {"i": 3, "j": 6, "lower": 3.2, "upper": 8.0},
            {"i": 4, "j": 7, "lower": 3.2, "upper": 8.0},
            {"i": 1, "j": 99, "lower": 3.2, "upper": 8.0},
        ],
    )
    assert loss._pairs.shape[0] == 4


def test_annealing_scales_the_loss_to_zero(tmp_path):
    """``at_progress`` ramps the restraints off by ``stop_progress``."""
    atom_array = poly_alanine(6, spacing=4.0)
    path = write_restraints(
        tmp_path, attractive=[{"i": 1, "j": 4, "lower": 3.2, "upper": 8.0}]
    )
    loss = DCAContactsLossFunction(contacts_path=path, stop_progress=0.5)
    loss.prepare(loss_inputs_for(atom_array))
    coords = torch.as_tensor(atom_array.coord, dtype=torch.float32).unsqueeze(0)

    assert score(loss.at_progress(0.0), coords) > 0.0
    assert score(loss.at_progress(0.5), coords) == pytest.approx(0.0, abs=1e-6)
    assert score(loss.at_progress(1.0), coords) == pytest.approx(0.0, abs=1e-6)


def test_call_before_prepare_raises(tmp_path):
    """Scoring without the model atoms is a programming error, not a silent zero."""
    path = write_restraints(tmp_path, attractive=[{"i": 1, "j": 2}])
    loss = DCAContactsLossFunction(contacts_path=path)
    with pytest.raises(RuntimeError, match="prepare"):
        score(loss, torch.zeros(1, 4, 3))


def test_builder_requires_an_existing_file(tmp_path):
    """A missing restraints file fails at build time."""
    options = DCAContactsOptions(contacts_path=str(tmp_path / "absent.json"))
    with pytest.raises(FileNotFoundError):
        build_dca_contacts_loss(options, context=None)


def test_builder_requires_contacts_path():
    """The loss cannot be built without restraints."""
    with pytest.raises(ValueError, match="contacts-path"):
        build_dca_contacts_loss(DCAContactsOptions(), context=None)


def write_restraints_with_sequence(tmp_path, sequence, attractive=()):
    """Write a restraints JSON recording the sequence its indices count along."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "contacts.json"
    path.write_text(
        json.dumps(
            {
                "atom_type": "CB",
                "index_base": 1,
                "sequence": sequence,
                "attractive": list(attractive),
                "repulsive": [],
            }
        )
    )
    return path


def test_matching_sequence_is_accepted(tmp_path):
    """A model whose residues match the recorded sequence prepares normally."""
    atom_array = poly_alanine(6)
    path = write_restraints_with_sequence(
        tmp_path, "A" * 6, attractive=[{"i": 1, "j": 4, "lower": 3.2, "upper": 8.0}]
    )
    loss = DCAContactsLossFunction(contacts_path=path)
    loss.prepare(loss_inputs_for(atom_array))
    assert loss._pairs.shape[0] == 1


def test_model_with_extra_residues_is_rejected(tmp_path):
    """A predictor that models residues the deposit lacks shifts every later index."""
    atom_array = poly_alanine(8)
    path = write_restraints_with_sequence(
        tmp_path, "A" * 6, attractive=[{"i": 1, "j": 4, "lower": 3.2, "upper": 8.0}]
    )
    loss = DCAContactsLossFunction(contacts_path=path)
    with pytest.raises(ValueError, match="6-residue chain but chain A of the model has 8"):
        loss.prepare(loss_inputs_for(atom_array))


def test_same_length_different_sequence_is_rejected(tmp_path):
    """Equal residue counts do not mean the same residues."""
    atom_array = poly_alanine(6)
    path = write_restraints_with_sequence(
        tmp_path, "AAGGAA", attractive=[{"i": 1, "j": 4, "lower": 3.2, "upper": 8.0}]
    )
    loss = DCAContactsLossFunction(contacts_path=path)
    with pytest.raises(ValueError, match="differs from the sequence"):
        loss.prepare(loss_inputs_for(atom_array))


def test_restraints_without_a_recorded_sequence_still_prepare(tmp_path):
    """Files built before the sequence was recorded keep working, with a warning."""
    atom_array = poly_alanine(6)
    loss = prepared_loss(
        tmp_path, atom_array, attractive=[{"i": 1, "j": 4, "lower": 3.2, "upper": 8.0}]
    )
    assert loss._pairs.shape[0] == 1
