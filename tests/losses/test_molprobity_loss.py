"""Tests for the soft heavy-atom MolProbity score."""

import biotite.structure as struc
import numpy as np
import pytest
import torch
from biotite.structure import array, Atom, AtomArray, AtomArrayStack, BondList
from sampleworks.core.losses.molprobity import (
    _contour_grids,
    dihedral,
    MolProbityLossFunction,
    RAMACHANDRAN_FAVORED,
)
from sampleworks.core.losses.protocol import LossInputs, PreparableLossFunctionProtocol
from sampleworks.core.losses.registry import build_single_loss, LossBuildContext
from sampleworks.utils.guidance_constants import Losses

from tests.losses.loss_input_helpers import renumber_with_insertion_codes


@pytest.fixture(scope="module")
def protein_1vme(structure_1vme) -> AtomArray:
    atom_array = structure_1vme["asym_unit"]
    if isinstance(atom_array, AtomArrayStack):
        atom_array = atom_array[0]
    resolved = ~np.isnan(atom_array.coord).any(axis=-1)
    return atom_array[struc.filter_amino_acids(atom_array) & resolved]


@pytest.fixture(scope="module")
def loss_1vme(protein_1vme) -> MolProbityLossFunction:
    loss = MolProbityLossFunction()
    loss.prepare(LossInputs.from_atom_array(protein_1vme, ensemble_size=1))
    return loss


def penalty(loss: MolProbityLossFunction, coordinates: torch.Tensor) -> torch.Tensor:
    """Call ``loss`` with placeholder per-atom inputs, which it ignores."""
    unused = torch.zeros(coordinates.shape[:-1])
    return loss(coordinates, unused.long(), unused, unused)


def as_batch(coords) -> torch.Tensor:
    return torch.as_tensor(np.asarray(coords), dtype=torch.float32).reshape(1, -1, 3)


def test_is_preparable_and_registered():
    loss = build_single_loss(Losses.MOLPROBITY, {}, LossBuildContext(structure={}))

    assert isinstance(loss, MolProbityLossFunction)
    assert isinstance(loss, PreparableLossFunctionProtocol)


def test_dihedral_matches_biotite_with_sign():
    points = np.random.default_rng(2).normal(size=(64, 4, 3))  # 64 random point quadruples
    expected = np.rad2deg(struc.dihedral(*points.transpose(1, 0, 2)))

    angles = dihedral(torch.as_tensor(points)).numpy()

    np.testing.assert_allclose(angles, expected, atol=1e-4)  # biotite computes in float32
    assert np.all((angles > -180) & (angles <= 180))


@pytest.mark.parametrize("angle", [0.0, 60.0, -60.0, 180.0])
def test_dihedral_recovers_a_constructed_torsion(angle):
    # Bond 1-2 on the z axis; atom 0 on +x, atom 3 rotated by ``angle`` about z.
    radians = np.deg2rad(angle)
    points = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.5],
            [np.cos(radians), np.sin(radians), 1.5],
        ],
        dtype=torch.float64,
    )

    assert dihedral(points).item() == pytest.approx(angle, abs=1e-9)


@pytest.mark.parametrize(
    ("table", "phi_psi", "favored"),
    [
        # phi/psi and verdicts from wwPDB validation reports, which run MolProbity.
        ("general", (-113.6, 49.0), False),  # 2YL0 A59
        ("general", (-71.1, -60.9), False),  # 2YL0 A76, at the contour edge
        ("general", (-147.9, 10.2), False),  # 5SOP A129
        ("isoleucine_valine", (-50.2, -16.7), False),  # 5SOP A137
        ("general", (-70.1, -32.5), True),  # 1VME A319
    ],
)
def test_ramachandran_grids_reproduce_molprobity_verdicts(table, phi_psi, favored):
    value = _contour_grids()[("rama", table)](torch.tensor(phi_psi)).item()

    assert (value >= RAMACHANDRAN_FAVORED) is favored


def test_a_deposited_structure_scores_like_a_well_refined_one_and_noise_raises_it(
    loss_1vme, protein_1vme
):
    coordinates = as_batch(protein_1vme.coord)
    rng = np.random.default_rng(0)
    noisy = as_batch(protein_1vme.coord + rng.normal(scale=0.5, size=protein_1vme.coord.shape))

    assert loss_1vme.rotamer_outliers(coordinates).item() < 2.0
    assert loss_1vme.ramachandran_outside_favored(coordinates).item() < 6.0
    assert penalty(loss_1vme, noisy) > penalty(loss_1vme, coordinates)


@pytest.mark.parametrize("noise", [0.0, 0.5])
def test_score_combines_its_components_as_the_molprobity_score_does(loss_1vme, protein_1vme, noise):
    """The penalty is the MolProbity score of Chen et al. (2010) without its 0.5 offset.

    Deposited 1VME has under 1% rotamer outliers and over 2% non-favored Ramachandran
    residues, so its score tests the floors; the noised copy is above both.
    """
    rng = np.random.default_rng(0)
    coordinates = as_batch(
        protein_1vme.coord + rng.normal(scale=noise, size=protein_1vme.coord.shape)
    )
    clashscore = loss_1vme.clashscore(coordinates[0]).item()
    rotamer_outliers = loss_1vme.rotamer_outliers(coordinates).item()
    outside_favored = loss_1vme.ramachandran_outside_favored(coordinates).item()

    expected = (
        0.426 * np.log1p(clashscore)
        + 0.33 * np.log1p(max(0.0, rotamer_outliers - 1.0))
        + 0.25 * np.log1p(max(0.0, outside_favored - 2.0))
    )

    assert penalty(loss_1vme, coordinates).item() == pytest.approx(expected, rel=1e-5)


def test_gradients_are_finite_and_a_descent_step_lowers_the_score(loss_1vme, protein_1vme):
    rng = np.random.default_rng(1)
    noisy = as_batch(protein_1vme.coord + rng.normal(scale=0.3, size=protein_1vme.coord.shape))
    noisy.requires_grad_(True)

    before = penalty(loss_1vme, noisy)
    before.backward()
    gradient = noisy.grad
    assert gradient is not None
    stepped = (noisy - 1e-2 * gradient / gradient.norm(dim=-1, keepdim=True).max()).detach()

    assert torch.isfinite(gradient).all()
    assert penalty(loss_1vme, stepped) < before


def test_insertion_codes_keep_sequence_neighbors_and_ramachandran_sites(loss_1vme, protein_1vme):
    renumbered = MolProbityLossFunction()
    renumbered.prepare(
        LossInputs.from_atom_array(
            renumber_with_insertion_codes(protein_1vme, residue=40, count=2), ensemble_size=1
        )
    )
    rng = np.random.default_rng(3)
    noisy = as_batch(protein_1vme.coord + rng.normal(scale=0.3, size=protein_1vme.coord.shape))

    assert penalty(renumbered, noisy).item() == pytest.approx(
        penalty(loss_1vme, noisy).item(), rel=1e-6
    )


def cysteine_sulfurs(bonded: bool) -> AtomArray:
    """Sulfur atoms of two cysteines far apart in sequence, joined by a disulfide if ``bonded``.

    Parameters
    ----------
    bonded
        Record the SG-SG bond in the atom array's ``bonds``.

    Returns
    -------
    AtomArray
        The two SG atoms, 2.05 A apart.
    """
    sulfurs = array(
        [
            Atom(
                [2.05 * k, 0.0, 0.0],
                chain_id="A",
                res_id=res_id,
                res_name="CYS",
                atom_name="SG",
                element="S",
                b_factor=20.0,
                occupancy=1.0,
            )
            for k, res_id in enumerate((10, 40))
        ]
    )
    sulfurs.bonds = BondList(2, np.array([[0, 1]]) if bonded else np.empty((0, 2), dtype=int))
    return sulfurs


# Unbonded, the pair overlaps by 1.55 A, far past the 0.4 A clash cutoff: one full clash
# among two heavy atoms is 500 per 1000 atoms.
@pytest.mark.parametrize(("bonded", "expected_clashscore"), [(True, 0.0), (False, 500.0)])
def test_only_an_explicitly_bonded_sulfur_pair_is_excluded_from_clashes(
    bonded, expected_clashscore
):
    sulfurs = cysteine_sulfurs(bonded)
    loss = MolProbityLossFunction()
    loss.prepare(LossInputs.from_atom_array(sulfurs, ensemble_size=1))

    clashscore = loss.clashscore(torch.as_tensor(sulfurs.coord)).item()

    assert clashscore == pytest.approx(expected_clashscore, rel=1e-3)


def test_sequence_neighbors_never_clash_but_the_same_atoms_across_a_chain_break_do(protein_1vme):
    residue_starts = struc.get_residue_starts(protein_1vme)
    neighbors = protein_1vme[residue_starts[10] : residue_starts[12]]
    broken = neighbors.copy()
    second = broken.res_id == broken.res_id[-1]
    broken.res_id[second] += 1  # a numbering gap: the residues are no longer adjacent

    clashscores = []
    for residues in (neighbors, broken):
        loss = MolProbityLossFunction()
        loss.prepare(LossInputs.from_atom_array(residues, ensemble_size=1))
        clashscores.append(loss.clashscore(torch.as_tensor(residues.coord)).item())

    assert clashscores[0] == 0.0
    # The 1.33 A peptide C-N pair alone is one full clash once adjacency is lost.
    assert clashscores[1] >= 0.99 * 1000.0 / len(broken)
