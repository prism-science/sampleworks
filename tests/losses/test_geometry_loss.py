"""Tests for ``BondGeometryLoss``, the bond-length and steric-clash penalty.

The toy systems are a water molecule (two O-H bonds, one non-bonded H-H pair) and
pairs of single-atom residues (no template bonds, one pair that is non-bonded unless
the atom array bonds it explicitly), placed by hand so the expected hinge values follow
from the covalent radii alone. One test scores the deposited 1VME protein against a
noised copy of it.
"""

import numpy as np
import pytest
import torch
from biotite.structure import (
    array,
    Atom,
    AtomArray,
    AtomArrayStack,
    BondList,
    filter_amino_acids,
)
from biotite.structure.info import residue
from sampleworks.core.losses.config import build_loss, LossConfig
from sampleworks.core.losses.geometry import BondGeometryLoss
from sampleworks.core.losses.options import BondGeometryOptions
from sampleworks.core.losses.protocol import (
    LossInputs,
    PreparableLossFunctionProtocol,
    prepare_loss_if_needed,
)
from sampleworks.core.losses.registry import LossBuildContext
from sampleworks.utils.elements import covalent_radius
from sampleworks.utils.guidance_script_arguments import GuidanceConfig


BOND_TOLERANCE = 0.2
CLASH_PADDING = 0.4
OH_IDEAL_LENGTH = covalent_radius("O") + covalent_radius("H")


def make_loss(atom_array: AtomArray, **kwargs) -> BondGeometryLoss:
    """A ``BondGeometryLoss`` with the default tolerance and padding, prepared on ``atom_array``.

    Parameters
    ----------
    atom_array
        Atoms whose order matches the coordinates the loss will score.
    **kwargs
        Further keyword arguments for ``BondGeometryLoss``.

    Returns
    -------
    BondGeometryLoss
        The prepared loss.
    """
    loss = BondGeometryLoss(bond_tolerance=BOND_TOLERANCE, clash_padding=CLASH_PADDING, **kwargs)
    loss.prepare(loss_inputs_for(atom_array), device="cpu")
    return loss


def loss_inputs_for(atom_array: AtomArray) -> LossInputs:
    """Loss inputs carrying ``atom_array`` as their topology, with placeholder per-atom tensors.

    The geometry loss reads only the topology and the coordinates, so the toy arrays here need no
    B-factor or occupancy annotations.

    Parameters
    ----------
    atom_array
        Atoms the inputs describe.

    Returns
    -------
    LossInputs
        Inputs for one ensemble member.
    """
    n_atoms = len(atom_array)
    return LossInputs(
        elements=torch.zeros((1, n_atoms), dtype=torch.long),
        b_factors=torch.zeros((1, n_atoms)),
        occupancies=torch.ones((1, n_atoms)),
        input_coords=torch.zeros((1, n_atoms, 3)),
        atom_array=atom_array,
    )


def score(loss: BondGeometryLoss, coords: torch.Tensor) -> torch.Tensor:
    """Call ``loss`` through ``LossFunctionProtocol``, with placeholder per-atom tensors.

    Parameters
    ----------
    loss
        Prepared loss.
    coords
        Coordinates, shape [batch, n_atoms, 3].

    Returns
    -------
    torch.Tensor
        Scalar penalty.
    """
    per_atom = torch.zeros(coords.shape[:-1])
    return loss(
        coordinates=coords,
        elements=per_atom.long(),
        b_factors=per_atom,
        occupancies=per_atom + 1.0,
    )


def water_coords(bond_length: float) -> torch.Tensor:
    """Water with both O-H bonds of ``bond_length`` at a right angle, in O, H1, H2 order.

    Parameters
    ----------
    bond_length
        Length of each O-H bond, in Å.

    Returns
    -------
    torch.Tensor
        Coordinates, shape [1, 3, 3] (ensemble member, atom, xyz).
    """
    return torch.tensor([[[0.0, 0.0, 0.0], [bond_length, 0.0, 0.0], [0.0, bond_length, 0.0]]])


def single_atom_residues(element: str) -> AtomArray:
    """Two unbonded single-atom residues of ``element``.

    ``UNX`` (unknown atom or ion) has no bonds in the component dictionary, so the
    pair is scored for clashes and has no bond term.

    Parameters
    ----------
    element
        Element symbol given to both atoms.

    Returns
    -------
    AtomArray
        Two atoms in residues 1 and 2.
    """
    return array(
        [
            Atom(
                np.zeros(3),
                chain_id="A",
                res_id=res_id,
                res_name="UNX",
                atom_name="UNK",
                element=element,
            )
            for res_id in (1, 2)
        ]
    )


def pair_coords(*distances: float) -> torch.Tensor:
    """Two atoms ``distance`` apart along x, one ensemble member per distance.

    Parameters
    ----------
    *distances
        Separation for each ensemble member, in Å.

    Returns
    -------
    torch.Tensor
        Coordinates, shape [len(distances), 2, 3].
    """
    return torch.tensor([[[0.0, 0.0, 0.0], [distance, 0.0, 0.0]] for distance in distances])


@pytest.fixture
def water() -> AtomArray:
    """Water from the component dictionary, with its O, H1, H2 atom names and elements."""
    return residue("HOH")


@pytest.mark.parametrize(
    ["deviation", "expected"],
    [[0.0, 0.0], [0.9 * BOND_TOLERANCE, 0.0], [-0.9 * BOND_TOLERANCE, 0.0]],
)
def test_bond_deviation_values(water, deviation, expected):
    """Bonds stretched or compressed by less than ``bond_tolerance`` cost nothing.

    Parameters
    ----------
    deviation
        Signed change of each O-H bond from its ideal length, in Å.
    """
    loss = make_loss(water)
    assert loss.bond_length_loss(water_coords(OH_IDEAL_LENGTH + deviation)) == expected


@pytest.mark.parametrize("bond_power", [1, 2])
@pytest.mark.parametrize("direction", [1.0, -1.0], ids=["stretched", "compressed"])
def test_bond_excess_beyond_tolerance_is_raised_to_bond_power(water, bond_power, direction):
    """Past the tolerance, each bond costs its excess deviation to the power ``bond_power``.

    Stretching and compressing by the same amount cost the same; water has two bonds.

    Parameters
    ----------
    bond_power
        Exponent on the bond-length hinge.
    direction
        +1 stretches both bonds, -1 compresses them.
    """
    excess = 0.3
    loss = make_loss(water, bond_power=bond_power)
    coords = water_coords(OH_IDEAL_LENGTH + direction * (BOND_TOLERANCE + excess))
    assert loss.bond_length_loss(coords).item() == pytest.approx(2 * excess**bond_power, rel=1e-4)


def test_bonded_atoms_are_not_scored_as_clashes(water):
    """An ideal O-H bond is shorter than the O-H clash distance, yet is not a clash.

    The H-H pair is non-bonded but far enough apart at a right angle to be clear.
    """
    loss = make_loss(water)
    assert loss.collision_loss(water_coords(OH_IDEAL_LENGTH)) == 0.0


def test_clash_penalty_grows_as_atoms_overlap():
    """Non-bonded atoms are free outside their clash distance and cost more the closer they get."""
    clash_distance = 2 * covalent_radius("C") + CLASH_PADDING
    loss = make_loss(single_atom_residues("C"))

    separations = [clash_distance + 0.1, clash_distance - 0.1, clash_distance - 0.3]
    penalties = [loss.collision_loss(pair_coords(d)).item() for d in separations]

    assert penalties[0] == 0.0
    assert 0.0 < penalties[1] < penalties[2]


def test_clash_gradient_pushes_atoms_apart():
    """A gradient-descent step on a clashing pair increases their separation."""
    loss = make_loss(single_atom_residues("C"))
    distance = 1.2
    coords = pair_coords(distance).requires_grad_(True)
    loss.collision_loss(coords).backward()

    assert coords.grad is not None
    stepped = coords.detach() - 0.01 * coords.grad
    assert (stepped[0, 1] - stepped[0, 0]).norm() > distance


def test_every_clashing_ensemble_member_receives_a_gradient():
    """A clash in a member that is not the worst one is still penalized."""
    loss = make_loss(single_atom_residues("C"))
    coords = pair_coords(1.0, 1.5).requires_grad_(True)
    loss.collision_loss(coords).backward()

    assert coords.grad is not None
    assert (coords.grad.norm(dim=(-2, -1)) > 0).all()


def test_separated_ensemble_member_does_not_offset_a_clash():
    """A member with no clash neither cancels another member's clash nor receives a gradient."""
    loss = make_loss(single_atom_residues("C"))
    coords = pair_coords(1.2, 5.0).requires_grad_(True)
    penalty = loss.collision_loss(coords)
    penalty.backward()

    assert penalty > 0
    assert coords.grad is not None
    assert coords.grad[0].norm() > 0
    assert coords.grad[1].norm() == 0


def test_unrecognized_element_uses_the_fallback_radius():
    """An unknown element symbol builds a loss, with gemmi's 0.50 Å unknown-element radius.

    Two such atoms clash below 0.50 + 0.50 + padding = 1.40 Å and not above it, where
    two carbons at the same separation would.
    """
    unknown = make_loss(single_atom_residues("?"))
    carbon = make_loss(single_atom_residues("C"))
    distance = 1.0 + CLASH_PADDING  # 2 * gemmi's unknown element radius + padding.

    assert unknown.collision_loss(pair_coords(distance - 0.05)) > 0
    assert unknown.collision_loss(pair_coords(distance)) == 0.0
    assert carbon.collision_loss(pair_coords(distance + 0.05)) > 0


def test_call_is_the_sum_of_both_penalties(water):
    """``__call__`` adds the bond and clash penalties, unweighted."""
    loss = make_loss(water)
    coords = water_coords(OH_IDEAL_LENGTH - 0.5)  # bond and H-H clash penalties both nonzero
    bond = loss.bond_length_loss(coords)
    clash = loss.collision_loss(coords)

    assert bond > 0 and clash > 0
    assert score(loss, coords).item() == pytest.approx((bond + clash).item())


def test_scoring_before_prepare_is_an_error():
    """An unprepared loss has no topology, so scoring it fails with a clear message."""
    with pytest.raises(RuntimeError, match="prepare"):
        score(BondGeometryLoss(), water_coords(OH_IDEAL_LENGTH))


def test_satisfies_the_preparable_loss_protocol():
    """The loss plugs into guidance wherever a two-phase loss does."""
    assert isinstance(BondGeometryLoss(), PreparableLossFunctionProtocol)


@pytest.fixture
def protein_1vme(structure_1vme) -> AtomArray:
    """The modelled amino-acid atoms of 1VME residues 1-40, first model only."""
    atom_array = structure_1vme["asym_unit"]
    if isinstance(atom_array, AtomArrayStack):
        atom_array = atom_array[0]
    modelled = np.isfinite(atom_array.coord).all(axis=-1)
    return atom_array[filter_amino_acids(atom_array) & modelled & (atom_array.res_id <= 40)]


def test_deposited_protein_scores_far_below_a_noised_copy(protein_1vme):
    """Deposited 1VME has near-ideal bonds and few clashes; noise breaks both.

    A few gradient-descent steps on the noised coordinates then lower the penalty.
    """
    loss = make_loss(protein_1vme)

    deposited = torch.tensor(protein_1vme.coord[None], dtype=torch.float32)  # [1, n_atoms, 3]
    generator = torch.Generator().manual_seed(0)
    noised = deposited + 0.3 * torch.randn(deposited.shape, generator=generator)

    assert loss.bond_length_loss(deposited) < 0.01 * loss.bond_length_loss(noised)
    assert loss.collision_loss(deposited) < 0.1 * loss.collision_loss(noised)

    coords = noised.clone().requires_grad_(True)
    optimizer = torch.optim.SGD([coords], lr=1e-3)
    initial = score(loss, coords).item()
    for _ in range(20):
        optimizer.zero_grad()
        score(loss, coords).backward()
        optimizer.step()
    assert score(loss, coords).item() < initial


def test_weighted_loss_configuration_scales_the_penalty(protein_1vme):
    """A ``bond_geometry`` entry in a loss configuration builds, prepares, and applies its weight.

    The inputs come from ``LossInputs.from_atom_array``, the path guidance runs take.
    """
    weight = 0.25
    config = LossConfig.from_mapping(
        {"bond_geometry": {"weight": weight, "loss_options": {"bond_tolerance": BOND_TOLERANCE}}}
    )
    loss_inputs = LossInputs.from_atom_array(protein_1vme, ensemble_size=2)
    configured = build_loss(config, LossBuildContext(structure={}))
    prepare_loss_if_needed(configured, loss_inputs)

    generator = torch.Generator().manual_seed(0)
    coords = loss_inputs.input_coords + 0.3 * torch.randn(
        loss_inputs.input_coords.shape, generator=generator
    )
    configured_value = configured(
        coordinates=coords,
        elements=loss_inputs.elements,
        b_factors=loss_inputs.b_factors,
        occupancies=loss_inputs.occupancies,
    )
    unweighted_value = score(make_loss(protein_1vme), coords)

    assert configured_value.item() == pytest.approx(weight * unweighted_value.item(), rel=1e-5)


def test_bond_geometry_is_selectable_from_the_command_line():
    """``--loss-type bond_geometry`` exposes the loss's own options as flags."""
    config = GuidanceConfig.from_cli(
        [
            "--model",
            "boltz2",
            "--guidance-type",
            "pure_guidance",
            "--protein",
            "1VME",
            "--structure",
            "1vme.cif",
            "--loss-type",
            "bond_geometry",
            "--clash-padding",
            "0.5",
        ]
    )
    (entry,) = config.resolved_loss_config().with_effective_options().entries

    assert entry.options["clash_padding"] == pytest.approx(0.5)
    assert entry.options["bond_tolerance"] == pytest.approx(0.2)


@pytest.mark.parametrize("option", ["bond_tolerance", "clash_padding"])
@pytest.mark.parametrize("value", [-0.1, float("inf")])
def test_options_reject_invalid_distances(option, value):
    """Negative or non-finite distances fail when the options are built, before any model loads.

    Parameters
    ----------
    option
        Distance option under test.
    value
        Invalid value for it.
    """
    with pytest.raises(ValueError, match=option):
        BondGeometryOptions(**{option: value})


@pytest.fixture
def explicitly_bonded_sulfurs() -> AtomArray:
    """Two single-atom sulfur residues joined by a bond the residue templates do not know.

    Stands in for a disulfide or a covalent ligand link: the bond exists only in the
    atom array's own ``bonds``.
    """
    sulfurs = single_atom_residues("S")
    sulfurs.bonds = BondList(sulfurs.array_length(), np.array([[0, 1]]))
    return sulfurs


def test_explicit_bond_is_not_scored_as_a_clash(explicitly_bonded_sulfurs):
    """An explicitly bonded pair at its ideal length costs nothing; unbonded, it clashes."""
    ideal_length = 2 * covalent_radius("S")
    coords = pair_coords(ideal_length)

    assert make_loss(single_atom_residues("S")).collision_loss(coords) > 0
    assert score(make_loss(explicitly_bonded_sulfurs), coords) == 0.0


def test_explicit_bond_is_held_at_its_ideal_length(explicitly_bonded_sulfurs):
    """Stretching an explicit bond past the tolerance costs the excess squared."""
    excess = 0.3
    stretched_length = 2 * covalent_radius("S") + BOND_TOLERANCE + excess
    loss = make_loss(explicitly_bonded_sulfurs)

    assert loss.bond_length_loss(pair_coords(stretched_length)).item() == pytest.approx(excess**2)


def accumulate(loss: BondGeometryLoss, coords: torch.Tensor, slices) -> torch.Tensor:
    """Score ``coords`` by slicing the ensemble and combining the pieces.

    Parameters
    ----------
    loss
        Prepared loss.
    coords
        Coordinates, shape [batch, n_atoms, 3].
    slices
        ``(start, stop)`` bounds partitioning the batch, in order.

    Returns
    -------
    torch.Tensor
        Scalar penalty.
    """
    per_atom = torch.zeros(coords.shape[:-1])
    contributions = [
        loss.member_contributions(
            coordinates=coords[start:stop],
            elements=per_atom[start:stop].long(),
            b_factors=per_atom[start:stop],
            occupancies=per_atom[start:stop] + 1.0,
        )
        for start, stop in slices
    ]
    return loss.reduce_contributions(contributions)


def test_scoring_the_ensemble_in_slices_matches_scoring_it_whole(water):
    # What makes LatentOptimization's gradient accumulation safe: the clash term reduces
    # over members with a maximum, so a slice cannot be scored to completion on its own
    # and the unreduced overlaps have to survive the split.
    loss = make_loss(water)
    coords = torch.cat([water_coords(length) for length in (OH_IDEAL_LENGTH, 0.6, 1.4)])
    whole = score(loss, coords)
    for slices in ([(0, 3)], [(0, 1), (1, 2), (2, 3)], [(0, 1), (1, 3)]):
        torch.testing.assert_close(accumulate(loss, coords, slices), whole)


def test_sliced_scoring_keeps_the_gradient_each_member_would_have_had():
    # Accumulation backpropagates each member on its own, so each member's gradient has to
    # be the one the whole-batch backward would have given it.
    atoms = single_atom_residues("C")
    loss = make_loss(atoms)
    coords = pair_coords(0.5, 3.0, 0.9)

    whole_batch = coords.clone().requires_grad_(True)
    score(loss, whole_batch).backward()

    sliced = coords.clone().requires_grad_(True)
    accumulate(loss, sliced, [(0, 1), (1, 3)]).backward()

    assert whole_batch.grad.abs().sum() > 0  # a zero gradient would pass trivially
    torch.testing.assert_close(sliced.grad, whole_batch.grad)
