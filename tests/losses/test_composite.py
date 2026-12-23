"""Tests for weighted loss combination."""

from pathlib import Path

import pytest
import torch
from sampleworks.core.losses.composite import CompositeLoss
from sampleworks.core.losses.config import build_loss, LossConfig, LossEntry
from sampleworks.core.losses.protocol import (
    accumulable_or_none,
    loss_at_progress,
    LossFunctionProtocol,
    LossInputs,
    ScheduledLossFunctionProtocol,
)
from sampleworks.core.losses.real_space_density import RealSpaceLossFunction
from sampleworks.core.losses.registry import LossBuildContext
from sampleworks.core.losses.weight_schedule import WeightSchedule
from sampleworks.utils.guidance_constants import Losses

from tests.losses.loss_input_helpers import build_loss_input_tensors_without_coords


class QuadraticLoss:
    """Loss = 0.5 * scale * ||coords||^2, so the gradient is scale * coords."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def __call__(
        self,
        coordinates: torch.Tensor,
        elements: torch.Tensor | None = None,
        b_factors: torch.Tensor | None = None,
        occupancies: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return 0.5 * self.scale * (coordinates**2).sum()


class PreparableQuadraticLoss(QuadraticLoss):
    """A quadratic loss that also binds to the loss inputs."""

    def __init__(self, scale: float = 1.0):
        super().__init__(scale)
        self.prepared_atom_counts: list[int] = []

    def prepare(self, loss_inputs: LossInputs, *, device="cpu") -> None:
        self.prepared_atom_counts.append(loss_inputs.b_factors.shape[-1])


def coords(value: float = 2.0) -> torch.Tensor:
    return torch.full((1, 3, 3), value)


def per_atom(n_atoms: int = 3) -> dict:
    return dict(
        elements=torch.ones(1, n_atoms, dtype=torch.long),
        b_factors=torch.full((1, n_atoms), 20.0),
        occupancies=torch.ones(1, n_atoms),
    )


def density_options(density_path: Path, loss_order: int = 1) -> dict:
    return {"density": str(density_path), "resolution": 1.8, "loss_order": loss_order}


def batched_inputs(test_coordinates_1vme, device) -> dict:
    """The 1vme occupied-atom coordinates and their per-atom inputs, as a batch of one."""
    coords_1vme, atom_array = test_coordinates_1vme
    elements, b_factors, occupancies = build_loss_input_tensors_without_coords(atom_array, device)
    return dict(
        coordinates=coords_1vme.unsqueeze(0),
        elements=elements.unsqueeze(0),
        b_factors=b_factors.unsqueeze(0),
        occupancies=occupancies.unsqueeze(0),
    )


class TestCompositeValue:
    def test_is_a_loss_function(self):
        assert isinstance(CompositeLoss([QuadraticLoss()]), LossFunctionProtocol)

    def test_value_is_the_weighted_sum_of_its_terms(self):
        """The composite value is each term's value scaled by its weight, then summed.

        The weights here sum to one, so this checks the weighted sum itself, not the
        normalization covered by ``test_a_single_term_keeps_its_weight``.
        """
        terms = [QuadraticLoss(1.0), QuadraticLoss(3.0)]
        composite = CompositeLoss(terms, [0.25, 0.75])
        x = coords()

        combined = composite(x, **per_atom())

        expected = 0.25 * terms[0](x) + 0.75 * terms[1](x)
        assert torch.isclose(combined, expected)

    def test_a_single_term_keeps_its_weight(self):
        """Weights are used as given, not renormalized to sum to one."""
        term = QuadraticLoss(2.0)
        composite = CompositeLoss([term], [0.5])
        x = coords()

        assert torch.equal(composite(x, **per_atom()), 0.5 * term(x))

    def test_default_weights_average_the_terms(self):
        composite = CompositeLoss([QuadraticLoss(1.0), QuadraticLoss(3.0)])

        assert torch.isclose(composite(coords(), **per_atom()), QuadraticLoss(2.0)(coords()))

    def test_gradient_is_the_weighted_sum_of_gradients(self):
        composite = CompositeLoss([QuadraticLoss(1.0), QuadraticLoss(3.0)], [0.5, 0.5])
        x = coords().requires_grad_(True)

        composite(x, **per_atom()).backward()

        assert x.grad is not None
        assert torch.allclose(x.grad, 2.0 * coords())

    def test_a_single_term_is_returned_unweighted(self):
        """A one-term composite must not quietly halve the gradient."""
        composite = CompositeLoss([QuadraticLoss(2.0)])

        assert torch.isclose(composite(coords(), **per_atom()), QuadraticLoss(2.0)(coords()))


class TestCompositeValidation:
    def test_no_losses_is_rejected(self):
        with pytest.raises(ValueError, match="needs at least one loss function"):
            CompositeLoss([])

    def test_mismatched_weight_count_is_rejected(self):
        with pytest.raises(ValueError, match="one to one"):
            CompositeLoss([QuadraticLoss()], [0.5, 0.5])

    def test_negative_weight_is_rejected(self):
        with pytest.raises(ValueError, match="must be non-negative"):
            CompositeLoss([QuadraticLoss()], [-1.0])

    def test_mismatched_schedule_count_is_rejected(self):
        with pytest.raises(ValueError, match="one to one"):
            CompositeLoss([QuadraticLoss()], [1.0], [None, None])


class TestCompositeSchedule:
    """A scheduled term contributes its weight times the schedule's fraction."""

    def test_is_a_scheduled_loss_function(self):
        assert isinstance(CompositeLoss([QuadraticLoss()]), ScheduledLossFunctionProtocol)

    def test_scheduled_term_is_scaled_and_unscheduled_term_is_not(self):
        data, prior = QuadraticLoss(1.0), QuadraticLoss(3.0)
        composite = CompositeLoss(
            [data, prior], [1.0, 0.1], [None, WeightSchedule(start=0.5, end=1.0)]
        )
        x = coords()

        values = [composite.at_progress(p)(x, **per_atom()) for p in (0.0, 0.75, 1.0)]

        assert torch.isclose(values[0], data(x))
        assert torch.isclose(values[1], data(x) + 0.05 * prior(x))
        assert torch.isclose(values[2], data(x) + 0.1 * prior(x))

    def test_scheduled_term_adds_no_gradient_before_it_starts(self):
        composite = CompositeLoss(
            [QuadraticLoss(1.0), QuadraticLoss(3.0)],
            [1.0, 1.0],
            [None, WeightSchedule(start=0.9, end=0.9)],
        )
        x = coords().requires_grad_(True)

        composite.at_progress(0.5)(x, **per_atom()).backward()

        assert x.grad is not None
        assert torch.allclose(x.grad, coords())

    def test_at_progress_leaves_the_schedule_in_place(self):
        """Each step's loss is a snapshot; later steps still see the configured weights."""
        composite = CompositeLoss(
            [QuadraticLoss(), QuadraticLoss()], [1.0, 0.1], [None, WeightSchedule(0.5, 1.0)]
        )

        composite.at_progress(0.0)

        assert composite.weights == [1.0, 0.1]
        assert torch.isclose(
            composite.at_progress(1.0)(coords(), **per_atom()),
            1.1 * QuadraticLoss()(coords()),
        )

    def test_unscheduled_composite_is_its_own_snapshot(self):
        composite = CompositeLoss([QuadraticLoss(), QuadraticLoss()], [0.5, 0.5])

        assert composite.at_progress(0.3) is composite

    def test_loss_without_a_schedule_is_used_as_is(self):
        loss = QuadraticLoss()

        assert loss_at_progress(loss, 0.3) is loss


def test_prepare_is_forwarded_only_to_terms_that_need_it():
    n_atoms = 6
    loss_inputs = LossInputs(
        elements=torch.zeros(1, n_atoms, dtype=torch.long),
        b_factors=torch.full((1, n_atoms), 20.0),
        occupancies=torch.ones(1, n_atoms),
        input_coords=torch.zeros(1, n_atoms, 3),
    )
    preparable = PreparableQuadraticLoss()
    composite = CompositeLoss([QuadraticLoss(), preparable])

    composite.prepare(loss_inputs, device="cpu")

    assert preparable.prepared_atom_counts == [n_atoms]


class TestBuildLoss:
    """build_loss turns a configuration into the loss a run scores against."""

    def test_a_single_loss_at_full_weight_is_not_wrapped(
        self, density_path_1vme, device, structure_1vme_density
    ):
        config = LossConfig.single(Losses.REAL_SPACE_DENSITY, **density_options(density_path_1vme))

        loss = build_loss(config, LossBuildContext(structure=structure_1vme_density, device=device))

        assert isinstance(loss, RealSpaceLossFunction)

    def test_a_scheduled_single_loss_keeps_its_schedule(
        self, density_path_1vme, device, structure_1vme_density
    ):
        schedule = WeightSchedule(start=0.6, end=1.0)
        config = LossConfig(
            entries=(
                LossEntry(
                    loss=Losses.REAL_SPACE_DENSITY,
                    options=density_options(density_path_1vme),
                    weight_schedule=schedule,
                ),
            )
        )

        loss = build_loss(config, LossBuildContext(structure=structure_1vme_density, device=device))

        assert isinstance(loss, CompositeLoss)
        assert loss.schedules == [schedule]
        assert loss.at_progress(0.3).weights == [0.0]

    @pytest.mark.gpu
    def test_a_single_loss_scores_at_its_configured_weight(
        self, density_path_1vme, device, structure_1vme_density, test_coordinates_1vme
    ):
        context = LossBuildContext(structure=structure_1vme_density, device=device)
        full_weight = build_loss(
            LossConfig.single(Losses.REAL_SPACE_DENSITY, **density_options(density_path_1vme)),
            context,
        )
        half_weight = build_loss(
            LossConfig(
                entries=(
                    LossEntry(
                        loss=Losses.REAL_SPACE_DENSITY,
                        weight=0.5,
                        options=density_options(density_path_1vme),
                    ),
                )
            ),
            context,
        )
        inputs = batched_inputs(test_coordinates_1vme, device)

        assert torch.equal(half_weight(**inputs), 0.5 * full_weight(**inputs))

    @pytest.mark.gpu
    def test_several_losses_are_combined_with_their_weights(
        self, density_path_1vme, device, structure_1vme_density, test_coordinates_1vme
    ):
        context = LossBuildContext(structure=structure_1vme_density, device=device)
        first_order = build_loss(
            LossConfig.single(Losses.REAL_SPACE_DENSITY, **density_options(density_path_1vme, 1)),
            context,
        )
        second_order = build_loss(
            LossConfig.single(Losses.REAL_SPACE_DENSITY, **density_options(density_path_1vme, 2)),
            context,
        )
        combined = CompositeLoss([first_order, second_order], weights=[0.25, 0.75])
        inputs = batched_inputs(test_coordinates_1vme, device)

        assert combined.weights == [0.25, 0.75]
        assert torch.isclose(
            combined(**inputs), 0.25 * first_order(**inputs) + 0.75 * second_order(**inputs)
        )


class _SquaredRadius:
    """Accumulable stand-in loss: each member's squared radius, summed over the ensemble."""

    def __call__(self, coordinates, elements, b_factors, occupancies):
        return self.reduce_contributions(
            [self.member_contributions(coordinates, elements, b_factors, occupancies)]
        )

    def member_contributions(self, coordinates, elements, b_factors, occupancies):
        del elements, b_factors, occupancies
        return (coordinates.pow(2).sum(dim=(-2, -1)),)

    def reduce_contributions(self, contributions):
        return torch.cat([contribution[0] for contribution in contributions]).sum()


class _FurthestAtom:
    """Accumulable stand-in loss whose reduction over members is a maximum, not a sum."""

    def __call__(self, coordinates, elements, b_factors, occupancies):
        return self.reduce_contributions(
            [self.member_contributions(coordinates, elements, b_factors, occupancies)]
        )

    def member_contributions(self, coordinates, elements, b_factors, occupancies):
        del elements, b_factors, occupancies
        return (coordinates.norm(dim=-1).amax(dim=-1),)

    def reduce_contributions(self, contributions):
        return torch.cat([contribution[0] for contribution in contributions]).max()


class _WholeEnsembleOnly:
    """Stand-in loss with no per-member split, so it cannot be accumulated."""

    def __call__(self, coordinates, elements, b_factors, occupancies):
        del elements, b_factors, occupancies
        return coordinates.pow(2).sum()


def _inputs(batch: int, n_atoms: int = 4) -> dict:
    """Loss keyword arguments for a batch of random coordinates."""
    torch.manual_seed(0)
    per_atom = torch.ones(batch, n_atoms)
    return dict(
        coordinates=torch.randn(batch, n_atoms, 3),
        elements=per_atom.long(),
        b_factors=per_atom * 20.0,
        occupancies=per_atom / batch,
    )


class TestCompositeAccumulation:
    """A combination can be scored member by member exactly when all its terms can."""

    def test_slicing_the_ensemble_matches_scoring_it_whole(self):
        # Each term reduces differently -- one sums over members, one takes a maximum -- so
        # the combination has to keep the terms apart across the split rather than pooling
        # their contributions.
        combination = CompositeLoss([_SquaredRadius(), _FurthestAtom()], weights=[0.25, 0.75])
        inputs = _inputs(batch=4)
        whole = combination(**inputs)
        for boundaries in ([(0, 4)], [(i, i + 1) for i in range(4)], [(0, 1), (1, 4)]):
            contributions = [
                combination.member_contributions(
                    **{name: value[start:stop] for name, value in inputs.items()}
                )
                for start, stop in boundaries
            ]
            torch.testing.assert_close(combination.reduce_contributions(contributions), whole)

    def test_a_combination_of_accumulable_terms_reports_that_it_is_accumulable(self):
        combination = CompositeLoss([_SquaredRadius(), _FurthestAtom()])
        assert accumulable_or_none(combination) is combination

    def test_one_term_without_a_split_makes_the_whole_combination_unaccumulable(self):
        # Reported rather than discovered mid-run, so a caller can refuse the option up front.
        combination = CompositeLoss([_SquaredRadius(), _WholeEnsembleOnly()])
        assert accumulable_or_none(combination) is None
        with pytest.raises(TypeError, match="_WholeEnsembleOnly"):
            combination.member_contributions(**_inputs(batch=2))
