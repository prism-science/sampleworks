"""Tests for FK steering resampling and output options."""

import math
from dataclasses import replace

import pytest
import torch
from sampleworks.core.losses.weight_schedule import WeightSchedule
from sampleworks.core.samplers.edm import AF3EDMSampler
from sampleworks.core.samplers.protocol import SamplerSchedule, SamplerStepOutput, StepParams
from sampleworks.core.scalers.fk_steering import FKSteering, resample_indices
from sampleworks.core.scalers.protocol import StepScalerProtocol
from sampleworks.core.scalers.step_scalers import DataSpaceDPSScaler
from sampleworks.models.protocol import FlowModelWrapper, GenerativeModelInput

from tests.mocks.losses import MockGradientLossFunction
from tests.mocks.model_wrappers import MockFlowModelWrapper


class TestResampleIndices:
    def test_systematic_gives_floor_or_ceil_offspring(self):
        weights = torch.tensor([0.5, 0.25, 0.25, 0.0])
        for _ in range(20):
            indices = resample_indices(weights.log(), "systematic")
            counts = torch.bincount(indices, minlength=4)
            assert counts.tolist() == [2, 1, 1, 0]

    @pytest.mark.parametrize("method", ["multinomial", "systematic"])
    def test_groups_resample_independently(self, method):
        log_weights = torch.randn(12)
        for _ in range(20):
            indices = resample_indices(log_weights, method, group_size=4)
            torch.testing.assert_close(indices // 4, torch.arange(12) // 4)

    def test_last_group_may_be_smaller(self):
        indices = resample_indices(torch.zeros(5), "systematic", group_size=2)
        assert indices.shape == (5,)
        assert indices[4] == 4

    @pytest.mark.parametrize("method", ["multinomial", "systematic"])
    def test_non_finite_particles_lose(self, method):
        log_weights = torch.tensor([math.nan, 0.0, math.inf, 0.0])
        for _ in range(20):
            indices = resample_indices(log_weights, method)
            assert set(indices.tolist()) <= {1, 3}

    @pytest.mark.parametrize("method", ["multinomial", "systematic"])
    def test_non_finite_particle_loses_to_very_low_weight(self, method):
        """A non-finite particle never wins, however low the finite log-weights are."""
        log_weights = torch.tensor([-12000.0, math.nan, -13000.0, -math.inf])
        for _ in range(20):
            indices = resample_indices(log_weights, method)
            assert set(indices.tolist()) <= {0, 2}

    @pytest.mark.parametrize("method", ["multinomial", "systematic"])
    def test_group_without_finite_weights_keeps_its_particles(self, method):
        log_weights = torch.tensor([math.nan, -math.inf, 0.0, 0.0])
        for _ in range(20):
            indices = resample_indices(log_weights, method, group_size=2)
            assert indices[:2].tolist() == [0, 1]
            assert set(indices[2:].tolist()) <= {2, 3}

    def test_rejects_unknown_method(self):
        with pytest.raises(ValueError, match="resampling method"):
            resample_indices(torch.zeros(3), "residual")  # ty:ignore[invalid-argument-type]


class TestFKSteeringOutput:
    def _sample(
        self,
        steering: FKSteering,
        structure: dict,
        model: MockFlowModelWrapper,
        edm_sampler: AF3EDMSampler,
    ):
        return steering.sample(
            structure=structure,
            model=model,
            sampler=edm_sampler,
            step_scaler=DataSpaceDPSScaler(step_size=0.0),
            loss_function=MockGradientLossFunction(),
            num_particles=3,
        )

    def test_default_returns_lowest_loss_particle(self, mock_structure, mock_wrapper, edm_sampler):
        """The returned ensemble is the particle with the lowest loss at the final step."""
        num_steps = 4
        # Lowest final loss (0.25) is particle 1: neither the first, the last, nor the most
        # negative value, so picking any of those instead would be caught.
        particle_values = torch.tensor([2.0, -0.5, 1.0, -3.0])
        steering = FKSteering(ensemble_size=2, num_steps=num_steps)
        out = steering.sample(
            structure=mock_structure,
            model=mock_wrapper,
            sampler=_FixedParticleSampler(edm_sampler, particle_values, num_steps),
            step_scaler=DataSpaceDPSScaler(step_size=0.0),
            loss_function=MockGradientLossFunction(),
            num_particles=len(particle_values),
        )
        final = torch.as_tensor(out.final_state)  # (ensemble, atoms, 3)
        torch.testing.assert_close(final, torch.full((2, 50, 3), -0.5))

    @pytest.mark.parametrize("method", ["multinomial", "systematic"])
    def test_return_all_particles(self, mock_structure, mock_wrapper, edm_sampler, method):
        steering = FKSteering(
            ensemble_size=2,
            num_steps=4,
            resampling_interval=2,
            resampling_method=method,
            resampling_group_size=2,
            return_all_particles=True,
        )
        out = self._sample(steering, mock_structure, mock_wrapper, edm_sampler)
        final = torch.as_tensor(out.final_state)
        assert final.shape == (6, 50, 3)
        assert torch.isfinite(final).all()


def test_weights_telescope_from_the_previous_resample():
    """With resampling_interval > 1, the weight covers every step since the last resample."""
    steering = FKSteering(resampling_method="systematic")
    coords = torch.tensor([0.0, 1.0]).reshape(2, 1, 1).expand(2, 1, 3)  # particle 0 and 1
    # Particle 0's weighted loss fell from 1000 to 500 since the last resample, then held.
    history = [torch.tensor([1000.0, 0.0]), torch.tensor([500.0, 0.0]), torch.tensor([500.0, 0.0])]

    resampled, resampled_shift, weighted_loss_at_resample = steering._resample_particles(
        coords=coords,
        previous_proposal_shift=None,
        weighted_loss_curr=history[-1],
        weighted_loss_at_last_resample=history[0],
        loss_history=history,
        log_proposal_correction=None,
        num_particles=2,
    )
    assert resampled[:, 0, 0].tolist() == [0.0, 0.0]
    assert resampled_shift is None
    assert weighted_loss_at_resample.tolist() == [500.0, 500.0]


class _ScriptedSampler:
    """EDM schedule, but each step keeps the state and reports a set loss and log proposal
    correction for each (step, particle)."""

    def __init__(
        self,
        schedule_sampler: AF3EDMSampler,
        corrections: torch.Tensor,
        losses: torch.Tensor | None = None,
    ):
        self.schedule_sampler = schedule_sampler
        self.corrections = corrections  # (steps, particles)
        self.losses = torch.zeros_like(corrections) if losses is None else losses
        self.calls = 0

    def compute_schedule(self, num_steps: int) -> SamplerSchedule:
        return self.schedule_sampler.compute_schedule(num_steps)

    def check_schedule(self, schedule: SamplerSchedule) -> None:
        self.schedule_sampler.check_schedule(schedule)

    def get_context_for_step(self, step_index: int, schedule: SamplerSchedule) -> StepParams:
        return self.schedule_sampler.get_context_for_step(step_index, schedule)

    def check_context(self, context: StepParams) -> None:
        self.schedule_sampler.check_context(context)

    def step(
        self,
        state: torch.Tensor,
        model_wrapper: FlowModelWrapper,
        context: StepParams,
        *,
        scaler: StepScalerProtocol | None = None,
        features: GenerativeModelInput | None = None,
    ) -> SamplerStepOutput:
        # FKSteering steps guided particles one at a time, in order.
        step_index, particle = divmod(self.calls, self.corrections.shape[1])
        self.calls += 1
        return SamplerStepOutput(
            state=state,
            loss=self.losses[step_index, particle],
            log_proposal_correction=self.corrections[step_index, particle],
        )


def test_proposal_corrections_sum_over_the_interval(mock_structure, mock_wrapper, edm_sampler):
    """A correction from early in the interval still counts at the next resample."""
    # Resamples happen before step 3 only (step 0 has no loss yet). Particle 0 is favored by
    # step 0's correction; steps 1 and 2 report none, so the last step alone gives equal weights.
    corrections = torch.zeros(4, 2)
    corrections[0, 0] = 50.0
    steering = FKSteering(
        num_steps=4,
        resampling_interval=3,
        resampling_method="systematic",
        return_all_particles=True,
    )
    out = steering.sample(
        structure=mock_structure,
        model=mock_wrapper,
        sampler=_ScriptedSampler(edm_sampler, corrections),
        step_scaler=DataSpaceDPSScaler(step_size=0.0),
        loss_function=MockGradientLossFunction(),
        num_particles=2,
    )
    final = torch.as_tensor(out.final_state)  # (particles, atoms, 3)
    torch.testing.assert_close(final[0], final[1])


@pytest.mark.parametrize(
    ("resampling_weight_schedule", "surviving_particle"),
    [(None, 0), (WeightSchedule(start=0.5, end=0.5), 1)],
)
def test_resampling_weight_schedule_gates_early_losses(
    mock_structure, mock_wrapper, edm_sampler, resampling_weight_schedule, surviving_particle
):
    """A late-starting schedule ignores the loss of early steps when resampling."""
    # Four guided steps at progress 0, 1/4, 1/2 and 3/4; resamples come before steps 1-3 and use
    # the previous step's loss. Step 0's loss favors particle 0, step 2's favors particle 1.
    losses = torch.zeros(4, 2)
    losses[0, 1] = 1000.0
    losses[2, 0] = 1000.0
    steering = FKSteering(
        num_steps=4,
        resampling_method="systematic",
        resampling_weight_schedule=resampling_weight_schedule,
        return_all_particles=True,
    )
    out = steering.sample(
        structure=mock_structure,
        model=mock_wrapper,
        sampler=_ScriptedSampler(edm_sampler, torch.zeros(4, 2), losses),
        step_scaler=DataSpaceDPSScaler(step_size=0.0),
        loss_function=MockGradientLossFunction(),
        num_particles=2,
    )
    initial = torch.as_tensor(out.trajectory[0])[:, 0]  # (particles, atoms, 3)
    final = torch.as_tensor(out.final_state)  # (particles, atoms, 3)
    for particle_coords in final:
        torch.testing.assert_close(particle_coords, initial[surviving_particle])


class _FixedParticleSampler(_ScriptedSampler):
    """EDM schedule, but particle ``p`` steps to a state filled with ``values[p]``.

    Its loss is ``values[p] ** 2`` on the final step and ``-values[p] ** 2`` before it, so the
    particle ranking at the final step is the reverse of the ranking at earlier steps.
    """

    def __init__(self, schedule_sampler: AF3EDMSampler, values: torch.Tensor, num_steps: int):
        super().__init__(schedule_sampler, corrections=torch.zeros(num_steps, len(values)))
        self.values = values  # (particles,)
        self.num_steps = num_steps

    def step(
        self,
        state: torch.Tensor,
        model_wrapper: FlowModelWrapper,
        context: StepParams,
        *,
        scaler: StepScalerProtocol | None = None,
        features: GenerativeModelInput | None = None,
    ) -> SamplerStepOutput:
        # FKSteering steps guided particles one at a time, in order.
        step_index, particle = divmod(self.calls, len(self.values))
        self.calls += 1
        value = self.values[particle]
        sign = 1.0 if step_index == self.num_steps - 1 else -1.0
        return SamplerStepOutput(state=torch.full_like(state, value.item()), loss=sign * value**2)


class _ShiftEchoSampler(_ScriptedSampler):
    """Like ``_ScriptedSampler``, but reports each particle's state as its guidance shift
    and records the (state, previous guidance shift) pair every step receives."""

    def __init__(self, schedule_sampler: AF3EDMSampler, corrections: torch.Tensor):
        super().__init__(schedule_sampler, corrections)
        self.received: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    def step(
        self,
        state: torch.Tensor,
        model_wrapper: FlowModelWrapper,
        context: StepParams,
        *,
        scaler: StepScalerProtocol | None = None,
        features: GenerativeModelInput | None = None,
    ) -> SamplerStepOutput:
        self.received.append((state.clone(), context.previous_proposal_shift))
        output = super().step(state, model_wrapper, context, scaler=scaler, features=features)
        return replace(output, proposal_shift=state.clone())


def test_guidance_shift_follows_its_particle_through_resampling(
    mock_structure, mock_wrapper, edm_sampler
):
    """Each step gets the previous step's guidance shift of its own particle's ancestor."""
    # Resamples before steps 1, 2 and 3; step 0's correction makes particle 1 win the first.
    corrections = torch.zeros(4, 2)
    corrections[0, 1] = 50.0
    sampler = _ShiftEchoSampler(edm_sampler, corrections)
    FKSteering(num_steps=4, resampling_method="systematic").sample(
        structure=mock_structure,
        model=mock_wrapper,
        sampler=sampler,
        step_scaler=DataSpaceDPSScaler(step_size=0.0),
        loss_function=MockGradientLossFunction(),
        num_particles=2,
    )

    assert [shift is None for _, shift in sampler.received] == [True] * 2 + [False] * 6
    for state, shift in sampler.received[2:]:
        torch.testing.assert_close(shift, state)
