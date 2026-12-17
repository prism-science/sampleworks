"""IT-opt's gradient accumulation must change memory use, not results.

``LatentOptimization(gradient_accumulation=True)`` scores and backpropagates one
ensemble member at a time instead of holding every member's denoiser graph at once.
These tests run one optimization round both ways from the same starting latents and
the same random draws, and check that the latent gradients, the optimizer's update
and the reported losses all agree. If they ever diverge, switching the option on
would quietly change what a run produces rather than only what it costs.

CPU-only and checkpoint-free: a stand-in wrapper whose prediction depends on the
latents stands in for the real model wrappers, and a small loss whose reduction over
the ensemble is a maximum plus a sum stands in for a data loss. The maximum matters
-- a reduction that is only a sum would hide any mistake in how the reduction's
gradient is handed back to each member.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from sampleworks.core.losses.protocol import LossInputs
from sampleworks.core.samplers.edm import AF3EDMSampler, EDMSamplerConfig
from sampleworks.core.scalers.latent_optimization import (
    _GradEnablingScaler,
    _PerMemberStepper,
    LatentAnchor,
    LatentOptimization,
)
from sampleworks.models.latent_adapter import AttrLatentIO
from sampleworks.models.protocol import GenerativeModelInput
from torch import Tensor


ENSEMBLE_SIZE = 3
NUM_ATOMS = 5
NUM_STEPS = 2
SEED = 7


@dataclass(frozen=True)
class _Cond:
    """Minimal conditioning carrying a single ``s`` and pair ``z``, like the wrappers."""

    s: Tensor
    z: Tensor


class _LatentDependentModel:
    """Stand-in wrapper whose prediction depends on the member's own latents.

    The equivalence being tested is about gradients reaching the latent leaves, so the
    prediction only has to depend on them differentiably and distinctly per member. The
    ``tanh`` keeps the prediction bounded as the schedule is walked, so the comparison is
    not swamped by a diverging trajectory.
    """

    def step(self, x_t: Tensor, t, *, features: GenerativeModelInput) -> Tensor:
        cond = features.conditioning
        return torch.tanh(x_t) * torch.tanh(cond.s).mean() + torch.tanh(cond.z).mean()

    def initialize_from_prior(self, *, batch_size: int, features) -> Tensor:
        del features
        return torch.randn(batch_size, NUM_ATOMS, 3)


class _MaxPlusSumLoss:
    """Per-member squared radius, reduced over the ensemble by a maximum plus a sum.

    Satisfies ``AccumulableLossFunctionProtocol``. The maximum is the point: it couples
    the members through something other than addition, so a slice cannot be scored to
    completion on its own and the reduction's gradient really has to be routed back to
    each member separately.
    """

    def __call__(self, coordinates, elements, b_factors, occupancies) -> Tensor:
        return self.reduce_contributions(
            [self.member_contributions(coordinates, elements, b_factors, occupancies)]
        )

    def member_contributions(
        self, coordinates, elements, b_factors, occupancies
    ) -> tuple[Tensor, ...]:
        del elements, b_factors, occupancies
        return (coordinates.pow(2).sum(dim=(-2, -1)),)  # [members in this slice]

    def reduce_contributions(self, contributions) -> Tensor:
        per_member = torch.cat([contribution[0] for contribution in contributions])
        return per_member.max() + per_member.sum()


def _loss_inputs() -> LossInputs:
    """Per-atom inputs of the shape the pipeline builds, with uniform ensemble occupancy."""
    shape = (ENSEMBLE_SIZE, NUM_ATOMS)
    return LossInputs(
        elements=torch.ones(shape, dtype=torch.long),
        b_factors=torch.full(shape, 20.0),
        occupancies=torch.full(shape, 1.0 / ENSEMBLE_SIZE),
        input_coords=torch.zeros(ENSEMBLE_SIZE, NUM_ATOMS, 3),
    )


def _round_result(*, gradient_accumulation: bool) -> tuple[list[float], list[Tensor], list[Tensor]]:
    """Run one optimization round and return its losses, updated latents and gradients.

    Every source of randomness is reseeded first, so the two ways of running the round
    see the same starting latents, the same prior noise and the same per-step draws.

    Parameters
    ----------
    gradient_accumulation
        Whether to score the ensemble one member at a time.

    Returns
    -------
    tuple
        The per-step data losses, the latents after the optimizer step, and their
        gradients at that point.
    """
    torch.manual_seed(SEED)
    scaler = LatentOptimization(
        ensemble_size=ENSEMBLE_SIZE,
        num_steps=NUM_STEPS,
        outer_steps=1,
        learning_rate=0.1,
        anchor_weight_single=0.1,
        anchor_weight_pair=0.2,
        single_attr="s",
        pair_attr="z",
        gradient_accumulation=gradient_accumulation,
    )
    latent_io = AttrLatentIO("s", "z")
    features = GenerativeModelInput(
        conditioning=_Cond(s=torch.randn(1, 6, 4), z=torch.randn(1, 6, 6, 2))
    )
    leaf_features, latents, baselines, anchor_weights = scaler._leaf_latents(features, latent_io)
    stepper = _PerMemberStepper(
        _LatentDependentModel(), latent_io, optimize_single=True, optimize_pair=True
    )
    sampler = AF3EDMSampler(EDMSamplerConfig())
    schedule = sampler.compute_schedule(num_steps=NUM_STEPS)

    torch.manual_seed(SEED)
    losses = scaler._optimize_one_round(
        model=stepper,
        sampler=sampler,
        loss_function=_MaxPlusSumLoss(),
        features=leaf_features,
        latents=latents,
        baselines=baselines,
        anchor=LatentAnchor(anchor_weights),
        optimizer=torch.optim.Adam(latents, lr=scaler.learning_rate),
        schedule=schedule,
        reconciler=None,
        alignment_reference=None,
        loss_inputs=_loss_inputs(),
        grad_enabler=_GradEnablingScaler(),
        round_index=0,
    )
    return (
        losses,
        [latent.detach().clone() for latent in latents],
        [latent.grad.detach().clone() for latent in latents],
    )


@pytest.fixture(scope="module")
def batched_and_accumulated():
    """One optimization round run both ways."""
    return _round_result(gradient_accumulation=False), _round_result(gradient_accumulation=True)


def test_accumulating_gives_the_same_latent_gradients(batched_and_accumulated):
    # Summing each member's gradient is what a backward over the whole batch does
    # internally, so the accumulated gradients must match element for element.
    batched, accumulated = batched_and_accumulated
    for batched_grad, accumulated_grad in zip(batched[2], accumulated[2], strict=True):
        assert batched_grad.abs().sum() > 0  # a zero gradient would pass trivially
        torch.testing.assert_close(accumulated_grad, batched_grad)


def test_accumulating_gives_the_same_optimizer_step(batched_and_accumulated):
    # Equal gradients only matter if the update Adam makes from them is equal too.
    batched, accumulated = batched_and_accumulated
    for batched_latent, accumulated_latent in zip(batched[1], accumulated[1], strict=True):
        torch.testing.assert_close(accumulated_latent, batched_latent)


def test_accumulating_reports_the_same_losses(batched_and_accumulated):
    # The reported loss is what a run is judged on, so it must not depend on how the
    # ensemble was scored.
    batched, accumulated = batched_and_accumulated
    assert accumulated[0] == pytest.approx(batched[0])


def test_latents_actually_moved(batched_and_accumulated):
    # Guards the three comparisons above: had the round left the latents where it found
    # them, they would agree without the accumulation path doing anything.
    batched, _ = batched_and_accumulated
    torch.manual_seed(SEED)
    starting = LatentOptimization(
        ensemble_size=ENSEMBLE_SIZE, num_steps=NUM_STEPS, single_attr="s", pair_attr="z"
    )._leaf_latents(
        GenerativeModelInput(conditioning=_Cond(s=torch.randn(1, 6, 4), z=torch.randn(1, 6, 6, 2))),
        AttrLatentIO("s", "z"),
    )[1]
    for before, after in zip(starting, batched[1], strict=True):
        assert not torch.allclose(before.detach(), after)


def test_accumulation_refuses_a_loss_it_cannot_split():
    # A loss with no per-member split would have to be scored on the whole ensemble at
    # once, which is the thing the option exists to avoid; say so rather than silently
    # scoring it that way.
    class _WholeEnsembleOnly:
        def __call__(self, coordinates, elements, b_factors, occupancies):
            del elements, b_factors, occupancies
            return coordinates.pow(2).sum()

    scaler = LatentOptimization(
        ensemble_size=ENSEMBLE_SIZE,
        num_steps=NUM_STEPS,
        single_attr="s",
        pair_attr="z",
        gradient_accumulation=True,
    )
    with pytest.raises(ValueError, match="one ensemble member at a time"):
        scaler._accumulated_optimizer_step(
            sampler=AF3EDMSampler(EDMSamplerConfig()),
            stepper=_PerMemberStepper(
                _LatentDependentModel(),
                AttrLatentIO("s", "z"),
                optimize_single=True,
                optimize_pair=True,
            ),
            features=GenerativeModelInput(conditioning=_Cond(s=torch.randn(1, 6, 4), z=torch.randn(1, 6, 6, 2))),
            coords=torch.randn(ENSEMBLE_SIZE, NUM_ATOMS, 3),
            context=None,
            loss_function=_WholeEnsembleOnly(),
            loss_inputs=_loss_inputs(),
            optimizer=torch.optim.Adam([torch.zeros(1, requires_grad=True)]),
            anchor=LatentAnchor([0.0]),
            latents=[],
            baselines=[],
            grad_enabler=_GradEnablingScaler(),
            reconciler=None,
            alignment_reference=None,
        )
