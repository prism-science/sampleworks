"""Tests for the Annealed Langevin SDE sampler's schedule, configuration and guidance clipping."""

import math

import pytest
import torch
from jaxtyping import Float
from sampleworks.core.samplers.edm import AF3EDMSampler, EDMSamplerConfig
from sampleworks.core.samplers.langevin import AnnealedLangevinSampler, LangevinSamplerConfig
from sampleworks.core.samplers.protocol import StepParams
from sampleworks.core.samplers.schedule import NoiseScheduleConfig

from tests.mocks.model_wrappers import GaussianDenoiserWrapper
from tests.mocks.scalers import MockStepScaler


NUM_STEPS = 50


@pytest.mark.parametrize(
    "schedule",
    [
        NoiseScheduleConfig(),
        NoiseScheduleConfig(sigma_data=10.3, s_max=80, s_min=0.001),
        NoiseScheduleConfig(p=None),
    ],
    ids=["default", "custom_karras", "geometric"],
)
def test_samplers_share_schedule(schedule: NoiseScheduleConfig) -> None:
    """Both samplers place their noise levels where the shared schedule config says."""
    langevin = AnnealedLangevinSampler(LangevinSamplerConfig(schedule=schedule))
    edm = AF3EDMSampler(EDMSamplerConfig(schedule=schedule))
    langevin_schedule = langevin.compute_schedule(NUM_STEPS)
    edm_schedule = edm.compute_schedule(NUM_STEPS)

    torch.testing.assert_close(langevin_schedule.sigma_tm, edm_schedule.sigma_tm)
    torch.testing.assert_close(langevin_schedule.sigma_t, edm_schedule.sigma_t)
    torch.testing.assert_close(
        langevin_schedule.sigma_tm[0], torch.tensor(schedule.sigma_data * schedule.s_max)
    )


def test_default_schedule_matches_edm_sampler() -> None:
    """Default Langevin and EDM configs share the Karras schedule."""
    langevin = AnnealedLangevinSampler(LangevinSamplerConfig()).compute_schedule(NUM_STEPS)
    edm = AF3EDMSampler(EDMSamplerConfig()).compute_schedule(NUM_STEPS)

    torch.testing.assert_close(langevin.sigma_tm, edm.sigma_tm)
    torch.testing.assert_close(langevin.sigma_t, edm.sigma_t)


@pytest.mark.parametrize(
    "schedule",
    [NoiseScheduleConfig(p=None), NoiseScheduleConfig(p=math.inf)],
    ids=["p_none", "p_inf"],
)
def test_geometric_schedule_is_uniform_in_log_sigma(schedule: NoiseScheduleConfig) -> None:
    """Geometric spacing puts sigma uniformly in log sigma between the schedule bounds."""
    sampler_schedule = AnnealedLangevinSampler(
        LangevinSamplerConfig(schedule=schedule)
    ).compute_schedule(NUM_STEPS)

    torch.testing.assert_close(
        sampler_schedule.sigma_tm[0], torch.tensor(schedule.sigma_data * schedule.s_max)
    )
    torch.testing.assert_close(
        sampler_schedule.sigma_t[-1], torch.tensor(schedule.sigma_data * schedule.s_min)
    )

    expected_ratio = (schedule.s_min / schedule.s_max) ** (1 / NUM_STEPS)
    ratios = sampler_schedule.sigma_t / sampler_schedule.sigma_tm  # (steps,)
    torch.testing.assert_close(ratios, torch.full_like(ratios, expected_ratio))


@pytest.mark.parametrize("p", [7.0, None])
def test_schedule_steps_are_consistent(p: float | None) -> None:
    """Each step starts where the previous one ended, with dt = sigma_t - sigma_tm."""
    config = LangevinSamplerConfig(schedule=NoiseScheduleConfig(p=p))
    schedule = AnnealedLangevinSampler(config).compute_schedule(NUM_STEPS)

    torch.testing.assert_close(schedule.sigma_tm[1:], schedule.sigma_t[:-1])
    torch.testing.assert_close(schedule.dt, schedule.sigma_t - schedule.sigma_tm)
    torch.testing.assert_close(schedule.t_hat, schedule.sigma_tm)
    assert torch.all(schedule.dt < 0)


@pytest.mark.parametrize(
    ("schedule_kwargs", "message"),
    [
        ({"p": 0.0}, "must be positive"),
        ({"p": -1.0}, "must be positive"),
        ({"s_min": 0.0}, "must be positive"),
        ({"s_min": 200.0}, "must be less than s_max"),
        ({"sigma_data": 0.0}, "must be positive"),
    ],
)
def test_schedule_config_rejects_invalid_values(schedule_kwargs: dict, message: str) -> None:
    """Noise levels and a finite p must be positive, with s_min below s_max."""
    with pytest.raises(ValueError, match=message):
        NoiseScheduleConfig(**schedule_kwargs)


def _guidance_shift(
    max_guidance_norm: float | None,
    guidance_direction: Float[torch.Tensor, "batch atoms 3"],
    guidance_weight: float,
    context: StepParams,
) -> Float[torch.Tensor, "batch atoms 3"]:
    """Return how far a deterministic Langevin step moves because of guidance.

    Parameters
    ----------
    max_guidance_norm
        Clipping threshold passed to ``LangevinSamplerConfig``.
    guidance_direction
        Fixed direction the step scaler returns.
    guidance_weight
        Guidance strength the step scaler reports.
    context
        Step context with the noise level and its step.

    Returns
    -------
    torch.Tensor
        Guided next state minus unguided next state, shape ``(batch, atoms, 3)``.
    """
    sampler = AnnealedLangevinSampler(
        LangevinSamplerConfig(
            sde_mode="ode",
            langevin_factor=0.0,
            augmentation=False,
            align_to_input=False,
            scale_guidance_to_diffusion=False,
            max_guidance_norm=max_guidance_norm,
        )
    )
    denoiser = GaussianDenoiserWrapper(sigma_data=16.0, num_atoms=guidance_direction.shape[1])
    state = torch.randn(guidance_direction.shape, generator=torch.Generator().manual_seed(0))
    scaler = MockStepScaler(guidance_tensor=guidance_direction, step_size=guidance_weight)

    guided = sampler.step(state, denoiser, context, scaler=scaler).state
    unguided = sampler.step(state, denoiser, context).state
    return guided - unguided


def test_max_guidance_norm_clips_each_structure_separately() -> None:
    """Guidance terms above the threshold shrink onto it; those below it are left unchanged.

    With ``scale_guidance_to_diffusion=False`` the guidance term is ``weight * direction /
    sigma``, so its norm per structure is known in advance. The ODE step is deterministic and
    linear in that term, so clipping scales each structure's guidance shift by
    ``min(1, max_norm / norm)``.
    """
    sigma, guidance_weight, max_guidance_norm = 2.0, 0.5, 1.0
    context = StepParams(step_index=0, total_steps=1, t=torch.tensor(sigma), dt=torch.tensor(-0.1))
    unit_directions = torch.randn(2, 8, 3, generator=torch.Generator().manual_seed(1))
    unit_directions = unit_directions / torch.linalg.norm(
        unit_directions, dim=(-1, -2), keepdim=True
    )
    # Guidance term norms of 10 and 0.1: the first structure is clipped, the second is not.
    direction_norms = torch.tensor([40.0, 0.4])[:, None, None]
    guidance_direction = direction_norms * unit_directions  # (batch, atoms, 3)

    unclipped_shift = _guidance_shift(None, guidance_direction, guidance_weight, context)
    clipped_shift = _guidance_shift(max_guidance_norm, guidance_direction, guidance_weight, context)

    guidance_term_norms = guidance_weight * direction_norms / sigma
    expected_ratio = torch.clamp(max_guidance_norm / guidance_term_norms, max=1.0)
    torch.testing.assert_close(clipped_shift, unclipped_shift * expected_ratio)
    assert expected_ratio[0].item() == pytest.approx(0.1)


def test_max_guidance_norm_leaves_zero_guidance_finite() -> None:
    """A zero guidance direction stays zero instead of becoming NaN when clipped."""
    context = StepParams(step_index=0, total_steps=1, t=torch.tensor(2.0), dt=torch.tensor(-0.1))
    shift = _guidance_shift(1.0, torch.zeros(2, 8, 3), 0.5, context)
    torch.testing.assert_close(shift, torch.zeros_like(shift))


@pytest.mark.parametrize("max_guidance_norm", [0.0, -1.0])
def test_max_guidance_norm_must_be_positive(max_guidance_norm: float) -> None:
    """A clipping threshold of zero or below would discard all guidance, so it is rejected."""
    with pytest.raises(ValueError, match="max_guidance_norm"):
        LangevinSamplerConfig(max_guidance_norm=max_guidance_norm)
