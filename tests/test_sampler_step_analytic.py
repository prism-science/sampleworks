"""Tests of sampler ``step()`` against a Gaussian target with an analytical denoiser.

For data ``N(0, sigma_data^2 I)`` noised as ``x_sigma = x_0 + sigma * eps``, the marginal at
noise level ``sigma`` is ``N(0, (sigma_data^2 + sigma^2) I)`` and the optimal denoiser is linear.
Every sampler update maps a Gaussian to a Gaussian whose variance is known exactly.

References
----------
Karras et al. "Elucidating the Design Space of Diffusion-Based Generative
Models" (NeurIPS 2022). https://arxiv.org/abs/2206.00364

AlphaFold3 Supplementary Information, Algorithm 18 "Sample".
https://www.nature.com/articles/s41586-024-07487-w

Ingraham et al. "Illuminating protein space with a programmable generative model"
(Nature 2023). AnnealedLangevinSampler follows the SDE modes of its Chroma model.
https://www.nature.com/articles/s41586-023-06728-8

Song et al. "Score-Based Generative Modeling through Stochastic Differential Equations"
(ICLR 2021). https://arxiv.org/abs/2011.13456
"""

from typing import Literal

import pytest
import torch
from jaxtyping import Float
from sampleworks.core.samplers.edm import AF3EDMSampler, EDMSamplerConfig
from sampleworks.core.samplers.langevin import AnnealedLangevinSampler, LangevinSamplerConfig
from sampleworks.core.samplers.protocol import StepParams
from sampleworks.core.samplers.schedule import NoiseScheduleConfig

from tests.mocks.model_wrappers import GaussianDenoiserWrapper
from tests.mocks.scalers import MockStepScaler


BATCH_SIZE = 4
NUM_ATOMS = 16384
# The sample variance of BATCH_SIZE * NUM_ATOMS * 3 Gaussian draws has a relative standard
# deviation of about 0.3%.
FIXED_POINT_RTOL = 0.02
# Adds the O(1 / num_steps) discretization error of TRAJECTORY_STEPS steps, at most 1.3%.
TRAJECTORY_RTOL = 0.03
TRAJECTORY_STEPS = 500
FIXED_POINT_ITERATIONS = 100
# Fraction of the distance to equilibrium that one Langevin step removes.
LANGEVIN_RELAXATION = 0.2


def repeat_step(
    sampler: AnnealedLangevinSampler | AF3EDMSampler,
    denoiser: GaussianDenoiserWrapper,
    context: StepParams,
) -> Float[torch.Tensor, "batch atoms 3"]:
    """Apply one step context repeatedly, starting from all-zero coordinates.

    Parameters
    ----------
    sampler
        Sampler whose ``step()`` is iterated.
    denoiser
        Analytic denoiser for the Gaussian target.
    context
        Step context reused for every iteration, so the noise level never changes.

    Returns
    -------
    torch.Tensor
        State after ``FIXED_POINT_ITERATIONS`` steps, shape ``(BATCH_SIZE, NUM_ATOMS, 3)``.
    """
    state = torch.zeros(BATCH_SIZE, NUM_ATOMS, 3)
    for _ in range(FIXED_POINT_ITERATIONS):
        state = sampler.step(state, denoiser, context).state
    return state


def run_trajectory(
    sampler: AnnealedLangevinSampler | AF3EDMSampler,
    denoiser: GaussianDenoiserWrapper,
) -> Float[torch.Tensor, "batch atoms 3"]:
    """Sample a full trajectory from the prior at the schedule's largest noise level.

    Parameters
    ----------
    sampler
        Sampler providing the schedule and the update.
    denoiser
        Analytic denoiser for the Gaussian target.

    Returns
    -------
    torch.Tensor
        Final state after ``TRAJECTORY_STEPS`` steps, shape ``(BATCH_SIZE, NUM_ATOMS, 3)``.
    """
    schedule = sampler.compute_schedule(TRAJECTORY_STEPS)
    state = schedule.sigma_tm[0] * denoiser.initialize_from_prior(BATCH_SIZE)
    for step_index in range(TRAJECTORY_STEPS):
        context = sampler.get_context_for_step(step_index, schedule)
        state = sampler.step(state, denoiser, context).state
    return state


# Noise-level ratios avoid 1.0, where swapping sigma and sigma_data would go unnoticed.
@pytest.mark.parametrize(
    ("sigma_data", "noise_level_ratio", "inverse_temperature", "langevin_factor"),
    [(1.0, 0.1, 1.0, 1.0), (16.0, 10.0, 0.5, 3.0), (16.0, 0.1, 6.0, 3.0)],
)
def test_langevin_step_equilibrates_to_tempered_marginal(
    sigma_data: float,
    noise_level_ratio: float,
    inverse_temperature: float,
    langevin_factor: float,
) -> None:
    """Langevin steps at a fixed noise level settle on the marginal raised to the power beta.

    The marginal ``N(0, V)`` with ``V = sigma_data^2 + sigma^2`` raised to ``beta`` has variance
    ``V / beta``, because ``exp(-x^2 / 2V)^beta = exp(-x^2 / (2V / beta))``. Euler-Maruyama
    removing a fraction ``r`` of the distance to equilibrium per step overshoots it by exactly
    ``1 / (1 - r / 2)``.

    With the exact denoiser, ``delta = (x - x_hat_0) / sigma = sigma x / V``. One step with
    ``n = langevin_factor`` Langevin units is then the AR(1) update
    ``x' = (1 - r) x + sqrt(q) z``, with ``r = n beta sigma |dsigma| / V`` and noise variance
    ``q = 2 n sigma |dsigma| = 2 r V / beta``. Its stationary variance is
    ``q / (1 - (1 - r)^2) = V / beta / (1 - r / 2)``.
    """
    torch.manual_seed(0)
    sampler = AnnealedLangevinSampler(
        LangevinSamplerConfig(
            schedule=NoiseScheduleConfig(sigma_data=sigma_data),
            inverse_temperature=inverse_temperature,
            langevin_factor=langevin_factor,
            sde_mode="langevin",
            augmentation=False,
            align_to_input=False,
        )
    )
    sigma = noise_level_ratio * sigma_data
    marginal_variance = sigma_data**2 + sigma**2
    # langevin_factor units each relax by beta * sigma * |dsigma| / V per step.
    dsigma = (
        -LANGEVIN_RELAXATION * marginal_variance / (langevin_factor * inverse_temperature * sigma)
    )
    context = StepParams(
        step_index=0, total_steps=1, t=torch.tensor(sigma), dt=torch.tensor(dsigma)
    )

    state = repeat_step(sampler, GaussianDenoiserWrapper(sigma_data, NUM_ATOMS), context)

    expected_variance = marginal_variance / inverse_temperature / (1 - LANGEVIN_RELAXATION / 2)
    assert state.var().item() == pytest.approx(expected_variance, rel=FIXED_POINT_RTOL)


AF3_STEP_SCALE = EDMSamplerConfig().step_scale
AF3_NOISE_SCALE = EDMSamplerConfig().noise_scale


@pytest.mark.parametrize(
    ("step_scale", "noise_scale", "sigma_data", "noise_level_ratio"),
    [
        pytest.param(AF3_STEP_SCALE, AF3_NOISE_SCALE, 16.0, 0.5, id="af3_defaults-16-0.5"),
        pytest.param(AF3_STEP_SCALE, AF3_NOISE_SCALE, 1.0, 10.0, id="af3_defaults-1-10"),
        pytest.param(1.0, 1.0, 1.0, 0.5, id="unit_scales-1-0.5"),
    ],
)
def test_edm_step_fixed_point_variance(
    step_scale: float, noise_scale: float, sigma_data: float, noise_level_ratio: float
) -> None:
    """Repeating one EDM step settles where its churn noise balances its Euler contraction.

    The step adds noise of variance ``injected`` and then multiplies the coordinates by
    ``contraction = 1 + step_scale * dt * t_hat / (sigma_data^2 + t_hat^2)``, so the variance
    converges to ``injected * contraction^2 / (1 - contraction^2)``. That value is the fixed
    point of the variance update ``v' = contraction^2 (v + injected)``. The step follows the
    stochastic sampler of Karras et al. (2022) and AF3 Algorithm 18.
    """
    torch.manual_seed(0)
    config = EDMSamplerConfig(
        schedule=NoiseScheduleConfig(sigma_data=sigma_data),
        step_scale=step_scale,
        noise_scale=noise_scale,
        augmentation=False,
        align_to_input=False,
    )
    sampler = AF3EDMSampler(config)
    schedule = sampler.compute_schedule(200)
    step_index = int(torch.argmin(torch.abs(schedule.sigma_tm - noise_level_ratio * sigma_data)))
    context = sampler.get_context_for_step(step_index, schedule)

    state = repeat_step(sampler, GaussianDenoiserWrapper(sigma_data, NUM_ATOMS), context)

    sigma_tm = schedule.sigma_tm[step_index].item()
    t_hat = sigma_tm * (1 + schedule.gamma[step_index].item())
    dt = schedule.sigma_t[step_index].item() - t_hat
    injected = config.noise_scale**2 * (t_hat**2 - sigma_tm**2)
    contraction = 1 + config.step_scale * dt * t_hat / (sigma_data**2 + t_hat**2)
    expected_variance = injected * contraction**2 / (1 - contraction**2)
    assert injected > 0
    assert state.var().item() == pytest.approx(expected_variance, rel=FIXED_POINT_RTOL)


@pytest.mark.parametrize(
    ("sde_mode", "inverse_temperature", "langevin_factor", "sigma_data"),
    [
        ("reverse_sde", 1.0, 0.0, 16.0),
        ("reverse_sde", 1.0, 3.0, 1.0),
        ("ode", 1.0, 0.0, 16.0),
        ("reverse_sde", 0.5, 0.0, 1.0),
        ("reverse_sde", 4.0, 0.0, 16.0),
    ],
)
def test_langevin_trajectory_reaches_tempered_target_variance(
    sde_mode: Literal["reverse_sde", "ode"],
    inverse_temperature: float,
    langevin_factor: float,
    sigma_data: float,
) -> None:
    """A full trajectory ends at the target variance divided by the inverse temperature.

    Covers the settings whose continuous-time limit is exact for a Gaussian target: any
    ``langevin_factor`` when untempered, and the reverse SDE without extra Langevin units when
    tempered. Without tempering, the reverse SDE and the probability-flow ODE both keep the
    samples distributed as the noised marginal at every noise level (Song et al. 2021).
    Langevin units also leave that marginal unchanged.
    """
    torch.manual_seed(0)
    sampler = AnnealedLangevinSampler(
        LangevinSamplerConfig(
            schedule=NoiseScheduleConfig(sigma_data=sigma_data),
            inverse_temperature=inverse_temperature,
            langevin_factor=langevin_factor,
            sde_mode=sde_mode,
            augmentation=False,
            align_to_input=False,
        )
    )

    state = run_trajectory(sampler, GaussianDenoiserWrapper(sigma_data, NUM_ATOMS))

    expected_variance = sigma_data**2 / inverse_temperature
    assert state.var().item() == pytest.approx(expected_variance, rel=TRAJECTORY_RTOL)


def test_edm_trajectory_reaches_target_variance() -> None:
    """A full Euler trajectory with unit step and noise scales ends at the target variance.

    Churn is off because ``gamma_0`` is applied at every step whatever the step count, so its
    discretization error does not vanish as the number of steps grows. Without churn, each
    step is an Euler step of the probability-flow ODE (Song et al. 2021). That ODE keeps the
    samples distributed as the noised marginal at every noise level.
    """
    sigma_data = 16.0
    torch.manual_seed(0)
    sampler = AF3EDMSampler(
        EDMSamplerConfig(
            schedule=NoiseScheduleConfig(sigma_data=sigma_data),
            gamma_0=0.0,
            step_scale=1.0,
            noise_scale=1.0,
            augmentation=False,
            align_to_input=False,
        )
    )

    state = run_trajectory(sampler, GaussianDenoiserWrapper(sigma_data, NUM_ATOMS))

    assert state.var().item() == pytest.approx(sigma_data**2, rel=TRAJECTORY_RTOL)


@pytest.mark.parametrize("guidance_weight", [0.0, 2.0])
def test_edm_proposal_correction_uses_previous_shift_and_this_steps_noise(
    guidance_weight: float,
) -> None:
    r"""The FK proposal correction weighs the previous step's guidance shift against this step's
    noise draw.

    Guidance in step :math:`k` shifts the mean of the next state by :math:`s_k`, and step
    :math:`k+1` draws :math:`\varepsilon_{k+1} \sim N(0, \sigma_{k+1}^2 I)` around the centered
    state, so the log-ratio of unguided to guided density of that draw is
    :math:`(\lVert\varepsilon_{k+1}\rVert^2 - \lVert\varepsilon_{k+1} + s_k\rVert^2)
    / 2\sigma_{k+1}^2`, with :math:`s_k` centered like the state. The first guided step has no
    earlier shift.
    """
    torch.manual_seed(0)
    config = EDMSamplerConfig(
        augmentation=False, align_to_input=False, scale_guidance_to_diffusion=False
    )
    sampler = AF3EDMSampler(config)
    schedule = sampler.compute_schedule(20)
    # Late steps, where the shift is comparable to the noise; the last three draw no noise.
    first_step = 15
    denoiser = GaussianDenoiserWrapper(sigma_data=1.0, num_atoms=8)
    guidance_direction = torch.randn(2, 8, 3)  # (batch, atoms, 3)
    scaler = MockStepScaler(guidance_tensor=guidance_direction, step_size=guidance_weight)
    state = schedule.sigma_tm[first_step] * denoiser.initialize_from_prior(2)

    first_context = sampler.get_context_for_step(first_step, schedule)
    first = sampler.step(state, denoiser, first_context, scaler=scaler)
    assert first.log_proposal_correction is None
    expected_shift = (
        config.step_scale
        * first_context.dt
        * guidance_weight
        * guidance_direction
        / first_context.t
    )
    torch.testing.assert_close(first.proposal_shift, expected_shift)

    next_context = sampler.get_context_for_step(
        first_step + 1, schedule
    ).with_previous_proposal_shift(first.proposal_shift)
    torch.manual_seed(1)
    second = sampler.step(first.state, denoiser, next_context, scaler=scaler)

    torch.manual_seed(1)
    noise_scale = torch.as_tensor(next_context.noise_scale)
    eps = torch.randn_like(first.state) * noise_scale
    centered_shift = expected_shift - expected_shift.mean(dim=-2, keepdim=True)
    expected_correction = (eps.square().sum() - (eps + centered_shift).square().sum()) / (
        2 * noise_scale**2
    )
    torch.testing.assert_close(second.log_proposal_correction, expected_correction)
    if guidance_weight == 0.0:
        assert second.log_proposal_correction == 0.0
