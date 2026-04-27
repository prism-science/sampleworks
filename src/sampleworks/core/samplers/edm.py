"""EDM-style sampler using AF3 schedule formula."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast, TYPE_CHECKING

import einx
import torch
from jaxtyping import Float
from loguru import logger

from sampleworks.core.losses.weight_schedule import trajectory_progress, WeightSchedule
from sampleworks.core.samplers.protocol import SamplerSchedule, SamplerStepOutput, StepParams
from sampleworks.core.samplers.schedule import NoiseScheduleConfig
from sampleworks.models.protocol import FlowModelWrapper, GenerativeModelInput
from sampleworks.utils.frame_transforms import (
    align_to_reference_frame,
    apply_forward_transform,
    create_random_transform,
    transform_coords_and_noise_to_frame,
    weighted_rigid_align_differentiable,
)
from sampleworks.utils.framework_utils import match_batch


if TYPE_CHECKING:
    from sampleworks.core.scalers.protocol import StepScalerProtocol


@dataclass(frozen=True, slots=True)
class EDMSchedule(SamplerSchedule):
    """EDM noise schedule arrays.

    All arrays are indexed by step (length ``num_steps``).  Derived quantities
    ``t_hat`` and ``dt`` are precomputed at construction time so that
    ``get_context_for_step`` is a simple lookup.
    """

    sigma_tm: Float[torch.Tensor, " steps"]
    sigma_t: Float[torch.Tensor, " steps"]
    gamma: Float[torch.Tensor, " steps"]
    t_hat: Float[torch.Tensor, " steps"]
    dt: Float[torch.Tensor, " steps"]

    def as_dict(self) -> dict[str, Float[torch.Tensor, ...]]:
        return {
            "sigma_tm": self.sigma_tm,
            "sigma_t": self.sigma_t,
            "gamma": self.gamma,
            "t_hat": self.t_hat,
            "dt": self.dt,
        }


@dataclass(frozen=True, slots=True)
class EDMSamplerConfig:
    r"""Config for an EDM sampler.

    Default values match the AF3 parameterization of the EDM framework
    (Karras et al., 2022) except for ``gamma_min``, which for now is set to 0.2
    instead of 1.0.

    Parameters
    ----------
    schedule
        Noise levels and spacing of the schedule; see :class:`NoiseScheduleConfig`.
    gamma_min
        Minimum sigma threshold below which stochastic noise inflation
        (:math:`\gamma`) is disabled (set to 0).  Prevents adding noise
        at near-clean noise levels where it would dominate the signal.
    gamma_0
        Stochastic noise inflation factor :math:`\gamma` applied at each
        step when :math:`\sigma > \gamma_\min`.  Called ``S_churn``
        (divided by num_steps) in Karras et al., Table 5.
    noise_scale
        Multiplier on the stochastic noise magnitude, corresponding to
        :math:`S_\text{noise}` in Karras et al., Table 5.  Values slightly
        above 1.0 compensate for discretization error.
    step_scale
        Multiplier on the Euler step size :math:`\Delta t`.  Values > 1
        take larger steps (AF3 uses 1.5).
    augmentation
        Whether to apply random SO(3) rotation augmentation + small translation before each
        denoising step.
    align_to_input
        Whether to rigidly align the denoised prediction :math:`\hat{x}_0`
        back to the input reference frame after each step.
    alignment_reverse_diffusion
        Whether to also align the noisy state to the denoised prediction
        before computing the denoising direction. This is from Boltz-1, and doesn't work
        well during inference for non-Boltz models.
    guidance_ramp
        Schedule that ramps the whole guidance term in over the trajectory, or ``None`` for
        no ramp. Like per-loss weight schedules, it is evaluated at progress ``i / N``.
        Defaults to the MLIPDiff ramp ``WeightSchedule(0, 1, "cosine")``.
    device
        Torch device for schedule tensor allocation.
    """

    schedule: NoiseScheduleConfig = field(default_factory=NoiseScheduleConfig)
    gamma_min: float = 0.2  # this is not the default value from AF3! AF3 uses 1.0
    gamma_0: float = 0.8
    noise_scale: float = 1.003
    step_scale: float = 1.5
    augmentation: bool = True
    align_to_input: bool = True
    alignment_reverse_diffusion: bool = False
    guidance_ramp: WeightSchedule | None = WeightSchedule(0.0, 1.0, "cosine")
    device: str | torch.device = "cpu"


class AF3EDMSampler:
    """EDM-style sampler from AF3-like models.

    Initialized with a single :class:`EDMSamplerConfig` object that holds all
    schedule hyperparameters and runtime options.  Default values in the config
    match the AF3 parameterization, except for ``gamma_min`` which is set to 0.2 instead of 1.0.

    This sampler implements the EDM (Karras et al.) style sampling
    approach as used in AlphaFold3 and related models, which is the Euler
    variant.

    References
    ----------
    Karras et al. "Elucidating the Design Space of Diffusion-Based Generative
    Models" (NeurIPS 2022). https://arxiv.org/abs/2206.00364

    AlphaFold3 Supplementary Information, Algorithm 18 "Sample".
    https://www.nature.com/articles/s41586-024-07487-w
    """

    def __init__(self, config: EDMSamplerConfig) -> None:
        """Initialize the sampler with a configuration object.

        Parameters
        ----------
        config : EDMSamplerConfig
            Configuration object containing all schedule hyperparameters
            (``schedule``, ``gamma_min``, ``gamma_0``, ``noise_scale``,
            ``step_scale``) and runtime flags
            (``augmentation``, ``align_to_input``,
            ``alignment_reverse_diffusion``, ``guidance_ramp``, ``device``).
        """
        self.config = config

    def check_context(self, context: StepParams) -> None:
        """Validate that the provided StepParams is ready for step.

        Raises
        ------
        ValueError
            If the context is incompatible with this sampler.
        """
        if not context.is_trajectory:
            raise ValueError("AF3EDMSampler requires trajectory-based StepParams with time info")
        if (
            context.t is None
            or context.dt is None
            or context.noise_scale is None
            or context.total_steps is None
        ):
            raise ValueError("AF3EDMSampler requires t, dt, and noise_scale in StepParams")
        if context.step_index >= context.total_steps:
            raise ValueError("StepParams step_index exceeds total_steps")

    def check_schedule(self, schedule: SamplerSchedule) -> None:
        """Validate that the provided schedule is compatible with this sampler.

        Raises
        ------
        ValueError
            If the schedule is incompatible with this sampler.
        """
        if not (
            hasattr(schedule, "sigma_tm")
            and hasattr(schedule, "sigma_t")
            and hasattr(schedule, "gamma")
        ):
            raise ValueError(
                "EDMSampler requires SamplerSchedule with sigma_tm, sigma_t, and gamma"
            )

    def compute_schedule(self, num_steps: int) -> EDMSchedule:
        """Compute the sigma-based schedule with AF3-style churn.

        Noise levels come from ``config.schedule`` (see
        :meth:`NoiseScheduleConfig.sigma`), with :math:`t` going from 0 to 1
        over ``num_steps``.

        Parameters
        ----------
        num_steps: int
            Number of diffusion sampling steps.

        Returns
        -------
        EDMSchedule
            Schedule object with `sigma_tm`, `sigma_t`, `gamma`, `t_hat`, and `dt` arrays.
        """
        t_values = torch.linspace(0, 1, num_steps + 1, device=self.config.device)
        sigmas = self.config.schedule.sigma(t_values)

        gammas = torch.where(
            sigmas > self.config.gamma_min,
            torch.tensor(self.config.gamma_0, device=self.config.device),
            torch.tensor(0.0, device=self.config.device),
        )

        sigma_tm = sigmas[:-1]
        sigma_t = sigmas[1:]
        gamma = gammas[1:]
        t_hat = sigma_tm * (1 + gamma)
        dt = sigma_t - t_hat

        return EDMSchedule(
            sigma_tm=sigma_tm,
            sigma_t=sigma_t,
            gamma=gamma,
            t_hat=t_hat,
            dt=dt,
        )

    def get_context_for_step(self, step_index: int, schedule: SamplerSchedule) -> StepParams:
        """Build StepParams from schedule for given step.

        Parameters
        ----------
        step_index: int
            Current timestep index (0-indexed).
        schedule: SamplerSchedule
            The schedule returned by compute_schedule() (must be SamplerSchedule with `sigma_tm`,
            `sigma_t`, `gamma`, `t_hat`, `dt`).

        Returns
        -------
        StepParams
            Context with t, dt, noise_scale populated for this step.
        """

        self.check_schedule(schedule)

        t_hat = schedule.t_hat[step_index]  # ty: ignore[missing-attribute] (accessible after check_schedule)
        dt = schedule.dt[step_index]  # ty: ignore[missing-attribute]
        sigma_tm = schedule.sigma_tm[step_index]  # ty: ignore[missing-attribute]
        eps_scale = self.config.noise_scale * torch.sqrt(t_hat**2 - sigma_tm**2)

        total_steps = len(schedule.sigma_t)  # ty: ignore[missing-attribute] (this will be accessible due to the check above)

        return StepParams(
            step_index=step_index,
            total_steps=total_steps,
            t=t_hat,
            dt=dt,
            noise_scale=eps_scale,
        )

    def _apply_scaler_guidance(
        self,
        scaler: StepScalerProtocol,
        # Denoised prediction in the working frame (after optional augmentation and alignment)
        x_hat_0_working_frame: Float[torch.Tensor, "*batch n 3"],
        noisy_state: Float[torch.Tensor, "*batch n 3"],
        delta: torch.Tensor,
        context: StepParams,
        model_wrapper: FlowModelWrapper,
        align_transform: Mapping[str, torch.Tensor] | None,
        allow_gradients: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        r"""Apply guidance from scaler to the denoising direction.

        Treats the scaler's weighted gradient :math:`w g` as the negative DPS likelihood score
        and adds it to the model score, capped at the model score's norm and ramped in by
        ``config.guidance_ramp`` :math:`R` (MLIPDiff, arXiv:2610.33315):
        :math:`\delta \leftarrow \delta + R(p)\,\mathrm{clip}(\hat{t}\,w g, \lVert\delta\rVert)`
        at :math:`p = i / N`. Per-loss weight schedules are evaluated at the same :math:`p`
        and are already part of :math:`g`, before the cap.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]
            (modified_delta, loss, proposal_shift)
        """
        scaler_metadata: dict[str, object] = {"x_t": noisy_state}
        scaler_context = context.with_metadata(scaler_metadata)

        guidance_direction, loss = scaler.scale(
            x_hat_0_working_frame, scaler_context, model=model_wrapper
        )

        # make sure device matches
        guidance_direction = torch.as_tensor(guidance_direction, device=noisy_state.device)
        loss = torch.as_tensor(loss)
        guidance_weight = scaler.guidance_strength(context)

        # Ensure guidance_weight has batch dimension matching guidance_direction
        batch_size = guidance_direction.shape[0]
        guidance_weight = torch.as_tensor(guidance_weight, device=noisy_state.device)
        if guidance_weight.ndim == 0:
            guidance_weight = guidance_weight.unsqueeze(0)
        # expand/match batch dimension of guidance weight to guidance_direction
        guidance_weight = torch.as_tensor(
            match_batch(guidance_weight, target_batch_size=batch_size),
            device=noisy_state.device,
        )

        if align_transform is not None and allow_gradients:
            guidance_direction = apply_forward_transform(
                guidance_direction, align_transform, rotation_only=True
            )

        ramp = 1.0
        if self.config.guidance_ramp is not None:
            progress = trajectory_progress(context.step_index, cast(int, context.total_steps))
            ramp = self.config.guidance_ramp.fraction(progress)

        # delta = -t_hat * model score, so adding the DPS likelihood score -w * g to the model
        # score adds t_hat * w * g here; the Euler step then scales it by the step's variance.
        likelihood_term = (
            einx.multiply("b, b n c -> b n c", guidance_weight, guidance_direction)
            * context.t_effective
        )
        delta_norm = torch.linalg.norm(delta, dim=(-1, -2), keepdim=True)
        likelihood_norm = torch.linalg.norm(likelihood_term, dim=(-1, -2), keepdim=True)
        # Cap the likelihood score at the model score's norm so guidance never outruns the prior
        scaled_delta_contribution = (
            ramp * likelihood_term * torch.clamp(delta_norm / (likelihood_norm + 1e-8), max=1.0)
        )
        proposal_shift = self.config.step_scale * context.dt * scaled_delta_contribution  # ty: ignore[unsupported-operator] (dt will be Array if check_context didn't raise)

        result = delta + scaled_delta_contribution
        return torch.as_tensor(result), loss, torch.as_tensor(proposal_shift)

    def step(
        self,
        state: Float[torch.Tensor, "*batch num_points 3"],
        model_wrapper: FlowModelWrapper,
        context: StepParams,
        *,
        scaler: StepScalerProtocol | None = None,
        features: GenerativeModelInput | None = None,
    ) -> SamplerStepOutput:
        r"""Take EDM diffusion step with optional guidance.

        Based on Supplemental Algorithm 18 from the AlphaFold3 paper.

        Parameters
        ----------
        state
            Current noisy coordinates.
        model_wrapper
            Model wrapper for :math:`\hat{x}_\theta` prediction.
        context
            Step context with t, dt, noise_scale, and optionally loss info.
        scaler
            Optional step scaler for computing guidance from losses.
        features
            Additional model features/inputs.

        Returns
        -------
        SamplerStepOutput
            Output containing updated state, denoised prediction :math:`\hat{x}_\theta`, and loss.
        """
        self.check_context(context)

        t_hat = context.t_effective
        dt = context.dt
        # check_context() guarantees noise_scale is present for sampling steps.
        eps_scale = cast(float, context.noise_scale)
        allow_gradients = True if scaler and getattr(scaler, "requires_gradients", False) else False

        centroid = einx.mean("... [n] c", state)
        state_centered = einx.subtract("... n c, ... c -> ... n c", state, centroid)

        transform = (
            create_random_transform(state_centered, center_before_rotation=False)
            if self.config.augmentation
            else None
        )

        maybe_augmented_state = (
            apply_forward_transform(state_centered, transform, rotation_only=False)
            if transform is not None
            else state_centered
        )

        # Store eps separately for proper frame transformation
        # eps_scale will be float if check_context didn't raise
        eps = torch.randn_like(maybe_augmented_state) * eps_scale
        noisy_state = maybe_augmented_state + eps
        noisy_state = torch.as_tensor(noisy_state).detach().requires_grad_(allow_gradients)

        # t_hat will be float if check_context didn't raise
        # Use no_grad when gradients aren't needed to avoid memory overhead from
        # gradient checkpointing holding intermediate activations
        with torch.set_grad_enabled(allow_gradients):
            x_hat_0 = model_wrapper.step(noisy_state, t_hat, features=features)

        reconciler = (
            context.reconciler.to(torch.as_tensor(x_hat_0).device)
            if context.reconciler is not None
            else None
        )

        # work in augmented frame
        x_hat_0_working_frame = x_hat_0
        noisy_state_working_frame = noisy_state
        align_transform = None
        alignment_reference = (
            torch.as_tensor(context.alignment_reference, device=x_hat_0.device, dtype=x_hat_0.dtype)
            if context.alignment_reference is not None
            else None
        )

        if alignment_reference is not None and x_hat_0.ndim == 3:
            alignment_reference = match_batch(
                alignment_reference,
                target_batch_size=x_hat_0.shape[0],
            )

        if self.config.align_to_input and alignment_reference is None:
            logger.warning(
                "align_to_input is True but no alignment_reference provided; "
                "skipping alignment. Set alignment_reference on StepParams via "
                "with_reconciler() to enable alignment."
            )

        if self.config.align_to_input and alignment_reference is not None:
            if reconciler is not None:
                x_hat_0_working_frame, align_transform = reconciler.align(
                    torch.as_tensor(x_hat_0),
                    alignment_reference,
                    allow_gradients=allow_gradients,
                )
            else:
                x_hat_0_working_frame, align_transform = align_to_reference_frame(
                    torch.as_tensor(x_hat_0),
                    alignment_reference,
                    allow_gradients=allow_gradients,
                )

            _, _, noisy_state_working_frame = transform_coords_and_noise_to_frame(
                torch.as_tensor(maybe_augmented_state), torch.as_tensor(eps), align_transform
            )

        if self.config.alignment_reverse_diffusion:
            noisy_state_working_frame = weighted_rigid_align_differentiable(
                torch.as_tensor(noisy_state_working_frame),
                torch.as_tensor(x_hat_0_working_frame),  # <-- this is what is being aligned to
                weights=torch.ones_like(torch.as_tensor(x_hat_0_working_frame)[..., 0]),
                mask=torch.ones_like(torch.as_tensor(x_hat_0_working_frame)[..., 0]),
                allow_gradients=False,
            )

        x_hat_0_working_frame_t = torch.as_tensor(x_hat_0_working_frame)
        noisy_state_working_frame_t = torch.as_tensor(noisy_state_working_frame)
        delta = torch.as_tensor((noisy_state_working_frame_t - x_hat_0_working_frame_t) / t_hat)

        log_proposal_correction = _log_proposal_correction(
            context.previous_proposal_shift, torch.as_tensor(eps), transform, eps_scale
        )

        loss = None
        proposal_shift = None
        if scaler is not None:
            delta, loss, proposal_shift = self._apply_scaler_guidance(
                scaler=scaler,
                x_hat_0_working_frame=x_hat_0_working_frame_t,
                noisy_state=noisy_state,
                delta=torch.as_tensor(delta),
                context=context,
                model_wrapper=model_wrapper,
                align_transform=align_transform,
                allow_gradients=allow_gradients,
            )
            # The next step only needs its value, not the graph of this step's guidance.
            proposal_shift = proposal_shift.detach()

        # Euler step: x_{t-1} = x_t + step_scale * dt * delta
        # ty sees dt as float | None, but it will be float if check_context didn't raise
        next_state = noisy_state_working_frame_t + self.config.step_scale * dt * delta  # ty: ignore[unsupported-operator]

        return SamplerStepOutput(
            state=next_state,
            denoised=x_hat_0_working_frame_t,
            loss=loss,
            log_proposal_correction=log_proposal_correction,
            proposal_shift=proposal_shift,
        )


def _log_proposal_correction(
    previous_proposal_shift: Float[torch.Tensor, "*batch n 3"] | None,
    eps: Float[torch.Tensor, "*batch n 3"],
    augmentation: Mapping[str, torch.Tensor] | None,
    eps_scale: float,
) -> Float[torch.Tensor, ""] | None:
    r"""Log-ratio of unguided to guided density of this step's noise draw (FK proposal correction).

    The previous step's guidance shift :math:`s` moved the mean that this step's noise
    :math:`\varepsilon \sim N(0, \sigma^2 I)` is added to, so the correction is the Girsanov
    log-ratio :math:`(\lVert\varepsilon\rVert^2 - \lVert\varepsilon + s\rVert^2) / 2\sigma^2`,
    with :math:`s` centered and rotated like the state before :math:`\varepsilon` was drawn.

    Parameters
    ----------
    previous_proposal_shift
        Shift guidance added to this step's input state, in that state's frame, or None.
    eps
        Noise drawn this step, in the centered and augmented frame it was added in.
    augmentation
        Random rigid transform applied to the centered state before the noise, or None.
    eps_scale
        Standard deviation :math:`\sigma` of each coordinate of ``eps``.

    Returns
    -------
    torch.Tensor | None
        Correction summed over structures, atoms and coordinates (scalar); None without a
        previous shift or when no noise is drawn.
    """
    noise_variance = eps_scale**2
    if previous_proposal_shift is None or noise_variance <= 0:
        return None
    shift = torch.as_tensor(previous_proposal_shift, device=eps.device, dtype=eps.dtype)
    # Centering the state removes the shift's mean over atoms from the noised mean.
    shift = einx.subtract("... n c, ... c -> ... n c", shift, einx.mean("... [n] c", shift))
    if augmentation is not None:
        shift = apply_forward_transform(shift, augmentation, rotation_only=True)
    return (eps**2 - (eps + shift) ** 2).sum() / (2 * noise_variance)
