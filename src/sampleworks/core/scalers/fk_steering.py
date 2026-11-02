"""Feynman-Kac Steering scaler implementation.

Implements TrajectoryScalerProtocol for particle-based guided diffusion sampling
using Feynman-Kaç steering. All per-step guidance comes from a given StepScalerProtocol.

Per Singhal et al. (arXiv 2501.06848) and Boltz-1x (doi:10.1101/2024.11.19.624167)
"""

from typing import Literal

import einx
import torch
import torch.nn.functional as F
from loguru import logger
from tqdm import tqdm

from sampleworks.core.losses.protocol import (
    loss_at_progress,
    LossFunctionProtocol,
    prepare_loss_if_needed,
)
from sampleworks.core.losses.weight_schedule import guidance_progress
from sampleworks.core.samplers.protocol import (
    SamplerStepOutput,
    StepParams,
    TrajectorySampler,
)
from sampleworks.core.scalers.protocol import GuidanceOutput, StepScalerProtocol
from sampleworks.models.protocol import FlowModelWrapper, GenerativeModelInput
from sampleworks.utils.structure_utils import (
    process_structure_to_trajectory_input,
    SampleworksProcessedStructure,
)


ResamplingMethod = Literal["multinomial", "systematic"]

# Log-weight given to particles with a non-finite potential, so that one bad particle loses
# every resample instead of turning its group's weights into NaN.
_NON_FINITE_LOG_WEIGHT = -1e4


def resample_indices(
    log_weights: torch.Tensor,
    method: ResamplingMethod = "multinomial",
    group_size: int | None = None,
) -> torch.Tensor:
    """Draw ancestor indices from unnormalized log-weights.

    Particles are resampled within consecutive groups of ``group_size`` (all particles when
    ``None``); a group never takes ancestors from another group, and the last group is smaller
    when ``group_size`` does not divide the particle count. Systematic resampling follows
    BioEmu2's ``systematic_resample``: one uniform offset per group, read at evenly spaced
    points of the group's weight CDF, so a particle of weight ``w`` in a group of ``n`` gets
    ``floor(n w)`` or ``ceil(n w)`` offspring.

    Parameters
    ----------
    log_weights : torch.Tensor
        Unnormalized log-weights, shape ``(particles,)``. Non-finite entries get a weight that
        loses every draw.
    method : {"multinomial", "systematic"}
        Draw independently with replacement, or systematically.
    group_size : int | None
        Particles per independent resampling group.

    Returns
    -------
    torch.Tensor
        Ancestor index of every particle, shape ``(particles,)``.
    """
    if group_size is not None and group_size < 1:
        raise ValueError(f"group_size must be at least 1, got {group_size}")
    log_weights = torch.where(
        torch.isfinite(log_weights),
        log_weights,
        torch.full_like(log_weights, _NON_FINITE_LOG_WEIGHT),
    )
    indices, offset = [], 0
    for group in log_weights.split(group_size or len(log_weights)):
        weights = F.softmax(group, dim=0)
        n = len(weights)
        if method == "multinomial":
            drawn = torch.multinomial(weights, n, replacement=True)
        elif method == "systematic":
            positions = (
                torch.arange(n, device=weights.device, dtype=weights.dtype)
                + torch.rand((), device=weights.device, dtype=weights.dtype)
            ) / n
            drawn = torch.searchsorted(weights.cumsum(0), positions).clamp(max=n - 1)
        else:
            raise ValueError(f"Unknown resampling method: {method!r}")
        indices.append(offset + drawn)
        offset += n
    return torch.cat(indices)


class FKSteering:
    """Feynman-Kac Steering trajectory scaler.

    The key difference from the standard FKSteering implementation is that "particles"
    are ensembles of structures, rather than individual structures. With ``ensemble_size=1``
    particles are single structures, as in Singhal et al. and BioEmu2.

    Between resamples the potential telescopes: a resample weighs each particle by
    ``exp(fk_lambda * (loss at the previous resample - current loss))``, or
    ``exp(-fk_lambda * loss)`` at the first one, times the sampler's proposal correction.

    Parameters
    ----------
    ensemble_size : int
        Number of structures per particle. Default is 1.
    num_steps : int
        Number of diffusion steps. Default is 200.
    resampling_interval : int
        Steps between FK resampling. Default is 1 (every step).
    fk_lambda : float
        Weight for FK log-likelihood in resampling. Default is 1.0.
    t_start : float
        Starting time fraction for partial diffusion. Default is 0.0.
    guidance_t_start : float
        Fraction of trajectory after which to start guidance. Default is 0.0.
    resampling_method : {"multinomial", "systematic"}
        How ancestors are drawn, see :func:`resample_indices`. Default is multinomial.
    resampling_group_size : int | None
        Particles per independent resampling group; ``None`` (default) resamples all
        particles together.
    return_all_particles : bool
        Return every particle's ensemble, ``(particles * ensemble, atoms, 3)``, instead of the
        lowest-loss particle's. Default is False.
    """

    def __init__(
        self,
        ensemble_size: int = 1,
        num_steps: int = 200,
        resampling_interval: int = 1,
        fk_lambda: float = 1.0,
        guidance_t_start: float = 0.0,
        t_start: float = 0.0,
        resampling_method: ResamplingMethod = "multinomial",
        resampling_group_size: int | None = None,
        return_all_particles: bool = False,
    ):
        self.ensemble_size = ensemble_size
        self.num_steps = num_steps
        self.resampling_interval = resampling_interval
        self.fk_lambda = fk_lambda
        self.guidance_start = int(guidance_t_start * num_steps)
        self.starting_step = int(t_start * num_steps)
        self.resampling_method: ResamplingMethod = resampling_method
        self.resampling_group_size = resampling_group_size
        self.return_all_particles = return_all_particles

    def sample(
        self,
        structure: dict,
        model: FlowModelWrapper,
        sampler: TrajectorySampler,
        step_scaler: StepScalerProtocol[FlowModelWrapper],
        loss_function: LossFunctionProtocol,
        num_particles: int = 1,
    ) -> GuidanceOutput:
        """Generate samples using Feynman-Kac steering.

        Parameters
        ----------
        structure : dict
            Input atomworks structure dictionary.
        model : FlowModelWrapper
            Model wrapper for denoising steps.
        sampler : TrajectorySampler
            Sampler for trajectory generation (provides schedule and step mechanics).
        step_scaler : StepScalerProtocol
            Step scaler for per-step guidance.
        loss_function : LossFunctionProtocol
            Loss function for computing particle energies.
        num_particles : int
            Number of particles. Default is 1, i.e., no population.

        Returns
        -------
        GuidanceOutput
            Output containing final state, trajectory, losses, and metadata.
        """

        features = model.featurize(structure)

        # Each particle is independently sampled from the prior to start
        coords = torch.as_tensor(
            model.initialize_from_prior(
                batch_size=self.ensemble_size * num_particles, features=features
            ),
        )

        processed: SampleworksProcessedStructure = process_structure_to_trajectory_input(
            structure=structure,
            coords_from_prior=coords[: self.ensemble_size],
            features=features,
            ensemble_size=self.ensemble_size,
        )

        reconciler = processed.reconciler.to(coords.device)
        loss_inputs = processed.to_loss_inputs(device=coords.device)
        # Two-phase losses are bound to the same inputs every step hands to `loss_function`: model
        # atom order, the structure's B-factors on the common atoms, and the reconciled
        # reference coordinates. `processed` (a frozen dataclass) and its atom arrays are
        # never written to.
        prepare_loss_if_needed(loss_function, loss_inputs, device=coords.device)

        schedule = sampler.compute_schedule(self.num_steps)
        loss_history: list[torch.Tensor] = []
        # Per-particle loss when particles were last resampled, aligned with the current particles.
        loss_at_last_resample: torch.Tensor | None = None

        trajectory_denoised: list[torch.Tensor] = []
        trajectory_next_step: list[torch.Tensor] = []
        losses: list[float | None] = []

        loss_prev: torch.Tensor | None = None
        log_proposal_correction_prev: torch.Tensor | None = None

        if self.starting_step > 0:
            logger.info(
                f"Partial diffusion starting from step {self.starting_step} of {self.num_steps}."
            )
            starting_context = sampler.get_context_for_step(self.starting_step - 1, schedule)
            # coords will be a noisy version of input coords at this t
            # input_coords: (ensemble, atoms, 3), coords: (particles * ensemble, atoms, 3)
            coords = einx.add(
                "e a c, (p e) a c -> (p e) a c",
                processed.input_coords,
                coords * torch.as_tensor(starting_context.noise_scale),
            )

        coords_4d_current = coords.reshape(num_particles, self.ensemble_size, -1, 3)

        first_guided_step = max(self.starting_step, self.guidance_start)
        pbar = tqdm(range(self.starting_step, self.num_steps), desc="FK Steering")
        for i in pbar:
            context = sampler.get_context_for_step(i, schedule)
            apply_guidance = i >= self.guidance_start

            if apply_guidance:
                # A scheduled loss changes between steps; the potential increments below then
                # telescope to the loss in force at the end, as for any annealed FK potential.
                progress = guidance_progress(i, first_guided_step, self.num_steps)
                context = context.with_loss(loss_at_progress(loss_function, progress), loss_inputs)

            context = context.with_reconciler(
                reconciler=reconciler,
                alignment_reference=processed.input_coords,
            )

            # RESAMPLE
            if apply_guidance and loss_prev is not None and self._should_resample(i, context):
                coords, loss_at_last_resample = self._resample_particles(
                    coords=coords,
                    loss_curr=loss_prev,
                    loss_at_last_resample=loss_at_last_resample,
                    loss_history=loss_history,
                    log_proposal_correction=log_proposal_correction_prev,
                    num_particles=num_particles,
                )

            # PROPOSE
            step_output, denoised_4d = self._run_step(
                coords=coords,
                model=model,
                sampler=sampler,
                features=features,
                context=context,
                step_scaler=step_scaler if apply_guidance else None,
                num_particles=num_particles,
            )

            # Store for next iteration's resampling
            loss = step_output.loss
            if loss is not None:
                loss = torch.as_tensor(loss)
                loss_prev = loss
                loss_history.append(loss.clone())

            if step_output.log_proposal_correction is not None:
                log_proposal_correction_prev = torch.as_tensor(step_output.log_proposal_correction)

            if denoised_4d is not None:
                trajectory_denoised.append(denoised_4d.clone().cpu())

            current_loss = (
                loss.mean().item()
                if loss is not None
                else (loss_history[-1].mean().item() if loss_history else 0.0)
            )
            losses.append(current_loss)
            pbar.set_postfix({"loss": current_loss})

            coords = step_output.state
            coords_4d_current = coords.reshape(num_particles, self.ensemble_size, -1, 3)
            trajectory_next_step.append(coords_4d_current.clone().cpu())

        # final_coords_4d: (particles, ensemble, atoms, 3)
        final_coords_4d = coords_4d_current
        if self.return_all_particles:
            # (particles * ensemble, atoms, 3)
            final_state = final_coords_4d.reshape(-1, final_coords_4d.shape[-2], 3)
        else:
            # The particle (ensemble) with the lowest final loss: (ensemble, atoms, 3).
            lowest_loss_index = torch.argmin(loss_history[-1]) if loss_history else 0
            final_state = final_coords_4d[lowest_loss_index]

        metadata: dict = {"trajectory_denoised": trajectory_denoised}

        # Mismatch outputs need the model topology, filtered input topology, and canonical CPU
        # mapping so save_everything can restore input identities without stale coordinates.
        if reconciler.has_mismatch and processed.model_atom_array is not None:
            metadata["model_atom_array"] = processed.model_atom_array
            metadata["struct_atom_array"] = processed.atom_array
            metadata["reconciler"] = processed.reconciler

        return GuidanceOutput(
            structure=structure,
            final_state=final_state,
            trajectory=trajectory_next_step,
            losses=losses,
            metadata=metadata,
        )

    def _run_step(
        self,
        coords: torch.Tensor,
        model: FlowModelWrapper,
        sampler: TrajectorySampler,
        features: GenerativeModelInput,
        context: StepParams,
        step_scaler: StepScalerProtocol | None,
        num_particles: int,
    ) -> tuple[SamplerStepOutput, torch.Tensor | None]:
        r"""Run a single denoising step, optionally with per-particle guidance.

        In FK steering, each "particle" is an ensemble of structures/trajectories.
        The particle dimension indexes independent
        populations that are resampled according to FK weights.

        When step_scaler is provided, loops over particles to ensure each particle
        receives independent guidance. This gives correct FK semantics where each
        particle's loss gradient is computed only from its own state.

        Parameters
        ----------
        coords : torch.Tensor
            Current coordinates, shape ``(particles * ensemble, atoms, 3)``.
            Comes from the previous step's output (or ``initialize_from_prior``
            on the first step).
        model : FlowModelWrapper
            Model wrapper for denoising.
        sampler : TrajectorySampler
            Sampler that handles the step mechanics.
        features : GenerativeModelInput
            Model features/inputs.
        context : StepParams
            Step context with time info and optionally loss.
        step_scaler : StepScalerProtocol | None
            Step scaler for guidance (None if guidance not active).
        num_particles : int
            Number of particles.

        Returns
        -------
        tuple[SamplerStepOutput, torch.Tensor | None]
            ``(step_output, denoised_4d)`` where
            - ``step_output.state`` has shape ``(particles * ensemble, atoms, 3)``
            - ``denoised_4d`` has shape ``(particles, ensemble, atoms, 3)``
        """
        coords_4d = coords.reshape(num_particles, self.ensemble_size, -1, 3)

        if step_scaler is None:
            # No guidance - batch all particles together (fast path)
            step_output = sampler.step(
                state=coords,
                model_wrapper=model,
                context=context,
                scaler=None,
                features=features,
            )

            denoised_4d = None
            if step_output.denoised is not None:
                denoised_4d = step_output.denoised.reshape(num_particles, self.ensemble_size, -1, 3)

            return step_output, denoised_4d

        return self._run_guided_step_per_particle(
            coords_4d, model, sampler, features, context, step_scaler, num_particles
        )

    def _run_guided_step_per_particle(
        self,
        coords_4d: torch.Tensor,
        model: FlowModelWrapper,
        sampler: TrajectorySampler,
        features: GenerativeModelInput,
        context: StepParams,
        step_scaler: StepScalerProtocol,
        num_particles: int,
    ) -> tuple[SamplerStepOutput, torch.Tensor | None]:
        r"""Run the denoising step one particle at a time, then restack to a batch.

        Each particle is stepped independently so its guidance gradient is computed
        only from its own state (correct FK semantics). This is the guided
        counterpart to the batched fast path in :meth:`_run_step`; the two are kept
        separate because the fast path runs a single forward pass over all particles,
        which cannot provide per-particle gradients.

        Parameters
        ----------
        coords_4d : torch.Tensor
            Current coordinates, shape ``(particles, ensemble, atoms, 3)``.
        model : FlowModelWrapper
            Model wrapper for denoising.
        sampler : TrajectorySampler
            Sampler that handles the step mechanics.
        features : GenerativeModelInput
            Model features/inputs.
        context : StepParams
            Step context with time info and optionally loss.
        step_scaler : StepScalerProtocol
            Active step scaler providing per-particle guidance.
        num_particles : int
            Number of particles to iterate over.

        Returns
        -------
        tuple[SamplerStepOutput, torch.Tensor | None]
            ``(step_output, denoised_4d)`` matching :meth:`_run_step`, with
            ``step_output.state`` shape ``(particles * ensemble, atoms, 3)`` and
            ``denoised_4d`` shape ``(particles, ensemble, atoms, 3)``.
        """
        states_per_particle: list[torch.Tensor] = []
        denoised_per_particle: list[torch.Tensor] = []
        losses_per_particle: list[torch.Tensor] = []
        log_proposal_corrections_per_particle: list[torch.Tensor] = []

        for p in range(num_particles):
            particle_coords = coords_4d[p]  # (ensemble, atoms, 3)

            particle_output = sampler.step(
                state=particle_coords,
                model_wrapper=model,
                context=context,
                scaler=step_scaler,
                features=features,
            )

            states_per_particle.append(particle_output.state)

            if particle_output.denoised is not None:
                denoised_per_particle.append(particle_output.denoised)

            if particle_output.loss is not None:
                loss = particle_output.loss
                if loss.ndim > 0:
                    loss = loss.mean()
                losses_per_particle.append(torch.as_tensor(loss))

            if particle_output.log_proposal_correction is not None:
                log_proposal_correction = particle_output.log_proposal_correction
                if log_proposal_correction.ndim > 0:
                    log_proposal_correction = log_proposal_correction.mean()
                log_proposal_corrections_per_particle.append(
                    torch.as_tensor(log_proposal_correction)
                )

        # Stack results back to 4D: (particles, ensemble, atoms, 3)
        state_4d = torch.stack(states_per_particle, dim=0)

        denoised_4d = None
        if denoised_per_particle:
            denoised_4d = torch.stack(denoised_per_particle, dim=0)

        loss_per_particle = None
        if losses_per_particle:
            loss_per_particle = torch.stack(losses_per_particle, dim=0)

        log_proposal_per_particle = None
        if log_proposal_corrections_per_particle:
            log_proposal_per_particle = torch.stack(log_proposal_corrections_per_particle, dim=0)

        combined_output = SamplerStepOutput(
            state=state_4d.reshape(-1, state_4d.shape[-2], 3),
            denoised=(
                denoised_4d.reshape(-1, denoised_4d.shape[-2], 3)
                if denoised_4d is not None
                else None
            ),
            loss=loss_per_particle,
            log_proposal_correction=log_proposal_per_particle,
        )

        return combined_output, denoised_4d

    def _should_resample(self, step: int, context: StepParams) -> bool:
        """Determine if FK resampling should occur at this step.

        Called once per step with the StepParams produced by the sampler's
        schedule.  The noise_scale check guards against misconfigured schedules.
        """
        if context.noise_scale is None:
            message = "Cannot determine FK resampling step due to None noise_scale in StepParams."
            logger.error(message)
            raise ValueError(message)

        is_resampling_step = step % self.resampling_interval == 0 and float(context.noise_scale) > 0
        is_final_step = step == self.num_steps - 1
        return is_resampling_step or is_final_step

    def _resample_particles(
        self,
        coords: torch.Tensor,
        loss_curr: torch.Tensor,
        loss_at_last_resample: torch.Tensor | None,
        loss_history: list[torch.Tensor],
        log_proposal_correction: torch.Tensor | None,
        num_particles: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Resample particles using FK weights before the next step.

        Each *particle* is an ensemble of ``self.ensemble_size`` structures.
        Resampling duplicates or drops entire ensembles — individual structures
        within a particle are never split across particles.

        Parameters
        ----------
        coords : torch.Tensor
            Coordinates, shape ``(particles * ensemble, atoms, 3)``.
        loss_curr : torch.Tensor
            Loss per particle from the current step, shape ``(particles,)``.
        loss_at_last_resample : torch.Tensor | None
            Loss per particle at the previous resample, shape ``(particles,)``, or ``None``
            before the first one.
        loss_history : list[torch.Tensor]
            History of per-particle loss tensors from previous steps; resampled in place.
        log_proposal_correction : torch.Tensor | None
            Log-ratio of base to guided proposal, shape ``(particles,)``, or
            ``None`` when the sampler does not produce a correction term.
        num_particles : int
            Number of FK particles.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Resampled coordinates, shape ``(particles * ensemble, atoms, 3)``, and the resampled
            ``loss_curr``, shape ``(particles,)``, for the next resample's increment.
        """
        if loss_at_last_resample is None:
            log_G = -self.fk_lambda * loss_curr
        else:
            log_G = self.fk_lambda * (loss_at_last_resample - loss_curr)

        if log_proposal_correction is not None:
            log_G = log_G + log_proposal_correction

        indices = resample_indices(log_G, self.resampling_method, self.resampling_group_size)

        # Resample coordinates
        coords_4d = coords.reshape(num_particles, self.ensemble_size, -1, 3)
        resampled = coords_4d[indices]

        # Also resample loss history to keep particle correspondence
        for j in range(len(loss_history)):
            loss_history[j] = loss_history[j][indices]

        return resampled.reshape(-1, coords_4d.shape[-2], 3), loss_curr[indices]
