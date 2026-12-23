"""Inference-time latent-space optimization (IT-opt).

A Sampleworks port of the method in Maddipatla et al., "Inference-time optimization for
experiment-grounded protein ensemble generation" (ICML 2026, https://arxiv.org/abs/2602.24007).
Reference implementation: https://github.com/sai-advaith/it_opt -- cited paths such as
``run_it_optimization`` in ``protenix/it_optimization_manager.py`` are relative to that repo, and
name symbols rather than line numbers, which drift as that repo changes.

It treats the frozen structure model as a differentiable sampler and optimizes its cached
post-trunk latents -- the single representation ``s`` and the pair representation ``z`` -- against
an experimental loss evaluated on the *denoised* structure. No model weights are updated. See
``docs/IT_OPT_DESIGN.md`` for the design and its mapping to the reference.

The algorithm (kept faithful to the reference), with the reference's bugs fixed:

    extract (s, z) from the trunk once  ->  make them optimizable leaves
    for each optimization round (fresh diffusion noise each round):
        build ONE Adam over [s, z]                       # reference rebuilt it per step
        for each diffusion step:
            x0_hat  = differentiable denoise(noisy_t, s, z)   # one forward
            loss    = loss_function(x0_hat) + anchor(s, z)
            loss.backward();  per-latent grad-clip (s, then z);  adam.step()
            advance the trajectory one step (latents frozen)
    final clean sampling round with the optimized latents -> saved ensemble

Terminology: a **round** is one full traversal of the ``num_steps`` diffusion schedule; a **step**
is one point on it, costing one denoiser forward. ``outer_steps`` counts the optimization rounds,
and one final sampling round follows them. "Pass" is used only in its usual sense of a forward
pass through the model, never as a synonym for either unit.

Only Boltz1 and RF3 propagate gradients cleanly to the cached latents out of the
box. Protenix now does too -- its ``step()`` keeps an injected latent leaf attached
via ``detach_unless_leaf`` -- but still needs its diffusion cache disabled for z;
Boltz2 needs its diffusion conditioning recomputed. See ``docs/IT_OPT_TESTING.md``.

v1 does ONLY latent optimization: coordinate-space guidance is not applied (the
attached scaler produces a zero coordinate direction), so the sole steering comes
from the evolving latents.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import torch
from loguru import logger
from torch import Tensor
from tqdm import tqdm

from sampleworks.core.losses.protocol import (
    accumulable_or_none,
    loss_at_progress,
    LossFunctionProtocol,
    prepare_loss_if_needed,
)
from sampleworks.core.losses.weight_schedule import guidance_progress
from sampleworks.core.samplers.protocol import TrajectorySampler
from sampleworks.core.scalers.protocol import GuidanceOutput, StepScalerProtocol
from sampleworks.core.scalers.step_scalers import NoScalingScaler
from sampleworks.models.latent_adapter import AttrLatentIO
from sampleworks.models.protocol import FlowModelWrapper, GenerativeModelInput
from sampleworks.utils.structure_utils import process_structure_to_trajectory_input


# ---- Reading the type hints in this file --------------------------------------
# A ": type" after a name (or "-> type" after a function) is only a HINT -- it CLAIMS what a
# value should be, but nothing enforces it: pass the wrong type and Python still runs the code,
# and deleting every hint changes nothing. Hints are for humans (and optional checkers like ty).
# (In the table, "|" means "or".)
#
#   with the hint                  plain Python             what it claims (useless in runtime)
#   num_steps: int = 200           num_steps = 200          should be an int
#   learning_rate: float = 0.05    learning_rate = 0.05     should be a float
#   optimize_single: bool = True   optimize_single = True   should be True or False
#   structure: dict                structure                should be a dict
#   model: FlowModelWrapper        model                    should be a FlowModelWrapper
#   weights: Sequence[float]       weights                  should be a list/tuple of floats
#   latents: Sequence[Tensor]      latents                  should be a list/tuple of Tensors
#   losses: list[float]            losses                   should be a list of floats
#   denoised: Tensor | None        denoised                 should be a Tensor, or None
#   f(...) -> GuidanceOutput       f(...)                   f should return a GuidanceOutput
# -------------------------------------------------------------------------------


# TODO(#364): fold this into NoScalingScaler in the step-scalers module.
class _GradEnablingScaler(NoScalingScaler):
    """``NoScalingScaler`` that also asks the sampler to run its denoiser under autograd.

    The zero-guidance behavior is inherited unchanged; the flag below is the only difference.
    ``AF3EDMSampler`` runs its denoiser forward under autograd only when the attached scaler
    exposes ``requires_gradients=True``, and it reads that with ``getattr(..., False)``. Plain
    ``NoScalingScaler`` therefore leaves :attr:`SamplerStepOutput.denoised` detached, and IT-opt
    would get no gradient back to the injected latent leaves.

    Keeping guidance at zero leaves the diffusion *advance* unguided, realizing "coordinate
    guidance disabled" without editing the sampler. The loss is recomputed by the trajectory
    scaler on ``denoised``, so there is exactly one denoiser forward and one loss evaluation
    per step (the reference's Tier-2 single-forward optimization, for free).
    """

    requires_gradients = True


# TODO(#363): move under core.losses once the losses interface admits latent-space terms.
class LatentAnchor:
    r"""On-manifold prior penalizing drift of the latents from their trunk baseline.

    ``penalty = Σ_i w_i · mean((latent_i − baseline_i)²)``.

    The reference ``AnchorLossFunction`` uses a per-sample Frobenius **norm**
    ``‖latent − baseline‖`` (see ``anchor_loss_function.py``). We use the *mean
    squared* deviation instead: it is shape-agnostic and normalizes for the very
    different element counts of ``s`` and ``z`` (``z`` is O(tokens) larger), so the
    weights ``w_s`` and ``w_z`` land on a comparable scale -- part of keeping the
    two latent updates harmonized. Retune the weights when switching objectives.

    Planned move: this belongs under ``core.losses`` with
    ``BondGeometryLoss``, so regularizers are collected and reusable. Deferred
    because its input is *latents*, not coordinates, so it fits neither
    ``LossFunctionProtocol`` nor the coordinate-space shape of that package --
    the losses interface has to admit latent-space terms first.
    """

    def __init__(self, weights: Sequence[float]):
        self.weights = list(weights)

    def __call__(self, latents: Sequence[Tensor], baselines: Sequence[Tensor]) -> Tensor:
        terms = [
            w * torch.mean((lat - base) ** 2)
            for w, lat, base in zip(self.weights, latents, baselines)
        ]
        return torch.stack(terms).sum()


class _PerMemberStepper:
    """Denoise one ensemble member at a time, each with its OWN trunk latent.

    The it_opt "multiple-leaf" scheme gives every ensemble member its own latent, so ``s``/``z``
    carry a leading ``ensemble_size`` batch dim. Stock model diffusion modules instead take an
    un-batched conditioning and broadcast it internally, so a batched latent either crashes
    (Protenix) or mis-broadcasts (Boltz's ``multiplicity``). This adapter sidesteps that in a
    model-agnostic way: for each member it slices that member's latent, runs the wrapped model's
    normal un-batched ``step`` on that member alone, and stacks the results. Members stay
    independent, so gradients stay per-member; the summed density loss couples them only through
    the ensemble average. Cost is N forwards instead of one batched call, with an equivalent result.

    ``featurize`` / ``initialize_from_prior`` pass straight through to the wrapped model.
    """

    def __init__(
        self,
        model,
        latent_io: AttrLatentIO,
        *,
        optimize_single: bool,
        optimize_pair: bool,
        member_index: int | None = None,
    ):
        """Initialize the per-member stepping adapter.

        Parameters
        ----------
        model
            Model wrapper to loop over; its ``step`` is called once per member.
        latent_io
            Reads and writes the single/pair representations on the conditioning.
        optimize_single
            Whether the single representation is per-member and should be sliced.
            When False it stays on the conditioning as the shared baseline.
        optimize_pair
            Same, for the pair representation.
        member_index
            Ensemble member whose latent to use, for a caller stepping one member on
            its own. None (the default) walks the whole ensemble, taking each member's
            latent in turn.
        """
        self._model = model
        self._latent_io = latent_io
        self._optimize_single = optimize_single
        self._optimize_pair = optimize_pair
        self._member_index = member_index

    def for_member(self, member_index: int) -> _PerMemberStepper:
        """Return a stepper that uses one member's latent, for a batch holding only it.

        Parameters
        ----------
        member_index
            Which ensemble member's latent to read.

        Returns
        -------
        _PerMemberStepper
            Adapter over the same model and latents, pinned to that member.
        """
        return _PerMemberStepper(
            self._model,
            self._latent_io,
            optimize_single=self._optimize_single,
            optimize_pair=self._optimize_pair,
            member_index=member_index,
        )

    def step(self, x_t: Tensor, t, *, features: GenerativeModelInput) -> Tensor:
        """Loop the wrapped model's ``step`` over ensemble members; stack the per-member results."""
        cond = features.conditioning
        per_member: list[Tensor] = []
        # Which latent each row of x_t belongs to. Pinned to one member, x_t holds that
        # member alone, so its single row reads that member's latent.
        latent_indices = (
            range(x_t.shape[0]) if self._member_index is None else [self._member_index]
        )
        for row, i in enumerate(latent_indices):
            # Slice only the OPTIMIZED latents (they carry the ensemble batch dim); a non-optimized
            # latent stays the shared un-batched baseline already on ``cond``.
            cond_i = cond
            if self._optimize_single:
                cond_i = self._latent_io.write_single(cond_i, self._latent_io.read_single(cond)[i])
            if self._optimize_pair:
                # read_pair returns None when the latent_io addresses no pair rep. sample() only
                # sets optimize_pair together with a pair_attr, so this is a misconfigured
                # latent_io reaching us directly; say so rather than failing on a None subscript
                # mid-denoise.
                pair = self._latent_io.read_pair(cond)
                if pair is None:
                    raise ValueError(
                        "optimize_pair is set, but the latent_io addresses no pair representation."
                    )
                cond_i = self._latent_io.write_pair(cond_i, pair[i])
            t_i = t
            if isinstance(t, Tensor) and t.ndim >= 1 and t.shape[0] == x_t.shape[0]:
                t_i = t[row : row + 1]
            features_i = GenerativeModelInput(conditioning=cond_i)
            per_member.append(self._model.step(x_t[row : row + 1], t_i, features=features_i))
        return torch.cat(per_member, dim=0)

    def featurize(self, *args, **kwargs):
        return self._model.featurize(*args, **kwargs)

    def initialize_from_prior(self, *args, **kwargs):
        return self._model.initialize_from_prior(*args, **kwargs)


class LatentOptimization:
    """Trajectory scaler that optimizes the model's ``s``/``z`` latents (IT-opt).

    Satisfies ``TrajectoryScalerProtocol`` and drops in alongside ``PureGuidance``
    / ``FKSteering``.
    """

    def __init__(
        self,
        ensemble_size: int = 1,
        num_steps: int = 200,
        guidance_t_start: float = 0.0,
        *,
        t_start: float = 0.0,
        outer_steps: int = 1,
        learning_rate: float = 0.05,
        max_grad_norm: float = 1.0,
        optimize_single: bool = True,
        optimize_pair: bool = True,
        gradient_accumulation: bool = False,
        anchor_weight_single: float = 0.0,
        anchor_weight_pair: float = 0.0,
        single_attr: str = "s",
        pair_attr: str = "z",
    ):
        """Initialize the latent-optimization trajectory scaler.

        Parameters
        ----------
        ensemble_size
            Number of structures sampled in parallel, each with its own ``s``/``z`` leaf.
        num_steps
            Number of diffusion steps in one round.
        guidance_t_start
            Fraction of ``num_steps`` after which to begin optimizing within each
            round. Before it, steps are plain frozen-latent diffusion. Default 0
            (optimize from the first step, as the reference does).
        outer_steps
            Number of optimization rounds. Each traverses the whole schedule with fresh
            prior noise, sharing the persisting latents (the reference's
            ``outer_diffusion_steps``). Default 1 for a cheap first run.
        learning_rate
            Adam learning rate. A *real* persistent Adam is built once per round --
            unlike the reference, which rebuilt it every diffusion step and thereby
            degenerated to signed gradient descent (its headline bug).
        max_grad_norm
            Per-latent gradient-clip threshold: each optimized latent (``s``, ``z``)
            is clipped to this norm **independently** (matching the reference), so
            ``s``'s update is not scaled down by ``z``'s much larger gradient. A single
            joint clip over ``[s, z]`` does the opposite -- ``z`` dominates the shared
            coefficient and starves ``s``.
        optimize_single, optimize_pair
            Which representations to optimize. Both by default.
        gradient_accumulation
            Score and backpropagate one ensemble member at a time instead of holding
            every member's denoiser graph at once. Peak memory then stops growing with
            the ensemble, at the cost of a second set of forwards per step (the first
            set runs without gradients, to get the prediction and the reduction's
            gradient; the second re-runs each member to backpropagate it). The latent
            gradients and the optimizer step are the same either way, which
            ``tests/scalers/test_latent_optimization_accumulation.py`` checks. Requires a
            loss implementing
            :class:`~sampleworks.core.losses.protocol.AccumulableLossFunctionProtocol`.
        anchor_weight_single, anchor_weight_pair
            Weights of the on-manifold L2-to-baseline anchor per latent.
        single_attr, pair_attr
            Conditioning attribute names for the single / pair representation
            (``"s"``/``"z"`` for Boltz, ``"s_trunk"``/``"z_trunk"`` for
            Protenix/RF3).
        """
        # Reject unusable settings here rather than at the CLI. An invalid value does not fail
        # loudly downstream -- outer_steps <= 0 skips optimization entirely and still writes an
        # ensemble, and a negative weight makes the penalty go in the other direction (e.g.
        # encourage drift from the baseline latents) -- so both would read as a successful run. Both
        # paths that build this scaler (GuidanceConfig.from_cli and the grid search's
        # populate_config_for_guidance_type) converge on this constructor.
        for name, value in (
            ("ensemble_size", ensemble_size),
            ("num_steps", num_steps),
            ("outer_steps", outer_steps),
            ("learning_rate", learning_rate),
            ("max_grad_norm", max_grad_norm),
        ):
            if value <= 0:
                raise ValueError(f"LatentOptimization requires {name} > 0, got {value!r}.")
        for name, value in (
            ("anchor_weight_single", anchor_weight_single),
            ("anchor_weight_pair", anchor_weight_pair),
        ):
            if value < 0:
                raise ValueError(f"LatentOptimization requires {name} >= 0, got {value!r}.")

        logger.info(
            f"Initialized LatentOptimization (IT-opt): outer_steps={outer_steps}, "
            f"num_steps={num_steps}, lr={learning_rate}, "
            f"optimize_single={optimize_single}, optimize_pair={optimize_pair}, "
            f"gradient_accumulation={gradient_accumulation}."
        )
        self.ensemble_size = ensemble_size
        self.num_steps = num_steps
        self.guidance_start = int(guidance_t_start * num_steps)
        # Partial diffusion: rollouts begin here, from the noised input structure rather than the
        # prior. Mirrors PureGuidance.starting_step.
        self.starting_step = int(t_start * num_steps)
        self.outer_steps = outer_steps
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.optimize_single = optimize_single
        self.optimize_pair = optimize_pair
        self.gradient_accumulation = gradient_accumulation
        self.anchor_weight_single = anchor_weight_single
        self.anchor_weight_pair = anchor_weight_pair
        self.single_attr = single_attr
        self.pair_attr = pair_attr

    def sample(
        self,
        structure: dict,
        model: FlowModelWrapper,
        sampler: TrajectorySampler,
        step_scaler: StepScalerProtocol,
        loss_function: LossFunctionProtocol,
        num_particles=1,
    ) -> GuidanceOutput:
        """Optimize the latents against ``loss_function``, then sample the final ensemble.

        ``step_scaler`` is ignored: v1 does latent optimization only (no
        coordinate-space guidance). ``loss_function`` is evaluated on the
        reconciler-aligned denoised prediction.
        """
        latent_io = AttrLatentIO(
            single_attr=self.single_attr,
            pair_attr=self.pair_attr if self.optimize_pair else None,
        )

        # --- extract (s, z) once and make them optimizable leaves ---------------
        # no_grad avoids retaining a graph into the (frozen) trunk; we build leaves
        # from detached copies. (reference: get_msa_features + clone/detach.)
        with torch.no_grad():
            features = model.featurize(structure)
        features, latents, baselines, anchor_weights = self._leaf_latents(features, latent_io)
        anchor = LatentAnchor(anchor_weights)

        # --- shared per-trajectory context (reconciler + loss inputs) ---------
        coords = torch.as_tensor(
            model.initialize_from_prior(batch_size=self.ensemble_size, features=features)
        )
        processed = process_structure_to_trajectory_input(
            structure=structure,
            coords_from_prior=coords,
            features=features,
            ensemble_size=self.ensemble_size,
        )
        reconciler = processed.reconciler.to(coords.device)
        loss_inputs = processed.to_loss_inputs(device=coords.device)
        prepare_loss_if_needed(loss_function, loss_inputs, device=coords.device)
        if self.gradient_accumulation and accumulable_or_none(loss_function) is None:
            # Fail here rather than at the first guided step, after the trunk forward.
            raise ValueError(
                f"gradient_accumulation needs a loss that can be scored one ensemble member "
                f"at a time, but {type(loss_function).__name__} cannot be. See "
                "AccumulableLossFunctionProtocol."
            )
        schedule = sampler.compute_schedule(num_steps=self.num_steps)
        grad_enabler = _GradEnablingScaler()

        # Denoise per member so each uses its own latent: stock model diffusion modules take an
        # un-batched conditioning, so the batched per-member latents can't go through in one call.
        stepper = _PerMemberStepper(
            model,
            latent_io,
            optimize_single=self.optimize_single,
            optimize_pair=self.optimize_pair,
        )

        # --- optimize the latents (outer resample × inner diffusion steps) ------
        # These two lists are diagnostics only -- reported in the returned metadata, never read by
        # the loop. One entry is appended per round.
        optimization_losses = []  # per round: the per-step data losses
        latent_drift = []  # per round: how far each latent moved from its baseline (see below)
        for outer in tqdm(range(self.outer_steps)):
            optimizer = torch.optim.Adam(latents, lr=self.learning_rate)  # a fresh, persistent Adam
            round_losses = self._optimize_one_round(
                model=stepper,
                sampler=sampler,
                loss_function=loss_function,
                features=features,
                latents=latents,
                baselines=baselines,
                anchor=anchor,
                optimizer=optimizer,
                schedule=schedule,
                reconciler=reconciler,
                alignment_reference=processed.input_coords,
                loss_inputs=loss_inputs,
                grad_enabler=grad_enabler,
                round_index=outer,
            )
            optimization_losses.append(round_losses)
            # relative drift of each latent from its trunk baseline -- shows which latent
            # actually moved (s vs z), which the loss trend alone cannot reveal.
            latent_drift.append(
                [
                    float((lat.detach() - base).norm() / (base.norm() + 1e-12))
                    for lat, base in zip(latents, baselines)
                ]
            )

        # --- final clean sampling round with the optimized latents --------------
        final_coords, trajectory, trajectory_denoised, losses = self._sample_with_frozen_latents(
            model=stepper,
            sampler=sampler,
            loss_function=loss_function,
            latent_io=latent_io,
            features=features,
            latents=latents,
            schedule=schedule,
            reconciler=reconciler,
            alignment_reference=processed.input_coords,
            loss_inputs=loss_inputs,
        )

        metadata = {
            "optimization_losses": optimization_losses,
            "latent_drift": latent_drift,
            "trajectory_denoised": trajectory_denoised,
        }
        if reconciler.has_mismatch and processed.model_atom_array is not None:
            metadata["model_atom_array"] = processed.model_atom_array
            metadata["struct_atom_array"] = processed.atom_array
            metadata["reconciler"] = processed.reconciler

        return GuidanceOutput(
            structure=structure,
            final_state=final_coords,
            trajectory=trajectory,
            losses=losses,
            metadata=metadata,
        )

    def _leaf_latents(self, features: GenerativeModelInput, latent_io: AttrLatentIO):
        """Replace ``s``/``z`` on the conditioning with fresh optimizable leaves.

        Returns the rewritten ``features`` plus parallel lists of leaves, their
        detached baselines (anchor targets), and per-latent anchor weights. Each
        leaf is a detached clone made ``requires_grad=True`` -- a true leaf severed
        from any trunk graph, so Adam updates it directly (leaves persist and are
        updated in place across rounds and steps).

        Each leaf gets a leading ``ensemble_size`` batch dimension -- one INDEPENDENT latent per
        ensemble member, all cloned from the same trunk baseline (the it_opt "multiple-leaf"
        scheme), so members can diverge rather than share one latent. The baseline kept for the
        anchor stays un-batched and broadcasts across members.
        """
        conditioning = features.conditioning
        latents: list[Tensor] = []
        baselines: list[Tensor] = []
        anchor_weights: list[float] = []

        # One row per optimizable latent: (optimize it?, its attribute on the conditioning, its
        # anchor weight). We handle the single representation, then the pair.
        specs = (
            (self.optimize_single, latent_io.single_attr, self.anchor_weight_single),
            (self.optimize_pair, latent_io.pair_attr, self.anchor_weight_pair),
        )
        for enabled, attr, anchor_weight in specs:
            if not enabled:
                continue
            baseline = getattr(conditioning, attr, None)
            if baseline is None:
                # Enabled but absent means the configured attribute name is wrong for this model.
                # Skipping it would optimize fewer latents than asked for and look like success.
                raise ValueError(
                    f"LatentOptimization was asked to optimize {attr!r}, but the model's "
                    "conditioning does not expose it. Check the attribute names for this model."
                )
            baseline = baseline.detach()
            # it_opt "multiple-leaf" scheme: give each ensemble member its OWN latent. We stack
            # ensemble_size independent copies of the trunk baseline into a leading batch dim, so
            # each member gets its own gradient and can diverge, instead of collapsing onto one
            # shared latent. (The reference does the same via batch-expand-then-clone.) Stock
            # diffusion modules take an un-batched conditioning, so _PerMemberStepper slices this
            # batch dim back apart and runs one forward per member at denoise time.
            member_copies = [baseline for _ in range(self.ensemble_size)]
            leaf = torch.stack(member_copies).requires_grad_(True)
            # The conditioning is a frozen dataclass, so setattr would raise; replace() returns a
            # copy with this one field swapped and every sidecar field left untouched.
            conditioning = dataclasses.replace(conditioning, **{attr: leaf})
            latents.append(leaf)
            baselines.append(baseline)
            anchor_weights.append(anchor_weight)

        # A missing attribute already raised above, so reaching here means neither latent was
        # enabled -- nothing to optimize, which is a misconfiguration rather than a valid run.
        if not latents:
            raise ValueError(
                "LatentOptimization has no latent enabled "
                f"(optimize_single={self.optimize_single}, optimize_pair={self.optimize_pair})."
            )
        # Rebuild with the rewritten conditioning only. #330 removed x_init from
        # GenerativeModelInput; initial coords now come from initialize_from_prior at sampling time.
        features = GenerativeModelInput(conditioning=conditioning)
        return features, latents, baselines, anchor_weights

    def _optimize_one_round(
        self,
        *,
        model,
        sampler,
        loss_function,
        features,
        latents,
        baselines,
        anchor,
        optimizer,
        schedule,
        reconciler,
        alignment_reference,
        loss_inputs,
        grad_enabler,
        round_index,
    ) -> list[float]:
        """One optimization round: a full traversal of the schedule that updates the latents.

        Fresh prior noise; the persisting latents are updated once per diffusion
        step against the loss on that step's denoised prediction, then the
        trajectory is advanced with the latents frozen. Returns the per-step data
        losses.
        """
        coords = torch.as_tensor(
            model.initialize_from_prior(batch_size=self.ensemble_size, features=features)
        )
        if self.starting_step > 0:
            starting_context = sampler.get_context_for_step(self.starting_step - 1, schedule)
            coords = alignment_reference + coords * torch.as_tensor(starting_context.noise_scale)
        losses: list[float] = []
        first_guided_step = max(self.starting_step, self.guidance_start)
        steps = tqdm(range(self.starting_step, self.num_steps), f"IT-opt round {round_index}")
        for i in steps:
            optimize = i >= self.guidance_start
            context = sampler.get_context_for_step(i, schedule)
            step_loss = loss_at_progress(
                loss_function, guidance_progress(i, first_guided_step, self.num_steps)
            )
            if optimize:
                context = context.with_loss(step_loss, loss_inputs)
            context = context.with_reconciler(
                reconciler=reconciler, alignment_reference=alignment_reference
            )

            if optimize and self.gradient_accumulation:
                data_loss, coords = self._accumulated_optimizer_step(
                    sampler=sampler,
                    stepper=model,
                    features=features,
                    coords=coords,
                    context=context,
                    loss_function=step_loss,
                    loss_inputs=loss_inputs,
                    optimizer=optimizer,
                    anchor=anchor,
                    latents=latents,
                    baselines=baselines,
                    grad_enabler=grad_enabler,
                    reconciler=reconciler,
                    alignment_reference=alignment_reference,
                )
                losses.append(data_loss)
                steps.set_postfix(loss=data_loss)
                continue

            step_output = sampler.step(
                state=coords,
                model_wrapper=model,
                context=context,
                scaler=grad_enabler if optimize else None,
                features=features,
            )

            if optimize:
                data_loss = self._latent_optimizer_step(
                    denoised=step_output.denoised,
                    loss_function=step_loss,
                    loss_inputs=loss_inputs,
                    optimizer=optimizer,
                    anchor=anchor,
                    latents=latents,
                    baselines=baselines,
                )
                losses.append(data_loss)
                steps.set_postfix(loss=data_loss)

            coords = step_output.state.detach()
        return losses

    def _accumulated_optimizer_step(
        self,
        *,
        sampler,
        stepper: _PerMemberStepper,
        features: GenerativeModelInput,
        coords: Tensor,
        context,
        loss_function: LossFunctionProtocol,
        loss_inputs,
        optimizer: torch.optim.Optimizer,
        anchor: LatentAnchor,
        latents: Sequence[Tensor],
        baselines: Sequence[Tensor],
        grad_enabler: StepScalerProtocol,
        reconciler,
        alignment_reference: Tensor | None,
    ) -> tuple[float, Tensor]:
        """One optimizer step whose peak memory does not grow with the ensemble.

        The whole ensemble is stepped once without gradients, which gives the aligned
        prediction, the trajectory advance, and the random draw to repeat. The loss is
        then assembled from per-member contributions so that the reduction's gradient
        with respect to each member is available on its own. Each member's step is
        repeated with gradients enabled -- replaying that draw, so the prediction is the
        one already scored -- backpropagated with that gradient, and its graph dropped
        before the next member starts.

        Summing the members' gradients is what ``backward()`` on the whole batch does
        internally, so the latent gradients and the optimizer step match the batched
        path. The anchor does not depend on the ensemble and is added once.

        Parameters
        ----------
        sampler
            Trajectory sampler; stepped once for the ensemble, then once per member.
        stepper
            Per-member adapter over the model wrapper.
        features
            Model input carrying the latent leaves.
        coords
            Current noisy coordinates for the whole ensemble.
        context
            Step context for this diffusion step.
        loss_function
            Loss in force this step; must be scorable member by member.
        loss_inputs
            Per-atom inputs the loss is fed. Their occupancies already carry the
            ``1 / ensemble_size`` weighting, so the members' contributions combine
            into the ensemble's.
        optimizer
            Adam over the latent leaves.
        anchor
            On-manifold penalty on latent drift.
        latents, baselines
            The optimized leaves and their trunk baselines.
        grad_enabler
            Zero-guidance scaler that asks the sampler for a differentiable forward.
        reconciler
            Atom reconciler for alignment.
        alignment_reference
            Input coordinates each member is aligned to, batched over the ensemble, or
            None for a run that does not align to an input.

        Returns
        -------
        tuple of float and Tensor
            The data loss this step, and the advanced coordinates.

        Raises
        ------
        RuntimeError
            If the sampler returns no denoised prediction, or no draw to repeat.
        ValueError
            If ``loss_function`` cannot be scored member by member.
        """
        accumulable = accumulable_or_none(loss_function)
        if accumulable is None:
            raise ValueError(
                f"{type(loss_function).__name__} cannot be scored one ensemble member at a "
                "time; gradient_accumulation needs a loss that can be."
            )

        with torch.no_grad():
            ensemble_step = sampler.step(
                state=coords,
                model_wrapper=stepper,
                context=context,
                scaler=None,
                features=features,
            )
        if ensemble_step.denoised is None:
            raise RuntimeError("Sampler returned no denoised prediction to score.")
        if ensemble_step.perturbation is None:
            raise RuntimeError(
                "Sampler returned no perturbation, so the per-member steps cannot repeat "
                "the ensemble step and would score a different prediction."
            )
        members = ensemble_step.denoised.shape[0]

        # Build the loss from per-member contributions held as leaves, so backward gives
        # d(loss)/d(contribution) for each member separately -- the piece each member's own
        # backward needs, and the only part of the reduction (a sum of grids here, a maximum
        # elsewhere) that couples the members.
        contributions = [
            tuple(
                part.detach().requires_grad_(True)
                for part in accumulable.member_contributions(
                    ensemble_step.denoised[i : i + 1],
                    loss_inputs.elements[i : i + 1],
                    loss_inputs.b_factors[i : i + 1],
                    loss_inputs.occupancies[i : i + 1],
                )
            )
            for i in range(members)
        ]
        data_loss = accumulable.reduce_contributions(contributions)
        optimizer.zero_grad()
        data_loss.backward()

        for i in range(members):
            # The reference is per-member when it carries the ensemble axis, shared when it
            # is a single structure the sampler broadcasts, and absent for a run that does
            # not align to an input at all.
            member_reference = alignment_reference
            if alignment_reference is not None and alignment_reference.ndim > 2:
                member_reference = alignment_reference[i : i + 1]
            member_context = context.with_reconciler(
                reconciler=reconciler, alignment_reference=member_reference
            )
            member_step = sampler.step(
                state=coords[i : i + 1],
                model_wrapper=stepper.for_member(i),
                context=member_context,
                scaler=grad_enabler,
                features=features,
                perturbation=ensemble_step.perturbation.select(i),
            )
            member_contribution = accumulable.member_contributions(
                member_step.denoised,
                loss_inputs.elements[i : i + 1],
                loss_inputs.b_factors[i : i + 1],
                loss_inputs.occupancies[i : i + 1],
            )
            upstream = [part.grad for part in contributions[i]]
            torch.autograd.backward(member_contribution, upstream)

        anchor(latents, baselines).backward()
        for latent in latents:
            torch.nn.utils.clip_grad_norm_(latent, self.max_grad_norm)
        optimizer.step()
        return float(data_loss.detach()), ensemble_step.state.detach()

    def _latent_optimizer_step(
        self,
        *,
        denoised: Tensor | None,
        loss_function: LossFunctionProtocol,
        loss_inputs,
        optimizer: torch.optim.Optimizer,
        anchor: LatentAnchor,
        latents: Sequence[Tensor],
        baselines: Sequence[Tensor],
    ) -> float:
        """Score the denoised structure, backprop to the latents, take one optimizer step.

        ``denoised`` is the sampler's aligned prediction and carries a graph back to
        the latent leaves. Any ``torch.optim.Optimizer`` works here; the wiring passes
        Adam because that is the reference's choice (Maddipatla et al.,
        arXiv:2602.24007). Geometry restraints such as ``BondGeometryLoss`` arrive as
        terms of ``loss_function`` (configured with ``--loss-config``). Each latent is
        gradient-clipped **separately** so ``s``'s step is not scaled down by ``z``'s
        much larger gradient. Returns the ``loss_function`` value, without the anchor,
        for logging.
        """
        if denoised is None:
            raise RuntimeError(
                "Sampler returned no denoised prediction; the grad-enabling scaler "
                "should have been attached this step so the latent gradient exists."
            )
        data_loss = loss_function(
            coordinates=denoised,
            elements=loss_inputs.elements,
            b_factors=loss_inputs.b_factors,
            occupancies=loss_inputs.occupancies,
        )
        loss = data_loss + anchor(latents, baselines)

        optimizer.zero_grad()
        loss.backward()
        # Clip each latent SEPARATELY (the reference makes two clip_grad_norm_ calls too), never
        # as one joint [s, z] group. NB: with the density loss the gradients are tiny (grad-norm
        # ~1e-4, far below a max_grad_norm of 1.0), so this clip is effectively inert here -- it
        # bites only for losses whose gradients exceed the threshold, where separate (not joint)
        # clips keep s's step decoupled from z's much larger gradient scale.
        for latent in latents:
            torch.nn.utils.clip_grad_norm_(latent, self.max_grad_norm)
        optimizer.step()
        return float(data_loss.detach())

    # TODO(#433): this and _optimize_one_round repeat PureGuidance's/FKSteering's schedule walk.
    def _sample_with_frozen_latents(
        self,
        *,
        model,
        sampler,
        loss_function,
        latent_io,
        features,
        latents,
        schedule,
        reconciler,
        alignment_reference,
        loss_inputs,
    ):
        """Final clean sampling round with the optimized latents held fixed.

        No optimization and no coordinate guidance (``scaler=None``). This produces
        the ensemble that is returned/saved -- the reference's
        ``run_diffusion_process_it_optimized``. The per-step loss (evaluated under
        no-grad on the denoised prediction) is returned for logging.
        """
        # Re-inject detached copies so the final round is purely a frozen sampler.
        conditioning = features.conditioning
        detached = [lat.detach() for lat in latents]
        if self.optimize_single and latent_io.read_single(conditioning) is not None:
            conditioning = latent_io.write_single(conditioning, detached.pop(0))
        if self.optimize_pair and latent_io.read_pair(conditioning) is not None:
            conditioning = latent_io.write_pair(conditioning, detached.pop(0))
        frozen_features = GenerativeModelInput(conditioning=conditioning)  # #330: conditioning-only

        coords = torch.as_tensor(
            model.initialize_from_prior(batch_size=self.ensemble_size, features=frozen_features)
        )
        if self.starting_step > 0:
            starting_context = sampler.get_context_for_step(self.starting_step - 1, schedule)
            coords = alignment_reference + coords * torch.as_tensor(starting_context.noise_scale)
        trajectory: list[Tensor] = []
        trajectory_denoised: list[Tensor] = []
        losses: list[float | None] = []
        steps = tqdm(range(self.starting_step, self.num_steps), "IT-opt final sampling")
        for i in steps:
            context = sampler.get_context_for_step(i, schedule).with_reconciler(
                reconciler=reconciler, alignment_reference=alignment_reference
            )
            step_output = sampler.step(
                state=coords,
                model_wrapper=model,
                context=context,
                scaler=None,
                features=frozen_features,
            )
            coords = step_output.state.detach()
            trajectory.append(coords.clone().cpu())

            if step_output.denoised is not None:
                trajectory_denoised.append(step_output.denoised.clone().cpu())
                with torch.no_grad():
                    loss = loss_function(
                        coordinates=step_output.denoised,
                        elements=loss_inputs.elements,
                        b_factors=loss_inputs.b_factors,
                        occupancies=loss_inputs.occupancies,
                    )
                losses.append(float(loss))
            else:
                losses.append(None)
        return coords, trajectory, trajectory_denoised, losses
