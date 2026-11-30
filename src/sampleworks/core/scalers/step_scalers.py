"""Step scaler implementations for per-step guidance."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from jaxtyping import Float
from torch import Tensor


if TYPE_CHECKING:
    from sampleworks.core.samplers.protocol import StepParams
    from sampleworks.models.protocol import FlowModelWrapper


def _raise_value_error_if_atom_count_mismatch(
    state: Float[Tensor, "*batch atoms 3"],
    context: StepParams,
) -> None:
    """Raise ValueError if state and loss_inputs have different atom counts."""
    assert context.loss_inputs is not None
    n_state_atoms = state.shape[-2]
    n_loss_atoms = context.loss_inputs.elements.shape[-1]
    if n_state_atoms != n_loss_atoms:
        raise ValueError(
            f"State atom count ({n_state_atoms}) != loss_inputs atom count ({n_loss_atoms}). "
            "Ensure loss_inputs are built with the correct number of atoms when a mismatch "
            "exists."
        )


def _normalize_per_member(
    grad: Float[Tensor, "*batch atoms 3"],
) -> Float[Tensor, "*batch atoms 3"]:
    """Scale each batch member's gradient to unit Frobenius norm (returns a new tensor)."""
    return grad / (grad.norm(dim=(-1, -2), keepdim=True) + 1e-8)


class NoScalingScaler:
    """No-op scaler that returns zero guidance."""

    def scale(
        self,
        state: Float[Tensor, "*batch atoms 3"],
        context: StepParams,
        *,
        model: FlowModelWrapper | None = None,
    ) -> tuple[Float[Tensor, "*batch atoms 3"], Float[Tensor, " batch"]]:
        zeros = torch.zeros_like(state)
        loss = torch.zeros(state.shape[0], device=state.device)
        return zeros, loss

    def guidance_strength(self, context: StepParams) -> Float[Tensor, " batch"]:
        return torch.zeros_like(torch.as_tensor(context.t_effective))


class DataSpaceDPSScaler:
    r"""Step scaler that operates in the data space.

    Computes gradients only on the denoised prediction :math:`\hat{x}_\theta`, avoiding backprop
    through the model. This is faster but may be less accurate than full backprop.
    """

    def __init__(self, step_size: float = 0.1, gradient_normalization: bool = False):
        self.step_size = step_size
        self.gradient_normalization = gradient_normalization

    def scale(
        self,
        state: Float[Tensor, "*batch atoms 3"],
        context: StepParams,
        *,
        model: FlowModelWrapper | None = None,
    ) -> tuple[Float[Tensor, "*batch atoms 3"], Float[Tensor, " batch"]]:
        if context.loss_function is None or context.loss_inputs is None:
            raise ValueError(
                "StepParams missing loss_function/loss_inputs. "
                "Use context.with_loss() before calling scale()."
            )

        _raise_value_error_if_atom_count_mismatch(state, context)

        x0_for_grad = state.detach().requires_grad_(True)
        loss = context.loss_function(
            coordinates=x0_for_grad,
            elements=context.loss_inputs.elements,
            b_factors=context.loss_inputs.b_factors,
            occupancies=context.loss_inputs.occupancies,
        )
        loss.backward()

        grad = x0_for_grad.grad
        if grad is None:
            raise RuntimeError(f"Gradient computation failed in {self.__class__.__name__}")

        if self.gradient_normalization:
            grad = _normalize_per_member(grad)

        return grad, loss.detach()

    def guidance_strength(self, context: StepParams) -> Float[Tensor, " batch"]:
        return torch.ones_like(torch.as_tensor(context.t_effective)) * self.step_size


class NoiseSpaceDPSScaler:
    """Step scaler with full backprop through model, operating in the noise space.

    Computes gradients through the full model forward pass by taking gradients
    with respect to the noisy input x_t. More accurate but slower than data space.

    NOTE: For this scaler to work, the sampler must:
    1. Set requires_grad=True on noisy_state BEFORE model.step()
    2. Pass the noisy_state tensor to scale() as part of context.metadata["x_t"]
    """

    def __init__(self, step_size: float = 0.1, gradient_normalization: bool = False):
        self.step_size = step_size
        self.gradient_normalization = gradient_normalization
        self.requires_gradients = True

    def scale(
        self,
        state: Float[Tensor, "*batch atoms 3"],
        context: StepParams,
        *,
        model: FlowModelWrapper | None = None,
    ) -> tuple[Float[Tensor, "*batch atoms 3"], Float[Tensor, " batch"]]:
        if context.loss_function is None or context.loss_inputs is None:
            raise ValueError("StepParams missing loss_function/loss_inputs")

        if context.metadata is None or "x_t" not in context.metadata:
            raise ValueError(
                "NoiseSpaceDPSScaler requires 'x_t' in context.metadata. "
                "Sampler must pass noisy_state with requires_grad=True to be compatible with this"
                " scaler."
            )

        x_t = context.metadata["x_t"]

        _raise_value_error_if_atom_count_mismatch(state, context)

        loss = context.loss_function(
            coordinates=state,  # x0_pred, connected to x_t via model
            elements=context.loss_inputs.elements,
            b_factors=context.loss_inputs.b_factors,
            occupancies=context.loss_inputs.occupancies,
        )

        # Use loss.backward() instead of torch.autograd.grad() to work with
        # gradient checkpointing (which models like Boltz/Protenix use)
        if x_t.grad is not None:
            x_t.grad.zero_()
        loss.backward()

        grad = x_t.grad
        if grad is None:
            raise RuntimeError(
                "Gradient computation failed. Ensure x_t has requires_grad=True "
                "before model forward pass."
            )

        if self.gradient_normalization:
            grad = _normalize_per_member(grad)

        return grad, loss.detach()

    def guidance_strength(self, context: StepParams) -> Float[Tensor, " batch"]:
        t = context.t_effective
        return torch.ones_like(torch.as_tensor(t)) * self.step_size


class ProximalRefinementScaler:
    r"""Step scaler that refines :math:`\hat{x}_\theta` with LBFGS and guides by the result.

    Each call minimizes the proximal objective
    :math:`F(x) = L(x) + \frac{\lambda}{2}\lVert x - \hat{x}_\theta \rVert^2` with LBFGS,
    starting from :math:`\hat{x}_\theta`. Its minimum over :math:`x` is the Moreau envelope
    :math:`M(\hat{x}_\theta)`, a smoothed :math:`L`, whose gradient follows from the envelope
    theorem without differentiating through the optimizer:
    :math:`\nabla M(\hat{x}_\theta) = \lambda (\hat{x}_\theta - x^*)`. Guidance therefore
    pulls the denoised prediction toward the structure refinement reaches from it. The
    gradient is exact only when LBFGS converges within ``refine_steps``; ensemble members are
    refined jointly, since the loss may couple them.

    In noise space, the envelope gradient is backpropagated through the model to the noisy
    input :math:`x_t`, as :class:`NoiseSpaceDPSScaler` does with the loss gradient; the sampler
    must then pass ``x_t`` (with ``requires_grad=True``) in ``context.metadata["x_t"]``.

    Parameters
    ----------
    step_size
        Guidance weight returned by :meth:`guidance_strength`.
    proximal_weight
        :math:`\lambda`, how strongly refinement is tied to :math:`\hat{x}_\theta`; larger
        values keep :math:`x^*` closer and approach the plain data-space DPS gradient.
    refine_steps
        Maximum LBFGS iterations per diffusion step.
    gradient_normalization
        If True, scale each batch member's direction to unit norm.
    noise_space
        If True, return the gradient with respect to :math:`x_t` instead of
        :math:`\hat{x}_\theta`.
    """

    def __init__(
        self,
        step_size: float = 0.1,
        proximal_weight: float = 1.0,
        refine_steps: int = 20,
        gradient_normalization: bool = False,
        noise_space: bool = False,
    ):
        if proximal_weight <= 0:
            raise ValueError(f"proximal_weight must be positive, got {proximal_weight}.")
        if refine_steps < 1:
            raise ValueError(f"refine_steps must be at least 1, got {refine_steps}.")
        self.step_size = step_size
        self.proximal_weight = proximal_weight
        self.refine_steps = refine_steps
        self.gradient_normalization = gradient_normalization
        # The sampler keeps the model graph to x_t only for scalers that ask for it.
        self.requires_gradients = noise_space

    def scale(
        self,
        state: Float[Tensor, "*batch atoms 3"],
        context: StepParams,
        *,
        model: FlowModelWrapper | None = None,
    ) -> tuple[Float[Tensor, "*batch atoms 3"], Float[Tensor, ""]]:
        """Refine ``state`` with LBFGS and return the envelope gradient and value.

        Parameters
        ----------
        state
            Denoised prediction in the loss frame; in noise space, still attached to ``x_t``.
        context
            Step context carrying ``loss_function`` and ``loss_inputs``.
        model
            Unused; refinement acts on coordinates only.

        Returns
        -------
        tuple[Tensor, Tensor]
            ``λ (state − x*)``, or its pullback to ``x_t`` in noise space (each optionally
            scaled to unit norm per member), and the envelope value ``F(x*)``.
        """
        if context.loss_function is None or context.loss_inputs is None:
            raise ValueError(
                "StepParams missing loss_function/loss_inputs. "
                "Use context.with_loss() before calling scale()."
            )
        x_t = (context.metadata or {}).get("x_t")
        if self.requires_gradients and x_t is None:
            raise ValueError(
                "ProximalRefinementScaler in noise space requires 'x_t' in context.metadata."
            )

        _raise_value_error_if_atom_count_mismatch(state, context)

        anchor = state.detach()
        refined = anchor.clone().requires_grad_(True)
        loss_function, loss_inputs = context.loss_function, context.loss_inputs

        def proximal_objective() -> Float[Tensor, ""]:
            data_loss = loss_function(
                coordinates=refined,
                elements=loss_inputs.elements,
                b_factors=loss_inputs.b_factors,
                occupancies=loss_inputs.occupancies,
            )
            return data_loss + 0.5 * self.proximal_weight * (refined - anchor).square().sum()

        optimizer = torch.optim.LBFGS(
            [refined], max_iter=self.refine_steps, line_search_fn="strong_wolfe"
        )

        def closure() -> Float[Tensor, ""]:
            optimizer.zero_grad()
            objective = proximal_objective()
            objective.backward()
            return objective

        with torch.enable_grad():
            optimizer.step(closure)
        with torch.no_grad():
            envelope = proximal_objective()

        grad = self.proximal_weight * (anchor - refined.detach())
        if self.requires_gradients and x_t is not None:
            grad = self._pull_back_to_noisy_input(state, grad, x_t)
        if self.gradient_normalization:
            grad = _normalize_per_member(grad)

        return grad, envelope

    @staticmethod
    def _pull_back_to_noisy_input(
        state: Float[Tensor, "*batch atoms 3"],
        grad: Float[Tensor, "*batch atoms 3"],
        x_t: Float[Tensor, "*batch atoms 3"],
    ) -> Float[Tensor, "*batch atoms 3"]:
        """Vector-Jacobian product ``grad · ∂state/∂x_t``; accumulates into ``x_t.grad``."""
        if x_t.grad is not None:
            x_t.grad.zero_()
        # backward() rather than autograd.grad() to work with gradient checkpointing.
        state.backward(gradient=grad)
        if x_t.grad is None:
            raise RuntimeError(
                "Gradient computation failed. Ensure x_t has requires_grad=True "
                "before model forward pass."
            )
        return x_t.grad

    def guidance_strength(self, context: StepParams) -> Float[Tensor, " batch"]:
        return torch.ones_like(torch.as_tensor(context.t_effective)) * self.step_size
