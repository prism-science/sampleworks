"""Loss-agnostic contract tests, parametrized over every loss function.

These tests exercise behavior that any `LossFunctionProtocol` implementation must
satisfy (see `sampleworks.core.losses.protocol`). They were extracted from
`test_real_space_density_loss.py` (whose header asked for exactly this generalization)
so that new loss functions inherit the shared contract by adding a single bundle entry
to `_LOSS_BUNDLES`.

`TestLossCorrelation` is where the package's sign convention is enforced: losses are
minimized, so moving away from the target must not lower the value (see
`LossFunctionProtocol`). A term written as a score to maximize fails here.

Only *loss-agnostic* checks live here:
- Absolute loss thresholds ARE shared, but the value is per-loss (see
  `LossBundle.recovery_threshold`): RealSpace's loss is MSE on normalized density (sigma
  units), so a wrong/random model scores ~O(1) while the true model scores ~0. Correlation
  is still checked relatively (true < perturbed < random, monotonic) on top of the
  absolute bar.
- The occupancy-gradient check IS shared (every loss consumes each conformer's
  occupancy); see `test_gradients_wrt_occupancies` below. Tests that change
  atom count / topology (single-atom) or rely on the density loss's `prepare()` (vmap) /
  `structure_to_loss_input` stay in the loss-specific files, since not every loss
  is independent of topology information or implements those methods.

Each loss runs against its own self-consistent data bundle (see `loss_case`): the
real_space case uses the recentered carved 1vme cif + `.ccp4` map; diffuse_bragg scores
Bragg alone here, since its diffuse term is an ensemble property that is identically
zero for the single conformer the contract scores.

Some loss terms are zero for a single conformer: the diffuse term needs distinct
conformations. To test them, a bundle's coordinate fixture may return several
conformations, and its loss fixture uses a target generated from those conformations.
diffuse_bragg registers its two-configuration 1vme ensemble once per Bragg weight. Every
test runs on every bundle.
"""

from dataclasses import dataclass

import pytest
import torch
from sampleworks.core.losses.protocol import accumulable_or_none, LossFunctionProtocol

from tests.losses.loss_input_helpers import build_loss_input_tensors_without_coords


# real_space and structure_factor exercise CUDA-targeted code on the `device` fixture
# (try_gpu), so those params are gpu-marked; diffuse_bragg runs on CPU and is
# left unmarked so `tests` covers it. Deliberately NOT `slow`: measured warm per-test time
# on the GPU losses is sub-0.5s.
# The fixed cost is a one-time import, the session-scoped synthetic target generation, and
# session-scoped loss construction, paid once per pytest invocation and not skippable by
# `slow`-marking these tests.


@dataclass(frozen=True)
class LossBundle:
    """Fixtures and recovery tolerance for one loss contract case."""

    coordinates_fixture: str  # returns ([N, 3] or [n_conformations, N, 3] coords, atom array)
    loss_fixture: str  # loss prepared on a target generated from those coordinates
    recovery_threshold: float  # absolute loss bar the true coordinates must score below


@dataclass(frozen=True)
class LossCase:
    """A loss function bundled with the conformations its target was generated from."""

    name: str
    loss_function: LossFunctionProtocol
    coords: torch.Tensor  # [n_conformations, N, 3]; one conformation for a single structure
    elements: torch.Tensor  # [N]
    b_factors: torch.Tensor  # [N]
    occupancies: torch.Tensor  # [N], per-atom occupancy of the whole ensemble
    recovery_threshold: float

    def batch(self, n: int = 1, coords: torch.Tensor | None = None) -> dict:
        """Build loss kwargs for ``coords`` repeated ``n`` times along the batch axis.

        ``coords`` is ``[n_conformations, N, 3]`` and defaults to the stored conformations.
        The ``B = n * n_conformations`` rows split the stored occupancy equally, as the
        guidance loop does.
        """
        coordinates = (self.coords if coords is None else coords).repeat(n, 1, 1)  # [B, N, 3]
        batch_size = coordinates.shape[0]
        return dict(
            coordinates=coordinates,
            elements=self.elements.expand(batch_size, -1),
            b_factors=self.b_factors.expand(batch_size, -1),
            occupancies=(self.occupancies / batch_size).expand(batch_size, -1),
        )


# Each bundle resolves its OWN coordinates/atom_array/loss so the inputs are
# self-consistent with that loss's target. real_space uses the recentered carved 1vme
# (matches its .ccp4 map frame); structure_factor uses the crystal-frame chain-A model the
# synthetic MTZ was generated from (recentering corrupts SF symmetry mates).
#
# recovery_threshold is the absolute loss bar for the TRUE coordinates. RealSpace's loss is
# MSE on normalized density (sigma units): for our 1VME case the true structure scores
# ~0.0018, a 0.5 A perturbation ~0.034, and random coordinates ~O(1). The 0.01 bar sits ~5x
# above the true loss (robust to device/precision variance) yet ~3x below the 0.5 A-perturbed
# loss, so it comfortably passes the truth while meaningfully failing a wrong structure.
# SFC (normalize_amplitude=True -> normalized E-values) measured on the synthetic MTZ:
# true ~2e-14, a 0.5 A perturbation ~0.34, and random ~0.44, so the 0.1 bar sits well
# above numerical zero and ~3x below the smallest perturbation signal. diffuse_bragg
# (normalize=True, fit_scale=True -> normalized MSE on scaled |F|) measured on the
# single-configuration target: true ~4e-14, a 0.5 A perturbation ~0.14, so 1e-3 sits far
# from both. The two-configuration bundles (86499 reflections) score with fit_scale off,
# because their targets are on the model's absolute scale. Their diffuse term is looser
# than the Bragg term because its anisotropic component survives subtracting a large radial
# background, which amplifies the relative error of the intensities it came from.
_LOSS_BUNDLES = {
    "real_space": LossBundle("test_coordinates_1vme", "loss_function_1vme", 0.01),
    "structure_factor": LossBundle("test_coordinates_1vme_sf", "loss_function_1vme_sf", 0.1),
    "diffuse_bragg": LossBundle(
        "test_coordinates_1vme_diffuse_bragg", "loss_function_1vme_diffuse_bragg", 1e-3
    ),
    "diffuse_bragg-ensemble-bragg": LossBundle(
        "ensemble_coordinates_1vme_diffuse_bragg",
        "loss_function_1vme_diffuse_bragg_ensemble_bragg",
        1e-6,
    ),
    "diffuse_bragg-ensemble-diffuse": LossBundle(
        "ensemble_coordinates_1vme_diffuse_bragg",
        "loss_function_1vme_diffuse_bragg_ensemble_diffuse",
        1e-6,
    ),
    "diffuse_bragg-ensemble-mixed": LossBundle(
        "ensemble_coordinates_1vme_diffuse_bragg",
        "loss_function_1vme_diffuse_bragg_ensemble_mixed",
        1e-6,
    ),
}
_GPU_BUNDLES = {"real_space", "structure_factor"}


@pytest.fixture(
    params=[
        pytest.param(name, marks=[pytest.mark.gpu] if name in _GPU_BUNDLES else [])
        for name in _LOSS_BUNDLES
    ]
)
def loss_case(request) -> LossCase:
    """Resolve one bundle's (loss, conformations, per-atom inputs), on the coords' device."""
    bundle = _LOSS_BUNDLES[request.param]
    coords, atom_array = request.getfixturevalue(bundle.coordinates_fixture)
    coords = coords.reshape(-1, *coords.shape[-2:])  # [n_conformations, N, 3]
    elements, b_factors, occupancies = build_loss_input_tensors_without_coords(
        atom_array, coords.device
    )
    loss_function = request.getfixturevalue(bundle.loss_fixture)
    return LossCase(
        request.param,
        loss_function,
        coords,
        elements,
        b_factors,
        occupancies,
        bundle.recovery_threshold,
    )


class TestLossFunctionInterface:
    """Output type/shape contract any loss must satisfy."""

    def test_loss_function_conforms_to_protocol(self, loss_case):
        """The loss satisfies the LossFunctionProtocol interface."""
        assert isinstance(loss_case.loss_function, LossFunctionProtocol)

    def test_loss_function_call_shapes(self, loss_case):
        """Single [N,3] and batched [B,N,3] inputs both return a scalar."""
        for n in (1, 3):
            loss = loss_case.loss_function(**loss_case.batch(n))
            assert loss.shape == torch.Size([])
            assert loss.ndim == 0

    def test_loss_function_output_is_scalar(self, loss_case):
        """A single structure returns a non-negative scalar loss."""
        loss = loss_case.loss_function(**loss_case.batch(1))
        assert isinstance(loss, torch.Tensor)
        assert loss.numel() == 1
        assert loss.item() >= 0.0

    def test_loss_function_deterministic(self, loss_case):
        """Same inputs give the same output."""
        loss1 = loss_case.loss_function(**loss_case.batch(1))
        loss2 = loss_case.loss_function(**loss_case.batch(1))
        torch.testing.assert_close(loss1, loss2)


class TestLossCorrelation:
    """Loss must rank structures by correctness (absolute bar + relative ordering)."""

    def test_perfect_structure_has_low_loss(self, loss_case):
        """The true structure clears the per-loss absolute bar (normalized scales)."""
        loss = loss_case.loss_function(**loss_case.batch(1)).item()
        assert loss < loss_case.recovery_threshold

    def test_perturbed_structure_has_higher_loss(self, loss_case):
        """Perturbed coordinates give higher loss than the true structure."""
        loss_true = loss_case.loss_function(**loss_case.batch(1)).item()

        torch.manual_seed(42)
        coords_perturbed = loss_case.coords + torch.randn_like(loss_case.coords) * 0.5
        loss_perturbed = loss_case.loss_function(
            **loss_case.batch(1, coords=coords_perturbed)
        ).item()

        assert loss_perturbed > loss_true

    def test_random_structure_has_higher_loss(self, loss_case):
        """Random coordinates score worse than the true structure.

        The original RealSpace test required random > 2x true; that 2x margin is a
        RealSpace-scale assumption, so the shared contract only asserts the robust
        ordering (random > true). Tighten per-loss if desired.
        """
        loss_true = loss_case.loss_function(**loss_case.batch(1)).item()

        torch.manual_seed(42)
        coords_random = torch.randn_like(loss_case.coords) * 10.0
        loss_random = loss_case.loss_function(**loss_case.batch(1, coords=coords_random)).item()

        assert loss_random > loss_true

    def test_loss_monotonic_with_perturbation(self, loss_case):
        """Loss increases (non-strictly) with per-atom perturbation magnitude."""
        torch.manual_seed(42)
        # Per-atom unit direction (normalized over dim=-1, NOT the whole tensor like before).
        direction = torch.randn_like(loss_case.coords)
        direction = direction / direction.norm(dim=-1, keepdim=True)

        losses = []
        for scale in [0.0, 0.1, 0.25, 0.5, 1.0]:
            coords_pert = loss_case.coords + direction * scale
            losses.append(loss_case.loss_function(**loss_case.batch(1, coords=coords_pert)).item())

        for i in range(len(losses) - 1):
            assert losses[i + 1] >= losses[i] - 1e-6


class TestLossGradientFlow:
    """Gradients must flow w.r.t. coordinates for guided sampling / optimization."""

    def test_gradients_wrt_coordinates(self, loss_case):
        """Every conformation receives a finite, non-zero, bounded gradient.

        Checked per conformation because a collapsed ensemble axis (only the first
        member receiving a gradient) still produces a plausible scalar loss.
        """
        torch.manual_seed(42)
        displaced = loss_case.coords + 0.1 * torch.randn_like(loss_case.coords)
        coords_opt = displaced.requires_grad_(True)
        loss_case.loss_function(**loss_case.batch(coords=coords_opt)).backward()

        assert coords_opt.grad is not None
        assert torch.all(torch.isfinite(coords_opt.grad))
        for i in range(coords_opt.shape[0]):
            assert coords_opt.grad[i].abs().max() > 0, f"conformation {i} received no gradient"
        assert coords_opt.grad.norm().item() < 1e6

    def test_gradients_wrt_occupancies(self, loss_case):
        """Occupancy must be differentiable.

        Finiteness only, no nonzero assertion: the gradient can vanish near the
        synthetic-data minimum.
        """
        inputs = loss_case.batch()
        occupancies_opt = inputs["occupancies"].clone().requires_grad_(True)
        loss = loss_case.loss_function(**{**inputs, "occupancies": occupancies_opt})
        loss.backward()

        assert occupancies_opt.grad is not None
        assert torch.all(torch.isfinite(occupancies_opt.grad))

    def test_gradient_points_downhill(self, loss_case):
        """A small step along -grad lowers the loss.

        A gradient whose sign disagrees with the loss would drive guidance away from the
        data while every magnitude check passed.
        """
        torch.manual_seed(42)
        displaced = loss_case.coords + 0.1 * torch.randn_like(loss_case.coords)
        coords_opt = displaced.clone().requires_grad_(True)
        loss = loss_case.loss_function(**loss_case.batch(coords=coords_opt))
        loss.backward()
        assert coords_opt.grad is not None

        # No coordinate moves more than 1e-3 A, keeping the step in the linear regime.
        step = 1e-3 / coords_opt.grad.abs().max().item()
        lowered = loss_case.loss_function(
            **loss_case.batch(coords=displaced - step * coords_opt.grad)
        )

        assert lowered.item() < loss.item(), (
            f"stepping along -grad raised the loss: {loss.item():.6e} -> {lowered.item():.6e}"
        )


# Batch sizes span a single conformer up to a 20-member ensemble. Even batch=20 is
# sub-second on the GPU losses (measured ~0.5s), so none is `slow`.
@pytest.mark.parametrize(
    "batch_size",
    [
        pytest.param(1, id="single"),
        pytest.param(3, id="ensemble-3"),
        pytest.param(5, id="ensemble-5"),
        pytest.param(20, id="ensemble-20"),
    ],
)
class TestLossBatchHandling:
    """The batch dim is an ensemble: an occupancy-weighted mixture of every conformer.

    The pipeline gives each of ``B`` conformers occupancy ``1/B`` and every loss sums the
    conformers' contributions (density, or complex structure factors). The tests use
    perturbed coordinates rather than the true structure, keeping the loss large enough for
    reliable relative comparisons.
    """

    def test_identical_conformers_at_split_occupancy_match_one_conformer(
        self, loss_case, batch_size
    ):
        """``B`` copies of the conformations at occupancy/B score like one copy alone.

        Fails if the batch is averaged instead of summed, or only one conformer is scored.
        """
        if loss_case.coords.shape[0] > 1 and batch_size > 3:
            pytest.skip("more repeats of a multi-conformation case only add runtime")
        torch.manual_seed(42)
        coords = loss_case.coords + torch.randn_like(loss_case.coords) * 0.5

        loss_single = loss_case.loss_function(**loss_case.batch(1, coords=coords))
        loss_ensemble = loss_case.loss_function(**loss_case.batch(batch_size, coords=coords))

        assert loss_ensemble.shape == torch.Size([])
        assert loss_single.item() > loss_case.recovery_threshold
        torch.testing.assert_close(loss_ensemble, loss_single, rtol=1e-4, atol=0.0)

    def test_moving_only_the_last_conformer_changes_the_loss(self, loss_case, batch_size):
        """Displacing the last conformer away from the truth raises the ensemble's loss.

        Fails if any conformer is dropped from the sum (e.g. only ``[0]`` scored), since
        the last conformer would then never be seen.
        """
        if loss_case.coords.shape[0] > 1 and batch_size > 3:
            pytest.skip("more repeats of a multi-conformation case only add runtime")
        torch.manual_seed(42)
        true_ensemble = loss_case.coords.repeat(batch_size, 1, 1)  # [B, N, 3]
        moved_ensemble = true_ensemble.clone()
        moved_ensemble[-1] += torch.randn_like(moved_ensemble[-1]) * 1.0

        def score(ensemble_coords: torch.Tensor) -> torch.Tensor:
            return loss_case.loss_function(**loss_case.batch(coords=ensemble_coords))

        assert score(moved_ensemble).item() > score(true_ensemble).item()


class TestLossEdgeCases:
    """Edge cases that keep the (prepared) atom topology intact."""

    def test_numerical_stability(self, loss_case):
        """Extreme coordinate values still produce a finite loss."""
        coords_far = loss_case.coords + torch.randn_like(loss_case.coords) * 1e9
        loss = loss_case.loss_function(**loss_case.batch(1, coords=coords_far))
        assert torch.isfinite(loss)


class TestAccumulationContract:
    """Scoring the ensemble in slices must give what scoring it at once gives.

    This is what makes ``LatentOptimization(gradient_accumulation=True)`` safe: it scores
    one member at a time to keep peak memory off the ensemble size, and relies on the
    split agreeing with the whole. A loss that does not offer the split is skipped --
    accumulation simply is not available for it.
    """

    def test_slicing_the_ensemble_matches_scoring_it_whole(self, loss_case):
        accumulable = accumulable_or_none(loss_case.loss_function)
        if accumulable is None:
            pytest.skip(f"{loss_case.name} cannot be scored one ensemble member at a time")

        inputs = loss_case.batch(4)
        whole = loss_case.loss_function(**inputs)
        members = inputs["coordinates"].shape[0]
        # Uneven slices as well as single members: the split must not depend on where it falls.
        for boundaries in ([(0, members)], [(i, i + 1) for i in range(members)], [(0, 1), (1, members)]):
            contributions = [
                accumulable.member_contributions(
                    **{name: value[start:stop] for name, value in inputs.items()}
                )
                for start, stop in boundaries
            ]
            torch.testing.assert_close(
                accumulable.reduce_contributions(contributions), whole, rtol=1e-4, atol=1e-6
            )
