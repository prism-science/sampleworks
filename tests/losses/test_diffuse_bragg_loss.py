"""Tests specific to the combined Bragg + diffuse loss.

The generic loss tests live in ``test_loss_function_contract.py``. There this
loss is registered twice: as the single-conformer ``diffuse_bragg`` bundle, which
scores the Bragg term alone because the diffuse term, ``<|F|²> − |<F>|²`` over
the ensemble, is identically zero for one conformer; and as one ensemble bundle
per Bragg weight, on the two-configuration fixtures in ``conftest.py``, so the
same recovery, monotonicity and gradient checks also run with a nonzero diffuse
term.

This file tests what is particular to this loss: a sign-flipped diffuse pattern
is not mistaken for a match, and the options this loss alone has: the convex
weight, separate Bragg and diffuse reflection lists, R-free and outlier
handling and bulk solvent.

The targets are written by the lunus generator in-process rather than read from a
checked-in file, so the fixtures cannot drift from the generator that made them.
"""

from dataclasses import replace
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import pytest
import reciprocalspaceship as rs
import torch
from biotite.structure import AtomArray
from sampleworks.core.losses.protocol import LossInputs
from sampleworks.synthetic.synthetic_utils import resolve_mtz_column

from tests.losses.conftest import DiffuseBraggTargets


pytest.importorskip("lunus.sf", reason="lunus[sf] not installed")

# Deliberately unmarked: these need neither a GPU nor model weights, and marking the
# module would hide the only coverage of the ensemble terms from `pixi run -e <env> tests`.


def prepared_loss(
    targets: DiffuseBraggTargets, atom_array, weight, fit_scale: bool = False, **kwargs
):
    """A loss on both ensemble targets at ``bragg_weight=weight``, prepared on ``atom_array``.

    Prepared the way the sampling loop does it, through single-conformer
    ``LossInputs``. ``fit_scale`` is off unless asked for: the targets are on the
    model's absolute scale, so only ``TestScaleFit`` needs the fit. Other keyword
    arguments go to ``DiffuseBraggLossFunction``.
    """
    from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

    loss_function = DiffuseBraggLossFunction(
        bragg_target=targets.bragg,
        diffuse_target=targets.diffuse,
        bragg_weight=weight,
        fit_scale=fit_scale,
        **kwargs,
    )
    loss_function.prepare(LossInputs.from_atom_array(atom_array, ensemble_size=1), device="cpu")
    return loss_function


@pytest.fixture(scope="module")
def solvent_targets(diffuse_bragg_targets: DiffuseBraggTargets) -> DiffuseBraggTargets:
    """The targets generated with bulk solvent, in the fields ``prepared_loss`` reads."""
    return replace(
        diffuse_bragg_targets,
        bragg=diffuse_bragg_targets.bragg_solvent,
        diffuse=diffuse_bragg_targets.diffuse_solvent,
    )


def score(loss_function, atom_array, coords, requires_grad=False):
    """Evaluate the loss on ``(n_configs, n_atoms, 3)`` coordinates as the loop would.

    Occupancies are divided by the configuration count because the loss undoes
    the ``1/N`` convention ``LossInputs`` imposes. Returns the loss and the
    coordinate tensor, which carries ``.grad`` after ``backward()``.
    """
    n = coords.shape[0]
    x = torch.as_tensor(coords, dtype=torch.float32)
    if requires_grad:
        x = x.detach().clone().requires_grad_(True)
    loss_inputs = LossInputs.from_atom_array(atom_array, ensemble_size=n)
    occ = torch.as_tensor(np.tile(np.asarray(atom_array.occupancy, dtype=np.float32) / n, (n, 1)))
    return loss_function(x, loss_inputs.elements, loss_inputs.b_factors, occ), x


N_OUTLIERS_IN_WORK = 50


@pytest.fixture(scope="module")
def bragg_with_outliers(
    diffuse_bragg_targets: DiffuseBraggTargets, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The Bragg target with some working-set amplitudes zeroed, which marks them as outliers.

    The strongest working-set reflections are the ones zeroed, so scoring them moves
    the loss well clear of its noise floor.
    """
    dataset = rs.read_mtz(str(diffuse_bragg_targets.bragg))
    amplitude_column = resolve_mtz_column(dataset, rs.StructureFactorAmplitudeDtype())
    amplitudes = dataset[amplitude_column].to_numpy(dtype=np.float64)
    work_rows = np.flatnonzero(dataset["R-free-flags"].to_numpy() != 1)
    outlier_rows = work_rows[np.argsort(amplitudes[work_rows])[-N_OUTLIERS_IN_WORK:]]
    dataset.iloc[outlier_rows, dataset.columns.get_loc(amplitude_column)] = 0.0
    path = tmp_path_factory.mktemp("outliers") / "bragg_outliers.mtz"
    dataset.write_mtz(str(path))
    return path


# ---------------------------------------------------------------------------
# The diffuse scale fit
# ---------------------------------------------------------------------------


def test_anticorrelated_diffuse_is_not_a_match(
    diffuse_bragg_ensemble, diffuse_bragg_targets, tmp_path
):
    """The fitted scale is floored at zero, so a sign-flipped pattern scores ~1, not ~0.

    The anisotropic diffuse component is signed on both sides. An unconstrained
    least-squares scale would go negative for an anticorrelated calc, flip it onto
    the target and report a perfect fit.
    """
    from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

    negated = rs.read_mtz(str(diffuse_bragg_targets.diffuse))
    negated["ID"] = -negated["ID"]
    path = tmp_path / "diffuse_negated.mtz"
    negated.write_mtz(str(path))

    atom_array, coords = diffuse_bragg_ensemble
    loss_function = DiffuseBraggLossFunction(diffuse_target=path, bragg_weight=0.0)
    loss_function.prepare(LossInputs.from_atom_array(atom_array, ensemble_size=1), device="cpu")
    loss, _ = score(loss_function, atom_array, coords)

    assert loss.item() == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# The convex weight
# ---------------------------------------------------------------------------


class TestWeightHandling:
    """The convex weight: what it requires, what it rejects, how a callable is read."""

    def test_nonzero_weight_requires_its_target(self, diffuse_bragg_targets):
        """A mixture needs both targets; the error names the missing one."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        with pytest.raises(ValueError, match="bragg_target is required"):
            DiffuseBraggLossFunction(diffuse_target=diffuse_bragg_targets.diffuse, bragg_weight=0.5)
        with pytest.raises(ValueError, match="diffuse_target is required"):
            DiffuseBraggLossFunction(bragg_target=diffuse_bragg_targets.bragg, bragg_weight=0.5)

    def test_fractional_numpy_weight_mixes_the_pure_terms_convexly(
        self, diffuse_bragg_ensemble, diffuse_bragg_targets, diffuse_bragg_losses
    ):
        """A np.float32 weight w scores exactly w * pure Bragg + (1 - w) * pure diffuse.

        The weight is 0.3 rather than 0.5 so that swapping the two terms' weights
        changes the answer. A np.float32 mistaken for a callable would raise instead.
        """
        atom_array, coords = diffuse_bragg_ensemble
        loss_function = prepared_loss(diffuse_bragg_targets, atom_array, np.float32(0.3))
        displaced = coords + 0.05 * np.random.default_rng(3).normal(size=coords.shape)

        mixed, _ = score(loss_function, atom_array, displaced)
        bragg_only, _ = score(diffuse_bragg_losses[1.0], atom_array, displaced)
        diffuse_only, _ = score(diffuse_bragg_losses[0.0], atom_array, displaced)

        assert bragg_only.item() != pytest.approx(diffuse_only.item(), rel=0.1)
        expected = 0.3 * bragg_only.item() + 0.7 * diffuse_only.item()
        assert mixed.item() == pytest.approx(expected, rel=1e-5)

    def test_weight_outside_the_unit_interval_is_rejected(self, diffuse_bragg_targets):
        """The mixture is convex, so a weight outside [0, 1] is refused at construction."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        with pytest.raises(ValueError, match="convex"):
            DiffuseBraggLossFunction(
                bragg_target=diffuse_bragg_targets.bragg,
                diffuse_target=diffuse_bragg_targets.diffuse,
                bragg_weight=1.5,
            )

    def test_callable_weight_without_a_time_is_a_clear_error(
        self, diffuse_bragg_ensemble, diffuse_bragg_targets
    ):
        """LossFunctionProtocol carries no t, so nothing sets current_time yet."""
        atom_array, coords = diffuse_bragg_ensemble
        loss_function = prepared_loss(diffuse_bragg_targets, atom_array, lambda t: t)

        with pytest.raises(RuntimeError, match="current_time"):
            score(loss_function, atom_array, coords)

    def test_callable_weight_is_evaluated_at_current_time(
        self, diffuse_bragg_ensemble, diffuse_bragg_targets, diffuse_bragg_losses
    ):
        """A step-function weight reproduces the pure-Bragg and pure-diffuse losses exactly."""
        atom_array, coords = diffuse_bragg_ensemble
        loss_function = prepared_loss(
            diffuse_bragg_targets, atom_array, lambda t: 1.0 if t > 0.5 else 0.0
        )
        displaced = coords + 0.05 * np.random.default_rng(3).normal(size=coords.shape)

        loss_function.current_time = 0.9
        at_high_t, _ = score(loss_function, atom_array, displaced)
        loss_function.current_time = 0.1
        at_low_t, _ = score(loss_function, atom_array, displaced)

        bragg_only, _ = score(diffuse_bragg_losses[1.0], atom_array, displaced)
        diffuse_only, _ = score(diffuse_bragg_losses[0.0], atom_array, displaced)
        assert at_high_t.item() == pytest.approx(bragg_only.item(), rel=1e-5)
        assert at_low_t.item() == pytest.approx(diffuse_only.item(), rel=1e-5)
        assert bragg_only.item() != pytest.approx(diffuse_only.item())


def test_prepare_without_an_atom_array_is_a_clear_error(
    diffuse_bragg_ensemble, diffuse_bragg_targets
):
    """The topology cannot be recovered from the tensors alone."""
    from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

    atom_array, _ = diffuse_bragg_ensemble
    inputs = LossInputs.from_atom_array(atom_array, ensemble_size=1)
    inputs.atom_array = None
    loss_function = DiffuseBraggLossFunction(
        bragg_target=diffuse_bragg_targets.bragg,
        diffuse_target=diffuse_bragg_targets.diffuse,
        bragg_weight=0.5,
    )

    with pytest.raises(ValueError, match="atom_array"):
        loss_function.prepare(inputs)


# ---------------------------------------------------------------------------
# R-free handling
# ---------------------------------------------------------------------------


class TestFreeReflections:
    """exclude_free_reflections leaves the test set out of the Bragg term."""

    def test_test_set_is_left_out_of_the_bragg_residual(self, diffuse_bragg_targets):
        """The scored count shrinks by the flagged count; both lists stay whole."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        targets = diffuse_bragg_targets
        both = {"bragg_target": targets.bragg, "diffuse_target": targets.diffuse}
        with_all = DiffuseBraggLossFunction(bragg_weight=0.5, **both)
        working = DiffuseBraggLossFunction(bragg_weight=0.5, exclude_free_reflections=True, **both)

        assert int(with_all._bragg_mask.sum()) == targets.n_reflections
        assert int(working._bragg_mask.sum()) == targets.n_reflections - targets.n_free
        assert len(working._bragg.hkl) == targets.n_reflections
        assert len(working._diffuse.hkl) == targets.n_reflections

    def test_wrong_convention_warns(self, diffuse_bragg_targets, caplog):
        """test_set_value=0 on a Phenix-convention file scores only the 10% test set."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        loss_function = DiffuseBraggLossFunction(
            bragg_target=diffuse_bragg_targets.bragg,
            bragg_weight=1.0,
            exclude_free_reflections=True,
            test_set_value=0,
        )

        assert int(loss_function._bragg_mask.sum()) == diffuse_bragg_targets.n_free
        assert "CCP4-convention" in caplog.text

    def test_reflection_with_a_missing_flag_stays_in_the_working_set(
        self, diffuse_bragg_targets, tmp_path
    ):
        """A null flag puts a reflection in neither set; it is kept in the working set."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        ds = rs.read_mtz(str(diffuse_bragg_targets.bragg))
        first_free = int(np.flatnonzero(ds["R-free-flags"].to_numpy() == 1)[0])
        ds.iloc[first_free, ds.columns.get_loc("R-free-flags")] = pd.NA
        path = tmp_path / "bragg_null_flag.mtz"
        ds.write_mtz(str(path))

        loss_function = DiffuseBraggLossFunction(
            bragg_target=path, bragg_weight=1.0, exclude_free_reflections=True
        )

        n = diffuse_bragg_targets.n_reflections - diffuse_bragg_targets.n_free + 1
        assert int(loss_function._bragg_mask.sum()) == n

    def test_missing_flag_column_is_a_clear_error(self, diffuse_bragg_targets):
        """A Bragg MTZ without an integer column cannot have its test set excluded."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        with pytest.raises(ValueError, match="needs R-free flags"):
            DiffuseBraggLossFunction(
                bragg_target=diffuse_bragg_targets.bragg_single,
                bragg_weight=1.0,
                exclude_free_reflections=True,
            )


# ---------------------------------------------------------------------------
# Outlier handling
# ---------------------------------------------------------------------------


class TestOutliers:
    """exclude_outliers leaves non-positive amplitudes out of the Bragg term."""

    @pytest.mark.parametrize(
        ("exclude_outliers", "exclude_free_reflections"),
        [(True, False), (False, False), (True, True)],
    )
    def test_scored_count_reflects_both_exclusions(
        self,
        diffuse_bragg_targets: DiffuseBraggTargets,
        bragg_with_outliers: Path,
        exclude_outliers: bool,
        exclude_free_reflections: bool,
    ) -> None:
        """Outliers are unscored by default, scored on request, and the target stays whole."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        targets = diffuse_bragg_targets
        loss_function = DiffuseBraggLossFunction(
            bragg_target=bragg_with_outliers,
            bragg_weight=1.0,
            exclude_outliers=exclude_outliers,
            exclude_free_reflections=exclude_free_reflections,
        )

        n_outliers_in_work = N_OUTLIERS_IN_WORK if exclude_outliers else 0
        n_free = targets.n_free if exclude_free_reflections else 0
        n_scored = targets.n_reflections - n_outliers_in_work - n_free
        assert loss_function._bragg is not None and loss_function._bragg_mask is not None
        assert int(loss_function._bragg_mask.sum()) == n_scored
        assert len(loss_function._bragg.hkl) == targets.n_reflections

    def test_outliers_do_not_reach_the_bragg_residual(
        self,
        diffuse_bragg_ensemble: tuple[AtomArray, np.ndarray],
        diffuse_bragg_targets: DiffuseBraggTargets,
        bragg_with_outliers: Path,
    ) -> None:
        """Excluded, the zeroed amplitudes leave the loss at ~0; scored, they raise it."""
        atom_array, coords = diffuse_bragg_ensemble
        zeroed = replace(diffuse_bragg_targets, bragg=bragg_with_outliers)
        loss = {
            excluded: score(
                prepared_loss(zeroed, atom_array, 1.0, exclude_outliers=excluded),
                atom_array,
                coords,
            )[0].item()
            for excluded in (True, False)
        }

        assert loss[True] < 1e-6
        assert loss[False] > 1e3 * max(loss[True], 1e-12)


# ---------------------------------------------------------------------------
# Separate reflection lists
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def thinned_diffuse(diffuse_bragg_targets, tmp_path_factory):
    """The diffuse target with every other reflection removed: ``(path, n_full, n_kept)``."""
    ds = rs.read_mtz(str(diffuse_bragg_targets.diffuse))
    thinned = ds.iloc[::2].copy()
    path = tmp_path_factory.mktemp("thinned") / "diffuse_thinned.mtz"
    thinned.write_mtz(str(path))
    return path, len(ds), len(thinned)


class TestSeparateReflectionLists:
    """Bragg and diffuse targets need not be indexed on the same reflections."""

    def test_each_term_keeps_its_own_reflections(
        self, diffuse_bragg_ensemble, diffuse_bragg_targets, thinned_diffuse
    ):
        """A thinned diffuse list leaves the Bragg list whole and the truth recoverable."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        path, n_full, n_thinned = thinned_diffuse
        loss_function = DiffuseBraggLossFunction(
            bragg_target=diffuse_bragg_targets.bragg, diffuse_target=path, bragg_weight=0.5
        )

        assert len(loss_function._bragg.hkl) == n_full
        assert len(loss_function._diffuse.hkl) == n_thinned
        assert len(loss_function._hkl) == n_full

        atom_array, coords = diffuse_bragg_ensemble
        loss_function.prepare(LossInputs.from_atom_array(atom_array, ensemble_size=1), device="cpu")
        loss, _ = score(loss_function, atom_array, coords)
        assert loss.item() < 1e-6

    def test_disjoint_lists_are_evaluated_together(
        self, diffuse_bragg_ensemble, diffuse_bragg_targets, thinned_diffuse
    ):
        """Bragg on the odd reflections, diffuse on the even: the union is the full set."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        diffuse_path, n_full, n_even = thinned_diffuse
        odd_bragg = diffuse_path.parent / "bragg_odd.mtz"
        rs.read_mtz(str(diffuse_bragg_targets.bragg)).iloc[1::2].copy().write_mtz(str(odd_bragg))

        loss_function = DiffuseBraggLossFunction(
            bragg_target=odd_bragg, diffuse_target=diffuse_path, bragg_weight=0.5
        )
        assert len(loss_function._bragg.hkl) == n_full - n_even
        assert len(loss_function._hkl) == n_full

        atom_array, coords = diffuse_bragg_ensemble
        loss_function.prepare(LossInputs.from_atom_array(atom_array, ensemble_size=1), device="cpu")
        loss, _ = score(loss_function, atom_array, coords)
        assert loss.item() < 1e-6

    @staticmethod
    def diffuse_on_cell(targets: DiffuseBraggTargets, tmp_path, scale_a: float):
        """The diffuse target rewritten with its ``a`` axis scaled by ``scale_a``."""
        ds = rs.read_mtz(str(targets.diffuse))
        c = targets.cell
        ds.cell = gemmi.UnitCell(c.a * scale_a, c.b, c.c, c.alpha, c.beta, c.gamma)
        path = tmp_path / f"diffuse_a_x{scale_a}.mtz"
        ds.write_mtz(str(path))
        return path

    def test_diffuse_cell_must_be_a_supercell_of_the_bragg_cell(
        self, diffuse_bragg_targets, tmp_path
    ):
        """A diffuse cell that is not an integer multiple of the Bragg cell is refused."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        other = self.diffuse_on_cell(diffuse_bragg_targets, tmp_path, 1.3)
        with pytest.raises(ValueError, match="integer supercell"):
            DiffuseBraggLossFunction(bragg_target=diffuse_bragg_targets.bragg, diffuse_target=other)

    def test_supercell_indexed_diffuse_is_not_yet_supported(self, diffuse_bragg_targets, tmp_path):
        """A diffuse target at fractional hkl is a valid input the loss cannot evaluate yet."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        doubled = self.diffuse_on_cell(diffuse_bragg_targets, tmp_path, 2.0)
        with pytest.raises(NotImplementedError, match=r"\(2, 1, 1\) supercell"):
            DiffuseBraggLossFunction(
                bragg_target=diffuse_bragg_targets.bragg, diffuse_target=doubled
            )


# ---------------------------------------------------------------------------
# Bulk solvent
# ---------------------------------------------------------------------------


class TestBulkSolvent:
    """The per-conformer solvent mask, built from the model's atoms."""

    def test_unknown_mode_is_rejected(self, diffuse_bragg_targets):
        """lunus has no single-mask mode, so ``"combined"`` is refused at construction."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        with pytest.raises(ValueError, match="bulk_solvent must be one of"):
            DiffuseBraggLossFunction(
                bragg_target=diffuse_bragg_targets.bragg, bragg_weight=0.5, bulk_solvent="combined"
            )

    @pytest.mark.parametrize("chain", ["A", "B"])
    def test_repreparing_on_a_new_topology_matches_a_fresh_prepare(
        self,
        diffuse_bragg_ensemble: tuple[AtomArray, np.ndarray],
        diffuse_bragg_targets: DiffuseBraggTargets,
        chain: str,
    ) -> None:
        """Re-preparing rebuilds the mask for the new atoms instead of keeping a stale one."""
        atom_array, coords = diffuse_bragg_ensemble
        in_chain = np.asarray(atom_array.chain_id) == chain
        subset, subset_coords = atom_array[in_chain], coords[:, in_chain]

        loss_function = prepared_loss(
            diffuse_bragg_targets, atom_array, 1.0, bulk_solvent="per_conformer"
        )
        loss_function.prepare(LossInputs.from_atom_array(subset, ensemble_size=1), device="cpu")
        fresh = prepared_loss(diffuse_bragg_targets, subset, 1.0, bulk_solvent="per_conformer")

        reprepared_loss, _ = score(loss_function, subset, subset_coords)
        fresh_loss, _ = score(fresh, subset, subset_coords)
        assert reprepared_loss.item() == pytest.approx(fresh_loss.item(), rel=1e-6)

    @pytest.mark.parametrize("weight", [1.0, 0.0, 0.5])
    def test_recovers_solvent_targets(
        self,
        diffuse_bragg_ensemble: tuple[AtomArray, np.ndarray],
        solvent_targets: DiffuseBraggTargets,
        weight: float,
    ) -> None:
        """Targets generated with bulk solvent are recovered by the loss's own mask.

        The generator and the loss each build the mask from the atoms they are
        given, so a ~0 loss here shows the two agree, and the
        ``bulk_solvent="off"`` loss fits the same targets far worse. The analogue
        of ``test_combined_fits_ftotal_column`` for the SFC loss. The gradient
        through the mask stays finite.
        """
        atom_array, coords = diffuse_bragg_ensemble
        losses = {
            mode: prepared_loss(solvent_targets, atom_array, weight, bulk_solvent=mode)
            for mode in ("per_conformer", "off")
        }

        with_solvent, x = score(losses["per_conformer"], atom_array, coords, requires_grad=True)
        with_solvent.backward()
        without, _ = score(losses["off"], atom_array, coords)

        assert with_solvent.item() < 1e-6
        assert without.item() > 1e3 * max(with_solvent.item(), 1e-12)
        assert x.grad is not None and torch.isfinite(x.grad).all()


# ---------------------------------------------------------------------------
# Scale fitting
# ---------------------------------------------------------------------------


class TestScaleFit:
    """``fit_scale`` puts each term's calc on its target's scale before the residual."""

    TARGET_SCALE = 2.0  # overall factor applied to the target amplitudes and intensities

    @pytest.mark.parametrize(
        ("weight", "bulk_solvent"), [(1.0, "off"), (1.0, "per_conformer"), (0.0, "off")]
    )
    def test_fit_scale_absorbs_rescaled_targets(
        self,
        diffuse_bragg_ensemble: tuple[AtomArray, np.ndarray],
        diffuse_bragg_targets: DiffuseBraggTargets,
        solvent_targets: DiffuseBraggTargets,
        tmp_path: Path,
        weight: float,
        bulk_solvent: str,
    ) -> None:
        """The true ensemble scored against its own targets times ``TARGET_SCALE``.

        Without the fit the whole scale mismatch stays in the loss; with it nearly
        all of it is absorbed, for either term and with or without bulk solvent.
        """
        atom_array, coords = diffuse_bragg_ensemble
        targets = solvent_targets if bulk_solvent == "per_conformer" else diffuse_bragg_targets
        rescaled_paths = {}
        for term in ("bragg", "diffuse"):
            dataset = rs.read_mtz(str(getattr(targets, term)))
            column = (
                resolve_mtz_column(dataset, rs.StructureFactorAmplitudeDtype())
                if term == "bragg"
                else "ID"
            )
            dataset[column] = dataset[column] * self.TARGET_SCALE
            rescaled_paths[term] = tmp_path / f"{term}_rescaled.mtz"
            dataset.write_mtz(str(rescaled_paths[term]))
        rescaled_targets = replace(targets, **rescaled_paths)

        loss_by_fit_scale = {}
        for fit_scale in (False, True):
            loss_function = prepared_loss(
                rescaled_targets, atom_array, weight, fit_scale=fit_scale, bulk_solvent=bulk_solvent
            )
            loss_by_fit_scale[fit_scale] = score(loss_function, atom_array, coords)[0].item()

        assert loss_by_fit_scale[True] < 0.01 * loss_by_fit_scale[False], (
            f"fitted scales should absorb the x{self.TARGET_SCALE} target scale, but the loss "
            f"is {loss_by_fit_scale[True]:.3e} against {loss_by_fit_scale[False]:.3e} without"
        )

    def test_scale_fit_runs_when_first_call_is_under_no_grad(
        self,
        diffuse_bragg_ensemble: tuple[AtomArray, np.ndarray],
        diffuse_bragg_targets: DiffuseBraggTargets,
    ) -> None:
        """The Bragg scale fit works when the first loss call is under ``torch.no_grad()``.

        The first call fits the scaling model with an optimizer that backpropagates
        through its own residual, so it needs autograd even when the caller has
        turned gradients off. Guidance does make such a call: latent optimization
        scores each denoised sample under ``no_grad``. If the fit stopped enabling
        gradients for itself, that call would raise or leave the scales unfitted.

        A later call with gradients on must still reach the coordinates, since the
        fitted scales are held as constants and only the structure factors carry
        the gradient.
        """
        atom_array, coords = diffuse_bragg_ensemble
        loss_function = prepared_loss(diffuse_bragg_targets, atom_array, 1.0, fit_scale=True)

        with torch.no_grad():
            assert torch.isfinite(score(loss_function, atom_array, coords)[0])
        loss, x = score(loss_function, atom_array, coords, requires_grad=True)
        loss.backward()

        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert x.grad.abs().max() > 0


# ---------------------------------------------------------------------------
# Registry builder and the single-configuration warning
# ---------------------------------------------------------------------------


class TestBuilder:
    """The registry builder: options in, a loss out, with the target checks it owns."""

    @staticmethod
    def build(targets: DiffuseBraggTargets, **overrides):
        """Build through the registry from both ensemble targets plus ``overrides``."""
        from sampleworks.core.losses.diffuse_bragg import build_diffuse_bragg_loss
        from sampleworks.core.losses.options import DiffuseBraggOptions
        from sampleworks.core.losses.registry import LossBuildContext

        options = {"bragg_target": str(targets.bragg), "diffuse_target": str(targets.diffuse)}
        options.update(overrides)
        return build_diffuse_bragg_loss(
            DiffuseBraggOptions(**options), LossBuildContext(structure={})
        )

    def test_builds_from_options(self, diffuse_bragg_targets):
        """The options dataclass reaches the loss's constructor."""
        from sampleworks.core.losses.diffuse_bragg import DiffuseBraggLossFunction

        loss_function = self.build(diffuse_bragg_targets, bragg_weight=0.3)

        assert isinstance(loss_function, DiffuseBraggLossFunction)
        assert loss_function.bragg_weight == 0.3

    def test_solvent_and_reflection_exclusion_options_reach_the_loss(
        self,
        diffuse_bragg_targets: DiffuseBraggTargets,
        bragg_with_outliers: Path,
    ) -> None:
        """Solvent, R-free and outlier options pass through the builder and take effect."""
        loss_function = self.build(
            diffuse_bragg_targets,
            bragg_target=str(bragg_with_outliers),
            bulk_solvent="per_conformer",
            exclude_free_reflections=True,
            exclude_outliers=False,
        )

        assert loss_function.bulk_solvent == "per_conformer"
        n = diffuse_bragg_targets.n_reflections - diffuse_bragg_targets.n_free
        assert int(loss_function._bragg_mask.sum()) == n

    def test_is_registered(self):
        """The registry knows the loss under its CLI name."""
        from sampleworks.core.losses.registry import get_loss_spec

        assert get_loss_spec("diffuse_bragg").options_cls.__name__ == "DiffuseBraggOptions"

    def test_weighted_bragg_term_requires_its_target(self, diffuse_bragg_targets):
        """The builder's own check names the CLI flag."""
        with pytest.raises(ValueError, match="--bragg-weight is 0"):
            self.build(diffuse_bragg_targets, bragg_target=None)

    def test_weighted_diffuse_term_requires_its_target(self, diffuse_bragg_targets):
        """The builder's own check names the CLI flag."""
        with pytest.raises(ValueError, match="--bragg-weight is 1"):
            self.build(diffuse_bragg_targets, diffuse_target=None)

    def test_pure_diffuse_needs_no_bragg_target(self, diffuse_bragg_targets):
        """A zero Bragg weight builds without a Bragg target."""
        loss_function = self.build(diffuse_bragg_targets, bragg_target=None, bragg_weight=0.0)

        assert loss_function.bragg_weight == 0.0

    def test_weight_outside_the_unit_interval_is_rejected(self, diffuse_bragg_targets):
        """The builder rejects a non-convex weight before constructing the loss."""
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            self.build(diffuse_bragg_targets, bragg_weight=1.5)


def test_single_configuration_with_a_weighted_diffuse_term_warns(
    diffuse_bragg_ensemble, diffuse_bragg_targets, caplog
):
    """The diffuse term of one configuration is identically zero, so prepare() says so."""
    atom_array, _ = diffuse_bragg_ensemble
    prepared_loss(diffuse_bragg_targets, atom_array, 0.5)

    assert "identically zero" in caplog.text


def test_pure_bragg_single_configuration_does_not_warn(
    diffuse_bragg_ensemble, diffuse_bragg_targets, caplog
):
    """A pure-Bragg loss has no diffuse term to warn about."""
    atom_array, _ = diffuse_bragg_ensemble
    prepared_loss(diffuse_bragg_targets, atom_array, 1.0)

    assert "identically zero" not in caplog.text
