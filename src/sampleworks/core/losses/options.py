"""Per-loss option schemas.

Each loss type declares its configurable options once, here, as a frozen
dataclass. Everything else is derived from that declaration: the CLI flags
(:func:`sampleworks.utils.guidance_script_arguments.add_loss_args`), the
``loss_options`` schema of a loss configuration file
(:mod:`sampleworks.core.losses.config`), container path remapping in
``GuidanceConfig.as_dict``, and the "unknown option" error messages.

Option names are the configuration-file keys, and the CLI flag for an option is
always its name with underscores as dashes -- ``loss_order`` is ``--loss-order``
and nothing else. Keeping that mapping mechanical is what lets one declaration
serve every consumer.

This module deliberately imports nothing heavy. The registry has to be
importable in every pixi environment to render ``--help`` or validate a config,
while the loss implementations themselves pull in environment-specific stacks
(``SFC_Torch``, the vendored qFit code); those are only imported when a loss is
actually built.
"""

from __future__ import annotations

import dataclasses
import math
import types
import typing
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class SFCBulkSolventMode(StrEnum):
    """Bulk-solvent treatments of the SFcalculator structure-factor loss."""

    OFF = "off"
    COMBINED = "combined"
    PER_CONFORMER = "per_conformer"


class SFCScaleFitMode(StrEnum):
    """Per-resolution-bin scale treatments of the SFcalculator structure-factor loss."""

    OFF = "off"
    ADAM = "adam"


class LunusBulkSolventMode(StrEnum):
    """Bulk-solvent treatments of the LUNUS diffuse-Bragg loss."""

    OFF = "off"
    PER_CONFORMER = "per_conformer"


def opt(
    default: Any,
    *,
    help: str,
    choices: tuple[Any, ...] | None = None,
    path: bool = False,
    json_arg: bool = False,
) -> Any:
    """Declare one loss option.

    Parameters
    ----------
    default
        Value used when neither the CLI nor a configuration file sets the option.
        The dataclass owns every default; the argparse layer defaults to ``None``
        so that "not passed" stays distinguishable from "passed the default".
    help
        Help text for the generated CLI flag.
    choices
        Allowed values, enforced by argparse and by config-file validation.
    path
        The value is a filesystem path, so it is remapped between container and
        host paths when the run configuration is serialized.
    json_arg
        The value is a JSON document on the command line (for dict-valued escape
        hatches such as ``sfcalculator_kwargs``).

    Returns
    -------
    Any
        A :func:`dataclasses.field` carrying the metadata above.
    """
    return field(
        default=default,
        metadata={"help": help, "choices": choices, "path": path, "json_arg": json_arg},
    )


def _is_finite_number(value: Any) -> bool:
    # A config file can hand over a string or a bool; reject it here rather than
    # let math.isfinite raise a TypeError that callers do not catch.
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and math.isfinite(value)


def _check_resolution(resolution: float | None):
    # Zero, negative or non-finite values otherwise surface as a division by zero
    # or an empty reflection set inside a worker, after the model has loaded.
    if resolution is None:
        return
    if not (_is_finite_number(resolution) and resolution > 0):
        raise ValueError(
            f"resolution must be a positive, finite number of Angstroms; got {resolution}."
        )


XRAY_SCATTERING_TABLES = ("wk1995", "it1992")
ELECTRON_SCATTERING_TABLES = ("electron", "c4322")
SCATTERING_TABLES = XRAY_SCATTERING_TABLES + ELECTRON_SCATTERING_TABLES


@dataclass(frozen=True)
class RealSpaceDensityOptions:
    """Options for :class:`~sampleworks.core.losses.real_space_density.RealSpaceLossFunction`."""

    density: str | None = opt(None, help="Input density map (CCP4/MRC/MAP or MTZ)", path=True)
    resolution: float | None = opt(None, help="Map resolution in Angstroms")
    loss_order: int = opt(2, help="L1 or L2 loss", choices=(1, 2))
    em: bool = opt(False, help="Use electron (cryo-EM) scattering factors")
    scattering_table: str | None = opt(
        None,
        help="Scattering table, as in Phenix (default: electron with --em, otherwise wk1995)",
        choices=SCATTERING_TABLES,
    )
    allow_torch_fallback: bool = opt(
        False,
        help="Use the slower PyTorch density path when the CUDA density kernel failed to "
        "build (default: fail)",
    )

    def __post_init__(self):
        _check_resolution(self.resolution)
        if not isinstance(self.allow_torch_fallback, bool):
            raise ValueError("allow_torch_fallback must be a boolean")


@dataclass(frozen=True)
class StructureFactorOptions:
    """Options for the structure-factor loss.

    See :class:`~sampleworks.core.losses.structure_factor.StructureFactorLossFunction`.
    """

    mtzfile: str | None = opt(None, help="MTZ holding the target amplitudes", path=True)
    expcolumns: list[str] | None = opt(
        None,
        help="MTZ amplitude and sigma column names, e.g. --expcolumns FP SIGFP "
        "(default: auto-detect, which requires exactly one of each)",
    )
    resolution: float | None = opt(
        None, help="High-resolution limit (dmin) in Angstroms (default: the MTZ's own)"
    )
    scattering_factor_mode: str = opt(
        "xray", help="SFcalculator scattering mode", choices=("xray", "cryoem")
    )
    bulk_solvent: str = opt(
        "off",
        help="Bulk-solvent treatment: off (score |Fprotein|), combined (one mask from "
        "the combined density), or per_conformer (mean of per-conformer masks)",
        choices=tuple(mode.value for mode in SFCBulkSolventMode),
    )
    normalize_amplitude: bool = opt(False, help="Score normalized amplitudes (|E|) instead of |F|")
    exclude_free_reflections: bool = opt(False, help="Score the working set only, dropping R-free")
    batch_partition: int = opt(10, help="Ensemble chunk size for the SFcalculator batch")
    scale_fit: str = opt(
        "off",
        help="Per-resolution-bin scale (kiso, kmask, uaniso) treatment: off (SFcalculator's "
        "default values) or adam (least-squares refit against |Fo| on every loss call; "
        "always on the working set, ignoring exclude_free_reflections)",
        choices=tuple(mode.value for mode in SFCScaleFitMode),
    )
    sfcalculator_kwargs: dict | None = opt(
        None,
        help="Extra SFcalculator keyword arguments as JSON, e.g. '{\"n_bins\": 15}'",
        json_arg=True,
    )

    def __post_init__(self):
        _check_resolution(self.resolution)
        if type(self.batch_partition) is not int or self.batch_partition <= 0:
            raise ValueError(
                f"batch_partition must be a positive integer, got {self.batch_partition!r}."
            )


@dataclass(frozen=True)
class DiffuseBraggOptions:
    """Options for the combined Bragg + diffuse loss.

    See :class:`~sampleworks.core.losses.diffuse_bragg.DiffuseBraggLossFunction`.
    """

    bragg_target: str | None = opt(
        None, help="MTZ of target amplitudes (required unless --bragg-weight is 0)", path=True
    )
    diffuse_target: str | None = opt(
        None,
        help="MTZ of target diffuse intensities (required unless --bragg-weight is 1)",
        path=True,
    )
    bragg_weight: float = opt(0.5, help="Convex mixture: 1.0 scores Bragg alone, 0.0 diffuse alone")
    bragg_column: str | None = opt(
        None, help="Amplitude column in the Bragg MTZ (default: auto-detect)"
    )
    diffuse_column: str | None = opt(
        None, help="Intensity column in the diffuse MTZ (default: auto-detect)"
    )
    resolution: float | None = opt(
        None, help="High-resolution limit (dmin) in Angstroms (default: the targets' own)"
    )
    normalize: bool = opt(True, help="Normalize each term by its target's squared norm")
    fit_scale: bool = opt(True, help="Fit and detach an overall scale before the residual")
    bulk_solvent: str = opt(
        "off",
        help="Bulk-solvent treatment: off (score |Fprotein|) or per_conformer (a mask from "
        "each configuration's own density)",
        choices=tuple(mode.value for mode in LunusBulkSolventMode),
    )
    solvent_cutoff: float | None = opt(
        None,
        help="Density below which a voxel is solvent, e/A^3 (default: calibrated to the "
        "solvent fraction of gemmi's geometric mask)",
    )
    solvent_taper_width: float = opt(
        0.10, help="Width of the solvent mask's transition, e/A^3, for an explicit cutoff"
    )
    exclude_free_reflections: bool = opt(
        False, help="Drop the R-free test set from the Bragg target"
    )
    free_flag_column: str | None = opt(
        None, help="R-free flag column in the Bragg MTZ (default: its sole integer column)"
    )
    test_set_value: int = opt(
        1, help="Flag value marking the test set: 1 (Phenix, default) or 0 (CCP4)"
    )

    def __post_init__(self):
        _check_resolution(self.resolution)
        # A NaN weight would otherwise slip past the required-target check, which
        # compares it against 0 and 1, and fail only once the loss is built.
        if not (_is_finite_number(self.bragg_weight) and 0.0 <= self.bragg_weight <= 1.0):
            raise ValueError(
                f"bragg_weight must lie in [0, 1] to be a convex mixture; got {self.bragg_weight}."
            )


@dataclass(frozen=True)
class BondGeometryOptions:
    """Options for :class:`~sampleworks.core.losses.geometry.BondGeometryLoss`."""

    bond_tolerance: float = opt(
        0.2, help="Bond-length deviation from ideal, in Angstroms, that costs nothing"
    )
    clash_padding: float = opt(
        0.4,
        help="Angstroms added to the sum of covalent radii below which non-bonded atoms clash",
    )
    bond_power: int = opt(2, help="Exponent on the bond-length hinge", choices=(1, 2))

    def __post_init__(self):
        if (
            not isinstance(self.bond_power, int)
            or isinstance(self.bond_power, bool)
            or self.bond_power not in (1, 2)
        ):
            raise ValueError(f"bond_power must be 1 or 2; got {self.bond_power!r}.")
        for name in ("bond_tolerance", "clash_padding"):
            value = getattr(self, name)
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not (is_number and math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a finite, non-negative distance; got {value!r}.")


@dataclass(frozen=True)
class CCDBoundsOptions:
    """Options for the CCD bound-violation penalty.

    See :class:`~sampleworks.core.losses.ccd_bounds.CCDBoundsLossFunction`. Defaults are
    Boltz-2's ``PoseBustersPotential`` buffers.
    """

    bond_buffer: float = opt(0.125, help="Relative widening of CCD bond-length bounds")
    angle_buffer: float = opt(0.125, help="Relative widening of CCD 1-3 distance bounds")
    clash_buffer: float = opt(
        0.10, help="Relative lowering of the lower bound of other intra-residue pairs"
    )


@dataclass(frozen=True)
class MolProbityOptions:
    """Options for the soft MolProbity score.

    See :class:`~sampleworks.core.losses.molprobity.MolProbityLossFunction`.
    """

    outlier_softness: float = opt(
        0.5,
        help="Width, in natural-log units of the contour value, of the soft rotamer and "
        "Ramachandran outlier indicators",
    )
    clash_chunk_size: int = opt(
        2048, help="Rows of the pairwise-distance matrix searched for clashes at a time"
    )
    skip_polar_pairs: bool = opt(
        False, help="Leave N/O pairs (hydrogen bonds, without hydrogens) out of the clashscore"
    )


@dataclass(frozen=True)
class DCAContactsOptions:
    """Options for the DCA / coevolutionary pairwise contact-restraint loss.

    See :class:`~sampleworks.core.losses.dca_contacts.DCAContactsLossFunction`.
    """

    contacts_path: str | None = opt(
        None,
        help="Path to JSON file containing attractive and repulsive DCA residue pairs",
        path=True,
    )
    attractive_weight: float = opt(1.0, help="Global multiplier on attractive contact penalties")
    repulsive_weight: float = opt(0.5, help="Global multiplier on repulsive contact penalties")
    loss_power: int = opt(
        2, help="Exponent on flat-bottom distance violation (1 or 2)", choices=(1, 2)
    )
    stop_progress: float = opt(
        1.0,
        help="Guided-step progress (in (0, 1]) by which DCA contact guidance anneals off to 0 "
        "(1.0 keeps full weight to the end; e.g. 0.80 ramps linearly down over [0.65, 0.80])",
    )

    def __post_init__(self):
        if (
            not isinstance(self.loss_power, int)
            or isinstance(self.loss_power, bool)
            or self.loss_power not in (1, 2)
        ):
            raise ValueError(f"loss_power must be 1 or 2; got {self.loss_power!r}.")
        for name in ("attractive_weight", "repulsive_weight"):
            value = getattr(self, name)
            if not (_is_finite_number(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and non-negative; got {value!r}.")
        if not (_is_finite_number(self.stop_progress) and 0.0 < self.stop_progress <= 1.0):
            raise ValueError(f"stop_progress must be in (0, 1]; got {self.stop_progress!r}.")


@dataclass(frozen=True)
class EnsembleContactsOptions:
    """Options for the ensemble-coupled flat-bottom distance-restraint loss.

    See :class:`~sampleworks.core.losses.ensemble_contacts.EnsembleContactsLossFunction`.
    """

    restraints_path: str | None = opt(
        None,
        help="Path to JSON file listing flat-bottom upper-bound residue-pair restraints",
        path=True,
    )
    reduction: str = opt(
        "r6",
        help="How each restraint's per-member distances collapse to one distance: 'r6' is "
        "the NMR ensemble average and lets different members satisfy different restraints, "
        "'kth' holds min-satisfying-members members to each restraint, 'mean' scores every "
        "member separately and so asks all of them to satisfy everything",
        choices=("r6", "kth", "mean"),
    )
    min_satisfying_members: int = opt(
        1, help="Members that must satisfy each restraint under the 'kth' reduction"
    )
    lower_bound: float = opt(
        0.0, help="Single steric floor applied to every restraint, in Angstrom (0 disables)"
    )
    loss_power: int = opt(
        2, help="Exponent on flat-bottom distance violation (1 or 2)", choices=(1, 2)
    )
    stop_progress: float = opt(
        1.0,
        help="Guided-step progress (in (0, 1]) by which the restraints anneal off to 0 "
        "(1.0 keeps full weight to the end)",
    )

    def __post_init__(self):
        if self.reduction not in ("r6", "kth", "mean"):
            raise ValueError(f"reduction must be 'r6', 'kth' or 'mean'; got {self.reduction!r}.")
        if (
            not isinstance(self.loss_power, int)
            or isinstance(self.loss_power, bool)
            or self.loss_power not in (1, 2)
        ):
            raise ValueError(f"loss_power must be 1 or 2; got {self.loss_power!r}.")
        if (
            not isinstance(self.min_satisfying_members, int)
            or isinstance(self.min_satisfying_members, bool)
            or self.min_satisfying_members < 1
        ):
            raise ValueError(
                "min_satisfying_members must be an integer of at least 1; "
                f"got {self.min_satisfying_members!r}."
            )
        if not (_is_finite_number(self.lower_bound) and self.lower_bound >= 0.0):
            raise ValueError(
                f"lower_bound must be finite and non-negative; got {self.lower_bound!r}."
            )
        if not (_is_finite_number(self.stop_progress) and 0.0 < self.stop_progress <= 1.0):
            raise ValueError(f"stop_progress must be in (0, 1]; got {self.stop_progress!r}.")


def option_type(options_cls: type, name: str) -> Any:
    """Return the declared type of one option, with ``None`` stripped from unions.

    ``str | None`` is reported as ``str``: optionality is expressed by the default,
    while consumers (argparse, config coercion) need the underlying value type.
    Non-union hints are returned whole, so ``list[str]`` stays ``list[str]`` rather
    than collapsing to its element type.

    Parameters
    ----------
    options_cls
        A loss's option dataclass.
    name
        Option name.

    Returns
    -------
    Any
        The option's value type, e.g. ``float``, ``bool``, ``list[str]``.
    """
    hint = typing.get_type_hints(options_cls)[name]
    if typing.get_origin(hint) not in (types.UnionType, typing.Union):
        return hint

    args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
    return args[0] if len(args) == 1 else hint


def path_option_names(options_cls: type) -> tuple[str, ...]:
    """Return the options of ``options_cls`` that hold filesystem paths.

    Parameters
    ----------
    options_cls
        A loss's option dataclass.

    Returns
    -------
    tuple[str, ...]
        Names of options declared with ``path=True``.
    """
    return tuple(f.name for f in dataclasses.fields(options_cls) if f.metadata.get("path"))
