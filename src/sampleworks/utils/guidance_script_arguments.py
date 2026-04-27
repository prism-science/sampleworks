from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import typing
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

from sampleworks.core.losses.config import LOSS_OPTIONS_KEY, LossConfig
from sampleworks.core.losses.options import option_type
from sampleworks.core.losses.registry import get_loss_spec, loss_type_names
from sampleworks.eval.occupancy_utils import parse_altloc_occupancies
from sampleworks.utils.guidance_constants import GuidanceType, Losses, StructurePredictor
from sampleworks.utils.sequence import resolve_sequence_arg


# Loss used when a run does not say which one it wants. Keeps every command
# line written before losses were selectable working unchanged.
DEFAULT_LOSS_TYPE = Losses.REAL_SPACE_DENSITY

# Namespace prefix for generated loss-option flags, so they cannot collide with
# a model or guidance argument of the same name.
_LOSS_OPTION_PREFIX = "loss_option_"

# Baked-in checkpoint paths (Docker image), ACTL shared-storage paths, and
# legacy fallbacks. Environment variables win when present.
_CHECKPOINT_ENV_VARS = {
    "boltz1": "BOLTZ1_CHECKPOINT",
    "boltz2": "BOLTZ2_CHECKPOINT",
    "rf3": "RF3_CHECKPOINT",
    "protenix": "PROTENIX_CHECKPOINT",
    "bioemu2": "BIOEMU2_CHECKPOINT",
}

_CHECKPOINT_CANDIDATES = {
    "boltz1": [
        "/checkpoints/boltz1_conf.ckpt",
        "/mnt/diffuse-shared/raw/checkpoints/boltz1_conf.ckpt",
        "~/.boltz/boltz1_conf.ckpt",
    ],
    "boltz2": [
        "/checkpoints/boltz2_conf.ckpt",
        "/mnt/diffuse-shared/raw/checkpoints/boltz2_conf.ckpt",
        "~/.boltz/boltz2_conf.ckpt",
    ],
    "rf3": [
        "/checkpoints/rf3_foundry_01_24_latest.ckpt",
        "/mnt/diffuse-shared/raw/checkpoints/rf3_foundry_01_24_latest.ckpt",
        "~/.foundry/checkpoints/rf3_foundry_01_24_latest.ckpt",
    ],
    "protenix": [
        "/checkpoints/protenix_base_default_v0.5.0.pt",
        "/mnt/diffuse-shared/raw/checkpoints/protenix_base_default_v0.5.0.pt",
        ".pixi/envs/protenix-dev/lib/python3.12/site-packages/release_data/checkpoint/protenix_base_default_v0.5.0.pt",
    ],
    "bioemu2": [
        "/checkpoints/bioemu2-preview/checkpoint.ckpt",
        "/mnt/diffuse-shared/raw/checkpoints/bioemu2-preview/checkpoint.ckpt",
    ],
}

# Files a checkpoint needs in its own directory; a candidate without them is skipped.
_CHECKPOINT_SIDECARS = {"bioemu2": ("config.yaml",)}


def _resolve_checkpoint(model_key: str) -> str:
    """Return the first checkpoint path that exists on disk for *model_key*.

    Model-specific environment variables from :data:`_CHECKPOINT_ENV_VARS` win
    when set. Otherwise, candidates from :data:`_CHECKPOINT_CANDIDATES` are
    tried in order, starting with baked-in ``/checkpoints/`` paths and then
    ACTL shared-storage and legacy development locations. A candidate counts only
    if the files in :data:`_CHECKPOINT_SIDECARS` sit beside it.

    Parameters
    ----------
    model_key : str
        Model name, e.g. ``"boltz2"`` or ``"bioemu2"``.

    Returns
    -------
    str
        Path to the checkpoint.

    Raises
    ------
    ValueError
        If the model has no candidates or none of them exists with its sidecar files.
    """
    env_var = _CHECKPOINT_ENV_VARS.get(model_key)
    candidates = []
    if env_var and os.environ.get(env_var):
        candidates.append(os.environ[env_var])
    candidates.extend(_CHECKPOINT_CANDIDATES.get(model_key, []))
    if not candidates:
        raise ValueError(
            f"Running guidance requires a model checkpoint for '{model_key}'. "
            f"Provide --model-checkpoint or bake checkpoints into /checkpoints/."
        )
    sidecars = _CHECKPOINT_SIDECARS.get(model_key, ())
    for candidate in candidates:
        resolved = Path(candidate).expanduser()
        if resolved.exists() and all(resolved.with_name(name).exists() for name in sidecars):
            return str(resolved)

    beside = f" with {', '.join(sidecars)} beside it" if sidecars else ""
    env_hint = _CHECKPOINT_ENV_VARS.get(model_key, "a checkpoint env var")
    raise ValueError(
        f"Model checkpoint for '{model_key}'{beside} was not found. Checked: {candidates}. "
        f"Provide --model-checkpoint or set {env_hint}."
    )


# ---------------------------------------------------------------------------
# Container-to-host path remapping (for job_metadata.json serialization)
# ---------------------------------------------------------------------------

_ENV_VAR_MAPPINGS = [
    # Order matters: most-specific container prefix first.
    ("SAMPLEWORKS_HOST_INPUT_DIR", "/data/inputs"),
    ("SAMPLEWORKS_HOST_RESULTS_DIR", "/data/results"),
    ("SAMPLEWORKS_HOST_DIR", "/data"),
]


def _remap_container_path(path_str: str) -> str:
    """Remap a container-internal path to its host equivalent.

    Uses environment variables to determine the mapping:

    * ``SAMPLEWORKS_HOST_INPUT_DIR``    replaces ``/data/inputs``
    * ``SAMPLEWORKS_HOST_RESULTS_DIR`` replaces ``/data/results``
    * ``SAMPLEWORKS_HOST_DIR``         replaces ``/data``  (fallback for single-mount setups)

    When none of these env vars are set, the path is returned unchanged.
    Paths that don't match any known container prefix (e.g. ``/checkpoints/``)
    are also returned unchanged.
    """
    env_pairs: list[tuple[str, str]] = []
    for env_var, container_prefix in _ENV_VAR_MAPPINGS:
        host_dir = os.environ.get(env_var)
        if host_dir is not None and host_dir.strip():
            host_dir = host_dir.strip()
            normalized_host = "/" if host_dir == "/" else host_dir.rstrip("/")
            env_pairs.append((container_prefix.rstrip("/"), normalized_host))

    for container_prefix, host_prefix in env_pairs:
        if path_str == container_prefix or path_str.startswith(container_prefix + "/"):
            result = host_prefix + path_str[len(container_prefix) :]
            return result[1:] if result.startswith("//") else result

    return path_str


def get_checkpoint(args: argparse.Namespace) -> str | None:
    """Resolve a model checkpoint path from an argparse namespace.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments from a parser that registers ``--model-checkpoint``.

    Returns
    -------
    str or None
        The checkpoint path, or ``None`` when it was left unset or blank.
    """
    value = args.model_checkpoint
    if value is not None and str(value).strip() != "":
        return str(value)

    return None


def validate_model_checkpoint(
    model: str | StructurePredictor,
    checkpoint: str | Path | None,
) -> str:
    """Validate and normalize the checkpoint path for ``model``.

    When *checkpoint* is ``None`` (no ``--model-checkpoint`` provided), the
    function auto-resolves by checking baked-in Docker paths first
    (``/checkpoints/``) and then legacy development paths.

    Returns
    -------
    str
        Absolute checkpoint path.

    Raises
    ------
    ValueError
        If checkpoint points to a directory.
    FileNotFoundError
        If checkpoint does not exist on disk.
    """
    # Auto-resolve when no explicit checkpoint was provided
    if checkpoint is None or str(checkpoint).strip() == "":
        model_key = str(model).lower().replace("structurepredictor.", "")
        resolved = _resolve_checkpoint(model_key)
        if not resolved:
            raise ValueError(
                f"Missing checkpoint for model '{model}'. "
                f"Provide --model-checkpoint or bake checkpoints into /checkpoints/."
            )
        checkpoint = resolved

    checkpoint_path = Path(str(checkpoint)).expanduser().resolve()

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint for model '{model}' does not exist: {checkpoint_path}. "
            f"Provide a valid path via --model-checkpoint."
        )

    if not checkpoint_path.is_file():
        raise ValueError(f"Checkpoint for model '{model}' must be a file, got: {checkpoint_path}")

    return str(checkpoint_path)


# Inference-time latent optimization (IT-opt) tunables. Named once here so that from_cli()
# and populate_config_for_guidance_type(), the two independent paths that copy CLI values onto
# a config, cannot drift apart as flags are added.
_LATENT_OPT_ATTRS = (
    "which_latent",
    "learning_rate",
    "outer_steps",
    "anchor_weight",
    "max_grad_norm",
)

# Attributes set dynamically by add_*_args helpers that should be copied
# from a parsed argparse.Namespace onto a GuidanceConfig instance.
_DYNAMIC_ATTRS = [
    # pure guidance
    "step_scaler_type",
    # fk steering
    "num_particles",
    "fk_resampling_interval",
    "fk_lambda",
    "num_gd_steps",
    "guidance_weight",
    "guidance_interval",
    # latent optimization (IT-opt) -- must be listed here or from_cli() drops the parsed
    # values and _run_guidance() always sees the defaults (flags = no-ops).
    *_LATENT_OPT_ATTRS,
    # model-specific
    "model_checkpoint",
    "method",
    "msa_path",
    "disable_chiral_features",
    "track_chiral_features",
    "protpardelle_config_path",
    "bioemu2_mode",
    "bioemu2_no_msa_server",
    # generic (overridable)
    "ensemble_size",
    "recycling_steps",
    "num_diffusion_steps",
]


@dataclass
class GuidanceConfig:
    """
    Class to hold guidance config arguments, compatible with argparse, but which
    also can do some basic validation.
    """

    # add basic arguments by default.
    protein: str
    structure: Path | str  # actually a path to a structure file
    density: Path | str | None
    model_name: str | StructurePredictor
    guidance_type: str | GuidanceType
    log_path: str
    output_dir: str = "output"
    # Reverse-time fractions in [0, 1], not step counts: a step number only means something
    # relative to a model's num_diffusion_steps, which differs per model (see #246).
    partial_diffusion_start: float = 0.0
    loss_order: int = 2
    resolution: float | None = None
    device: str = ""
    gradient_normalization: bool = False
    em: bool = False
    guidance_start: float = 0.0
    augmentation: bool = False
    align_to_input: bool = False
    alignment_reverse_diffusion: bool | None = None
    recycling_steps: int | None = None
    num_diffusion_steps: int = 200
    # Losses this run scores against, as the {loss: {weight, loss_options}}
    # mapping of issue #358. Kept as plain primitives, not a LossConfig: these
    # configs are pickled into job queues and read back by workers that may be
    # running a different sampleworks build. Left empty, __post_init__ fills it
    # in from the density fields below, which is how grid search builds configs.
    loss_config: dict[str, Any] = field(default_factory=dict)
    sequence: str | None = None
    deposit_cif: Path | str | None = None
    # Altloc label to its occupancy in the experimental data, recorded for evaluation.
    altloc_occupancies: dict[str, float] | None = None
    # Seed of every global random number generator. Left as None, the run picks one and
    # records it here, so the trial can be repeated.
    seed: int | None = None

    # DO NOT remove the **kwargs, it is for compatibility with argparse.
    def add_argument(self, name: str, default: Any = None, **kwargs):
        """Add an argument to the guidance config, in a form compatible with argparse"""
        setattr(self, name.lstrip("-").replace("-", "_"), default)

    @classmethod
    def from_cli(
        cls,
        argv: list[str] | None = None,
        model_name: str | None = None,
        guidance_type: str | None = None,
    ) -> GuidanceConfig:
        """Parse CLI arguments and return a fully populated GuidanceConfig.

        When *model_name* and *guidance_type* are provided (e.g. from legacy
        scripts), they are used directly and ``--model`` / ``--guidance-type``
        are not required on the command line.  Otherwise they are parsed as
        required CLI arguments.
        """
        model_choices = [m.value for m in StructurePredictor]
        guidance_choices = [g.value for g in GuidanceType]
        model_preset = model_name is not None
        guidance_preset = guidance_type is not None

        if model_preset and model_name not in model_choices:
            raise ValueError(f"Unknown model type: {model_name}")
        if guidance_preset and guidance_type not in guidance_choices:
            raise ValueError(f"Unknown guidance type: {guidance_type}")

        # -- first pass: resolve model, guidance_type, and the loss selection --
        # The loss decides which option flags exist, so it has to be known before
        # the real parser is built, exactly like the model and the guidance type.
        pre = argparse.ArgumentParser(add_help=False)
        if not model_preset:
            pre.add_argument(
                "--model",
                dest="model_name",
                type=str,
                required=True,
                choices=model_choices,
                help="Structure prediction model",
            )
        if not guidance_preset:
            pre.add_argument(
                "--guidance-type",
                type=str,
                required=True,
                choices=guidance_choices,
                help="Guidance method",
            )
        add_loss_selection_args(pre)
        pre_args, _ = pre.parse_known_args(argv)
        model_name = model_name or pre_args.model_name
        guidance_type = guidance_type or pre_args.guidance_type

        if model_name is None or guidance_type is None:
            raise RuntimeError("CLI parsing did not resolve a model name and guidance type")

        # -- full parser -----------------------------------------------------
        parser = argparse.ArgumentParser(
            description=f"Run {guidance_type} guidance with {model_name}",
        )
        parser.add_argument(
            "--model",
            dest="model_name",
            type=str,
            default=model_name,
            choices=model_choices,
            help=argparse.SUPPRESS if model_preset else "Structure prediction model",
        )
        parser.add_argument(
            "--guidance-type",
            type=str,
            default=guidance_type,
            choices=guidance_choices,
            help=argparse.SUPPRESS if guidance_preset else "Guidance method",
        )
        parser.add_argument(
            "--protein",
            type=str,
            required=True,
            help="Protein identifier (must match naming used in grid search / evaluation)",
        )
        add_generic_args(parser)
        add_loss_selection_args(parser)
        # A configuration file names its own losses, so the per-option flags of a
        # single loss would be ambiguous next to it: registering none of them
        # keeps --help honest about what this invocation accepts.
        if pre_args.loss_config is None:
            add_loss_args(parser, pre_args.loss_type)
        _MODEL_ARG_ADDERS[model_name](parser)
        _GUIDANCE_ARG_ADDERS[guidance_type](parser)

        args = parser.parse_args(argv)
        loss_config = cls._loss_config_from_args(parser, args, argv)

        if model_preset and args.model_name != model_name:
            parser.error(
                f"This script is fixed to --model {model_name}."
                f" Use sampleworks-guidance for other models."
            )
        if guidance_preset and args.guidance_type != guidance_type:
            parser.error(
                f"This script is fixed to --guidance-type {guidance_type}."
                f" Use sampleworks-guidance for other guidance types."
            )
        try:
            altloc_occupancies = (
                None
                if args.altloc_occupancies is None
                else parse_altloc_occupancies(args.altloc_occupancies)
            )
        except ValueError as err:
            parser.error(str(err))

        config = cls(
            protein=args.protein,
            structure=args.structure,
            density=None,  # mirrored from the loss configuration in __post_init__
            model_name=model_name,
            guidance_type=guidance_type,
            log_path=args.log_path,
            output_dir=args.output_dir,
            partial_diffusion_start=args.partial_diffusion_start,
            device=args.device,
            gradient_normalization=args.gradient_normalization,
            guidance_start=args.guidance_start,
            augmentation=args.augmentation,
            align_to_input=args.align_to_input,
            alignment_reverse_diffusion=args.alignment_reverse_diffusion,
            loss_config=loss_config.to_mapping(),
            sequence=resolve_sequence_arg(args.sequence),
            deposit_cif=args.deposit_cif,
            altloc_occupancies=altloc_occupancies,
            seed=args.seed,
        )

        # __post_init__ already set defaults for model/guidance-specific
        # attrs; override with any explicit CLI values.
        for attr in _DYNAMIC_ATTRS:
            val = getattr(args, attr, None)
            if val is not None:
                setattr(config, attr, val)

        return config

    @staticmethod
    def _loss_config_from_args(
        parser: argparse.ArgumentParser, args: argparse.Namespace, argv: list[str] | None
    ) -> LossConfig:
        """Resolve the run's losses from either CLI surface.

        Parameters
        ----------
        parser : argparse.ArgumentParser
            Parser to report user errors through, so they read as usage errors.
        args : argparse.Namespace
            Parsed arguments.
        argv : list[str] or None
            The arguments ``args`` was parsed from; ``None`` means ``sys.argv[1:]``.

        Returns
        -------
        LossConfig
            The losses this run scores against.
        """
        config = loss_config_from_args(parser, args, argv).with_effective_options()

        # Report a missing input as a usage error now, rather than after a model
        # has been loaded. The loss builders check this too.
        missing = config.missing_required_options()
        if missing:
            parser.error(
                "; ".join(
                    f"the {loss} loss requires "
                    + ", ".join("--" + option.replace("_", "-") for option in options)
                    for loss, options in missing.items()
                )
            )

        return config

    def __post_init__(self):
        """Set up guidance config for a given model and guidance type"""
        self._validate_step_fractions()

        try:
            _GUIDANCE_ARG_ADDERS[self.guidance_type](self)
        except KeyError:
            raise ValueError(f"Unknown guidance type: {self.guidance_type}")

        try:
            _MODEL_ARG_ADDERS[self.model_name](self)
        except KeyError:
            raise ValueError(f"Unknown model type: {self.model_name}")

        self._reconcile_loss_config()

    def _validate_step_fractions(self):
        """Reject out-of-range ``partial_diffusion_start`` / ``guidance_start``.

        Both are reverse-time fractions of the diffusion schedule, converted to a step
        index downstream as ``int(fraction * num_steps)``. This is the single
        construction chokepoint (``from_cli``, grid-search ``build_args_for_process_pool``,
        and direct construction all reach it), so catching bad values here stops them
        before a job is pickled into the queue (#411).

        ``partial_diffusion_start`` is bounded on ``[0, 1)``: ``1.0`` maps to the final
        step, leaving an empty ``range(num_steps, num_steps)`` sampling loop. ``guidance_start``
        is bounded on ``[0, 1]``: ``1.0`` simply means guidance is never applied. ``0.0`` is
        the default for both (full diffusion / guide from the first step).

        Raises
        ------
        ValueError
            If either fraction falls outside its allowed range.
        """
        if not 0.0 <= self.partial_diffusion_start < 1.0:
            raise ValueError(
                "partial_diffusion_start must be a reverse-time fraction in [0, 1), "
                f"got {self.partial_diffusion_start}. It is a fraction of the diffusion "
                "schedule, not a step count (see #246)."
            )
        if not 0.0 <= self.guidance_start <= 1.0:
            raise ValueError(
                "guidance_start must be a reverse-time fraction in [0, 1], "
                f"got {self.guidance_start}. It is a fraction of the diffusion schedule, "
                "not a step count (see #246)."
            )

    def _reconcile_loss_config(self):
        """Keep ``loss_config`` and the flat density fields agreeing with each other.

        The density loss's options predate the loss configuration and are still
        the shape grid search builds configs in, ``job_metadata.json`` records, and
        the evaluation scripts read back. So the two representations are kept in
        sync in one place, in whichever direction has the information: a config
        built without ``loss_config`` (grid search) derives it
        from the flat fields, and one built with it mirrors the density options
        back out.
        """
        if not self.loss_config:
            options = {
                "density": None if self.density is None else str(self.density),
                "resolution": self.resolution,
                "loss_order": self.loss_order,
                "em": self.em,
            }
            self.loss_config = LossConfig.single(
                DEFAULT_LOSS_TYPE,
                **{name: value for name, value in options.items() if value is not None},
            ).to_mapping()
            return

        density_options = self.loss_config.get(DEFAULT_LOSS_TYPE.value, {}).get(
            LOSS_OPTIONS_KEY, {}
        )
        self.density = density_options.get("density")
        self.resolution = density_options.get("resolution")
        self.loss_order = density_options.get("loss_order", 2)
        self.em = density_options.get("em", False)

    @property
    def loss_type(self) -> str:
        """Comma-separated names of the losses this run scores against."""
        return ",".join(self.loss_config)

    def resolved_loss_config(self) -> LossConfig:
        """Return this run's losses as a validated :class:`LossConfig`.

        Returns
        -------
        LossConfig
            Parsed from the stored mapping.
        """
        return LossConfig.from_mapping(self.loss_config)

    def populate_config_for_guidance_type(self, job: JobConfig, args: argparse.Namespace):
        """Apply per-job grid-search values onto this guidance configuration."""
        checkpoint = get_checkpoint(args)
        if checkpoint is not None:
            self.model_checkpoint = checkpoint
        elif not getattr(self, "model_checkpoint", None):
            # Auto-resolve from baked-in /checkpoints/ or legacy fallback paths
            model_key = str(self.model_name).lower().replace("structurepredictor.", "")
            self.model_checkpoint = _resolve_checkpoint(model_key)

        if job.model_name == StructurePredictor.BOLTZ_2 and job.method:
            self.method = job.method

        if job.model_name == StructurePredictor.RF3:
            self.disable_chiral_features = args.disable_chiral_features
            self.track_chiral_features = args.track_chiral_features

        if job.model_name == StructurePredictor.BIOEMU2:
            self.bioemu2_mode = getattr(args, "bioemu2_mode", "equilibrium")
            self.bioemu2_no_msa_server = getattr(args, "bioemu2_no_msa_server", False)

        if job.scaler == GuidanceType.FK_STEERING:
            self.guidance_weight = job.gradient_weight
            self.num_gd_steps = job.gd_steps
            self.num_particles = args.num_particles
            self.fk_lambda = args.fk_lambda
            self.fk_resampling_interval = args.fk_resampling_interval
            self.ensemble_size = job.ensemble_size
        elif job.scaler == GuidanceType.LATENT_OPT:
            for attr in _LATENT_OPT_ATTRS:
                setattr(self, attr, getattr(args, attr))
            self.ensemble_size = job.ensemble_size
        else:
            self.guidance_weight = job.gradient_weight
            self.step_scaler_type = args.step_scaler_type
            self.ensemble_size = job.ensemble_size

    def as_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of the guidance config, converting Path to strings.

        When host-path env vars are set, container-internal paths are remapped
        to their host equivalents so that
        ``job_metadata.json`` is reproducible outside the container.

        ``loss_config`` is emitted as a JSON string rather than a nested
        mapping: this dictionary is also written into the output CIF as the
        ``sampleworks`` category, where a nested value would be read as a column
        of rows and produce a broken category. ``altloc_occupancies`` is a JSON
        string for the same reason.
        """
        output = self.__dict__.copy()
        output["density"] = (
            None if self.density is None else _remap_container_path(str(self.density))
        )
        output["structure"] = _remap_container_path(str(self.structure))
        output["deposit_cif"] = (
            None if self.deposit_cif is None else _remap_container_path(str(self.deposit_cif))
        )
        output["output_dir"] = _remap_container_path(str(self.output_dir))
        output["log_path"] = _remap_container_path(str(self.log_path))
        output["loss_type"] = self.loss_type
        output["loss_config"] = json.dumps(
            self.resolved_loss_config().remapped_paths(_remap_container_path)
        )
        output["altloc_occupancies"] = (
            None if self.altloc_occupancies is None else json.dumps(self.altloc_occupancies)
        )
        return output

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state, migrating pickles that name the model ``model``.

        Job queues are pickled by whichever build submitted them and unpickled by
        the worker. Pickles from older builds are not necessarily migrated, so
        resubmit those jobs.
        """
        migrated = state.copy()
        if "model" in migrated:
            migrated.setdefault("model_name", migrated.pop("model"))
        self.__dict__.update(migrated)


def add_loss_selection_args(parser: argparse.ArgumentParser):
    """Add the two ways of choosing losses: one by name, or several from a file.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add ``--loss-type`` and ``--loss-config`` to.
    """
    parser.add_argument(
        "--loss-type",
        type=str,
        default=DEFAULT_LOSS_TYPE.value,
        choices=loss_type_names(),
        help=f"Loss to guide with (default: {DEFAULT_LOSS_TYPE.value}). Its options are "
        "listed below. Use --loss-config to combine several losses.",
    )
    parser.add_argument(
        "--loss-config",
        type=str,
        default=None,
        help="Loss configuration file (.yaml/.json/.toml) mapping each loss to its "
        "weight and loss_options. Takes the place of --loss-type and the "
        "per-loss flags, and is the only way to combine losses.",
    )


def loss_config_from_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace, argv: list[str] | None
) -> LossConfig:
    """Build the losses a command line selected, from ``--loss-type`` or ``--loss-config``.

    Only what was given is recorded: defaults are not materialized and required
    options are not checked, so a grid search can still fill in per-protein data.
    Path options that were given must name existing files.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to report user errors through, so they read as usage errors.
    args : argparse.Namespace
        Arguments parsed by a parser carrying :func:`add_loss_selection_args`.
    argv : list[str] or None
        The arguments ``args`` was parsed from; ``None`` means ``sys.argv[1:]``.

    Returns
    -------
    LossConfig
        The selected losses and the options given for them.
    """
    # The --loss-config file names its own losses; taking a --loss-type alongside it would
    # mean silently ignoring one of the two. --loss-type always has a default,
    # so "was it passed" has to be answered from the command line itself.
    given = argv if argv is not None else sys.argv[1:]
    if args.loss_config is not None and any(
        token.split("=", 1)[0] == "--loss-type" for token in given
    ):
        parser.error(
            "--loss-type and --loss-config are alternatives: the configuration "
            "file already names the losses it configures."
        )

    if args.loss_config is None:
        try:
            config = LossConfig.single(args.loss_type, **loss_options_from_args(args))
        except ValueError as error:
            parser.error(str(error))
    else:
        try:
            config = LossConfig.from_file(args.loss_config)
        except (OSError, ValueError) as error:
            parser.error(f"--loss-config {args.loss_config}: {error}")

    missing_files = config.missing_input_files()
    if missing_files:
        parser.error(
            "; ".join(
                f"the {loss} loss's {option} file does not exist: {path}"
                for loss, files in missing_files.items()
                for option, path in files.items()
            )
        )
    return config


def add_loss_args(parser: argparse.ArgumentParser, loss: Losses | str):
    """Add the CLI flags for one loss's options, derived from its option schema.

    Only the selected loss's flags are registered, so a flag belonging to a
    different loss is rejected by argparse rather than silently ignored. Every
    flag defaults to None here: the option schema owns the real defaults, and
    "not passed" has to stay distinguishable from "passed the default" so a
    configuration file can be layered underneath.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to add the loss's flags to.
    loss : Losses | str
        The selected loss type.
    """
    spec = get_loss_spec(loss)
    group = parser.add_argument_group(f"{spec.name.value} loss options", spec.description)

    for option in dataclasses.fields(spec.options_cls):
        value_type = option_type(spec.options_cls, option.name)
        metadata = option.metadata
        help_text = metadata["help"]
        if option.default is not None:
            help_text = f"{help_text} (default: {option.default})"

        kwargs: dict[str, Any] = {
            "dest": f"{_LOSS_OPTION_PREFIX}{option.name}",
            "default": None,
            "help": help_text,
        }
        if value_type is bool:
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            if not metadata["choices"]:
                # Otherwise the prefixed dest becomes the metavar and --help reads
                # "--mtzfile LOSS_OPTION_MTZFILE". Options with choices are left
                # alone so argparse can show the choices in their place.
                kwargs["metavar"] = option.name.upper()
            if metadata["json_arg"]:
                kwargs["type"] = json.loads
            elif typing.get_origin(value_type) is list:
                kwargs["type"] = typing.get_args(value_type)[0]
                kwargs["nargs"] = "+"
            else:
                kwargs["type"] = value_type

        if metadata["choices"] and value_type is not bool:
            kwargs["choices"] = list(metadata["choices"])

        group.add_argument("--" + option.name.replace("_", "-"), **kwargs)


def loss_options_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Collect the loss options that were actually passed on the command line.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    dict[str, Any]
        Option name to value, omitting everything left unset.
    """
    return {
        name.removeprefix(_LOSS_OPTION_PREFIX): value
        for name, value in vars(args).items()
        if name.startswith(_LOSS_OPTION_PREFIX) and value is not None
    }


def add_generic_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments shared by all models and guidance methods."""
    parser.add_argument("--structure", type=str, required=True, help="Input structure")
    parser.add_argument(
        "--sequence",
        type=str,
        default=None,
        help="Reference sequence, e.g. the deposited PDB sequence: an amino-acid string, or a "
        "path to a .fasta/.fa/.faa/.fas file. For several protein chains give one sequence per "
        "chain, in the structure's chain order: SEQ:SEQ, or one FASTA record per chain. Ligands "
        "keep their definitions from the structure. The structure predictor receives this "
        "sequence, so unmodeled regions are generated. Defaults to the sequences stated in the "
        "structure file's entity_poly_seq category when it has unresolved residues.",
    )
    parser.add_argument(
        "--deposit-cif",
        type=str,
        default=None,
        help="mmCIF whose chain, residue and entity ids we want to use to write our output. "
        "It needs the entity, entity_poly, "
        "entity_poly_seq, struct_asym and pdbx_poly_seq_scheme categories. Defaults to the "
        "RCSB entry named by --protein.",
    )
    parser.add_argument(
        "--altloc-occupancies",
        type=str,
        default=None,
        help="Occupancy of each altloc in the experimental data, e.g. 0.25occA_0.75occB for a "
        "synthetic map made with those occupancies. Recorded as altloc_occupancies in "
        "job_metadata.json, where evaluation reads the reference occupancies from.",
    )
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. Without it, the run picks a random seed and records it in "
        "job_metadata.json. Pass a recorded seed to repeat a trial.",
    )
    parser.add_argument(
        "--log-path", type=str, default="", help="Log file path (default: output-dir/run.log)"
    )
    parser.add_argument(
        "--partial-diffusion-start",
        type=float,
        default=0.0,
        help="Reverse-time fraction in [0, 1) to start partial diffusion from "
        "(0 = full diffusion). A fraction, not a step count, so it is portable across "
        "models with different schedules.",
    )
    parser.add_argument(
        "--device", type=str, default="", help="Device, e.g. cuda:0 or cpu (default: auto-detect)"
    )
    parser.add_argument(
        "--gradient-normalization",
        action="store_true",
        help="Enable gradient normalization",
    )
    parser.add_argument(
        "--guidance-start",
        type=float,
        default=0.0,
        help="Reverse-time fraction in [0, 1] after which to start applying guidance "
        "(default: 0.0, starts immediately). A fraction, not a step count.",
    )
    parser.add_argument(
        "--augmentation",
        action="store_true",
        help="Enable data augmentation",
    )
    parser.add_argument(
        "--align-to-input",
        action="store_true",
        help="Enable alignment to input",
    )
    parser.add_argument(
        "--alignment-reverse-diffusion",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Align the noisy state to the denoised prediction during reverse "
            "diffusion (described in Boltz-1 paper). Use "
            "--no-alignment-reverse-diffusion to disable. Default: enabled for "
            "Boltz, disabled for other models."
        ),
    )
    parser.add_argument(
        "--ensemble-size",
        type=int,
        default=4,
        help="Ensemble size to generate (per particle for FK-steering)",
    )
    parser.add_argument(
        "--recycling-steps",
        type=int,
        default=None,
        help="Number of recycling steps for the model (default: model-specific)",
    )
    parser.add_argument(
        "--num-diffusion-steps",
        type=int,
        default=200,
        help="Number of diffusion denoising steps (default: 200)",
    )


######################
# Guidance type specific arguments
######################
def add_pure_guidance_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments specific to pure guidance sampling."""
    parser.add_argument(
        "--guidance-weight",
        type=float,
        default=0.1,
        help="Weight of the guidance, which is the step size of the step scaler",
    )
    parser.add_argument(
        "--step-scaler-type",
        type=str,
        default="noisespace",
        choices=["dataspace", "noisespace", "none"],
        help="Type of step scaler to use: dataspace (DataSpaceDPSScaler), noisespace "
        "(NoiseSpaceDPSScaler), or none (NoScalingScaler)",
    )


def add_fk_steering_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments specific to Feynman-Kac steering."""
    parser.add_argument(
        "--num-particles",
        type=int,
        default=3,
        help="Number of particles for FK steering",
    )
    parser.add_argument(
        "--fk-resampling-interval",
        type=int,
        default=1,
        help="How often to apply resampling",
    )
    parser.add_argument(
        "--fk-lambda",
        type=float,
        default=1.0,
        help="Weighting factor for resampling",
    )
    parser.add_argument(
        "--num-gd-steps",
        type=int,
        default=1,
        help="Number of gradient descent steps on x0",
    )
    parser.add_argument(
        "--guidance-weight",
        type=float,
        default=0.01,
        help="Weight for gradient descent guidance",
    )
    parser.add_argument(
        "--guidance-interval",
        type=int,
        default=1,
        help="How often to apply guidance",
    )


###########
# Model specific arguments
###########
def add_boltz2_specific_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments specific to Boltz2 guidance runs."""
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        default=None,
        help="Path to Boltz2 checkpoint (default: auto-resolved from /checkpoints/ or ~/.boltz/)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="X-RAY DIFFRACTION",
        help="Boltz2 sampling method",
    )


def add_protenix_specific_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments specific to Protenix guidance runs."""
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        default=None,
        help="Path to Protenix checkpoint (default: auto-resolved from /checkpoints/ or pixi env)",
    )


def add_boltz1_specific_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments specific to Boltz1 guidance runs."""
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        default=None,
        help="Path to Boltz1 checkpoint (default: auto-resolved from /checkpoints/ or ~/.boltz/)",
    )


def add_rf3_specific_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments specific to RF3 guidance runs."""
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        default=None,
        help="Path to RF3 checkpoint (default: auto-resolved from /checkpoints/ or ~/.foundry/)",
    )
    parser.add_argument(
        "--msa-path",
        type=str,
        default=None,
        help="Path to MSA file (dict, JSON, or .a3m format)",
    )
    parser.add_argument(
        "--disable-chiral-features",
        action="store_true",
        help="Disable RF3 chiral gradient feature during guidance",
    )
    parser.add_argument(
        "--track-chiral-features",
        action="store_true",
        help="Log chiral gradient statistics at each denoising step",
    )


def add_protpardelle_specific_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments specific to Protpardelle guidance runs."""
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        default=None,
        help=(
            "Path to Protpardelle checkpoint "
            "(default: auto-resolved from /checkpoints/ or pixi env)"
        ),
    )
    default_ppdl_config = files("sampleworks.data").joinpath("cc89_epoch415.yaml")
    parser.add_argument(
        "--protpardelle-config-path",
        type=str,
        default=default_ppdl_config,
        help=f"Path to the Protpardelle model config YAML "
        f"(default: bundled cc89 config at {default_ppdl_config})",
    )


def add_bioemu2_specific_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments specific to BioEmu2 guidance runs."""
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        default=None,
        help=(
            "Path to the BioEmu2 checkpoint.ckpt, with config.yaml beside it "
            "(default: $BIOEMU2_CHECKPOINT or auto-resolved from /checkpoints/)"
        ),
    )
    parser.add_argument(
        "--bioemu2-mode",
        type=str,
        default="equilibrium",
        choices=["equilibrium", "structure"],
        help="BioEmu2 sampling mode: equilibrium ensemble or single folded structure",
    )
    parser.add_argument(
        "--msa-path",
        type=str,
        default=None,
        help="A3M file, JSON {chain_id: a3m}, or none to query the ColabFold server",
    )
    parser.add_argument(
        "--bioemu2-no-msa-server",
        action="store_true",
        help="Without --msa-path, use single-sequence MSAs instead of querying ColabFold",
    )


_MODEL_ARG_ADDERS: dict[str, Any] = {
    "boltz1": add_boltz1_specific_args,
    "boltz2": add_boltz2_specific_args,
    "protenix": add_protenix_specific_args,
    "rf3": add_rf3_specific_args,
    "protpardelle": add_protpardelle_specific_args,
    "bioemu2": add_bioemu2_specific_args,
}


def add_latent_opt_args(parser: argparse.ArgumentParser | GuidanceConfig):
    """Add CLI arguments specific to inference-time latent optimization (IT-opt)."""
    parser.add_argument(
        "--which-latent",
        type=str,
        default="pair",
        choices=["single", "pair", "both"],
        help="Which trunk latent(s) to optimize: single (s), pair (z), or both",
    )
    parser.add_argument("--learning-rate", type=float, default=0.05, help="Adam learning rate")
    parser.add_argument(
        "--outer-steps",
        type=int,
        default=2,
        help="Number of optimization rounds (fresh diffusion noise per round)",
    )
    parser.add_argument(
        "--anchor-weight",
        type=float,
        default=0.0,
        help="On-manifold L2-to-baseline anchor weight for the optimized latent(s)",
    )
    parser.add_argument(
        "--max-grad-norm", type=float, default=1.0, help="Per-latent gradient-clip threshold"
    )


_GUIDANCE_ARG_ADDERS: dict[str, Any] = {
    "pure_guidance": add_pure_guidance_args,
    "fk_steering": add_fk_steering_args,
    "latent_opt": add_latent_opt_args,
}


@dataclass
class JobConfig:
    """Resolved inputs and grid-search settings for one guidance job."""

    protein: str
    structure_path: Path | str
    # {loss: {weight, loss_options}} with this protein's data filled in; see
    # GuidanceConfig.loss_config for why it is a plain mapping.
    loss_config: dict[str, Any]
    model_name: str
    scaler: str
    ensemble_size: int
    gradient_weight: float
    gd_steps: int
    method: str | None
    output_dir: str
    log_path: str
    sequence: str | None = None
    deposit_cif: Path | None = None
    altloc_occupancies: dict[str, float] | None = None


@dataclass
class JobResult:
    """Serializable status record produced after a guidance job finishes."""

    protein: str
    model_name: str
    method: str | None
    ensemble_size: int
    status: str
    exit_code: int
    runtime_seconds: float
    started_at: str
    finished_at: str
    log_path: str
    output_dir: str
    # Comma-separated loss names. Results written before losses were selectable
    # were all density runs.
    loss_type: str = DEFAULT_LOSS_TYPE.value
    altloc_occupancies: dict[str, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of the job result.

        Mirrors :py:meth:`GuidanceConfig.as_dict`: when host-path env vars are set,
        ``output_dir`` and ``log_path`` are remapped to their host equivalents so
        ``job_metadata.json`` is reproducible outside the container.

        Returns
        -------
        dict[str, Any]
            JobResult fields with ``output_dir`` and ``log_path`` remapped via
            :py:func:`_remap_container_path`.
        """
        output = self.__dict__.copy()
        output["output_dir"] = _remap_container_path(str(self.output_dir))
        output["log_path"] = _remap_container_path(str(self.log_path))
        return output

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state while migrating legacy pickles from ``model``."""
        migrated = state.copy()
        if "model" in migrated:
            migrated.setdefault("model_name", migrated.pop("model"))
        self.__dict__.update(migrated)
