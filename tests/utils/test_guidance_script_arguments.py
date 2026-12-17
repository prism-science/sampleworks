"""Tests for guidance script argument handling."""

from __future__ import annotations

import json
import pickle
from argparse import Namespace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from sampleworks.utils.guidance_constants import GuidanceType, StructurePredictor
from sampleworks.utils.guidance_script_arguments import (
    _CHECKPOINT_CANDIDATES,
    _remap_container_path,
    _resolve_checkpoint,
    get_checkpoint,
    GuidanceConfig,
    JobConfig,
    JobResult,
    resolve_sequence_arg,
    validate_model_checkpoint,
)


# ============================================================================
# resolve_sequence_arg tests
# ============================================================================


def test_resolve_sequence_arg_handles_empty_values():
    """Empty and whitespace-only values should result in a None return value."""
    assert resolve_sequence_arg(None) is None
    assert resolve_sequence_arg("") is None
    assert resolve_sequence_arg("   ") is None


def test_resolve_sequence_arg_returns_trimmed_literal_sequence():
    """Non-file values should be returned as normalized sequence strings."""
    assert resolve_sequence_arg(" ACDEFG ") == "ACDEFG"


def test_resolve_sequence_arg_accepts_literal_longer_than_filename_limit():
    """Literal sequences longer than NAME_MAX (255) must not be stat'ed as paths."""
    sequence = "ACDEFGHIKLMNPQRSTVWY" * 20
    assert resolve_sequence_arg(sequence) == sequence


def test_resolve_sequence_arg_reads_relative_fasta_from_root(tmp_path: Path):
    """Relative FASTA paths should be resolved against the supplied root."""
    fasta = tmp_path / "sequence.fasta"
    fasta.write_text("; leading comment\n>protein\nACD\n; internal comment\nEF\n")

    assert resolve_sequence_arg("sequence.fasta", tmp_path) == "ACDEF"


@pytest.mark.parametrize("second_header", ["second", "first"])
def test_resolve_sequence_arg_joins_fasta_records_per_chain(tmp_path: Path, second_header: str):
    """Each FASTA record is one protein chain, kept in file order even when headers repeat.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for the FASTA input.
    second_header : str
        Distinct or repeated header for the second record.
    """
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(f">first\nACD\n>{second_header}\nEFG\n")

    assert resolve_sequence_arg(fasta) == "ACD:EFG"


def test_resolve_sequence_arg_normalizes_multichain_literal():
    """A ``SEQ:SEQ`` literal is validated and normalized chain by chain."""
    assert resolve_sequence_arg(" acd : EFG ") == "ACD:EFG"


@pytest.mark.parametrize("sequence", ["ACD::EFG", "ACD:"])
def test_resolve_sequence_arg_rejects_empty_chain_sequence(sequence: str):
    """An empty chain between separators is an error, not a skipped chain."""
    with pytest.raises(ValueError, match="empty"):
        resolve_sequence_arg(sequence)


def test_resolve_sequence_arg_rejects_fasta_with_empty_record(tmp_path: Path):
    """A FASTA record without residues cannot stand for a protein chain."""
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text(">first\nACD\n>second\n")

    with pytest.raises(ValueError, match="non-empty record"):
        resolve_sequence_arg(fasta)


def test_resolve_sequence_arg_rejects_empty_fasta(tmp_path: Path):
    """FASTA files without sequence data should fail with a useful error."""
    fasta = tmp_path / "empty.fasta"
    fasta.write_text(">protein\n")

    with pytest.raises(ValueError, match="non-empty record"):
        resolve_sequence_arg(fasta)


# ============================================================================
# get_checkpoint tests
# ============================================================================


def test_get_checkpoint_reads_model_checkpoint():
    """get_checkpoint should return the model_checkpoint value from the namespace."""
    args = Namespace(model_checkpoint="/tmp/model.ckpt")

    assert get_checkpoint(args) == "/tmp/model.ckpt"


def test_get_checkpoint_returns_none_when_unset():
    """get_checkpoint should return None when --model-checkpoint was left unset."""
    args = Namespace(model_checkpoint=None)

    assert get_checkpoint(args) is None


def test_get_checkpoint_treats_empty_string_as_missing():
    """Empty or whitespace-only model_checkpoint should be treated as missing."""
    args = Namespace(model_checkpoint="   ")

    assert get_checkpoint(args) is None


# ============================================================================
# populate_config_for_guidance_type tests
# ============================================================================


def _grid_search_args(**overrides: Any) -> Namespace:
    """Build the grid-search namespace fields populate_config_for_guidance_type reads.

    Parameters
    ----------
    **overrides
        Fields to replace, keyed by argparse destination.

    Returns
    -------
    Namespace
        Grid-search parser defaults with ``overrides`` applied.
    """
    defaults = {
        "model_checkpoint": "",
        "disable_chiral_features": False,
        "track_chiral_features": False,
        "step_scaler_type": "noisespace",
    }
    return Namespace(**(defaults | overrides))


def _build_job(model: StructurePredictor) -> JobConfig:
    return JobConfig(
        protein="protein",
        structure_path="/tmp/structure.cif",
        loss_config={
            "real_space_density": {
                "loss_options": {"density": "/tmp/density.mrc", "resolution": 2.0}
            }
        },
        model_name=model,
        scaler=GuidanceType.PURE_GUIDANCE,
        ensemble_size=1,
        gradient_weight=0.1,
        gd_steps=1,
        method=None,
        output_dir="/tmp/output",
        log_path="/tmp/output/run.log",
    )


@patch(
    "sampleworks.utils.guidance_script_arguments._resolve_checkpoint",
    return_value="/checkpoints/mock.ckpt",
)
def test_populate_config_resolves_checkpoint_when_none_provided(_mock_resolve, model_wrapper_type):
    """populate_config_for_guidance_type should auto-resolve checkpoint if no arg exists."""
    config = GuidanceConfig(
        protein="protein",
        structure="/tmp/structure.cif",
        density="/tmp/density.mrc",
        model_name=model_wrapper_type,
        guidance_type=GuidanceType.PURE_GUIDANCE,
        log_path="/tmp/output/run.log",
    )

    config.populate_config_for_guidance_type(
        _build_job(model_wrapper_type),
        _grid_search_args(),
    )

    assert config.model_checkpoint == "/checkpoints/mock.ckpt"


def test_populate_config_uses_model_checkpoint_argument(model_wrapper_type):
    """populate_config_for_guidance_type should read the model_checkpoint arg."""
    with patch(
        "sampleworks.utils.guidance_script_arguments._resolve_checkpoint",
        return_value="/checkpoints/mock.ckpt",
    ) as mock_resolve:
        config = GuidanceConfig(
            protein="protein",
            structure="/tmp/structure.cif",
            density="/tmp/density.mrc",
            model_name=model_wrapper_type,
            guidance_type=GuidanceType.PURE_GUIDANCE,
            log_path="/tmp/output/run.log",
        )
        mock_resolve.reset_mock()

        args = _grid_search_args(model_checkpoint="/tmp/custom.ckpt")
        config.populate_config_for_guidance_type(_build_job(model_wrapper_type), args)
        mock_resolve.assert_not_called()

    assert config.model_checkpoint == "/tmp/custom.ckpt"


def test_resolve_checkpoint_skips_bioemu2_checkpoint_without_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A BioEmu2 checkpoint counts only once its config.yaml sits beside it."""
    checkpoint = tmp_path / "checkpoint.ckpt"
    checkpoint.touch()
    monkeypatch.setenv("BIOEMU2_CHECKPOINT", str(checkpoint))
    # Shared-storage candidates exist on GPU runners; only the env var is under test.
    monkeypatch.setitem(_CHECKPOINT_CANDIDATES, "bioemu2", [])

    with pytest.raises(ValueError, match="config.yaml"):
        _resolve_checkpoint("bioemu2")

    (tmp_path / "config.yaml").touch()
    assert _resolve_checkpoint("bioemu2") == str(checkpoint)


# ============================================================================
# validate_model_checkpoint tests
# ============================================================================


@patch(
    "sampleworks.utils.guidance_script_arguments._resolve_checkpoint",
    side_effect=ValueError(
        "Running guidance requires a model checkpoint for 'model'. "
        "Provide --model-checkpoint or bake checkpoints into /checkpoints/."
    ),
)
def test_validate_model_checkpoint_requires_non_empty_value(_mock_resolve, model_wrapper_type):
    """Validation should fail fast when checkpoint is missing and can't be auto-resolved."""
    with pytest.raises(ValueError, match="requires a model checkpoint"):
        validate_model_checkpoint(model_wrapper_type, "")


def test_validate_model_checkpoint_requires_existing_file(model_wrapper_type, tmp_path: Path):
    """Validation should fail for missing files."""
    missing = tmp_path / "does_not_exist.ckpt"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        validate_model_checkpoint(model_wrapper_type, str(missing))


def test_validate_model_checkpoint_rejects_directories(model_wrapper_type, tmp_path: Path):
    """Validation should reject directory paths."""
    with pytest.raises(ValueError, match="must be a file"):
        validate_model_checkpoint(model_wrapper_type, str(tmp_path))


def test_validate_model_checkpoint_returns_resolved_path(model_wrapper_type, tmp_path: Path):
    """Validation should return the resolved absolute checkpoint path."""
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_text("weights")

    validated = validate_model_checkpoint(model_wrapper_type, str(checkpoint))

    assert validated == str(checkpoint.resolve())


# ============================================================================
# _remap_container_path tests
# ============================================================================


def test_remap_noop_when_no_env_vars(monkeypatch):
    for var in (
        "SAMPLEWORKS_HOST_INPUT_DIR",
        "SAMPLEWORKS_HOST_RESULTS_DIR",
        "SAMPLEWORKS_HOST_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    assert _remap_container_path("/data/inputs/structure.cif") == "/data/inputs/structure.cif"
    assert _remap_container_path("/data/results/output") == "/data/results/output"


def test_remap_data_dir_env(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_RESULTS_DIR", raising=False)
    monkeypatch.delenv("SAMPLEWORKS_HOST_DIR", raising=False)

    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", "/mnt/nfs/proteins")
    assert _remap_container_path("/data/inputs/1abc.cif") == "/mnt/nfs/proteins/1abc.cif"
    # results path should pass through (no env var for it)
    assert _remap_container_path("/data/results/run1") == "/data/results/run1"


def test_remap_results_dir_env(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_INPUT_DIR", raising=False)
    monkeypatch.delenv("SAMPLEWORKS_HOST_DIR", raising=False)

    monkeypatch.setenv("SAMPLEWORKS_HOST_RESULTS_DIR", "/results/exp1")
    result = _remap_container_path("/data/results/protein/boltz2/run.log")
    assert result == "/results/exp1/protein/boltz2/run.log"
    # inputs path should pass through
    assert _remap_container_path("/data/inputs/1abc.cif") == "/data/inputs/1abc.cif"


def test_remap_catchall_dir_env(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_INPUT_DIR", raising=False)
    monkeypatch.delenv("SAMPLEWORKS_HOST_RESULTS_DIR", raising=False)

    monkeypatch.setenv("SAMPLEWORKS_HOST_DIR", "/mnt/storage")
    assert _remap_container_path("/data/inputs/1abc.cif") == "/mnt/storage/inputs/1abc.cif"
    assert _remap_container_path("/data/results/output") == "/mnt/storage/results/output"


def test_remap_specific_env_takes_priority_over_catchall(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_RESULTS_DIR", raising=False)
    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", "/specific/data")
    monkeypatch.setenv("SAMPLEWORKS_HOST_DIR", "/general")
    assert _remap_container_path("/data/inputs/foo.cif") == "/specific/data/foo.cif"
    # /data/results has no specific env var, so catch-all applies
    assert _remap_container_path("/data/results/bar") == "/general/results/bar"


def test_remap_leaves_checkpoint_unchanged(monkeypatch):
    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", "/host/data")
    monkeypatch.setenv("SAMPLEWORKS_HOST_RESULTS_DIR", "/host/results")
    monkeypatch.delenv("SAMPLEWORKS_HOST_DIR", raising=False)

    assert _remap_container_path("/checkpoints/boltz2.ckpt") == "/checkpoints/boltz2.ckpt"


def test_remap_trailing_slash_normalization(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_RESULTS_DIR", raising=False)
    monkeypatch.delenv("SAMPLEWORKS_HOST_DIR", raising=False)

    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", "/mnt/data/")
    assert _remap_container_path("/data/inputs/foo.cif") == "/mnt/data/foo.cif"


def test_remap_exact_prefix_match(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_RESULTS_DIR", raising=False)
    monkeypatch.delenv("SAMPLEWORKS_HOST_DIR", raising=False)

    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", "/mnt/data")
    assert _remap_container_path("/data/inputs") == "/mnt/data"


def test_remap_ignores_empty_env_var(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_RESULTS_DIR", raising=False)
    monkeypatch.delenv("SAMPLEWORKS_HOST_DIR", raising=False)
    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", "")
    assert _remap_container_path("/data/inputs/foo.cif") == "/data/inputs/foo.cif"


def test_remap_whitespace_padded_env_var(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_RESULTS_DIR", raising=False)
    monkeypatch.delenv("SAMPLEWORKS_HOST_DIR", raising=False)
    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", " /mnt/data ")
    assert _remap_container_path("/data/inputs/foo.cif") == "/mnt/data/foo.cif"


def test_remap_root_env_var(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_RESULTS_DIR", raising=False)
    monkeypatch.delenv("SAMPLEWORKS_HOST_DIR", raising=False)
    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", "/")
    assert _remap_container_path("/data/inputs/foo.cif") == "/foo.cif"
    assert _remap_container_path("/data/inputs") == "/"


# ============================================================================
# as_dict path remapping tests
# ============================================================================


def test_as_dict_remaps_all_four_path_fields(monkeypatch):
    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", "/host/data")
    monkeypatch.setenv("SAMPLEWORKS_HOST_RESULTS_DIR", "/host/results")
    monkeypatch.delenv("SAMPLEWORKS_HOST_DIR", raising=False)

    config = GuidanceConfig(
        protein="1abc",
        structure="/data/inputs/structures/1abc.cif",
        density="/data/inputs/maps/1abc.ccp4",
        model_name=StructurePredictor.BOLTZ_2,
        guidance_type=GuidanceType.PURE_GUIDANCE,
        log_path="/data/results/1abc/boltz2/run.log",
        output_dir="/data/results/1abc/boltz2",
    )
    d = config.as_dict()
    assert d["structure"] == "/host/data/structures/1abc.cif"
    assert d["density"] == "/host/data/maps/1abc.ccp4"
    assert d["output_dir"] == "/host/results/1abc/boltz2"
    assert d["log_path"] == "/host/results/1abc/boltz2/run.log"
    # Non-path fields unchanged
    assert d["protein"] == "1abc"


def test_as_dict_unchanged_when_no_env_vars(monkeypatch):
    for var in (
        "SAMPLEWORKS_HOST_INPUT_DIR",
        "SAMPLEWORKS_HOST_RESULTS_DIR",
        "SAMPLEWORKS_HOST_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    config = GuidanceConfig(
        protein="1abc",
        structure="/data/inputs/structures/1abc.cif",
        density="/data/inputs/maps/1abc.ccp4",
        model_name=StructurePredictor.BOLTZ_2,
        guidance_type=GuidanceType.PURE_GUIDANCE,
        log_path="/data/results/1abc/run.log",
        output_dir="/data/results/1abc",
    )
    d = config.as_dict()
    assert d["structure"] == "/data/inputs/structures/1abc.cif"
    assert d["density"] == "/data/inputs/maps/1abc.ccp4"
    assert d["output_dir"] == "/data/results/1abc"
    assert d["log_path"] == "/data/results/1abc/run.log"


def test_as_dict_remaps_with_catchall_host_dir(monkeypatch):
    monkeypatch.delenv("SAMPLEWORKS_HOST_INPUT_DIR", raising=False)
    monkeypatch.delenv("SAMPLEWORKS_HOST_RESULTS_DIR", raising=False)
    monkeypatch.setenv("SAMPLEWORKS_HOST_DIR", "/mnt/storage")
    config = GuidanceConfig(
        protein="1abc",
        structure="/data/inputs/structures/1abc.cif",
        density="/data/inputs/maps/1abc.ccp4",
        model_name=StructurePredictor.BOLTZ_2,
        guidance_type=GuidanceType.PURE_GUIDANCE,
        log_path="/data/results/1abc/run.log",
        output_dir="/data/results/1abc",
    )
    d = config.as_dict()
    assert d["structure"] == "/mnt/storage/inputs/structures/1abc.cif"
    assert d["density"] == "/mnt/storage/inputs/maps/1abc.ccp4"
    assert d["output_dir"] == "/mnt/storage/results/1abc"
    assert d["log_path"] == "/mnt/storage/results/1abc/run.log"
    assert d["protein"] == "1abc"


def test_guidance_config_migrates_legacy_model_pickle() -> None:
    """Old job queues restore ``model`` state as ``model_name``."""
    config = GuidanceConfig(
        protein="1abc",
        structure="structure.cif",
        density="density.ccp4",
        model_name=StructurePredictor.BOLTZ_2,
        guidance_type=GuidanceType.PURE_GUIDANCE,
        log_path="run.log",
    )
    config.__dict__["model"] = config.__dict__.pop("model_name")

    restored = pickle.loads(pickle.dumps(config))

    assert restored.model_name == StructurePredictor.BOLTZ_2
    assert "model" not in restored.__dict__
    assert "model" not in restored.as_dict()


def test_job_result_migrates_legacy_model_pickle() -> None:
    """Old result pickles restore ``model`` state as ``model_name``."""
    result = JobResult(
        protein="1abc",
        model_name="boltz2",
        method=None,
        scaler="pure_guidance",
        ensemble_size=1,
        gradient_weight=0.1,
        gd_steps=1,
        status="success",
        exit_code=0,
        runtime_seconds=1.0,
        started_at="2026-07-13T00:00:00",
        finished_at="2026-07-13T00:00:01",
        log_path="run.log",
        output_dir="output",
    )
    result.__dict__["model"] = result.__dict__.pop("model_name")

    restored = pickle.loads(pickle.dumps(result))

    assert restored.model_name == "boltz2"
    assert "model" not in restored.__dict__
    assert "model" not in restored.as_dict()


# ============================================================================
# latent-opt CLI flag plumbing (regression: flags must reach the config)
# ============================================================================


def test_deposit_cif_flag_reaches_the_config(tmp_path: Path):
    """--deposit-cif lands on the GuidanceConfig and in its metadata."""
    density = tmp_path / "d.ccp4"
    density.touch()
    argv = ["--protein", "1vme", "--structure", "s.cif", "--density", str(density)]
    argv += ["--resolution", "1.8", "--deposit-cif", "deposit.cif"]

    config = GuidanceConfig.from_cli(argv, model_name="boltz2", guidance_type="pure_guidance")

    assert config.deposit_cif == "deposit.cif"
    assert config.as_dict()["deposit_cif"] == "deposit.cif"


def _density_argv(tmp_path: Path) -> list[str]:
    density = tmp_path / "d.ccp4"
    density.touch()
    return ["--protein", "1vme", "--structure", "s.cif", "--density", str(density)]


def test_altloc_occupancies_flag_reaches_the_config(tmp_path: Path):
    """--altloc-occupancies lands on the GuidanceConfig, and as JSON text in its CIF metadata."""
    argv = _density_argv(tmp_path) + ["--resolution", "1.8"]
    argv += ["--altloc-occupancies", "0.25occA_0.75occB"]

    config = GuidanceConfig.from_cli(argv, model_name="boltz2", guidance_type="pure_guidance")

    assert config.altloc_occupancies == {"A": 0.25, "B": 0.75}
    assert json.loads(config.as_dict()["altloc_occupancies"]) == {"A": 0.25, "B": 0.75}


def test_altloc_occupancies_flag_is_optional(tmp_path: Path):
    """Without --altloc-occupancies no occupancies are recorded."""
    argv = _density_argv(tmp_path) + ["--resolution", "1.8"]

    config = GuidanceConfig.from_cli(argv, model_name="boltz2", guidance_type="pure_guidance")

    assert config.altloc_occupancies is None
    assert config.as_dict()["altloc_occupancies"] is None


def test_an_invalid_altloc_occupancies_flag_is_a_usage_error(tmp_path: Path, capsys):
    """Malformed occupancies stop the run at argument parsing, saying what is wrong."""
    argv = _density_argv(tmp_path) + ["--resolution", "1.8", "--altloc-occupancies", "A=0.5"]

    with pytest.raises(SystemExit):
        GuidanceConfig.from_cli(argv, model_name="boltz2", guidance_type="pure_guidance")

    assert "is not of the form" in capsys.readouterr().err


def test_latent_opt_cli_flags_reach_the_config(tmp_path: Path):
    """Every --guidance-type latent_opt flag must land on the GuidanceConfig.

    Regression guard: these attribute names have to be listed in
    ``_DYNAMIC_ATTRS`` or ``from_cli`` silently drops the parsed values and
    ``_run_guidance`` reads the defaults instead, making every flag a no-op.
    Passing *non-default* values here catches that.
    """
    density = tmp_path / "d.ccp4"
    density.touch()
    config = GuidanceConfig.from_cli(
        argv=[
            "--protein",
            "1vme",
            "--structure",
            "s.cif",
            "--density",
            str(density),
            "--resolution",
            "1.8",
            "--output-dir",
            "/tmp/out",
            # IT-opt flags, all set to values that differ from their defaults
            "--which-latent",
            "single",  # default "pair"
            "--learning-rate",
            "0.123",  # default 0.05
            "--outer-steps",
            "5",  # default 2
            "--anchor-weight",
            "0.7",  # default 0.0
            "--max-grad-norm",
            "2.0",  # default 1.0
        ],
        model_name="protenix",
        guidance_type="latent_opt",
    )

    assert config.which_latent == "single"
    assert config.learning_rate == pytest.approx(0.123)
    assert config.outer_steps == 5
    assert config.anchor_weight == pytest.approx(0.7)
    assert config.max_grad_norm == pytest.approx(2.0)


# Loss configuration on GuidanceConfig
# ============================================================================


def _density_config(
    density: str | None = "/data/inputs/1abc.ccp4",
    resolution: float | None = 1.8,
    loss_order: int = 2,
    em: bool = False,
    loss_config: dict | None = None,
) -> GuidanceConfig:
    """A config built the way grid search builds one: flat density fields only."""
    return GuidanceConfig(
        protein="1abc",
        structure="/data/inputs/1abc.cif",
        density=density,
        model_name=StructurePredictor.BOLTZ_2,
        guidance_type=GuidanceType.PURE_GUIDANCE,
        log_path="/data/results/run.log",
        resolution=resolution,
        loss_order=loss_order,
        em=em,
        loss_config=loss_config or {},
    )


def test_flat_density_fields_become_a_loss_configuration():
    """Grid search builds configs field by field and never sets loss_config."""
    config = _density_config(loss_order=1, em=True)

    assert config.loss_config == {
        "real_space_density": {
            "loss_options": {
                "density": "/data/inputs/1abc.ccp4",
                "resolution": 1.8,
                "loss_order": 1,
                "em": True,
            }
        }
    }


def test_a_loss_configuration_mirrors_back_onto_the_flat_density_fields():
    """The evaluation scripts read density and resolution out of job_metadata.json."""
    config = _density_config(
        density=None,
        resolution=None,
        loss_config={
            "real_space_density": {
                "loss_options": {"density": "/data/x.ccp4", "resolution": 2.4, "loss_order": 1}
            }
        },
    )

    assert (config.density, config.resolution, config.loss_order) == ("/data/x.ccp4", 2.4, 1)


def test_a_pickled_loss_configuration_survives_the_job_queue():
    """Job queues are pickled by the submitter and unpickled by the worker."""
    config = _density_config(
        density=None,
        resolution=None,
        loss_config={
            "real_space_density": {
                "weight": 0.4,
                "loss_options": {"density": "/data/inputs/1abc.ccp4", "resolution": 1.8},
            },
            "structure_factor": {
                "weight": 0.6,
                "loss_options": {"mtzfile": "/data/inputs/1abc.mtz"},
            },
        },
    )

    restored = pickle.loads(pickle.dumps(config))

    assert restored.resolved_loss_config() == config.resolved_loss_config()
    assert (restored.density, restored.resolution) == ("/data/inputs/1abc.ccp4", 1.8)


def test_as_dict_serializes_the_loss_configuration_as_a_string(monkeypatch):
    """job_metadata.json also becomes a CIF category, which cannot hold nested values."""
    monkeypatch.setenv("SAMPLEWORKS_HOST_INPUT_DIR", "/host/data")
    config = _density_config(density="/data/inputs/1abc.ccp4")

    serialized = config.as_dict()

    assert serialized["loss_type"] == "real_space_density"
    assert isinstance(serialized["loss_config"], str)
    options = json.loads(serialized["loss_config"])["real_space_density"]["loss_options"]
    assert options["density"] == "/host/data/1abc.ccp4"


def test_run_metadata_survives_a_round_trip_through_the_output_cif(tmp_path):
    """add_category_to_cif reads any non-string iterable as a column of rows."""
    import numpy as np
    from biotite.structure import AtomArray
    from biotite.structure.io.pdbx import CIFFile, set_structure
    from sampleworks.utils.cif_utils import add_category_to_cif

    config = _density_config()
    atom_array = AtomArray(1)
    atom_array.coord = np.zeros((1, 3), dtype=np.float32)

    cif = CIFFile()
    set_structure(cif, atom_array)
    add_category_to_cif(cif, config.as_dict(), category_name="sampleworks")
    written = tmp_path / "refined.cif"
    cif.write(str(written))

    reread = CIFFile.read(str(written)).block["sampleworks"]
    stored = json.loads(reread["loss_config"].as_item())
    assert stored["real_space_density"]["loss_options"]["resolution"] == 1.8


def test_populate_config_passes_bioemu2_flags():
    """Grid-search jobs carry the BioEmu2 flags into the guidance config."""
    config = GuidanceConfig(
        protein="protein",
        structure="/tmp/structure.cif",
        density="/tmp/density.mrc",
        model_name=StructurePredictor.BIOEMU2,
        guidance_type=GuidanceType.PURE_GUIDANCE,
        log_path="/tmp/output/run.log",
    )
    args = Namespace(
        model_checkpoint="/tmp/checkpoint.ckpt",
        step_scaler_type="noisespace",
        bioemu2_mode="structure",
        bioemu2_no_msa_server=True,
    )
    config.populate_config_for_guidance_type(_build_job(StructurePredictor.BIOEMU2), args)

    assert getattr(config, "bioemu2_mode") == "structure"
    assert getattr(config, "bioemu2_no_msa_server") is True
