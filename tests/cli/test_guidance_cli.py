"""Tests for the unified guidance CLI and GuidanceConfig.from_cli()."""

from __future__ import annotations

import subprocess
import sys

import pytest
from sampleworks.utils.guidance_script_arguments import GuidanceConfig


COMMON_ARGS = [
    "--protein",
    "1VME",
    "--structure",
    "test.cif",
    "--density",
    "test.ccp4",
    "--resolution",
    "1.8",
    "--output-dir",
    "output",
]

# The CLI refuses loss input files that do not exist, so every test runs in a
# directory that holds the (empty) files its arguments name.
LOSS_INPUT_FILES = ("test.ccp4", "test.mtz", "1vme.mtz", "bragg.mtz", "diffuse.mtz")


@pytest.fixture(autouse=True)
def _in_dir_with_loss_inputs(tmp_path, monkeypatch):
    """Run each test from a directory holding the loss input files the tests name.

    Side effect: changes the working directory to ``tmp_path`` for the test.
    """
    for name in LOSS_INPUT_FILES:
        (tmp_path / name).touch()
    monkeypatch.chdir(tmp_path)


class TestFromCliUnified:
    """Test from_cli() when model and guidance_type come from CLI args."""

    def test_boltz2_pure_guidance(self):
        argv = ["--model", "boltz2", "--guidance-type", "pure_guidance"] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.model_name == "boltz2"
        assert config.guidance_type == "pure_guidance"
        assert config.protein == "1VME"
        assert config.structure == "test.cif"
        assert config.density == "test.ccp4"
        assert config.resolution == 1.8

    def test_rf3_fk_steering(self):
        argv = ["--model", "rf3", "--guidance-type", "fk_steering"] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.model_name == "rf3"
        assert config.guidance_type == "fk_steering"
        assert config.num_particles == 3
        assert config.fk_lambda == 1.0

    def test_model_specific_args_boltz2_method(self):
        argv = [
            "--model",
            "boltz2",
            "--guidance-type",
            "pure_guidance",
            "--method",
            "MD",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.method == "MD"

    def test_model_specific_args_rf3_msa(self):
        argv = [
            "--model",
            "rf3",
            "--guidance-type",
            "pure_guidance",
            "--msa-path",
            "/data/msa.a3m",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert getattr(config, "msa_path") == "/data/msa.a3m"

    def test_model_specific_args_protpardelle_sampling(self):
        argv = [
            "--model",
            "protpardelle",
            "--guidance-type",
            "pure_guidance",
            "--model-checkpoint",
            "/data/cc89.pth",
            "--protpardelle-config-path",
            "/data/cc89.yaml",
            "--num-diffusion-steps",
            "64",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert getattr(config, "model_checkpoint") == "/data/cc89.pth"
        assert getattr(config, "protpardelle_config_path") == "/data/cc89.yaml"
        assert config.num_diffusion_steps == 64

    def test_model_specific_args_bioemu2(self):
        argv = [
            "--model",
            "bioemu2",
            "--guidance-type",
            "pure_guidance",
            "--model-checkpoint",
            "/data/bioemu2-preview/checkpoint.ckpt",
            "--bioemu2-mode",
            "structure",
            "--msa-path",
            "/data/msa.a3m",
            "--bioemu2-no-msa-server",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert getattr(config, "model_checkpoint") == "/data/bioemu2-preview/checkpoint.ckpt"
        assert getattr(config, "bioemu2_mode") == "structure"
        assert getattr(config, "msa_path") == "/data/msa.a3m"
        assert getattr(config, "bioemu2_no_msa_server") is True

    def test_bioemu2_defaults_to_equilibrium_mode(self):
        argv = ["--model", "bioemu2", "--guidance-type", "pure_guidance"] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert getattr(config, "bioemu2_mode") == "equilibrium"
        assert not getattr(config, "bioemu2_no_msa_server")

    def test_guidance_specific_args_fk(self):
        """Every FK steering flag lands on the config with the value passed.

        Each value differs from the flag's default, so a flag that is parsed
        but never copied onto the config cannot pass by falling back to it.
        """
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "fk_steering",
            "--num-particles",
            "5",  # default 3
            "--fk-lambda",
            "2.0",  # default 1.0
            "--fk-resampling-interval",
            "4",  # default 1
            "--num-gd-steps",
            "3",  # default 1
            "--guidance-weight",
            "0.25",  # default 0.01
            "--guidance-interval",
            "2",  # default 1
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.num_particles == 5
        assert config.fk_lambda == 2.0
        assert config.fk_resampling_interval == 4
        assert config.num_gd_steps == 3
        assert config.guidance_weight == 0.25
        assert config.guidance_interval == 2

    def test_guidance_specific_args_pure(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--step-size",
            "0.5",
            "--step-scaler-type",
            "dataspace",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.step_size == 0.5
        assert config.step_scaler_type == "dataspace"

    def test_guidance_specific_args_proximal_refinement(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--step-scaler-type",
            "proximal_refinement",
            "--proximal-weight",
            "2.0",
            "--refine-steps",
            "5",
            "--proximal-noise-space",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.step_scaler_type == "proximal_refinement"
        assert config.proximal_weight == 2.0
        assert config.refine_steps == 5
        assert config.proximal_noise_space is True


class TestFromCliLegacyScripts:
    """Test from_cli() when model/guidance_type are pre-set (legacy script pattern)."""

    def test_preset_model_and_guidance_type(self):
        config = GuidanceConfig.from_cli(
            COMMON_ARGS,
            model_name="boltz2",
            guidance_type="pure_guidance",
        )
        assert config.model_name == "boltz2"
        assert config.guidance_type == "pure_guidance"
        assert config.protein == "1VME"

    def test_no_model_guidance_type_on_cli_required(self):
        """Legacy scripts should not require --model/--guidance-type on CLI."""
        config = GuidanceConfig.from_cli(
            COMMON_ARGS,
            model_name="protenix",
            guidance_type="fk_steering",
        )
        assert config.model_name == "protenix"
        assert config.guidance_type == "fk_steering"

    @pytest.mark.parametrize("model", ["boltz1", "boltz2", "protenix", "rf3"])
    @pytest.mark.parametrize("guidance_type", ["pure_guidance", "fk_steering"])
    def test_all_model_guidance_combos(self, model, guidance_type):
        config = GuidanceConfig.from_cli(
            COMMON_ARGS,
            model_name=model,
            guidance_type=guidance_type,
        )
        assert config.model_name == model
        assert config.guidance_type == guidance_type


class TestFromCliValidation:
    """Test error handling for invalid inputs."""

    def test_missing_protein_errors(self):
        argv = [
            "--model",
            "boltz2",
            "--guidance-type",
            "pure_guidance",
            "--structure",
            "test.cif",
            "--density",
            "test.ccp4",
            "--resolution",
            "1.8",
        ]
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_invalid_model_errors(self):
        argv = ["--model", "invalid_model", "--guidance-type", "pure_guidance"] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_invalid_guidance_type_errors(self):
        argv = ["--model", "boltz2", "--guidance-type", "invalid_type"] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_missing_required_structure_errors(self):
        argv = [
            "--model",
            "boltz2",
            "--guidance-type",
            "pure_guidance",
            "--protein",
            "1VME",
            "--density",
            "test.ccp4",
            "--resolution",
            "1.8",
        ]
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)


class TestFromCliDefaults:
    """Test that defaults are applied correctly."""

    def test_generic_defaults(self):
        argv = ["--model", "boltz1", "--guidance-type", "pure_guidance"] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.output_dir == "output"
        assert config.partial_diffusion_start == 0.0
        assert config.loss_order == 2
        assert config.guidance_start == 0.0
        assert config.augmentation is False
        assert config.align_to_input is False
        assert config.ensemble_size == 4
        # Empty means auto-detect the device and log to output-dir/run.log downstream.
        assert config.device == ""
        assert config.log_path == ""

    def test_boolean_flags(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--augmentation",
            "--align-to-input",
            "--gradient-normalization",
            "--em",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.augmentation is True
        assert config.align_to_input is True
        assert config.gradient_normalization is True
        assert config.em is True


class TestCrossModelArgRejection:
    """Test that model-specific args are rejected for the wrong model."""

    def test_method_rejected_for_protenix(self):
        argv = [
            "--model",
            "protenix",
            "--guidance-type",
            "pure_guidance",
            "--method",
            "MD",
        ] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_method_rejected_for_rf3(self):
        argv = [
            "--model",
            "rf3",
            "--guidance-type",
            "pure_guidance",
            "--method",
            "MD",
        ] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_msa_path_rejected_for_boltz1(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--msa-path",
            "/data/msa.a3m",
        ] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_conflicting_model_in_preset_mode(self):
        argv = ["--model", "boltz2"] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv, model_name="rf3", guidance_type="fk_steering")

    def test_conflicting_guidance_type_in_preset_mode(self):
        argv = ["--guidance-type", "fk_steering"] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv, model_name="boltz1", guidance_type="pure_guidance")

    def test_fk_args_rejected_for_pure_guidance(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--num-particles",
            "5",
        ] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_pure_args_rejected_for_fk_steering(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "fk_steering",
            "--step-scaler-type",
            "dataspace",
        ] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_msa_path_rejected_for_boltz2(self):
        argv = [
            "--model",
            "boltz2",
            "--guidance-type",
            "pure_guidance",
            "--msa-path",
            "/data/msa.a3m",
        ] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_chiral_flags_rejected_for_boltz1(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--disable-chiral-features",
        ] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)


class TestPresetMatchingAccepted:
    """Matching preset values should not trigger false-positive rejection."""

    def test_matching_model_accepted(self):
        argv = ["--model", "boltz1"] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv, model_name="boltz1", guidance_type="fk_steering")
        assert config.model_name == "boltz1"

    def test_matching_guidance_type_accepted(self):
        argv = ["--guidance-type", "pure_guidance"] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv, model_name="boltz2", guidance_type="pure_guidance")
        assert config.guidance_type == "pure_guidance"


class TestArgPassthrough:
    """Test that non-default argument values propagate to GuidanceConfig."""

    def test_model_checkpoint(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--model-checkpoint",
            "/custom/path.ckpt",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.model_checkpoint == "/custom/path.ckpt"

    def test_device(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--device",
            "cpu",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.device == "cpu"

    def test_output_dir_override(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--output-dir",
            "/custom/output",
            "--protein",
            "1VME",
            "--structure",
            "test.cif",
            "--density",
            "test.ccp4",
            "--resolution",
            "1.8",
        ]
        config = GuidanceConfig.from_cli(argv)
        assert config.output_dir == "/custom/output"

    def test_partial_diffusion_start(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--partial-diffusion-start",
            "0.25",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.partial_diffusion_start == 0.25

    def test_log_path(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--log-path",
            "/tmp/run.log",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.log_path == "/tmp/run.log"

    def test_ensemble_size(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "fk_steering",
            "--ensemble-size",
            "8",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.ensemble_size == 8

    def test_rf3_chiral_features(self):
        argv = [
            "--model",
            "rf3",
            "--guidance-type",
            "pure_guidance",
            "--disable-chiral-features",
            "--track-chiral-features",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.disable_chiral_features is True
        assert config.track_chiral_features is True

    def test_loss_order(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--loss-order",
            "1",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.loss_order == 1

    def test_guidance_start(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--guidance-start",
            "0.5",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.guidance_start == 0.5

    def test_recycling_steps(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--recycling-steps",
            "3",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.recycling_steps == 3

    def test_num_diffusion_steps(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--num-diffusion-steps",
            "100",
        ] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.num_diffusion_steps == 100

    def test_recycling_steps_default_none(self):
        argv = ["--model", "boltz1", "--guidance-type", "pure_guidance"] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.recycling_steps is None

    def test_num_diffusion_steps_default(self):
        argv = ["--model", "boltz1", "--guidance-type", "pure_guidance"] + COMMON_ARGS
        config = GuidanceConfig.from_cli(argv)
        assert config.num_diffusion_steps == 200


class TestValidationEdgeCases:
    """Additional validation edge cases."""

    def test_no_args_at_all(self):
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli([])

    def test_missing_resolution(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--protein",
            "1VME",
            "--structure",
            "test.cif",
            "--density",
            "test.ccp4",
        ]
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_missing_density(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--protein",
            "1VME",
            "--structure",
            "test.cif",
            "--resolution",
            "1.8",
        ]
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_invalid_loss_order(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--loss-order",
            "3",
        ] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_invalid_step_scaler_type(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--step-scaler-type",
            "invalid",
        ] + COMMON_ARGS
        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)


def _config(**overrides):
    """Build a minimal valid GuidanceConfig, overriding the fields under test.

    Parameters
    ----------
    **overrides
        Field values to set in place of the defaults.

    Returns
    -------
    GuidanceConfig
        A configuration whose required inputs are satisfied.
    """
    kwargs = dict(
        protein="1VME",
        structure="test.cif",
        density="test.ccp4",
        model_name="boltz1",
        guidance_type="pure_guidance",
        log_path="",
        resolution=1.8,
    )
    kwargs.update(overrides)
    return GuidanceConfig(**kwargs)


class TestStepFractionValidation:
    """partial_diffusion_start / guidance_start are validated as [0, 1] fractions (#246, #411)."""

    @pytest.mark.parametrize("value", [0.0, 0.5, 0.999])
    def test_partial_diffusion_start_accepts_in_range(self, value):
        assert _config(partial_diffusion_start=value).partial_diffusion_start == value

    @pytest.mark.parametrize("value", [-0.1, 1.0, 1.5])
    def test_partial_diffusion_start_rejects_out_of_range(self, value):
        # 1.0 maps to the final step, leaving an empty sampling loop; negatives index backwards.
        with pytest.raises(ValueError, match="partial_diffusion_start"):
            _config(partial_diffusion_start=value)

    @pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
    def test_guidance_start_accepts_in_range(self, value):
        # 1.0 is allowed here: it simply means guidance is never applied.
        assert _config(guidance_start=value).guidance_start == value

    @pytest.mark.parametrize("value", [-0.5, 1.5])
    def test_guidance_start_rejects_out_of_range(self, value):
        with pytest.raises(ValueError, match="guidance_start"):
            _config(guidance_start=value)

    def test_from_cli_rejects_out_of_range_partial_diffusion_start(self):
        argv = [
            "--model",
            "boltz1",
            "--guidance-type",
            "pure_guidance",
            "--partial-diffusion-start",
            "1.5",
        ] + COMMON_ARGS
        with pytest.raises(ValueError, match="partial_diffusion_start"):
            GuidanceConfig.from_cli(argv)


class TestEntrypointSmoke:
    """Smoke test the actual CLI entrypoint."""

    def test_help_exits_zero(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "sampleworks.cli.guidance",
                "--model",
                "boltz1",
                "--guidance-type",
                "pure_guidance",
                "--help",
            ],
            capture_output=True,
        )
        assert result.returncode == 0
        assert b"--protein" in result.stdout
        assert b"--structure" in result.stdout

    def test_invalid_preset_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            GuidanceConfig.from_cli(COMMON_ARGS, model_name="typo", guidance_type="fk_steering")

    def test_invalid_preset_guidance_type_raises(self):
        with pytest.raises(ValueError, match="Unknown guidance type"):
            GuidanceConfig.from_cli(COMMON_ARGS, model_name="boltz1", guidance_type="typo")


class TestAlignmentReverseDiffusion:
    """--alignment-reverse-diffusion can be none, yes, or no and propagates into the config."""

    BASE = ["--model", "boltz2", "--guidance-type", "pure_guidance"] + COMMON_ARGS

    def test_omitted_defaults_to_none(self):
        config = GuidanceConfig.from_cli(self.BASE)
        assert config.alignment_reverse_diffusion is None

    def test_enable_flag_sets_true(self):
        config = GuidanceConfig.from_cli(self.BASE + ["--alignment-reverse-diffusion"])
        assert config.alignment_reverse_diffusion is True

    def test_disable_flag_sets_false(self):
        """--no-alignment-reverse-diffusion must be able to force the feature off."""
        config = GuidanceConfig.from_cli(self.BASE + ["--no-alignment-reverse-diffusion"])
        assert config.alignment_reverse_diffusion is False


class TestLossSelection:
    """--loss-type picks a loss and brings that loss's options with it."""

    MODEL_ARGS = ["--model", "boltz2", "--guidance-type", "pure_guidance"]
    STRUCTURE_ARGS = ["--protein", "1VME", "--structure", "test.cif"]

    def test_density_is_the_default_loss(self):
        """Every command line written before losses were selectable still means density."""
        config = GuidanceConfig.from_cli(self.MODEL_ARGS + COMMON_ARGS)

        assert list(config.loss_config) == ["real_space_density"]
        # Defaults are written out, so the run records what it actually used.
        assert config.loss_config["real_space_density"]["loss_options"] == {
            "density": "test.ccp4",
            "resolution": 1.8,
            "loss_order": 2,
            "em": False,
            "allow_torch_fallback": False,
        }

    def test_density_options_still_reach_the_flat_config_fields(self):
        """Grid search and the evaluation scripts read these; they must keep working."""
        config = GuidanceConfig.from_cli(
            self.MODEL_ARGS + COMMON_ARGS + ["--loss-order", "1", "--em"]
        )

        assert (config.density, config.resolution, config.loss_order, config.em) == (
            "test.ccp4",
            1.8,
            1,
            True,
        )

    def test_structure_factor_loss_takes_its_own_options(self):
        config = GuidanceConfig.from_cli(
            self.MODEL_ARGS
            + self.STRUCTURE_ARGS
            + [
                "--loss-type",
                "structure_factor",
                "--mtzfile",
                "1vme.mtz",
                "--bulk-solvent",
                "combined",
                "--expcolumns",
                "FP",
                "SIGFP",
                "--normalize-amplitude",
            ]
        )

        assert list(config.loss_config) == ["structure_factor"]
        options = config.loss_config["structure_factor"]["loss_options"]
        assert options["mtzfile"] == "1vme.mtz"
        assert options["expcolumns"] == ["FP", "SIGFP"]
        assert options["bulk_solvent"] == "combined"
        assert options["normalize_amplitude"] is True
        assert options["batch_partition"] == 10  # defaulted, and recorded as such

    def test_diffuse_bragg_loss_takes_its_own_options(self):
        config = GuidanceConfig.from_cli(
            self.MODEL_ARGS
            + self.STRUCTURE_ARGS
            + [
                "--loss-type",
                "diffuse_bragg",
                "--bragg-target",
                "bragg.mtz",
                "--diffuse-target",
                "diffuse.mtz",
                "--bragg-weight",
                "0.3",
            ]
        )

        assert list(config.loss_config) == ["diffuse_bragg"]
        options = config.loss_config["diffuse_bragg"]["loss_options"]
        assert options["bragg_target"] == "bragg.mtz"
        assert options["diffuse_target"] == "diffuse.mtz"
        assert options["bragg_weight"] == 0.3
        assert options["normalize"] is True  # defaulted, and recorded as such

    def test_options_of_another_loss_are_rejected(self):
        """--density means nothing to the structure-factor loss, so it must not be accepted."""
        argv = (
            self.MODEL_ARGS
            + self.STRUCTURE_ARGS
            + [
                "--loss-type",
                "structure_factor",
                "--mtzfile",
                "1vme.mtz",
                "--density",
                "test.ccp4",
            ]
        )

        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_an_unknown_loss_type_is_rejected(self):
        argv = self.MODEL_ARGS + COMMON_ARGS + ["--loss-type", "diffuse_scattering"]

        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_a_loss_missing_a_required_input_fails_before_anything_is_loaded(self):
        argv = self.MODEL_ARGS + self.STRUCTURE_ARGS + ["--loss-type", "structure_factor"]

        with pytest.raises(SystemExit):
            GuidanceConfig.from_cli(argv)

    def test_help_lists_the_selected_loss_s_options(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "sampleworks.cli.guidance",
                "--model",
                "boltz1",
                "--guidance-type",
                "pure_guidance",
                "--loss-type",
                "structure_factor",
                "--help",
            ],
            capture_output=True,
        )

        assert result.returncode == 0
        assert b"--mtzfile" in result.stdout
        assert b"--density" not in result.stdout


class TestLossConfigFile:
    """--loss-config is the same configuration, from a file, and the only way to compose."""

    BASE = [
        "--model",
        "boltz2",
        "--guidance-type",
        "pure_guidance",
        "--protein",
        "1VME",
        "--structure",
        "test.cif",
    ]
    # Complete on its own, so a rejection can only come from the check under test.
    VALID_DENSITY = "real_space_density:\n  loss_options: {density: test.ccp4, resolution: 1.8}\n"

    def write_config(self, tmp_path, text: str) -> str:
        config_file = tmp_path / "losses.yaml"
        config_file.write_text(text)
        return str(config_file)

    def test_file_and_flags_describe_the_same_run(self, tmp_path):
        from_file = GuidanceConfig.from_cli(
            self.BASE
            + [
                "--loss-config",
                self.write_config(
                    tmp_path,
                    "real_space_density:\n"
                    "  loss_options:\n"
                    "    density: test.ccp4\n"
                    "    resolution: 1.8\n"
                    "    loss_order: 1\n",
                ),
            ]
        )
        from_flags = GuidanceConfig.from_cli(
            self.BASE + ["--density", "test.ccp4", "--resolution", "1.8", "--loss-order", "1"]
        )

        assert from_file.loss_config == from_flags.loss_config

    def test_several_weighted_losses_can_be_configured(self, tmp_path):
        config = GuidanceConfig.from_cli(
            self.BASE
            + [
                "--loss-config",
                self.write_config(
                    tmp_path,
                    "real_space_density:\n"
                    "  weight: 0.4\n"
                    "  loss_options: {density: test.ccp4, resolution: 1.8}\n"
                    "structure_factor:\n"
                    "  weight: 0.6\n"
                    "  loss_options: {mtzfile: test.mtz}\n",
                ),
            ]
        )

        assert config.resolved_loss_config().resolved_weights() == (0.4, 0.6)
        assert config.density == "test.ccp4"  # the density term still mirrors out

    @pytest.mark.parametrize(
        "loss_type_args",
        [["--loss-type", "real_space_density"], ["--loss-type=real_space_density"]],
    )
    def test_a_config_file_and_a_loss_type_together_are_rejected(
        self, tmp_path, capsys, loss_type_args
    ):
        argv = (
            self.BASE
            + ["--loss-config", self.write_config(tmp_path, self.VALID_DENSITY)]
            + loss_type_args
        )

        with pytest.raises(SystemExit) as excinfo:
            GuidanceConfig.from_cli(argv)

        assert excinfo.value.code == 2
        assert "--loss-type and --loss-config are alternatives" in capsys.readouterr().err

    def test_per_loss_flags_are_not_accepted_alongside_a_config_file(self, tmp_path, capsys):
        argv = self.BASE + [
            "--loss-config",
            self.write_config(tmp_path, self.VALID_DENSITY),
            "--loss-order",
            "1",
        ]

        with pytest.raises(SystemExit) as excinfo:
            GuidanceConfig.from_cli(argv)

        assert excinfo.value.code == 2
        assert "unrecognized arguments: --loss-order 1" in capsys.readouterr().err

    def test_a_broken_config_file_is_a_usage_error(self, tmp_path, capsys):
        argv = self.BASE + [
            "--loss-config",
            self.write_config(
                tmp_path,
                "real_space_density:\n"
                "  loss_options: {density: test.ccp4, resolution: 1.8, looss: 1}\n",
            ),
        ]

        with pytest.raises(SystemExit) as excinfo:
            GuidanceConfig.from_cli(argv)

        assert excinfo.value.code == 2
        assert "Unknown option(s) ['looss']" in capsys.readouterr().err

    def test_a_missing_input_file_in_a_config_file_is_a_usage_error(self, tmp_path, capsys):
        argv = self.BASE + [
            "--loss-config",
            self.write_config(
                tmp_path,
                "real_space_density:\n  loss_options: {density: absent.ccp4, resolution: 1.8}\n",
            ),
        ]

        with pytest.raises(SystemExit) as excinfo:
            GuidanceConfig.from_cli(argv)

        assert excinfo.value.code == 2
        assert "density file does not exist: absent.ccp4" in capsys.readouterr().err


class TestMissingInputFiles:
    """A loss input that does not exist stops the run before a model is loaded."""

    MODEL_ARGS = ["--model", "boltz2", "--guidance-type", "pure_guidance"]
    STRUCTURE_ARGS = ["--protein", "1VME", "--structure", "test.cif"]

    @pytest.mark.parametrize(
        ("loss_args", "message"),
        [
            (
                ["--density", "absent.ccp4", "--resolution", "1.8"],
                "real_space_density loss's density file does not exist: absent.ccp4",
            ),
            (
                ["--loss-type", "structure_factor", "--mtzfile", "absent.mtz"],
                "structure_factor loss's mtzfile file does not exist: absent.mtz",
            ),
            (
                [
                    "--loss-type",
                    "diffuse_bragg",
                    "--bragg-target",
                    "bragg.mtz",
                    "--diffuse-target",
                    "absent.mtz",
                ],
                "diffuse_bragg loss's diffuse_target file does not exist: absent.mtz",
            ),
        ],
    )
    def test_a_missing_input_file_is_a_usage_error(self, capsys, loss_args, message):
        with pytest.raises(SystemExit) as excinfo:
            GuidanceConfig.from_cli(self.MODEL_ARGS + self.STRUCTURE_ARGS + loss_args)

        assert excinfo.value.code == 2
        assert message in capsys.readouterr().err
