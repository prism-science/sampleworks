"""Tests for grid-search job generation and result serialization."""

import itertools
import json
import os
from pathlib import Path

import pytest
from run_grid_search import (
    build_args_for_process_pool,
    detect_gpus,
    generate_jobs,
    get_pixi_env,
    GridSearchConfig,
    parse_args,
    save_results,
)
from sampleworks.eval.occupancy_utils import occupancy_to_str
from sampleworks.runs.schema import VALID_PIXI_ENVS
from sampleworks.utils.guidance_constants import StructurePredictor
from sampleworks.utils.guidance_script_arguments import JobResult


def test_save_results_normalizes_legacy_model_key(tmp_path) -> None:
    """Existing result records migrate to ``model_name`` without duplicates."""
    legacy_run = {
        "protein": "1abc",
        "model": "boltz2",
        "method": None,
        "scaler": "pure_guidance",
        "ensemble_size": 1,
        "gradient_weight": 0.1,
        "gd_steps": 1,
        "status": "failed",
    }
    (tmp_path / "results.json").write_text(json.dumps({"runs": [legacy_run]}))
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
    config = GridSearchConfig(
        model_name="boltz2",
        scalers=["pure_guidance"],
        ensemble_sizes=[1],
        gradient_weights=[0.1],
        gd_steps=[1],
        method="",
        proteins_file="proteins.csv",
        output_dir=str(tmp_path),
        loss_config={"real_space_density": {}},
    )

    save_results([result], config, str(tmp_path), total_time=1.0)

    saved = json.loads((tmp_path / "results.json").read_text())
    assert len(saved["runs"]) == 1
    assert saved["runs"][0]["model_name"] == "boltz2"
    assert saved["runs"][0]["loss_type"] == "real_space_density"
    assert "model" not in saved["runs"][0]


def test_every_structure_predictor_has_a_valid_pixi_env() -> None:
    """Each supported model resolves to a pixi environment declared in pyproject.

    A model that reaches the grid search without a mapped environment only
    fails inside the worker subprocess, so this is checked up front.
    """
    for predictor in StructurePredictor:
        assert get_pixi_env(predictor) in VALID_PIXI_ENVS


def test_get_pixi_env_rejects_unknown_model() -> None:
    """An unrecognized model name fails with the valid options listed."""
    with pytest.raises(ValueError, match="Unknown model: not-a-model"):
        get_pixi_env("not-a-model")


@pytest.fixture
def grid_inputs(tmp_path: Path) -> Path:
    """A directory with one protein's structure, map, and MTZ."""
    for name in ("s.cif", "d.ccp4", "x.mtz"):
        (tmp_path / name).write_text("")
    return tmp_path


def _grid_args(inputs: Path, csv_text: str, *extra: str):
    csv_path = inputs / "proteins.csv"
    csv_path.write_text(csv_text)
    return parse_args(
        [
            "--proteins",
            str(csv_path),
            "--output-dir",
            str(inputs / "out"),
            "--scalers",
            "pure_guidance",
            "--ensemble-sizes",
            "4",
            "--gradient-weights",
            "0.1",
            "--model-checkpoint",
            str(inputs / "model.ckpt"),
            *extra,
        ]
    )


class TestLossSelection:
    """Any registered loss can be swept, with its data coming from the proteins CSV."""

    def test_density_grids_keep_their_inputs_and_paths(self, grid_inputs):
        args = _grid_args(grid_inputs, "name,structure,density,resolution\n1ABC,s.cif,d.ccp4,1.8\n")

        (job,) = generate_jobs(args)

        options = job.loss_config["real_space_density"]["loss_options"]
        assert options["density"] == str(grid_inputs / "d.ccp4")
        assert options["resolution"] == 1.8
        assert Path(job.output_dir).name == "ens4_gw0.1"

    def test_loss_order_flag_still_reaches_the_density_loss(self, grid_inputs):
        args = _grid_args(
            grid_inputs,
            "name,structure,density,resolution\n1ABC,s.cif,d.ccp4,1.8\n",
            "--loss-order",
            "1",
        )

        (job,) = generate_jobs(args)
        config = build_args_for_process_pool(job, args)

        assert config.loss_order == 1
        assert config.density == str(grid_inputs / "d.ccp4")

    def test_structure_factor_grid_reads_the_mtz_from_the_csv(self, grid_inputs):
        args = _grid_args(
            grid_inputs,
            "name,structure,mtzfile\n1ABC,s.cif,x.mtz\n",
            "--loss-type",
            "structure_factor",
            "--bulk-solvent",
            "combined",
        )

        (job,) = generate_jobs(args)
        config = build_args_for_process_pool(job, args)

        options = config.resolved_loss_config().entries[0].options
        assert config.loss_type == "structure_factor"
        assert options["mtzfile"] == str(grid_inputs / "x.mtz")
        assert options["bulk_solvent"] == "combined"
        assert config.density is None
        assert Path(job.output_dir).name == "ens4_gw0.1_structure_factor"

    def test_a_missing_input_file_on_the_command_line_stops_the_grid(self, grid_inputs, capsys):
        with pytest.raises(SystemExit) as excinfo:
            _grid_args(
                grid_inputs,
                "name,structure\n1ABC,s.cif\n",
                "--loss-type",
                "structure_factor",
                "--mtzfile",
                str(grid_inputs / "absent.mtz"),
            )

        assert excinfo.value.code == 2
        assert "mtzfile file does not exist" in capsys.readouterr().err

    def test_one_csv_serves_density_and_structure_factor_sweeps(self, grid_inputs):
        csv_text = "name,structure,density,mtzfile,resolution\n1ABC,s.cif,d.ccp4,x.mtz,1.8\n"

        (density_job,) = generate_jobs(_grid_args(grid_inputs, csv_text))
        (sf_job,) = generate_jobs(
            _grid_args(grid_inputs, csv_text, "--loss-type", "structure_factor")
        )

        assert list(density_job.loss_config) == ["real_space_density"]
        assert list(sf_job.loss_config) == ["structure_factor"]
        assert density_job.output_dir != sf_job.output_dir

    def test_loss_config_file_combines_losses(self, grid_inputs):
        (grid_inputs / "losses.json").write_text(
            json.dumps(
                {
                    "real_space_density": {"weight": 0.5},
                    "structure_factor": {"weight": 0.5},
                }
            )
        )
        args = _grid_args(
            grid_inputs,
            "name,structure,density,mtzfile,resolution\n1ABC,s.cif,d.ccp4,x.mtz,1.8\n",
            "--loss-config",
            str(grid_inputs / "losses.json"),
        )

        (job,) = generate_jobs(args)

        assert job.loss_config["structure_factor"]["loss_options"]["mtzfile"] == str(
            grid_inputs / "x.mtz"
        )
        assert Path(job.output_dir).name == "ens4_gw0.1_real_space_density+structure_factor"

    def test_a_missing_data_column_fails_before_any_job_is_queued(self, grid_inputs):
        args = _grid_args(
            grid_inputs,
            "name,structure,density,resolution\n1ABC,s.cif,d.ccp4,1.8\n",
            "--loss-type",
            "structure_factor",
        )

        with pytest.raises(ValueError, match="Protein '1ABC' has no value for mtzfile"):
            generate_jobs(args)

    @pytest.mark.parametrize(
        ("csv_text", "missing"),
        [
            ("name,structure\n1ABC,s.cif\n", "bragg_target, diffuse_target"),
            ("name,structure,bragg_target\n1ABC,s.cif,x.mtz\n", "diffuse_target"),
        ],
    )
    def test_diffuse_bragg_targets_are_checked_before_any_job_is_queued(
        self, grid_inputs, csv_text, missing
    ):
        args = _grid_args(grid_inputs, csv_text, "--loss-type", "diffuse_bragg")

        with pytest.raises(ValueError, match=f"Protein '1ABC' has no value for {missing} "):
            generate_jobs(args)

    def test_diffuse_bragg_needs_only_the_target_its_weight_scores(self, grid_inputs):
        args = _grid_args(
            grid_inputs,
            "name,structure,bragg_target\n1ABC,s.cif,x.mtz\n",
            "--loss-type",
            "diffuse_bragg",
            "--bragg-weight",
            "1.0",
        )

        (job,) = generate_jobs(args)

        assert job.loss_config["diffuse_bragg"]["loss_options"]["bragg_target"] == str(
            grid_inputs / "x.mtz"
        )

    @pytest.mark.parametrize("resolution", ["0", "-1", "nan", "inf"])
    def test_an_invalid_resolution_fails_before_any_job_is_queued(self, grid_inputs, resolution):
        args = _grid_args(
            grid_inputs, f"name,structure,density,resolution\n1ABC,s.cif,d.ccp4,{resolution}\n"
        )

        with pytest.raises(ValueError, match="Protein '1ABC': resolution must be a positive"):
            generate_jobs(args)

    def test_another_loss_s_flag_is_rejected(self, grid_inputs, capsys):
        with pytest.raises(SystemExit):
            _grid_args(
                grid_inputs,
                "name,structure,density,resolution\n1ABC,s.cif,d.ccp4,1.8\n",
                "--bulk-solvent",
                "combined",
            )

        assert "--bulk-solvent" in capsys.readouterr().err


def test_csv_altloc_occupancies_reach_the_worker_config(grid_inputs):
    """The proteins CSV's occupancies, not its protein name, reach every job's worker config."""
    occupancy_dict = {"A": 0.25, "B": 0.75}
    args = _grid_args(
        grid_inputs,
        "name,structure,density,resolution,altloc_occupancies\n"
        f"lysozyme,s.cif,d.ccp4,1.8,{occupancy_to_str(**occupancy_dict)}\n",
        "--scalers",
        "pure_guidance fk_steering",
    )

    configs = [build_args_for_process_pool(job, args) for job in generate_jobs(args)]

    assert len(configs) == 2
    assert all(config.altloc_occupancies == occupancy_dict for config in configs)


def test_save_results_records_altloc_occupancies(tmp_path) -> None:
    """results.json carries each run's input occupancies."""
    result = JobResult(
        protein="lysozyme",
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
        altloc_occupancies={"A": 0.25, "B": 0.75},
    )
    config = GridSearchConfig(
        model_name="boltz2",
        scalers=["pure_guidance"],
        ensemble_sizes=[1],
        gradient_weights=[0.1],
        gd_steps=[1],
        method="",
        proteins_file="proteins.csv",
        output_dir=str(tmp_path),
        loss_config={"real_space_density": {}},
    )

    save_results([result], config, str(tmp_path), total_time=1.0)

    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["runs"][0]["altloc_occupancies"] == {"A": 0.25, "B": 0.75}


def test_every_swept_setting_reaches_the_worker_config_of_its_own_job(grid_inputs):
    """Each point of the sweep becomes one job whose worker config carries that point.

    Pure guidance sweeps ensemble size and step size; FK steering also sweeps the
    number of gradient-descent steps. The output directory names the settings, so a
    run's results are filed under the values it was actually run with.
    """
    ensemble_sizes, gradient_weights, gd_steps = (2, 4), (0.3, 0.7), (1, 3)
    args = _grid_args(
        grid_inputs,
        "name,structure,density,resolution\n1ABC,s.cif,d.ccp4,1.8\n",
        "--scalers",
        "pure_guidance fk_steering",
        "--ensemble-sizes",
        "2 4",
        "--gradient-weights",
        "0.3 0.7",
        "--num-gd-steps",
        "1 3",
    )
    # Keyed by trial directory name; values are (ensemble size, gradient weight[, GD steps]).
    expected_pure = {
        f"ens{ens}_gw{weight}": (ens, weight)
        for ens, weight in itertools.product(ensemble_sizes, gradient_weights)
    }
    expected_fk = {
        f"ens{ens}_gw{weight}_gd{steps}": (ens, weight, steps)
        for ens, weight, steps in itertools.product(ensemble_sizes, gradient_weights, gd_steps)
    }

    configs = [build_args_for_process_pool(job, args) for job in generate_jobs(args)]
    pure_configs = [config for config in configs if config.guidance_type == "pure_guidance"]
    fk_configs = [config for config in configs if config.guidance_type == "fk_steering"]

    assert len(pure_configs) == 4
    assert len(fk_configs) == 8
    assert {
        Path(config.output_dir).name: (config.ensemble_size, config.step_size)
        for config in pure_configs
    } == expected_pure
    assert {
        Path(config.output_dir).name: (
            config.ensemble_size,
            config.guidance_weight,
            config.num_gd_steps,
        )
        for config in fk_configs
    } == expected_fk


@pytest.fixture
def four_gpu_pod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for a pod with four GPUs, as ``nvidia-smi`` reports them.

    ``nvidia-smi`` ignores ``CUDA_VISIBLE_DEVICES`` and lists every GPU in the container,
    so a script on ``PATH`` that prints indices 0-3 is the whole of that interface.
    """
    fake_nvidia_smi = tmp_path / "nvidia-smi"
    fake_nvidia_smi.write_text("#!/bin/sh\nprintf '0\\n1\\n2\\n3\\n'\n")
    fake_nvidia_smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")


def test_detect_gpus_accepts_a_job_assigned_later_gpus_of_the_pod(
    four_gpu_pod: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job given GPUs 2,3 by ``run_experiment`` keeps them (issue #535).

    Inside that process CUDA remaps the two GPUs to ordinals 0 and 1, which is what
    PyTorch reports; those must not be mistaken for the pod's GPU indices.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")

    assert detect_gpus() == ["2", "3"]


def test_detect_gpus_rejects_gpus_the_pod_does_not_have(
    four_gpu_pod: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asking for GPU 4 on a four-GPU pod fails before any job is launched."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4")

    with pytest.raises(ValueError, match=r"not visible in this container: \['4'\]"):
        detect_gpus()
