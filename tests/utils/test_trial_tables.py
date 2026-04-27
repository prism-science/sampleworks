"""Tests for results.json, the record of the trials of a grid search."""

import json
from pathlib import Path

import pandas as pd
from sampleworks.eval.export_utils import MetricTable, write_export
from sampleworks.utils.trial_tables import add_trial, write_config, write_total_runtime

from tests.eval.export_reading import read_table


def write_trial(trial_dir: Path, trial_id: str, status: str = "success") -> Path:
    """Write the ``job_metadata.json`` of a trial, in the shape that ``run_guidance`` records."""
    succeeded = status == "success"
    refined_cif = {"path": "refined.cif", "md5": f"cif-{trial_id}", "ensemble_members": [1, 2]}
    metadata = {
        "trial_id": trial_id,
        "protein": "1VME",
        "protein_name": "1VME_0.5occA_0.5occB",
        "altloc_occupancies": {"A": 0.5, "B": 0.5},
        "resolution": 1.8,
        "model_name": "boltz2",
        "guidance_weight": 0.1,
        "seed": 17,
        "status": status,
        "output_dir": f"/host/results/{trial_dir.name}",
        "log_path": f"/host/results/{trial_dir.name}/run.log",
        "recycling_steps": None,
        "loss_config": json.dumps({"real_space_density": {"loss_options": {"resolution": 1.8}}}),
        "structure": "/inputs/1vme.cif",
        "density": "/inputs/1vme.ccp4",
        "model_checkpoint": "/checkpoints/boltz2_conf.ckpt",
        "checkpoint_md5": "checkpoint",
        "inputs": [
            {"role": "structure", "path": "/inputs/1vme.cif", "md5": "structure"},
            {"role": "density", "path": "/inputs/1vme.ccp4", "md5": "map"},
        ],
        "outputs": [refined_cif] if succeeded else [],
    }
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "job_metadata.json").write_text(json.dumps(metadata))
    return trial_dir


def test_finished_trials_are_added_one_by_one_with_their_files(tmp_path: Path) -> None:
    """Each trial adds its row, its inputs and its refined CIF; a failed trial has no output."""
    results_path = tmp_path / "results.json"
    add_trial(results_path, write_trial(tmp_path / "1VME" / "boltz2" / "ens2_gw0.1", "t4"))
    after_one_trial = json.loads(results_path.read_text())
    assert [trial["trial_id"] for trial in after_one_trial["trials"]] == ["t4"]

    add_trial(
        results_path, write_trial(tmp_path / "1VME" / "boltz2" / "ens2_gw0.5", "t5", "failed")
    )
    results = json.loads(results_path.read_text())

    assert [trial["trial_id"] for trial in results["trials"]] == ["t4", "t5"]
    assert results["summary"] == {"total": 2, "successful": 1, "failed": 1}
    assert [output["trial_id"] for output in results["trial_outputs"]] == ["t4"]
    assert len(results["trial_inputs"]) == 4
    paths = {row["file_id"]: row["path"] for row in results["files"]}
    assert paths["cif-t4"] == "1VME/boltz2/ens2_gw0.1/refined.cif"
    assert paths["structure"] == "/inputs/1vme.cif"
    assert paths["checkpoint"] == "/checkpoints/boltz2_conf.ckpt"


def test_trial_row_has_settings_and_points_to_files_by_id(tmp_path: Path) -> None:
    """File paths and unset settings are not trial columns, and loss_config is nested."""
    results_path = tmp_path / "results.json"
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.1", "t4"))

    (trial,) = json.loads(results_path.read_text())["trials"]

    assert trial["checkpoint_file_id"] == "checkpoint"
    assert (trial["output_dir"], trial["log_path"]) == ("ens2_gw0.1", "ens2_gw0.1/run.log")
    assert trial["loss_config"]["real_space_density"]["loss_options"]["resolution"] == 1.8
    assert not {"structure", "density", "model_checkpoint", "inputs", "recycling_steps"} & set(
        trial
    )


def test_trial_that_is_run_again_replaces_its_entry_and_config_is_kept(tmp_path: Path) -> None:
    """A rerun with the same trial_id leaves one entry, and the grid search options stay."""
    results_path = tmp_path / "results.json"
    write_config(results_path, {"model_name": "boltz2", "proteins_file": "proteins.csv"})
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.1", "t4", "failed"))
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.1", "t4"))

    results = json.loads(results_path.read_text())

    assert [trial["status"] for trial in results["trials"]] == ["success"]
    assert len(results["trial_inputs"]) == 2
    assert results["config"]["proteins_file"] == "proteins.csv"
    assert results["summary"] == {"total": 1, "successful": 1, "failed": 0}


def test_an_analysis_job_can_write_its_export_from_the_trial_tables(tmp_path: Path) -> None:
    """The tables of results.json are what ``write_export`` takes, and the export is valid."""
    results_path = tmp_path / "results.json"
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.1", "t4"))
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.5", "t5"))
    results = json.loads(results_path.read_text())
    scored_output = next(row for row in results["trial_outputs"] if row["trial_id"] == "t4")
    clashscore = MetricTable(
        "clashscore",
        1,
        ("output_id", "ensemble_member"),
        {"clashscore": "float64"},
        [
            {
                "output_id": scored_output["output_id"],
                "ensemble_member": 1,
                "status": "success",
                "clashscore": 3.2,
            }
        ],
    )

    export = write_export(
        tmp_path / "clashscore",
        results,
        job="clashscore",
        version=1,
        settings={},
        metrics=[clashscore],
        strict=True,
    )

    assert read_table(export, "trials")["trial_id"].tolist() == ["t4"]
    assert read_table(export, "files")["path"].tolist() == [
        "/checkpoints/boltz2_conf.ckpt",
        "/inputs/1vme.cif",
        "/inputs/1vme.ccp4",
        "ens2_gw0.1/refined.cif",
    ]


def test_trial_run_again_in_its_folder_without_a_seed_replaces_the_failed_run(
    tmp_path: Path,
) -> None:
    """A rerun picks a new seed and so a new trial_id; the folder marks it as the same trial."""
    results_path = tmp_path / "results.json"
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.1", "t4", "failed"))
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.5", "t5"))
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.1", "t6"))

    results = json.loads(results_path.read_text())

    assert [trial["trial_id"] for trial in results["trials"]] == ["t5", "t6"]
    assert {row["trial_id"] for row in results["trial_inputs"]} == {"t5", "t6"}
    assert results["summary"] == {"total": 2, "successful": 2, "failed": 0}


def test_total_runtime_is_kept_when_a_later_trial_is_added(tmp_path: Path) -> None:
    results_path = tmp_path / "results.json"
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.1", "t7"))
    write_total_runtime(results_path, 12.345)
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.5", "t8"))

    summary = json.loads(results_path.read_text())["summary"]

    assert summary == {"total": 2, "successful": 2, "failed": 0, "total_runtime_seconds": 12.35}


def test_each_protein_gets_one_reference_and_a_hand_edit_is_kept(tmp_path: Path) -> None:
    """A user points a protein at other data; later trials must not undo that."""
    results_path = tmp_path / "results.json"
    references_path = tmp_path / "references.csv"
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.1", "t9"))

    references = pd.read_csv(references_path)
    assert references.to_dict("records") == [
        {
            "protein_name": "1VME_0.5occA_0.5occB",
            "protein": "1VME",
            "structure": "/inputs/1vme.cif",
            "experiment_files": '["/inputs/1vme.ccp4"]',
            "resolution": 1.8,
            "altloc_occupancies": '{"A": 0.5, "B": 0.5}',
        }
    ]

    references["experiment_files"] = '["/held_out/1vme.ccp4"]'
    references.to_csv(references_path, index=False)
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.5", "t10"))

    assert pd.read_csv(references_path)["experiment_files"].tolist() == ['["/held_out/1vme.ccp4"]']


def test_a_trial_guided_with_other_files_than_the_listed_ones_is_reported(
    tmp_path: Path, caplog
) -> None:
    """A user reruns a protein with another map into the same output folder."""
    results_path = tmp_path / "results.json"
    add_trial(results_path, write_trial(tmp_path / "ens2_gw0.1", "t11"))
    rerun_dir = write_trial(tmp_path / "ens2_gw0.5", "t12")
    metadata = json.loads((rerun_dir / "job_metadata.json").read_text())
    metadata["resolution"] = 2.5
    (rerun_dir / "job_metadata.json").write_text(json.dumps(metadata))

    add_trial(results_path, rerun_dir)

    assert "different resolution" in caplog.text
    assert pd.read_csv(tmp_path / "references.csv")["resolution"].tolist() == [1.8]
