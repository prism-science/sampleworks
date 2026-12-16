"""Tests for reading the trials of a grid search from results.json and references.csv."""

import json

import pandas as pd
import pytest
from sampleworks.eval.grid_search_eval_utils import load_trials
from sampleworks.utils.trial_tables import add_trial


def test_trials_carry_their_settings_and_the_reference_listed_for_their_protein(
    rscc_fixture_factory,
) -> None:
    fx = rscc_fixture_factory(n_groups=2, trials_per_group=1)
    results_root = fx.grid_search_results_path

    trials = load_trials([results_root / "results.json"])

    assert [trial.protein_name for trial in trials] == [
        "1vme_0.5occA_0.5occB",
        "1vme_0.25occA_0.75occB",
    ]
    trial = trials[0]
    assert (trial.model, trial.scaler, trial.ensemble_size) == ("boltz2", "fk_steering", 2)
    assert trial.refined_cif_path == trial.trial_dir / "refined.cif"
    assert trial.refined_cif_path.exists()
    assert trial.reference_structure_path == fx.protein_configs_csv.parent / "0.5occA_0.5occB.cif"
    assert trial.density_path == fx.protein_configs_csv.parent / "0.5occA_0.5occB.ccp4"
    assert trial.experiment_files == [trial.density_path]
    assert trial.resolution == 2.0
    assert trial.altloc_occupancies == {"A": 0.5, "B": 0.5}


def test_trials_are_scored_against_an_edited_copy_of_the_references_file(
    rscc_fixture_factory, tmp_path
) -> None:
    """A user copies references.csv, points a protein at held-out data and passes the copy."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    references = pd.read_csv(fx.grid_search_results_path / "references.csv")
    references["structure"] = "/held_out/1vme.cif"
    references["experiment_files"] = '["/held_out/1vme.mtz", "/held_out/1vme.ccp4"]'
    edited_references_path = tmp_path / "held_out_references.csv"
    references.to_csv(edited_references_path, index=False)

    (trial,) = load_trials([fx.grid_search_results_path / "results.json"], edited_references_path)

    assert str(trial.reference_structure_path) == "/held_out/1vme.cif"
    assert [str(path) for path in trial.experiment_files] == [
        "/held_out/1vme.mtz",
        "/held_out/1vme.ccp4",
    ]
    assert str(trial.density_path) == "/held_out/1vme.ccp4"


def test_a_failed_trial_is_not_evaluated(rscc_fixture_factory) -> None:
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    results_path = fx.grid_search_results_path / "results.json"
    failed_dir = fx.grid_search_results_path / "failed_trial"
    failed_dir.mkdir()
    metadata = {
        "trial_id": "failed",
        "protein": "1vme",
        "status": "failed",
        "output_dir": str(failed_dir),
        "inputs": [],
        "outputs": [],
    }
    (failed_dir / "job_metadata.json").write_text(json.dumps(metadata))
    add_trial(results_path, failed_dir)

    trials = load_trials([results_path])

    assert [trial.trial_id for trial in trials] == ["trial-0.5occA_0.5occB-0"]


def test_a_missing_references_file_is_an_error(rscc_fixture_factory) -> None:
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    (fx.grid_search_results_path / "references.csv").unlink()

    with pytest.raises(FileNotFoundError, match="--references-csv"):
        load_trials([fx.grid_search_results_path / "results.json"])
