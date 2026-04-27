"""Tests for ``scripts/eval/run_and_process_phenix_clashscore.py``."""

import shutil
from pathlib import Path

import pytest

from tests.eval.export_reading import read_table
from tests.script_loader import load_script


_NEEDS_PHENIX = pytest.mark.skipif(
    shutil.which("phenix.clashscore") is None, reason="phenix is not installed"
)


@pytest.fixture
def clashscore_script():
    """The clashscore script, imported by path."""
    return load_script(
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "eval"
        / "run_and_process_phenix_clashscore.py"
    )


@_NEEDS_PHENIX
@pytest.mark.slow
def test_each_ensemble_member_gets_a_clashscore(rscc_fixture_factory, clashscore_script):
    """A user reads the clashscore of each ensemble member of a refined CIF."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)

    clashscore_script.main(fx)

    (trial_output,) = read_table(fx.output_dir, "trial_outputs").to_dict("records")
    (row,) = read_table(fx.output_dir, "clashscore").to_dict("records")
    assert row["output_id"] == trial_output["output_id"]
    assert row["ensemble_member"] == "1"
    assert row["status"] == "success"
    assert float(row["clashscore"]) >= 0
    assert int(row["num_clashes"]) >= 0


def test_each_model_of_the_summary_is_an_ensemble_member(clashscore_script):
    summary_results = {
        "1": {"clashscore": 4.5, "num_clashes": 12},
        "2": {"clashscore": None, "num_clashes": None},
    }

    scored, unscored, missing = clashscore_script.summary_rows(summary_results, "output", (1, 2, 3))

    assert scored == {
        "output_id": "output",
        "ensemble_member": 1,
        "status": "success",
        "clashscore": 4.5,
        "num_clashes": 12,
    }
    assert (unscored["ensemble_member"], unscored["status"]) == (2, "undefined")
    assert (missing["ensemble_member"], missing["status"]) == (3, "error")
    assert "clashscore" not in unscored and "clashscore" not in missing


def test_the_only_model_of_a_file_is_its_only_ensemble_member(clashscore_script):
    """phenix gives the only model of a file an empty model ID."""
    (row,) = clashscore_script.summary_rows({"": {"clashscore": 0.0, "num_clashes": 0}}, "o", (1,))

    assert (row["ensemble_member"], row["status"], row["clashscore"]) == (1, "success", 0.0)
