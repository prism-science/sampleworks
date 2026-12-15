"""Tests for ``scripts/eval/run_and_process_tortoize.py``."""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from tests.eval.export_reading import read_table
from tests.script_loader import load_script


_NEEDS_TORTOIZE = pytest.mark.skipif(
    shutil.which("tortoize") is None,
    reason="tortoize is installed in the analysis environments",
)


@pytest.fixture
def tortoize_script():
    """The tortoize script, imported by path."""
    return load_script(
        Path(__file__).resolve().parents[2] / "scripts" / "eval" / "run_and_process_tortoize.py"
    )


@_NEEDS_TORTOIZE
@pytest.mark.slow
def test_each_ensemble_member_and_residue_gets_z_scores(rscc_fixture_factory, tortoize_script):
    """A user reads the z-scores of each ensemble member and of each of its residues."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)

    tortoize_script.main(fx)

    (trial_output,) = read_table(fx.output_dir, "trial_outputs").to_dict("records")
    (protein_row,) = read_table(fx.output_dir, "tortoize_protein_stats").to_dict("records")
    assert protein_row["output_id"] == trial_output["output_id"]
    assert protein_row["ensemble_member"] == "1"
    assert protein_row["status"] == "success"
    assert not pd.isna(protein_row["ramachandran_z_score"])
    assert not pd.isna(protein_row["torsion_z_score"])

    residues = read_table(fx.output_dir, "tortoize_residues")
    assert (residues["status"] == "success").all()
    assert residues[["asymID", "compID", "seqID", "strandID", "ss_type"]].notna().all(axis=None)
    assert not residues.duplicated(["ensemble_member", "asymID", "seqID"]).any()
    # tortoize reports no torsion z-score for a residue without side-chain torsion angles
    glycines = residues[residues["compID"] == "GLY"]
    assert len(glycines) > 0
    assert glycines["ramachandran_z_score"].notna().all()
    assert glycines["torsion_z_score"].isna().all()


@_NEEDS_TORTOIZE
@pytest.mark.slow
def test_a_refined_cif_that_tortoize_cannot_read_gets_error_rows(
    rscc_fixture_factory, tortoize_script
):
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    (refined_cif,) = Path(fx.grid_search_results_path).rglob("refined.cif")
    # the refined CIF of the fixture links to a test resource
    refined_cif.unlink()
    refined_cif.write_text("not a CIF file")

    tortoize_script.main(fx)

    for table in ("tortoize_residues", "tortoize_protein_stats"):
        (row,) = read_table(fx.output_dir, table).to_dict("records")
        assert row["ensemble_member"] == "1"
        assert row["status"] == "error"
        assert row["reason"]


def test_a_residue_with_neither_z_score_is_undefined(tortoize_script):
    ids = {"output_id": "output", "ensemble_member": 1}
    scored = {"asymID": "A", "compID": "SER", "seqID": 1, "ramachandran": {"z-score": -0.5}}
    unscored = {"asymID": "A", "compID": "SER", "seqID": 2}

    scored_row, unscored_row = tortoize_script.flatten_residues(
        {"residues": [scored, unscored]}, ids
    )

    assert scored_row["status"] == "success"
    assert scored_row["ramachandran_z_score"] == -0.5
    assert scored_row["torsion_z_score"] is None
    assert unscored_row["status"] == "undefined"
    assert unscored_row["seqID"] == 2
    assert "ramachandran_z_score" not in unscored_row
