"""Each ported eval script writes an export that follows ``scripts/eval/DATA_CONTRACT.md``.

A script is added to ``PORTED_SCRIPTS`` when it is ported to ``write_export``.
"""

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from tests.eval.conftest import _REAL_CIF
from tests.eval.export_reading import JSONL_TABLES, read_table
from tests.script_loader import load_script


_EVAL_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "eval"
# Script file of each ported analysis job, and the metric tables that it writes.
PORTED_SCRIPTS = {
    "rscc_grid_search_script.py": {"rscc"},
    "lddt_evaluation_script.py": {"silhouette", "predicted_occupancy"},
    "rmsd_evaluation_script.py": {"min_altloc_rmsd"},
    "bond_geometry_eval.py": {
        "bond_length",
        "bond_angle",
        "bond_length_outliers",
        "bond_angle_outliers",
    },
    "run_and_process_tortoize.py": {"tortoize_residues", "tortoize_protein_stats"},
    "run_and_process_phenix_clashscore.py": {"clashscore"},
    "classify_altloc_regions.py": {"altloc_classification"},
}
# Tables that a job writes only if it uses selections and references.
REFERENCE_TABLES = {"selections", "references", "reference_occupancy"}
SCRIPTS_WITHOUT_REFERENCES = {
    "bond_geometry_eval.py",
    "run_and_process_tortoize.py",
    "run_and_process_phenix_clashscore.py",
}
# Tables that every export of a job with trials, selections and references holds.
SHARED_TABLES = {
    "trials",
    "trial_inputs",
    "trial_outputs",
    "files",
    "selections",
    "references",
    "evaluations",
    "reference_occupancy",
}


def documented_columns() -> dict[str, set[str]]:
    """Read the columns of each table from the "Column types" section of the contract."""
    contract = (_EVAL_SCRIPTS / "DATA_CONTRACT.md").read_text()
    contract = contract[contract.index("\n## Column types\n") :]
    columns: dict[str, set[str]] = {}
    for table, column in re.findall(r"^\| `(\w+)` \| `?(\w+)`? \| ", contract, re.MULTILINE):
        columns.setdefault(table, set()).add(column)
    return columns


@pytest.mark.slow
@pytest.mark.parametrize("script_name", sorted(PORTED_SCRIPTS))
def test_export_has_the_documented_tables_and_columns(script_name, rscc_fixture_factory, tmp_path):
    if script_name == "lddt_evaluation_script.py":
        pytest.importorskip("sklearn", reason="scikit-learn not installed")
    if script_name == "bond_geometry_eval.py":
        pytest.importorskip("peppr", reason="peppr is installed in the analysis environments")
    if script_name == "run_and_process_tortoize.py" and shutil.which("tortoize") is None:
        pytest.skip("tortoize is installed in the analysis environments")
    if (
        script_name == "run_and_process_phenix_clashscore.py"
        and shutil.which("phenix.clashscore") is None
    ):
        pytest.skip("phenix is not installed")
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    expected_shared = SHARED_TABLES
    if script_name in SCRIPTS_WITHOUT_REFERENCES:
        expected_shared = SHARED_TABLES - REFERENCE_TABLES
    if script_name == "classify_altloc_regions.py":
        # This job classifies the selections of a structure file, not the trials.
        expected_shared = {"files", "selections", "evaluations"}
        input_csv = tmp_path / "altloc_selections.csv"
        selections = pd.read_csv(fx.protein_configs_csv).assign(structure=str(_REAL_CIF))
        selections.to_csv(input_csv, index=False)
        fx = argparse.Namespace(
            input_csv=input_csv,
            cif_root=None,
            output_dir=fx.output_dir,
            strict=True,
            domain_shift_min_span=50,
            loop_score_metric="lddt",
            loop_score_threshold=None,
        )

    load_script(_EVAL_SCRIPTS / script_name).main(fx)

    written_tables = {path.stem for path in fx.output_dir.iterdir()} - {"manifest"}
    assert written_tables == expected_shared | PORTED_SCRIPTS[script_name]
    documented = documented_columns()
    for table in written_tables:
        rows = read_table(fx.output_dir, table)
        assert len(rows) > 0, f"{table} is empty"
        # A JSON Lines table leaves out the keys that have no value.
        if table in JSONL_TABLES:
            assert set(rows.columns) <= documented[table], table
        else:
            assert set(rows.columns) == documented[table], table
