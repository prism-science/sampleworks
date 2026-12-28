"""An analyst reads back the export tables that ``write_table`` writes."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sampleworks.eval.export_utils import write_table

from tests.eval.export_reading import merge_jsonl, read_table


def test_metric_table_reads_back_ids_labels_and_missing_values(tmp_path: Path) -> None:
    """IDs and labels that look like numbers or NaN come back as written; missing is empty."""
    rows = [
        {"output_id": "1E10", "altloc_id": "NA", "status": "success", "min_rmsd": 0.42},
        {
            "output_id": "o17",
            "altloc_id": "B",
            "status": "error",
            "reason": 'no atoms match "chain A, resi 13-46"',
            "min_rmsd": float("nan"),
        },
    ]
    columns = ["output_id", "altloc_id", "status", "reason", "min_rmsd"]

    write_table(tmp_path, "min_altloc_rmsd", rows, columns)
    min_altloc_rmsd = read_table(tmp_path, "min_altloc_rmsd")

    assert list(min_altloc_rmsd.columns) == columns
    assert min_altloc_rmsd["output_id"].tolist() == ["1E10", "o17"]
    assert min_altloc_rmsd["altloc_id"].tolist() == ["NA", "B"]
    assert pd.isna(min_altloc_rmsd.loc[0, "reason"])
    assert min_altloc_rmsd.loc[1, "reason"] == 'no atoms match "chain A, resi 13-46"'
    min_rmsd = min_altloc_rmsd["min_rmsd"].astype(float)
    assert min_rmsd[0] == 0.42
    assert math.isnan(min_rmsd[1])


def test_altloc_labels_read_back_from_a_json_cell(tmp_path: Path) -> None:
    """A blank, lower-case or numeric altloc label survives, and [] differs from missing."""
    rows = [
        {"selection_id": "s1", "altloc_ids": ["A", "", "a", "1"]},
        {"selection_id": "s2", "altloc_ids": []},
        {"selection_id": "s3", "altloc_ids": None},
    ]

    write_table(tmp_path, "selections", rows)
    altloc_ids = read_table(tmp_path, "selections")["altloc_ids"]

    assert json.loads(altloc_ids[0]) == ["A", "", "a", "1"]
    assert json.loads(altloc_ids[1]) == []
    assert pd.isna(altloc_ids[2])


def test_integers_and_booleans_read_back_next_to_missing_values(tmp_path: Path) -> None:
    """An integer stays an integer beside a missing value, and a boolean is true or false."""
    rows = [
        {"output_id": "o17", "ensemble_member": 1, "has_outliers": True},
        {"output_id": "o17", "ensemble_member": None, "has_outliers": np.bool_(False)},
    ]

    write_table(tmp_path, "bond_length", rows)
    bond_length = read_table(tmp_path, "bond_length")

    assert bond_length.loc[0, "ensemble_member"] == "1"
    assert pd.isna(bond_length.loc[1, "ensemble_member"])
    assert (bond_length["has_outliers"] == "true").tolist() == [True, False]


def test_table_with_no_rows_keeps_its_columns_and_extra_columns_follow(tmp_path: Path) -> None:
    """An empty table still has its header, and a column outside ``columns`` is kept."""
    columns = ["output_id", "ensemble_member", "bond_length"]

    write_table(tmp_path, "bond_length_outliers", [], columns)
    write_table(tmp_path, "clashscore", [{"clashscore": 4.2, "output_id": "o17"}], ["output_id"])

    assert list(read_table(tmp_path, "bond_length_outliers").columns) == columns
    assert list(read_table(tmp_path, "clashscore").columns) == ["output_id", "clashscore"]


def test_trials_read_back_nested_settings_without_unused_ones(tmp_path: Path) -> None:
    """A dictionary stays a dictionary, and an unused setting is left out of the line."""
    loss_config = {"real_space_density": {"weight": 1.0, "loss_options": {"resolution": 1.8}}}
    rows = [
        {
            "trial_id": "t4",
            "protein": "1E10",
            "guidance_weight": 0.1,
            "num_gd_steps": None,
            "loss_config": loss_config,
        }
    ]

    path = write_table(tmp_path, "trials", rows)
    trials = read_table(tmp_path, "trials")

    assert "num_gd_steps" not in path.read_text()
    assert trials.loc[0, "protein"] == "1E10"
    assert trials.loc[0, "loss_config"] == loss_config


def test_shared_rows_repeated_in_two_exports_merge_to_one(tmp_path: Path) -> None:
    """The same trial written by two jobs is one row after merging their exports."""
    exports = [tmp_path / "rscc", tmp_path / "lddt"]
    for export in exports:
        export.mkdir()
    write_table(exports[0], "trials", [{"trial_id": "t4", "seed": 17, "protein": "6DUR"}])
    write_table(exports[1], "trials", [{"protein": "6DUR", "seed": 17, "trial_id": "t4"}])
    for export in exports:
        output = {"output_id": "o17", "trial_id": "t4", "ensemble_members": [1, 2], "file_id": "f9"}
        write_table(export, "trial_outputs", [output])

    trials = merge_jsonl(exports, "trials")
    trial_outputs = pd.concat(read_table(e, "trial_outputs") for e in exports).drop_duplicates()

    assert trials["trial_id"].tolist() == ["t4"]
    assert trial_outputs["output_id"].tolist() == ["o17"]
