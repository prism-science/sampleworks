"""
Unit tests for ``scripts/eval/classify_altloc_regions.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pytest
from atomworks.io.utils.io_utils import load_any
from sampleworks.eval.grid_search_eval_utils import translate_selection
from sampleworks.utils.atom_array_utils import detect_altlocs, load_structure_with_altlocs
from sampleworks.utils.cif_utils import find_altloc_selections

from tests.eval.export_reading import read_table
from tests.script_loader import load_script
from tests.utils.atom_array_builders import altlocs_to_ensemble_cif


_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "eval" / "classify_altloc_regions.py"
)


@pytest.fixture
def classify_script():
    """Import the script module by path so tests don't require it on ``sys.path``."""
    return load_script(_SCRIPT_PATH)


def _classify_input_csv(tmp_path: Path, resources_dir: Path, selection: str) -> Path:
    """Write a one-row input CSV for the 1vme altloc CIF with the given selection.

    Skips the test if the CIF resource is missing.
    """
    cif_path = resources_dir / "1vme" / "1vme_final_carved_edited_0.5occA_0.5occB.cif"
    if not cif_path.exists():
        pytest.skip(f"Test resource not found: {cif_path}")
    input_csv = tmp_path / "input.csv"
    pd.DataFrame([{"protein": "1VME", "structure": str(cif_path), "selection": selection}]).to_csv(
        input_csv, index=False
    )
    return input_csv


def _make_args(*, input_csv: Path, output_dir: Path, metric: str = "lddt") -> argparse.Namespace:
    return argparse.Namespace(
        input_csv=input_csv,
        cif_root=None,
        output_dir=output_dir,
        strict=True,
        domain_shift_min_span=50,
        loop_score_metric=metric,
        loop_score_threshold=None,
    )


def _classifications(export_dir: Path) -> pd.DataFrame:
    """Read ``altloc_classification`` with the text and altlocs of each selection."""
    rows = read_table(export_dir, "altloc_classification")
    return rows.merge(read_table(export_dir, "selections"), on="selection_id", how="left")


def test_union_selection_is_not_classified(tmp_path: Path, resources_dir: Path, classify_script):
    """Every span of 1VME is classified once and the union appended after them is skipped.

    The selection is find_altloc_selections's own spans and unions for the 1VME resource,
    joined. The classified rows must be exactly the spans.
    """
    cif_path = resources_dir / "1vme" / "1vme_final_carved_edited_0.5occA_0.5occB.cif"
    if not cif_path.exists():
        pytest.skip(f"Test resource not found: {cif_path}")
    spans, unions = find_altloc_selections(cif_path, "label_alt_id", 1)
    assert unions, "the resource should produce a union to append after its spans"

    input_csv = _classify_input_csv(tmp_path, resources_dir, ";".join(spans + unions))
    output_dir = tmp_path / "export"

    classify_script.main(_make_args(input_csv=input_csv, output_dir=output_dir))

    df = _classifications(output_dir)
    classified = df[df["status"] == "success"]
    # The selections table holds each selection in the atomworks syntax.
    assert classified["selection_text"].tolist() == [translate_selection(s) for s in spans]
    assert classified["change_class"].notna().all()
    skipped = df[df["status"] == "skipped"]
    assert skipped["selection_text"].tolist() == [translate_selection(s) for s in unions]
    assert skipped["reason"].str.contains("union").all()
    assert skipped["change_class"].isna().all()
    # The rows describe a structure file, so the export has no trial tables.
    assert not (output_dir / "trials.jsonl").exists()


def test_a_structure_file_that_does_not_exist_gets_a_skipped_row(tmp_path: Path, classify_script):
    input_csv = tmp_path / "input.csv"
    missing_cif = tmp_path / "missing.cif"
    pd.DataFrame(
        [{"protein": "1VME", "structure": str(missing_cif), "selection": "chain A and resi 1-5"}]
    ).to_csv(input_csv, index=False)
    output_dir = tmp_path / "export"

    classify_script.main(_make_args(input_csv=input_csv, output_dir=output_dir))

    (row,) = read_table(output_dir, "altloc_classification").to_dict("records")
    assert row["status"] == "skipped"
    assert str(missing_cif) in row["reason"]
    assert pd.isna(row["selection_id"]) and pd.isna(row["change_class"])


@pytest.mark.parametrize("metric", ["lddt", "rmsd"])
def test_ensemble_classification_matches_single_model(
    tmp_path: Path, resources_dir: Path, metric: str, classify_script
) -> None:
    """A two-altloc structure rewritten as a 2-model ensemble gets the same classifications.

    Parameters
    ----------
    tmp_path
        Directory for the ensemble CIF.
    resources_dir
        Test resources root.
    metric
        Loop scoring metric.
    classify_script
        The script module.
    """
    cif_path = resources_dir / "1vme" / "1vme_final_carved_edited_0.5occA_0.5occB.cif"
    ensemble_path = altlocs_to_ensemble_cif(cif_path, tmp_path / "ensemble.cif")
    # The fixture has exactly altlocs A and B, so the ensemble has two models and each side has
    # one conformer pair: A-B and model_0-model_1.
    assert detect_altlocs(load_structure_with_altlocs(cif_path)).altloc_ids == ["A", "B"]
    assert load_any(ensemble_path).stack_depth() == 2
    spans, _ = find_altloc_selections(cif_path, min_span=1)
    selection = ";".join(spans)

    def classify(path: Path) -> pd.DataFrame:
        """Classify every altloc selection of the single-model structure on ``path``.

        Parameters
        ----------
        path
            Structure to classify the selections on.

        Returns
        -------
        pd.DataFrame
            One ``altloc_classification`` row per selection, with its ``selections`` row.
        """
        input_csv = tmp_path / f"{path.stem}.csv"
        pd.DataFrame([{"protein": "1VME", "structure": str(path), "selection": selection}]).to_csv(
            input_csv, index=False
        )
        output_dir = tmp_path / f"{path.stem}_export"
        classify_script.main(_make_args(input_csv=input_csv, output_dir=output_dir, metric=metric))
        return _classifications(output_dir)

    single_model, ensemble = classify(cif_path), classify(ensemble_path)
    assert len(single_model) > 0, "no selections were classified"
    assert (single_model["status"] == "success").all()
    for column in ("selection_text", "status", "change_class", "n_backbone_altloc_residues"):
        assert ensemble[column].tolist() == single_model[column].tolist()
    assert ensemble["score"].astype(float).tolist() == pytest.approx(
        single_model["score"].astype(float).tolist(), nan_ok=True
    )
    assert set(single_model["altloc_ids"]) == {'["A", "B"]'}
    assert set(ensemble["altloc_ids"]) == {'["model_0", "model_1"]'}
    # Every loop row is scored by the one conformer pair; other rows have no pair scores
    single_pairs = [json.loads(cell) for cell in single_model["pair_scores"].dropna()]
    ensemble_pairs = [json.loads(cell) for cell in ensemble["pair_scores"].dropna()]
    assert set().union(*single_pairs) == {"A-B"}
    assert set().union(*ensemble_pairs) == {"model_0-model_1"}
