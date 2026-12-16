"""
Integration tests for ``scripts/eval/rscc_grid_search_script.py``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import pytest
from sampleworks.eval.grid_search_eval_utils import translate_selection

from tests.eval.export_reading import read_table
from tests.script_loader import load_script


_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "eval" / "rscc_grid_search_script.py"
)


@pytest.fixture
def rscc_script():
    """Import the script module by path so tests don't require it on ``sys.path``."""
    return load_script(_SCRIPT_PATH)


def _read_results(fx) -> pd.DataFrame:
    """Read the rscc table of the export, with the text of each row's selection."""
    selections = read_table(fx.output_dir, "selections")[["selection_id", "selection_text"]]
    results = read_table(fx.output_dir, "rscc").merge(selections, on="selection_id")
    return results.rename(columns={"selection_text": "selection"}).astype({"rscc": float})


@pytest.mark.slow
def test_main_end_to_end_writes_an_export(rscc_fixture_factory, rscc_script):
    """2 groups x 2 trials x 2 selections -> 8 rows, each with near-perfect RSCC.

    refined.cif is identical to the reference whose density is the base map, so a
    correct end-to-end run (parse, align, density, RSCC) must yield RSCC ~1.0.
    Also pins the result columns and that identical trials yield identical RSCC.
    """
    fx = rscc_fixture_factory(n_groups=2, trials_per_group=2)

    rscc_script.main(fx)

    df = _read_results(fx)
    assert len(df) == 2 * 2 * 2

    assert (df["status"] == "success").all(), "no error rows expected on happy path"
    # Each row leads to its trial through trial_outputs, and both groups were scored.
    trial_outputs = read_table(fx.output_dir, "trial_outputs")
    trials = read_table(fx.output_dir, "trials")
    wide = df.merge(trial_outputs, on="output_id").merge(trials, on="trial_id")
    assert wide["protein_name"].nunique() == 2
    assert wide["reference_id"].nunique() == 2
    # refined.cif == the reference whose density is the base map, so each selection's RSCC is a
    # strong self-correlation: ~1.0 on CPU, but ~0.90 on GPU (the fixture builds the base map, which
    # may be on CPU or GPU depending on the test environment), and the two forward-model kernels
    # differ slightly — the smaller selection dips to ~0.897 on an H100). 0.89 keeps margin for
    # CPU/GPU variation.
    assert (df["rscc"] > 0.89).all(), f"expected strong self-correlation, got {df['rscc'].tolist()}"
    # Identical refined.cif across trials must yield identical RSCC per selection (catches a
    # cached base map being mutated/corrupted between trials).
    for sel, grp in df.groupby("selection"):
        assert np.allclose(grp["rscc"], grp["rscc"].iloc[0], atol=1e-6), (
            f"RSCC drifted across identical trials for {sel}: {grp['rscc'].tolist()}"
        )
    assert set(df["selection"]) == {translate_selection(s) for s in fx.selections}


@pytest.mark.slow
def test_trial_parse_failure_emits_error_rows(rscc_fixture_factory, rscc_script, monkeypatch):
    """
    Trial-level structure parsing failure results in one NaN-RSCC row per valid selection.
    """
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)

    real_parse_structure = rscc_script.parse_structure

    def flaky_parse_structure(path, **kwargs):
        if "refined" in str(path):
            raise RuntimeError("simulated trial parse failure")
        return real_parse_structure(path, **kwargs)

    monkeypatch.setattr(rscc_script, "parse_structure", flaky_parse_structure)

    rscc_script.main(fx)

    df = _read_results(fx)
    assert len(df) == len(fx.selections)
    assert df["rscc"].isna().all()
    assert (df["status"] == "error").all()
    assert df["reason"].str.contains("simulated trial parse failure").all()
    assert set(df["selection"]) == {translate_selection(s) for s in fx.selections}


@pytest.mark.slow
def test_per_selection_failure_isolated(rscc_fixture_factory, rscc_script, monkeypatch):
    """One selection's RSCC raise must not abort the other selection's row."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    bad_selection = translate_selection(fx.selections[0])

    real_rscc = rscc_script.rscc

    class FlakyRSCC:
        """Raise once on the first call, then delegate to the real rscc."""

        def __init__(self, real):
            self.real = real
            self.target_is_next = True

        def __call__(self, a, b):
            if self.target_is_next:
                self.target_is_next = False
                raise RuntimeError("simulated rscc failure")
            return self.real(a, b)

    # The selection loop calls rscc once per selection, in CSV order. Fail the first call.
    monkeypatch.setattr(rscc_script, "rscc", FlakyRSCC(real_rscc))

    rscc_script.main(fx)

    df = _read_results(fx).set_index("selection")
    assert len(df) == len(fx.selections)
    assert np.isnan(df.loc[bad_selection, "rscc"])
    assert df.loc[bad_selection, "status"] == "error"

    good_selection = translate_selection(fx.selections[1])
    assert not np.isnan(df.loc[good_selection, "rscc"])
    assert df.loc[good_selection, "status"] == "success"


@pytest.mark.slow
def test_selections_missing_from_ref_coords_warn_and_produce_a_skipped_row(
    rscc_fixture_factory, rscc_script, caplog
):
    """A selection absent from the reference structure gets a ``skipped`` row and a warning,
    while the valid selections are scored.
    """
    selections = (
        "chain A and resi 326-339",
        "chain A and resi 326-332",
        "chain Z and resi 9999-10000",  # no atoms in 1vme
    )
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1, selections=selections)

    with caplog.at_level(logging.WARNING):
        rscc_script.main(fx)

    df = _read_results(fx).set_index("selection")
    assert len(df) == 3
    scored, also_scored, missing = (translate_selection(s) for s in selections)
    assert df.loc[[scored, also_scored], "rscc"].notna().all()
    assert df.loc[missing, "status"] == "skipped"
    assert np.isnan(df.loc[missing, "rscc"])
    assert selections[2] in caplog.text, "the missing selection should be named in a warning"


def test_a_trial_without_a_density_map_gets_skipped_rows(rscc_fixture_factory, rscc_script):
    """A trial guided with reciprocal-space data only has no map to compute RSCC against."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    references_path = fx.grid_search_results_path / "references.csv"
    references = pd.read_csv(references_path)
    references["experiment_files"] = "[]"
    references.to_csv(references_path, index=False)

    rscc_script.main(fx)

    df = _read_results(fx)
    assert len(df) == len(fx.selections)
    assert (df["status"] == "skipped").all()
    assert df["reason"].str.contains("no density map").all()
    assert df["rscc"].isna().all()


def test_a_trial_without_a_reference_structure_gets_one_skipped_row(
    rscc_fixture_factory, rscc_script
):
    """Without the reference structure, the selections and the reference cannot be described."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    references_path = fx.grid_search_results_path / "references.csv"
    references = pd.read_csv(references_path)
    references["structure"] = "/not_there/1vme.cif"
    references.to_csv(references_path, index=False)

    rscc_script.main(fx)

    (row,) = read_table(fx.output_dir, "rscc").to_dict("records")
    assert row["status"] == "skipped"
    assert "no reference structure" in row["reason"]
    assert pd.isna(row["selection_id"])
    assert pd.isna(row["reference_id"])


def _list_experiment_files(fx, experiment_files: list[str]) -> None:
    """List other experimental data files for the protein of a one-group fixture."""
    references_path = fx.grid_search_results_path / "references.csv"
    references = pd.read_csv(references_path)
    references["experiment_files"] = json.dumps(experiment_files)
    references.to_csv(references_path, index=False)


def _listed_density_map(fx) -> str:
    references = pd.read_csv(fx.grid_search_results_path / "references.csv")
    (density_map,) = json.loads(references["experiment_files"].iloc[0])
    return density_map


@pytest.mark.slow
def test_a_trial_with_two_density_maps_has_the_rscc_of_each_map(
    rscc_fixture_factory, rscc_script, tmp_path
):
    """A user reads the RSCC against each map from one row, by the ID of the map file."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    density_map = _listed_density_map(fx)
    # RSCC does not depend on the scale of the map, so both maps give the same value.
    rescaled_map = gemmi.read_ccp4_map(density_map)
    rescaled_map.grid.array[:] *= 2
    rescaled_map.update_ccp4_header()
    rescaled_map.write_ccp4_map(str(tmp_path / "rescaled.ccp4"))
    _list_experiment_files(fx, [density_map, str(tmp_path / "rescaled.ccp4")])

    rscc_script.main(fx)

    df = read_table(fx.output_dir, "rscc")
    assert len(df) == len(fx.selections)
    assert (df["status"] == "success").all()
    (reference,) = read_table(fx.output_dir, "references").to_dict("records")
    assert set(df["reference_id"]) == {reference["reference_id"]}
    for rscc_by_map in df["rscc"].map(json.loads):
        assert set(rscc_by_map) == set(reference["experiment_file_ids"])
        first, second = rscc_by_map.values()
        assert first == pytest.approx(second, abs=1e-4)


@pytest.mark.slow
def test_a_trial_with_a_missing_experiment_file_gets_skipped_rows(
    rscc_fixture_factory, rscc_script
):
    """The reference cannot be identified without all of its files, so nothing is evaluated."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    _list_experiment_files(fx, [_listed_density_map(fx), "/not_there/1vme.ccp4"])

    rscc_script.main(fx)

    df = _read_results(fx)
    assert len(df) == len(fx.selections)
    assert (df["status"] == "skipped").all()
    assert df["reason"].str.contains("/not_there/1vme.ccp4").all()
    assert df["reference_id"].isna().all()
