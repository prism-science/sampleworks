"""Tests for the export that ``scripts/eval/lddt_evaluation_script.py`` writes."""

from pathlib import Path

import pandas as pd
import pytest
from atomworks.io.utils.io_utils import to_cif_file
from biotite.structure import stack
from sampleworks.eval.grid_search_eval_utils import load_reference_conformers

from tests.eval.conftest import _REAL_CIF
from tests.eval.export_reading import read_table
from tests.script_loader import load_script


_SELECTION = "chain A and resi 326-339"


@pytest.fixture
def lddt_script():
    """The lDDT evaluation script, imported by path."""
    # The script clusters with scikit-learn, an `analysis` dependency some model envs lack.
    pytest.importorskip("sklearn", reason="scikit-learn not installed")
    return load_script(
        Path(__file__).resolve().parents[2] / "scripts" / "eval" / "lddt_evaluation_script.py"
    )


def _write_refined_cifs_from_reference_altlocs(fx, members_per_altloc: int) -> None:
    """Replace each refined CIF with copies of altloc A and altloc B of the reference."""
    altloc_a, altloc_b = load_reference_conformers(_REAL_CIF, (_SELECTION,))[_SELECTION].stack
    ensemble = stack([altloc_a, altloc_b] * members_per_altloc)
    for refined_cif in Path(fx.grid_search_results_path).rglob("refined.cif"):
        refined_cif.unlink()
        to_cif_file(ensemble, refined_cif)


def test_an_ensemble_split_between_two_altlocs_has_half_occupancies_and_a_silhouette(
    rscc_fixture_factory, lddt_script
):
    """A user reads the predicted occupancy of each altloc and the silhouette of a trial."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1, selections=(_SELECTION,))
    _write_refined_cifs_from_reference_altlocs(fx, members_per_altloc=2)

    lddt_script.main(fx)

    occupancies = read_table(fx.output_dir, "predicted_occupancy").set_index("altloc_id")
    assert (occupancies["status"] == "success").all(), occupancies["reason"].tolist()
    assert occupancies["predicted_occupancy"].astype(float).to_dict() == {"A": 0.5, "B": 0.5}
    (silhouette,) = read_table(fx.output_dir, "silhouette").to_dict("records")
    assert silhouette["status"] == "success", silhouette["reason"]
    assert silhouette["altloc_ids"] == '["A", "B"]'
    assert float(silhouette["avg_silhouette"]) == pytest.approx(1.0)
    assert float(silhouette["avg_silhouette_to_ref"]) == pytest.approx(1.0)


def test_one_member_per_altloc_has_occupancies_but_no_silhouette(rscc_fixture_factory, lddt_script):
    """A silhouette score needs more ensemble members than clusters."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1, selections=(_SELECTION,))
    _write_refined_cifs_from_reference_altlocs(fx, members_per_altloc=1)

    lddt_script.main(fx)

    occupancy = read_table(fx.output_dir, "predicted_occupancy")
    assert (occupancy["status"] == "success").all()
    assert occupancy["predicted_occupancy"].astype(float).tolist() == [0.5, 0.5]
    (silhouette,) = read_table(fx.output_dir, "silhouette").to_dict("records")
    assert silhouette["status"] == "success"
    assert pd.isna(silhouette["avg_silhouette"])
    assert float(silhouette["avg_silhouette_to_ref"]) == pytest.approx(1.0)


def test_a_trial_without_a_reference_structure_gets_skipped_rows(rscc_fixture_factory, lddt_script):
    """Without the reference structure, the selection and the altlocs cannot be described."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1, selections=(_SELECTION,))
    references_path = fx.grid_search_results_path / "references.csv"
    references = pd.read_csv(references_path)
    references["structure"] = "/not_there/1vme.cif"
    references.to_csv(references_path, index=False)

    lddt_script.main(fx)

    for table in ("silhouette", "predicted_occupancy"):
        (row,) = read_table(fx.output_dir, table).to_dict("records")
        assert row["status"] == "skipped"
        assert pd.isna(row["selection_id"])
        assert pd.isna(row["reference_id"])


def test_a_trial_with_a_missing_experiment_file_gets_skipped_rows(
    rscc_fixture_factory, lddt_script
):
    """The reference cannot be identified without all of its files, so nothing is evaluated."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1, selections=(_SELECTION,))
    references_path = fx.grid_search_results_path / "references.csv"
    references = pd.read_csv(references_path)
    references["experiment_files"] = '["/not_there/1vme.ccp4"]'
    references.to_csv(references_path, index=False)

    lddt_script.main(fx)

    for table in ("silhouette", "predicted_occupancy"):
        rows = read_table(fx.output_dir, table)
        assert (rows["status"] == "skipped").all()
        assert rows["reason"].str.contains("/not_there/1vme.ccp4").all()
        assert rows["selection_id"].notna().all()
        assert rows["reference_id"].isna().all()
