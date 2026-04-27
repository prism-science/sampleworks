"""
Integration tests for ``scripts/eval/rmsd_evaluation_script.py``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tests.eval.export_reading import read_table
from tests.script_loader import load_script


_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "eval" / "rmsd_evaluation_script.py"
)


@pytest.fixture
def rmsd_script():
    """Import the script module by path so tests don't require it on ``sys.path``."""
    return load_script(_SCRIPT_PATH)


def _read_results(fx) -> pd.DataFrame:
    return read_table(fx.output_dir, "min_altloc_rmsd")


@pytest.mark.parametrize("occupancy_a", [0.5, 0.7, 1.0])
def test_each_reference_altloc_gets_a_min_rmsd(rscc_fixture_factory, rmsd_script, occupancy_a):
    """1 group x 1 trial x 1 selection produces one row per altloc of the reference.

    The fixture is the same CIF as both the reference and
    the trial's ``refined.cif``. ``load_any`` defaults pick a single altloc, so the trial is
    effectively the altloc-A reference. That is, ``min_rmsd`` to A must be ~0 while
    ``min_rmsd`` to B must be strictly positive.

    The trial finds its reference by its protein name at every occupancy, whether or not
    ``1 - occupancy_a`` is exact in floating point (0.7 is not).
    """
    fx = rscc_fixture_factory(
        group_occupancies=[(occupancy_a, 1.0 - occupancy_a)],
        trials_per_group=1,
        selections=("chain A and resi 326-339",),
    )

    rmsd_script.main(fx)

    df = _read_results(fx)
    (selection,) = read_table(fx.output_dir, "selections").to_dict("records")
    (reference,) = read_table(fx.output_dir, "references").to_dict("records")
    assert (df["selection_id"] == selection["selection_id"]).all()
    assert (df["reference_id"] == reference["reference_id"]).all()
    assert (df["status"] == "success").all()
    min_rmsd = df.set_index("altloc_id")["min_rmsd"].astype(float)
    assert sorted(min_rmsd.index) == ["A", "B"]
    assert min_rmsd["A"] == pytest.approx(0.0, abs=1e-4)
    assert min_rmsd["B"] > 0.1


def test_missing_reference_produces_a_skipped_row(rscc_fixture_factory, rmsd_script):
    """Trials whose protein has no listed reference produce a ``skipped`` row.

    The script must still emit a row for the trial, with no ``min_rmsd``, rather than
    aborting.
    """
    fx = rscc_fixture_factory(
        n_groups=1, trials_per_group=1, selections=("chain A and resi 326-339",)
    )

    references_path = fx.grid_search_results_path / "references.csv"
    pd.read_csv(references_path).iloc[:0].to_csv(references_path, index=False)

    rmsd_script.main(fx)

    (row,) = _read_results(fx).to_dict("records")
    assert row["status"] == "skipped"
    assert row["reason"].startswith("no reference structure")
    assert pd.isna(row["min_rmsd"])
    assert pd.isna(row["selection_id"]) and pd.isna(row["altloc_id"])


def test_a_refined_cif_that_cannot_be_read_gets_error_rows(rscc_fixture_factory, rmsd_script):
    fx = rscc_fixture_factory(
        n_groups=1, trials_per_group=1, selections=("chain A and resi 326-339",)
    )
    (refined_cif,) = Path(fx.grid_search_results_path).rglob("refined.cif")
    # the refined CIF of the fixture links to a test resource
    refined_cif.unlink()
    refined_cif.write_text("not a CIF file")

    rmsd_script.main(fx)

    df = _read_results(fx)
    assert sorted(df["altloc_id"]) == ["A", "B"]
    assert (df["status"] == "error").all()
    assert df["reason"].notna().all() and df["min_rmsd"].isna().all()
