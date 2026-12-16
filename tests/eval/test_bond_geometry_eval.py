"""Tests for ``scripts/eval/bond_geometry_eval.py``."""

import json
from pathlib import Path

import pytest
from atomworks.io.utils.io_utils import load_any, to_cif_file
from biotite.structure import stack

from tests.eval.export_reading import read_table
from tests.script_loader import load_script


pytest.importorskip("peppr", reason="peppr is installed in the analysis environments")

_OUTLIER_ATOM_COLUMNS = ["chain_id", "residue_id", "residue_name", "atom_id"]


@pytest.fixture
def bond_geometry_script():
    """The bond geometry script, imported by path."""
    return load_script(
        Path(__file__).resolve().parents[2] / "scripts" / "eval" / "bond_geometry_eval.py"
    )


def _unlinked_refined_cif(fx) -> Path:
    """Remove the refined CIF of a one-trial fixture, which links to a test resource."""
    (refined_cif,) = Path(fx.grid_search_results_path).rglob("refined.cif")
    refined_cif.unlink()
    return refined_cif


@pytest.mark.slow
def test_each_ensemble_member_gets_a_fraction_of_outliers(
    rscc_fixture_factory, bond_geometry_script
):
    """A user reads the fraction of outlier bonds and angles of each ensemble member."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)

    bond_geometry_script.main(fx)

    (trial_output,) = read_table(fx.output_dir, "trial_outputs").to_dict("records")
    for table in ("bond_length", "bond_angle"):
        rows = read_table(fx.output_dir, table)
        assert (rows["output_id"] == trial_output["output_id"]).all()
        assert rows["ensemble_member"].astype(int).tolist() == json.loads(
            trial_output["ensemble_members"]
        )
        assert (rows["status"] == "success").all()
        assert rows["outlier_fraction"].astype(float).between(0, 1).all()


@pytest.mark.slow
def test_a_stretched_bond_is_listed_as_an_outlier_of_its_ensemble_member(
    rscc_fixture_factory, bond_geometry_script
):
    """Moving one CA atom by 3 Å in the second of two ensemble members breaks its bonds."""
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    (linked_cif,) = Path(fx.grid_search_results_path).rglob("refined.cif")
    intact = load_any(linked_cif)[0]
    refined_cif = _unlinked_refined_cif(fx)
    stretched = intact.copy()
    moved_atom = (stretched.res_id == 100) & (stretched.atom_name == "CA")
    assert moved_atom.sum() == 1
    stretched.coord[moved_atom] += 3.0
    to_cif_file(stack([intact, stretched]), refined_cif)

    bond_geometry_script.main(fx)

    outliers = read_table(fx.output_dir, "bond_length_outliers")
    is_moved_atom = (
        (outliers["atom1_residue_id"] == "100") & (outliers["atom1_atom_id"] == "CA")
    ) | ((outliers["atom2_residue_id"] == "100") & (outliers["atom2_atom_id"] == "CA"))
    assert set(outliers.loc[is_moved_atom, "ensemble_member"]) == {"2"}
    assert (
        outliers.loc[is_moved_atom, "bond_length"].astype(float)
        > outliers.loc[is_moved_atom, "upper_bound"].astype(float)
    ).all()
    fractions = read_table(fx.output_dir, "bond_length").astype({"outlier_fraction": float})
    intact_fraction, stretched_fraction = fractions.sort_values("ensemble_member")[
        "outlier_fraction"
    ]
    assert stretched_fraction > intact_fraction
    angle_outliers = read_table(fx.output_dir, "bond_angle_outliers")
    assert "outer_atom_distance" in angle_outliers.columns


@pytest.mark.slow
def test_a_refined_cif_that_cannot_be_read_gets_error_rows(
    rscc_fixture_factory, bond_geometry_script
):
    fx = rscc_fixture_factory(n_groups=1, trials_per_group=1)
    _unlinked_refined_cif(fx).write_text("not a CIF file")

    bond_geometry_script.main(fx)

    for table in ("bond_length", "bond_angle"):
        (row,) = read_table(fx.output_dir, table).to_dict("records")
        assert row["ensemble_member"] == "1"
        assert row["status"] == "error"
        assert row["reason"]
    assert len(read_table(fx.output_dir, "bond_length_outliers")) == 0
