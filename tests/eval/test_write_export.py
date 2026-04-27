"""An analysis job writes an export with ``write_export`` and an analyst reads it back.

The tables are read with the recipe from the "Reading exports" section of
``scripts/eval/EVALUATION.md``, which is the usual way to read an export, not the only one.
"""

import json
import logging
from pathlib import Path

import gemmi
import pandas as pd
import pytest
from atomworks.io.utils.io_utils import to_cif_file
from sampleworks.eval.export_utils import (
    MetricTable,
    Reference,
    Selection,
    write_export,
)
from sampleworks.eval.grid_search_eval_utils import load_reference_conformers
from sampleworks.eval.occupancy_utils import altloc_occupancies
from sampleworks.utils.atom_array_utils import load_structure_with_altlocs
from sampleworks.utils.tracking import source_md5

from tests.eval.export_reading import merge_jsonl, read_table


REFERENCE_STRUCTURE = (
    Path(__file__).resolve().parents[1]
    / "resources"
    / "1vme"
    / "1vme_final_carved_edited_0.5occA_0.5occB.cif"
)
SELECTION = Selection(
    structure=REFERENCE_STRUCTURE,
    selection_text="chain_id == 'A' and res_id >= 326 and res_id <= 339",
    numbering="author",
    altloc_ids=("A", "B"),
)
# Two trials of one grid search, in the shape that results.json records them. Only t4 is scored.
TRIAL_TABLES = {
    "trials": [
        {"trial_id": "t4", "protein": "1VME", "guidance_weight": 0.1, "checkpoint_file_id": "f0"},
        {"trial_id": "t5", "protein": "1VME", "guidance_weight": 0.5, "checkpoint_file_id": "f0"},
    ],
    "trial_inputs": [
        {"trial_id": "t4", "file_id": "f1", "role": "structure"},
        {"trial_id": "t5", "file_id": "f1", "role": "structure"},
    ],
    "trial_outputs": [
        {"output_id": "o17", "trial_id": "t4", "ensemble_members": [1, 2], "file_id": "f9"},
        {"output_id": "o18", "trial_id": "t5", "ensemble_members": [1, 2], "file_id": "f8"},
    ],
    "files": [
        {"file_id": "f0", "path": "boltz2_conf.ckpt"},
        {"file_id": "f1", "path": "1vme.cif"},
        {"file_id": "f8", "path": "ens2_gw0.5/refined.cif"},
        {"file_id": "f9", "path": "ens2_gw0.1/refined.cif"},
    ],
}


@pytest.fixture
def synthetic_reference(tmp_path: Path) -> Reference:
    """A reference whose map was generated with altloc A at 0.25 and altloc B at 0.75."""
    density_map = tmp_path / "1vme_0.25occA_0.75occB.ccp4"
    density_map.write_bytes(b"a synthetic map")
    return Reference(
        structure=REFERENCE_STRUCTURE,
        experiment_files=(density_map,),
        settings={"resolution": 1.8, "occupancies": {"A": 0.25, "B": 0.75}},
    )


def rscc_table(reference: Reference, **row: object) -> MetricTable:
    """Build an rscc table with one row for output o17, scored on ``SELECTION``."""
    ids = {
        "output_id": "o17",
        "selection_id": SELECTION.selection_id,
        "reference_id": reference.reference_id,
    }
    return MetricTable(
        name="rscc",
        version=1,
        ids=("output_id", "selection_id", "reference_id"),
        values={"rscc": "float64"},
        rows=[{**ids, **row}],
    )


def write_rscc_export(output_dir: Path, reference: Reference, **kwargs: object) -> Path:
    """Write an rscc export with one successful row."""
    options = {
        "job": "rscc",
        "version": 1,
        "settings": {"occupancies": [0.25]},
        "metrics": [rscc_table(reference, status="success", rscc=0.16)],
        "selections": [SELECTION],
        "references": [reference],
        **kwargs,
    }
    return write_export(output_dir, TRIAL_TABLES, **options)  # ty:ignore[invalid-argument-type]


def test_score_joins_back_to_its_trial_selection_and_reference(
    tmp_path: Path, synthetic_reference: Reference
) -> None:
    """Every ID of a metric row leads to one row of the shared table that it names."""
    export = write_rscc_export(tmp_path / "rscc", synthetic_reference, strict=True)

    rscc = read_table(export, "rscc").astype({"rscc": float})
    wide = (
        rscc.merge(read_table(export, "trial_outputs"), on="output_id")
        .merge(read_table(export, "trials"), on="trial_id")
        .merge(read_table(export, "selections"), on="selection_id")
        .merge(read_table(export, "references"), on="reference_id")
        .merge(read_table(export, "evaluations"), on="evaluation_id")
    )

    assert len(wide) == 1
    row = wide.iloc[0]
    assert row["rscc"] == 0.16
    assert row["guidance_weight"] == 0.1
    assert row["selection_text"] == SELECTION.selection_text
    assert json.loads(row["altloc_ids"]) == ["A", "B"]
    assert row["settings_x"] == {"resolution": 1.8, "occupancies": {"A": 0.25, "B": 0.75}}
    assert row["job"] == "rscc"


def test_export_holds_only_the_trials_that_were_scored(
    tmp_path: Path, synthetic_reference: Reference
) -> None:
    """The unscored trial and its files are left out; the reference's files are added."""
    export = write_rscc_export(tmp_path / "rscc", synthetic_reference)

    assert read_table(export, "trials")["trial_id"].tolist() == ["t4"]
    assert read_table(export, "trial_inputs")["trial_id"].tolist() == ["t4"]
    assert read_table(export, "trial_outputs")["output_id"].tolist() == ["o17"]
    paths = read_table(export, "files")["path"].tolist()
    assert "ens2_gw0.5/refined.cif" not in paths
    assert {"boltz2_conf.ckpt", "1vme.cif", "ens2_gw0.1/refined.cif"} <= set(paths)
    assert {str(REFERENCE_STRUCTURE), str(synthetic_reference.experiment_files[0])} <= set(paths)


def test_manifest_lists_the_tables_and_defines_the_metrics(
    tmp_path: Path, synthetic_reference: Reference
) -> None:
    """A reader learns each metric's ID and value columns from manifest.json."""
    export = write_rscc_export(tmp_path / "rscc", synthetic_reference)

    manifest = json.loads((export / "manifest.json").read_text())

    assert manifest["contract_version"] == 1
    assert manifest["written_by"]["job"] == "rscc"
    assert manifest["written_by"]["source_md5"] == source_md5()
    assert {path.stem for path in export.iterdir()} == {*manifest["tables"], "manifest"}
    assert manifest["metrics"]["rscc"] == {
        "version": 1,
        "ids": ["evaluation_id", "output_id", "selection_id", "reference_id"],
        "values": {"rscc": "float64"},
    }
    assert manifest["metrics"]["reference_occupancy"]["ids"] == [
        "reference_id",
        "selection_id",
        "altloc_id",
    ]


def test_reference_occupancy_of_a_synthetic_map_is_its_generation_occupancies(
    tmp_path: Path, synthetic_reference: Reference
) -> None:
    """The occupancies come from the reference's settings, not from the structure file."""
    export = write_rscc_export(tmp_path / "rscc", synthetic_reference)

    occupancy = read_table(export, "reference_occupancy").astype({"occupancy": float})

    assert dict(zip(occupancy["altloc_id"], occupancy["occupancy"], strict=True)) == {
        "A": 0.25,
        "B": 0.75,
    }
    assert occupancy["status"].tolist() == ["success", "success"]


def test_reference_occupancy_of_experimental_data_is_read_from_the_structure(
    tmp_path: Path,
) -> None:
    """Without generation occupancies, each altloc's occupancy is read from the mmCIF."""
    experimental_reference = Reference(structure=REFERENCE_STRUCTURE)

    export = write_rscc_export(tmp_path / "rscc", experimental_reference)
    occupancy = read_table(export, "reference_occupancy").astype({"occupancy": float})

    assert dict(zip(occupancy["altloc_id"], occupancy["occupancy"], strict=True)) == {
        "A": 0.5,
        "B": 0.5,
    }


def test_reference_occupancy_is_a_dictionary_when_the_selected_atoms_disagree(
    tmp_path: Path,
) -> None:
    """Residue 330 differs from 329 and 331, so each altloc groups the residues by occupancy."""
    structure = gemmi.read_structure(str(REFERENCE_STRUCTURE))
    for residue in structure[0]["A"]:
        if residue.seqid.num == 330:
            for atom in residue:
                atom.occ = {"A": 0.6, "B": 0.4}.get(atom.altloc, atom.occ)
    mixed_structure = tmp_path / "mixed_occupancies.cif"
    structure.make_mmcif_document().write_file(str(mixed_structure))
    two_residues = Selection(
        mixed_structure,
        "chain_id == 'A' and res_id >= 329 and res_id <= 331",
        "atomworks",
        "author",
    )
    reference = Reference(structure=mixed_structure)
    row = {
        "output_id": "o17",
        "selection_id": two_residues.selection_id,
        "reference_id": reference.reference_id,
        "status": "success",
        "rscc": 0.4,
    }
    rscc = MetricTable(
        "rscc", 1, ("output_id", "selection_id", "reference_id"), {"rscc": "float64"}, [row]
    )

    export = write_rscc_export(
        tmp_path / "rscc", reference, metrics=[rscc], selections=[two_residues]
    )
    occupancy = read_table(export, "reference_occupancy").set_index("altloc_id")["occupancy"]

    assert json.loads(occupancy["A"]) == {
        "chain_id == 'A' and ((res_id == 329) or (res_id == 331))": 0.5,
        "chain_id == 'A' and ((res_id == 330))": 0.6,
    }
    assert json.loads(occupancy["B"]) == {
        "chain_id == 'A' and ((res_id == 329) or (res_id == 331))": 0.5,
        "chain_id == 'A' and ((res_id == 330))": 0.4,
    }


def test_reference_occupancy_that_cannot_be_read_is_an_error_row(tmp_path: Path) -> None:
    """A selection without altlocs gives one row with a reason, and the export is still written."""
    no_altlocs = Selection(
        REFERENCE_STRUCTURE,
        "chain_id == 'A' and res_id >= 100 and res_id <= 105",
        "atomworks",
        "author",
    )
    reference = Reference(structure=REFERENCE_STRUCTURE)
    row = {"output_id": "o17", "selection_id": no_altlocs.selection_id, "status": "success"}
    rscc = MetricTable(
        name="rscc",
        version=1,
        ids=("output_id", "selection_id", "reference_id"),
        values={"rscc": "float64"},
        rows=[{**row, "reference_id": reference.reference_id, "rscc": 0.4}],
    )

    export = write_rscc_export(
        tmp_path / "rscc", reference, metrics=[rscc], selections=[no_altlocs]
    )
    occupancy = read_table(export, "reference_occupancy")

    assert occupancy["status"].tolist() == ["error"]
    assert "altloc label" in occupancy.loc[0, "reason"]
    assert pd.isna(occupancy.loc[0, "occupancy"])


def test_a_job_without_selections_and_references_does_not_write_their_tables(
    tmp_path: Path,
) -> None:
    """A metric measured on an ensemble member alone has no selection and no reference."""
    clashscore = MetricTable(
        name="clashscore",
        version=1,
        ids=("output_id", "ensemble_member"),
        values={"clashscore": "float64"},
        rows=[{"output_id": "o17", "ensemble_member": 1, "status": "success", "clashscore": 2.5}],
    )

    export = write_export(
        tmp_path / "clashscore",
        TRIAL_TABLES,
        job="phenix_clashscore",
        version=1,
        settings={},
        metrics=[clashscore],
        strict=True,
    )

    written = {path.stem for path in export.iterdir()}
    assert written.isdisjoint({"selections", "references", "reference_occupancy"})
    assert "clashscore" in written


def _write_multi_model_export(tmp_path: Path, settings: dict) -> Path:
    """Write an rscc export against a two-model reference: altlocs A and B as two models."""
    selection_text = "chain A and resi 326-339"
    conformers = load_reference_conformers(REFERENCE_STRUCTURE, (selection_text,))
    multi_model_structure = tmp_path / "two_models.cif"
    # to_cif_file writes one model per member of a stack, but is annotated for one model
    to_cif_file(conformers[selection_text].stack, multi_model_structure)  # ty:ignore[invalid-argument-type]
    selection = Selection.of_structure(multi_model_structure, selection_text)
    assert list(selection.altloc_ids) == ["model_0", "model_1"]
    reference = Reference(structure=multi_model_structure, settings=settings)
    ids = {
        "output_id": "o17",
        "selection_id": selection.selection_id,
        "reference_id": reference.reference_id,
    }
    rscc = MetricTable(
        name="rscc",
        version=1,
        ids=("output_id", "selection_id", "reference_id"),
        values={"rscc": "float64"},
        rows=[{**ids, "status": "success", "rscc": 0.4}],
    )
    return write_rscc_export(tmp_path / "rscc", reference, metrics=[rscc], selections=[selection])


def test_models_of_a_multi_model_reference_get_equal_occupancies(tmp_path: Path) -> None:
    """A user joins predicted occupancies to the reference on the ``model_<i>`` labels."""
    export = _write_multi_model_export(tmp_path, settings={})

    occupancy = read_table(export, "reference_occupancy").astype({"occupancy": float})

    assert dict(zip(occupancy["altloc_id"], occupancy["occupancy"], strict=True)) == {
        "model_0": 0.5,
        "model_1": 0.5,
    }


def test_recorded_occupancies_of_a_multi_model_reference_are_used(tmp_path: Path) -> None:
    """Occupancies recorded per model replace the equal ones."""
    recorded = {"model_0": 0.3, "model_1": 0.7}
    export = _write_multi_model_export(tmp_path, settings={"occupancies": recorded})

    occupancy = read_table(export, "reference_occupancy").astype({"occupancy": float})

    assert dict(zip(occupancy["altloc_id"], occupancy["occupancy"], strict=True)) == recorded


def test_altloc_keyed_occupancies_of_a_multi_model_reference_are_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Occupancies recorded for altlocs A and B match no model, so the user is told to edit them."""
    with caplog.at_level(logging.ERROR):
        export = _write_multi_model_export(tmp_path, settings={"occupancies": {"A": 0.5, "B": 0.5}})

    occupancy = read_table(export, "reference_occupancy")

    assert occupancy["status"].tolist() == ["skipped"]
    assert "Edit altloc_occupancies" in occupancy.loc[0, "reason"]
    assert "do not match the conformers" in caplog.text


def test_two_jobs_that_describe_the_same_thing_write_the_same_ids(
    tmp_path: Path, synthetic_reference: Reference
) -> None:
    """Shared rows from two jobs merge to one row each; the two evaluations stay apart."""
    exports = [
        write_rscc_export(tmp_path / "rscc", synthetic_reference),
        write_rscc_export(tmp_path / "rscc_again", synthetic_reference, job="rscc_again"),
    ]

    selections = pd.concat(read_table(e, "selections") for e in exports).drop_duplicates()
    assert len(selections) == 1
    assert len(merge_jsonl(exports, "trials")) == 1
    assert len(merge_jsonl(exports, "references")) == 1
    assert len(merge_jsonl(exports, "evaluations")) == 2


def test_broken_export_is_written_with_a_warning_and_fails_when_strict(
    tmp_path: Path, synthetic_reference: Reference, caplog: pytest.LogCaptureFixture
) -> None:
    """A value in an error row and an output that no trial wrote are both reported."""
    broken = rscc_table(
        synthetic_reference, output_id="o99", status="error", reason="boom", rscc=0.16
    )

    with caplog.at_level(logging.WARNING):
        export = write_rscc_export(tmp_path / "lenient", synthetic_reference, metrics=[broken])
    assert read_table(export, "rscc")["output_id"].tolist() == ["o99"]
    assert "output_id does not match a row in trial_outputs" in caplog.text
    assert "a value in a row whose status is not success" in caplog.text

    with pytest.raises(ValueError, match="output_id does not match a row in trial_outputs"):
        write_rscc_export(tmp_path / "strict", synthetic_reference, metrics=[broken], strict=True)
    assert (tmp_path / "strict" / "rscc.csv").exists()


def test_occupancy_selection_keys_tell_apart_residues_with_insertion_codes(tmp_path: Path) -> None:
    """Residue 329A differs from 329 and 331, and each key selects only its own residues."""
    structure = gemmi.read_structure(str(REFERENCE_STRUCTURE))
    for residue in structure[0]["A"]:
        if residue.seqid.num == 330:
            residue.seqid.num, residue.seqid.icode = 329, "A"
            for atom in residue:
                atom.occ = {"A": 0.6, "B": 0.4}.get(atom.altloc, atom.occ)
    inserted_structure = tmp_path / "insertion_code.cif"
    structure.make_mmcif_document().write_file(str(inserted_structure))
    atoms = load_structure_with_altlocs(inserted_structure)
    selected = atoms[atoms.mask("chain_id == 'A' and res_id >= 329 and res_id <= 331")]

    occupancies = altloc_occupancies(selected)

    with_code = "chain_id == 'A' and ((res_id == 329 and ins_code == 'A'))"
    without_code = "chain_id == 'A' and ((res_id == 329 and ins_code == '') or (res_id == 331))"
    assert occupancies == {
        "A": {without_code: 0.5, with_code: 0.6},
        "B": {without_code: 0.5, with_code: 0.4},
    }
    of_altloc_a = selected[selected.altloc_id == "A"]
    for selection_text, occupancy in {without_code: 0.5, with_code: 0.6}.items():
        assert set(of_altloc_a.occupancy[of_altloc_a.mask(selection_text)].round(2)) == {occupancy}


def test_file_id_without_a_files_row_is_reported_for_every_file_column(
    tmp_path: Path, synthetic_reference: Reference
) -> None:
    """A trial whose checkpoint has no row in ``files`` breaks the contract."""
    files_without_checkpoint = [row for row in TRIAL_TABLES["files"] if row["file_id"] != "f0"]
    trial_tables = {**TRIAL_TABLES, "files": files_without_checkpoint}

    with pytest.raises(
        ValueError, match="trials: checkpoint_file_id does not match a row in files"
    ):
        write_export(
            tmp_path / "rscc",
            trial_tables,
            job="rscc",
            version=1,
            settings={},
            metrics=[rscc_table(synthetic_reference, status="success", rscc=0.16)],
            selections=[SELECTION],
            references=[synthetic_reference],
            strict=True,
        )
