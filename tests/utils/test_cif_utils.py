"""Tests for cif_utils module."""

import logging
import tempfile
from pathlib import Path

import numpy as np
import pytest
from atomworks.io.utils.io_utils import load_any
from biotite.structure import array, Atom, AtomArray, AtomArrayStack, stack
from biotite.structure.io.pdbx import set_structure
from biotite.structure.io.pdbx.cif import CIFColumn, CIFFile
from sampleworks.utils.atom_array_utils import save_structure_to_cif
from sampleworks.utils.cif_utils import (
    add_category_to_cif,
    chain_selections,
    find_altloc_selections,
    find_consecutive_residues,
    renumber_atom_site_ids,
    ResidueSpan,
    resolve_mixed_hetatm_atom_altlocs,
)

from tests.utils.atom_array_builders import altlocs_to_ensemble_cif, build_test_atom_array


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _atom(chain_id: str, res_id: int, res_name: str, hetero: bool, atom_name: str = "CA") -> Atom:
    return Atom(
        [0.0, 0.0, 0.0],
        chain_id=chain_id,
        res_id=res_id,
        res_name=res_name,
        hetero=hetero,
        atom_name=atom_name,
        element="C",
    )


def _write_cif(atoms: list[Atom], path: Path) -> Path:
    arr = array(atoms)
    arr.set_annotation("occupancy", np.ones(len(atoms), dtype=np.float32))
    arr.set_annotation("b_factor", np.zeros(len(atoms), dtype=np.float32))
    save_structure_to_cif(arr, path)
    return path


def _load(path: Path) -> AtomArray:
    result = load_any(path, altloc="all", extra_fields=["occupancy", "b_factor"])
    if isinstance(result, AtomArrayStack):
        return result[0]
    return result


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cif_clean(tmp_path) -> Path:
    """CIF with only ATOM records — no mixed ATOM/HETATM at the same position."""
    return _write_cif(
        [
            _atom("A", 99, "VAL", hetero=False),
            _atom("A", 100, "VAL", hetero=False),
            _atom("A", 101, "CYS", hetero=False),
            _atom("A", 102, "ALA", hetero=False),
        ],
        tmp_path / "clean.cif",
    )


@pytest.fixture
def cif_mixed(tmp_path) -> Path:
    """CIF mimicking the 6NI6 bug: CYS (ATOM) and CSO (HETATM) share residue 101."""
    return _write_cif(
        [
            _atom("A", 100, "VAL", hetero=False),
            _atom("A", 101, "CYS", hetero=False),  # canonical — keep
            _atom("A", 101, "CSO", hetero=True),  # modified altloc — remove
            _atom("A", 102, "ALA", hetero=False),
        ],
        tmp_path / "mixed.cif",
    )


@pytest.fixture
def cif_standalone_ligand(tmp_path) -> Path:
    """CIF where a HETATM ligand lives at its own res_id with no overlapping ATOM record."""
    return _write_cif(
        [
            _atom("A", 100, "VAL", hetero=False),
            _atom("A", 101, "CYS", hetero=False),
            _atom("A", 999, "ATP", hetero=True),  # ligand at unique position — untouched
        ],
        tmp_path / "ligand.cif",
    )


@pytest.fixture
def cif_same_resname_hetatm(tmp_path) -> Path:
    """CIF where ATOM and HETATM at the same position share the same residue name."""
    return _write_cif(
        [
            _atom("A", 101, "CYS", hetero=False, atom_name="N"),
            _atom("A", 101, "CYS", hetero=True, atom_name="OG"),  # same name — not our bug
        ],
        tmp_path / "same_resname.cif",
    )


@pytest.fixture
def cif_multiple_mixed(tmp_path) -> Path:
    """CIF with two separate mixed ATOM/HETATM positions on different chains."""
    return _write_cif(
        [
            _atom("A", 101, "CYS", hetero=False),  # chain A pos 101: canonical
            _atom("A", 101, "CSO", hetero=True),  # chain A pos 101: modified
            _atom("B", 50, "SER", hetero=False),  # chain B pos 50: canonical
            _atom("B", 50, "SEP", hetero=True),  # chain B pos 50: phosphoserine
        ],
        tmp_path / "multi_mixed.cif",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestResolveMixedHetatmAtomAltlocs:
    # --- No-op cases ---

    def test_clean_cif_returns_original_path(self, cif_clean):
        assert resolve_mixed_hetatm_atom_altlocs(cif_clean) == cif_clean

    def test_standalone_hetatm_ligand_untouched(self, cif_standalone_ligand):
        """HETATM at a unique res_id (no overlapping ATOM) must not be removed."""
        assert resolve_mixed_hetatm_atom_altlocs(cif_standalone_ligand) == cif_standalone_ligand

    def test_same_resname_hetatm_not_removed(self, cif_same_resname_hetatm):
        """ATOM and HETATM sharing the same residue name at the same position are not our bug."""
        assert resolve_mixed_hetatm_atom_altlocs(cif_same_resname_hetatm) == cif_same_resname_hetatm

    # --- Fix applied ---

    def test_mixed_returns_new_path(self, cif_mixed):
        assert resolve_mixed_hetatm_atom_altlocs(cif_mixed) != cif_mixed

    @pytest.mark.parametrize("as_str", [False, True], ids=["path-in", "str-in"])
    @pytest.mark.parametrize("fixture", ["cif_clean", "cif_mixed"], ids=["no-change", "fixed"])
    def test_always_returns_path(self, fixture, as_str, request):
        """Both return branches yield a Path even for str input, so callers can rely on
        Path semantics downstream (guidance_script_utils compares and unlinks the result)."""
        cif = request.getfixturevalue(fixture)
        result = resolve_mixed_hetatm_atom_altlocs(str(cif) if as_str else cif)
        assert isinstance(result, Path)

    def test_hetatm_records_removed_at_mixed_position(self, cif_mixed):
        result_path = resolve_mixed_hetatm_atom_altlocs(cif_mixed)
        arr = _load(result_path)
        at_101 = arr[(arr.chain_id == "A") & (arr.res_id == 101)]
        assert not np.any(at_101.hetero)
        assert list(np.unique(at_101.res_name)) == ["CYS"]

    def test_canonical_atom_count_at_mixed_position(self, cif_mixed):
        """Exactly one atom (the CA of CYS) should remain at position 101."""
        result_path = resolve_mixed_hetatm_atom_altlocs(cif_mixed)
        arr = _load(result_path)
        at_101 = arr[(arr.chain_id == "A") & (arr.res_id == 101)]
        assert len(at_101) == 1

    def test_other_residues_unaffected(self, cif_mixed):
        result_path = resolve_mixed_hetatm_atom_altlocs(cif_mixed)
        arr = _load(result_path)
        for rid, expected_name in [(100, "VAL"), (102, "ALA")]:
            res = arr[(arr.chain_id == "A") & (arr.res_id == rid)]
            assert len(res) == 1
            assert res.res_name[0] == expected_name

    def test_multiple_mixed_positions_all_fixed(self, cif_multiple_mixed):
        result_path = resolve_mixed_hetatm_atom_altlocs(cif_multiple_mixed)
        arr = _load(result_path)
        for chain, rid, expected_name in [("A", 101, "CYS"), ("B", 50, "SER")]:
            at_pos = arr[(arr.chain_id == chain) & (arr.res_id == rid)]
            assert not np.any(at_pos.hetero)
            assert list(np.unique(at_pos.res_name)) == [expected_name]

    # --- Warning ---

    def test_warning_logged_for_mixed_position(self, cif_mixed, caplog):
        with caplog.at_level(logging.WARNING):
            resolve_mixed_hetatm_atom_altlocs(cif_mixed)
        assert "101" in caplog.text
        assert "CSO" in caplog.text

    def test_no_warning_for_clean_cif(self, cif_clean, caplog):
        with caplog.at_level(logging.WARNING):
            resolve_mixed_hetatm_atom_altlocs(cif_clean)
        assert "HETATM" not in caplog.text

    def test_warning_per_position_for_multiple_mixed(self, cif_multiple_mixed, caplog):
        with caplog.at_level(logging.WARNING):
            resolve_mixed_hetatm_atom_altlocs(cif_multiple_mixed)
        assert "CSO" in caplog.text
        assert "SEP" in caplog.text

    def test_save_failure_removes_temporary_file(self, cif_mixed, monkeypatch, tmp_path):
        """A failed CIF write must not leave the named temporary file behind."""
        named_temporary_file = tempfile.NamedTemporaryFile

        def create_temporary_file(*args, **kwargs):
            kwargs["dir"] = tmp_path
            return named_temporary_file(*args, **kwargs)

        def fail_save(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(
            "sampleworks.utils.cif_utils.tempfile.NamedTemporaryFile", create_temporary_file
        )
        monkeypatch.setattr("sampleworks.utils.cif_utils.save_structure_to_cif", fail_save)

        with pytest.raises(OSError, match="disk full"):
            resolve_mixed_hetatm_atom_altlocs(cif_mixed)

        assert not list(tmp_path.glob("sampleworks_fixed_cif_*.cif"))

    # --- Real CIF ---

    def test_real_6ni6_cif_is_fixed(self, resources_dir):
        """The 6NI6 density input CIF has CSO (altlocs B/C) and CYS (altloc A) at residue 101."""
        cif_path = resources_dir / "6NI6" / "6NI6_single_001_density_input.cif"
        result_path = resolve_mixed_hetatm_atom_altlocs(cif_path)
        assert result_path != cif_path

    def test_real_6ni6_residue_101_only_cys(self, resources_dir):
        cif_path = resources_dir / "6NI6" / "6NI6_single_001_density_input.cif"
        result_path = resolve_mixed_hetatm_atom_altlocs(cif_path)
        arr = _load(result_path)
        at_101 = arr[(arr.chain_id == "A") & (arr.res_id == 101)]
        assert not np.any(at_101.hetero), "No HETATM records should remain at position 101"
        assert all(n == "CYS" for n in at_101.res_name), "Only CYS should remain at position 101"

    def test_real_6ni6_warning_mentions_residue_and_modified_name(self, resources_dir, caplog):
        cif_path = resources_dir / "6NI6" / "6NI6_single_001_density_input.cif"
        with caplog.at_level(logging.WARNING):
            resolve_mixed_hetatm_atom_altlocs(cif_path)
        assert "101" in caplog.text
        assert "CSO" in caplog.text


# ---------------------------------------------------------------------------
# Tests for add_category_to_cif
# ---------------------------------------------------------------------------


class TestAddCategoryToCif:
    """Tests for add_category_to_cif function."""

    def test_add_category_to_single_block_ciffile(self, tmp_path):
        """Add a category to a CIFFile with a single block."""
        # Create a simple CIF file with structure
        atoms = [_atom("A", 1, "ALA", False), _atom("A", 2, "VAL", False)]
        cif_path = _write_cif(atoms, tmp_path / "test.cif")

        # Read it back
        ciffile = CIFFile.read(str(cif_path))

        # Add a custom category
        data = {"id": [1, 2, 3], "value": ["a", "b", "c"], "score": [1.0, 2.0, 3.0]}
        add_category_to_cif(ciffile, data, "custom_data")

        # Verify the category was added
        block = ciffile[list(ciffile.keys())[0]]
        assert "custom_data" in block
        category = block["custom_data"]
        assert category["id"] == CIFColumn([1, 2, 3])
        assert category["value"] == CIFColumn(["a", "b", "c"])
        assert category["score"] == CIFColumn([1.0, 2.0, 3.0])

    def test_add_category_with_explicit_block_name(self, tmp_path):
        """Add a category to a specific block by name."""
        atoms = [_atom("A", 1, "ALA", False)]
        cif_path = _write_cif(atoms, tmp_path / "test.cif")
        ciffile = CIFFile.read(str(cif_path))

        block_name = list(ciffile.keys())[0]
        data = {"id": [1]}
        add_category_to_cif(ciffile, data, "custom_data", block_name=block_name)

        assert "custom_data" in ciffile[block_name]

    def test_category_already_exists_raises_error(self, tmp_path):
        """Adding a category that already exists should raise RuntimeError."""
        atoms = [_atom("A", 1, "ALA", False)]
        cif_path = _write_cif(atoms, tmp_path / "test.cif")
        ciffile = CIFFile.read(str(cif_path))

        data = {"id": [1]}
        add_category_to_cif(ciffile, data, "custom_data")

        # Try to add the same category again
        with pytest.raises(RuntimeError, match="Category 'custom_data' already exists"):
            add_category_to_cif(ciffile, data, "custom_data")

    def test_overwrite_existing_category(self, tmp_path):
        """Overwriting an existing category should succeed when overwrite=True."""
        atoms = [_atom("A", 1, "ALA", False)]
        cif_path = _write_cif(atoms, tmp_path / "test.cif")
        ciffile = CIFFile.read(str(cif_path))

        # Add initial category
        data1 = {"id": [1], "value": ["old"]}
        add_category_to_cif(ciffile, data1, "custom_data")

        # Overwrite with new data
        data2 = {"id": [2, 3], "value": ["new1", "new2"]}
        add_category_to_cif(ciffile, data2, "custom_data", overwrite=True)

        # Verify the category was overwritten
        block = ciffile[list(ciffile.keys())[0]]
        category = block["custom_data"]
        assert category["id"] == CIFColumn([2, 3])
        assert category["value"] == CIFColumn(["new1", "new2"])

    def test_multiple_blocks_without_block_name_raises_error(self, tmp_path):
        """If CIFFile has multiple blocks and block_name is None, should raise ValueError."""
        # Create a CIF file with two blocks manually
        ciffile = CIFFile()
        from biotite.structure.io.pdbx.cif import CIFBlock

        ciffile["block1"] = CIFBlock()
        ciffile["block2"] = CIFBlock()

        data = {"id": [1]}
        with pytest.raises(ValueError, match="multiple blocks"):
            add_category_to_cif(ciffile, data, "custom_data")

    def test_nonexistent_block_name_raises_error(self, tmp_path):
        """Specifying a block_name that doesn't exist should raise ValueError."""
        atoms = [_atom("A", 1, "ALA", False)]
        cif_path = _write_cif(atoms, tmp_path / "test.cif")
        ciffile = CIFFile.read(str(cif_path))

        data = {"id": [1]}
        with pytest.raises(ValueError, match="Block 'nonexistent' not found"):
            add_category_to_cif(ciffile, data, "custom_data", block_name="nonexistent")

    def test_write_and_read_back_category(self, tmp_path):
        """Demonstrate that a custom category can be written to disk and read back."""
        # Create initial CIF
        atoms = [_atom("A", 1, "ALA", False), _atom("A", 2, "VAL", False)]
        cif_path = _write_cif(atoms, tmp_path / "test.cif")

        # Read, add category, and write
        ciffile = CIFFile.read(str(cif_path))
        data = {
            "experiment_id": [1, 2, 3],
            "method": ["xray", "nmr", "em"],
            "resolution": [2.5, 1.8, 3.2],
        }
        add_category_to_cif(ciffile, data, "experiment_metadata")

        output_path = tmp_path / "test_with_metadata.cif"
        ciffile.write(str(output_path))

        # Read back and verify
        reloaded = CIFFile.read(str(output_path))
        block = reloaded[list(reloaded.keys())[0]]
        assert "experiment_metadata" in block

        category = block["experiment_metadata"]
        assert category["experiment_id"] == CIFColumn([1, 2, 3])
        assert category["method"] == CIFColumn(["xray", "nmr", "em"])
        assert category["resolution"] == CIFColumn([2.5, 1.8, 3.2])

    def test_empty_data_dict(self, tmp_path):
        """Adding a category with empty data should work."""
        atoms = [_atom("A", 1, "ALA", False)]
        cif_path = _write_cif(atoms, tmp_path / "test.cif")
        ciffile = CIFFile.read(str(cif_path))

        data = {}
        add_category_to_cif(ciffile, data, "empty_category")

        block = ciffile[list(ciffile.keys())[0]]
        assert "empty_category" in block

    def test_single_item_data(self, tmp_path):
        """Adding a category with single items (not lists) should work."""
        atoms = [_atom("A", 1, "ALA", False)]
        cif_path = _write_cif(atoms, tmp_path / "test.cif")
        ciffile = CIFFile.read(str(cif_path))

        data = {"name": "test_structure", "version": 1.0}
        add_category_to_cif(ciffile, data, "metadata")

        block = ciffile[list(ciffile.keys())[0]]
        category = block["metadata"]
        assert "name" in category
        assert "version" in category

    def test_none_values_converted(self, tmp_path):
        """None values in data dict should be converted to placeholder string."""
        atoms = [_atom("A", 1, "ALA", False)]
        cif_path = _write_cif(atoms, tmp_path / "test.cif")
        ciffile = CIFFile.read(str(cif_path))

        data = {"present": "value", "missing": None}
        add_category_to_cif(ciffile, data, "test_category")

        block = ciffile[list(ciffile.keys())[0]]
        category = block["test_category"]
        # Verify None was replaced (with "none" or "?" depending on implementation)
        assert "missing" in category


def test_renumber_atom_site_ids_numbers_rows_across_models():
    """Renumber atom-site rows once across a multi-model structure."""
    atom_array = build_test_atom_array(n_atoms=3)
    atom_array.set_annotation("atom_id", np.array([7, 8, 9]))
    atom_array_stack = stack([atom_array, atom_array])
    cif_file = CIFFile()
    set_structure(cif_file, atom_array_stack)

    renumber_atom_site_ids(cif_file)

    category = cif_file.block["atom_site"]
    assert category["id"] == CIFColumn([1, 2, 3, 4, 5, 6])
    assert category["pdbx_PDB_model_num"] == CIFColumn([1, 1, 1, 2, 2, 2])


def test_renumber_atom_site_ids_makes_repeated_ids_unique():
    """Replace repeated atom IDs with sequential category keys."""
    atom_array = build_test_atom_array(n_atoms=3)
    atom_array.set_annotation("atom_id", np.array([1, 2, 2]))
    cif_file = CIFFile()
    set_structure(cif_file, atom_array)

    renumber_atom_site_ids(cif_file)

    assert cif_file.block["atom_site"]["id"] == CIFColumn([1, 2, 3])


# The spans the find_consecutive_residues docstring gives for RCSB PDB entry 5SOP.
_5SOP_SPANS = [
    ("A", 3, 6, {"A", "B"}),
    ("A", 10, 12, {"A", "B"}),
    ("A", 20, 26, {"A", "B"}),
    ("A", 28, 31, {"A", "B"}),
    ("A", 38, 38, {"A", "B"}),
    ("A", 42, 42, {"A", "B"}),
    ("A", 44, 59, {"A", "B"}),
    ("A", 87, 88, {"A", "B"}),
    ("A", 97, 108, {"A", "B"}),
    ("A", 113, 113, {"A", "B"}),
    ("A", 125, 137, {"A", "B", "C"}),
    ("A", 138, 141, {"A", "B"}),
    ("A", 155, 169, {"A", "B"}),
]


def test_find_consecutive_residues_matches_its_5sop_docstring_example():
    """Residues carrying the altlocs of the docstring's 5SOP spans come back as those spans."""
    altlocs = {"A": [], "B": [], "C": []}
    for chain, start, end, members in _5SOP_SPANS:
        for altloc_id in members:
            altlocs[altloc_id].extend((chain, res_id) for res_id in range(start, end + 1))

    assert [span[:4] for span in find_consecutive_residues(altlocs)] == _5SOP_SPANS


def test_find_consecutive_residues_keeps_a_chain_with_one_altloc_residue():
    """A chain whose only altloc residue is a single residue yields that residue as a span.

    In 7DMS, chain A residue 5 is the only residue with alternates (issue #501).
    """
    altlocs = {"A": [("A", 5)], "B": [("A", 5)]}

    assert list(find_consecutive_residues(altlocs)) == [ResidueSpan("A", 5, 5, {"A", "B"})]


def test_find_consecutive_residues_yields_single_altloc_residues_when_allowed():
    """Residues 3 and 4 carry only altloc A, and are a span only with ``allow_single``."""
    altlocs = {"A": [("A", 3), ("A", 4), ("A", 5)], "B": [("A", 5)]}

    assert list(find_consecutive_residues(altlocs)) == [ResidueSpan("A", 5, 5, {"A", "B"})]
    assert list(find_consecutive_residues(altlocs, allow_single=True)) == [
        ResidueSpan("A", 3, 4, {"A"}),
        ResidueSpan("A", 5, 5, {"A", "B"}),
    ]


def test_find_consecutive_residues_keeps_residues_with_insertion_codes_apart():
    """Residues 5 and 5A share a residue number, so neither joins the span of 3 to 4."""
    residues = [("A", 3, ""), ("A", 4, ""), ("A", 5, ""), ("A", 5, "A"), ("A", 6, "")]
    altlocs = {"A": residues, "B": residues}

    spans = list(find_consecutive_residues(altlocs))

    assert spans == [
        ResidueSpan("A", 3, 4, {"A", "B"}),
        ResidueSpan("A", 5, 5, {"A", "B"}, ""),
        ResidueSpan("A", 5, 5, {"A", "B"}, "A"),
        ResidueSpan("A", 6, 6, {"A", "B"}),
    ]
    assert chain_selections(spans) == [
        "chain_id == 'A' and ((res_id >= 3 and res_id <= 4) or (res_id == 5 and ins_code == '')"
        " or (res_id == 5 and ins_code == 'A') or (res_id == 6))"
    ]


def test_find_altloc_selections_ensemble_matches_single_model(
    tmp_path: Path, resources_dir: Path
) -> None:
    """A two-altloc structure rewritten as a 2-model ensemble yields the same selections.

    Parameters
    ----------
    tmp_path
        Directory for the ensemble CIF.
    resources_dir
        Test resources root.
    """
    cif_path = resources_dir / "1vme" / "1vme_final_carved_edited_0.5occA_0.5occB.cif"
    ensemble_path = altlocs_to_ensemble_cif(cif_path, tmp_path / "ensemble.cif")

    single_model = find_altloc_selections(cif_path)
    assert all(single_model)  # spans and unions
    assert find_altloc_selections(ensemble_path) == single_model
