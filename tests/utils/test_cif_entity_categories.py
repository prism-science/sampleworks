"""Tests for carrying deposited polymer entity categories into output CIFs."""

from pathlib import Path

import numpy as np
import pytest
import sampleworks.utils.guidance_script_utils as guidance_script_utils
import torch
from atomworks.enums import ChainType
from atomworks.io.utils.io_utils import load_any
from biotite.structure import (
    AtomArray,
    AtomArrayStack,
    BondList,
    BondType,
    filter_amino_acids,
    get_residue_positions,
    get_residue_starts,
    stack,
)
from biotite.structure.io.pdbx import get_structure
from biotite.structure.io.pdbx.cif import CIFBlock, CIFCategory, CIFFile
from sampleworks.utils.atom_reconciler import AtomReconciler
from sampleworks.utils.deposit_ids import (
    annotate_deposit_ids,
    Deposit,
    DEPOSIT_LABEL_ANNOTATIONS,
    DepositMismatchError,
    place_in_deposit,
    set_deposited_structure,
)
from sampleworks.utils.guidance_script_arguments import GuidanceConfig
from sampleworks.utils.guidance_script_utils import (
    _write_structure_cif,
    load_guidance_structure,
    relabel_model_residues,
    save_everything,
    saving_template,
)


# Deposited entity 1 (author chain P, label chain A), author-numbered from -3. Position 10 is
# microheterogeneous (CYS/CSO), and MSE/LYR/CSO are modified residues written as HETATM, as
# are the water, the glycerol ligand and the made-up ligand XYZ1 some tests add.
_SEQUENCE = ["MET", "GLY", "HIS", "HIS", "HIS", "HIS", "MSE", "CYS", "LYR", "CYS"]
_AUTHOR_OFFSET = -4  # pdb_seq_num = seq_id + _AUTHOR_OFFSET
_HETERO = {"MSE", "LYR", "CSO", "HOH", "GOL", "XYZ1"}
# Backbone atoms of a residue and their x offsets; residues sit 3.8 apart, so the C-N bond
# between neighbors is 1.33 angstrom.
_BACKBONE_X = (("N", 0.0), ("CA", 1.46), ("C", 2.47))


def _reference(chem_comp_ids: list[str] | None = None) -> CIFFile:
    """Build an RCSB-style deposit with a second, unmodeled entity (author Q, label B).

    Parameters
    ----------
    chem_comp_ids : list[str] | None
        Component ids to list in ``chem_comp``; omitted when ``None``.

    Returns
    -------
    CIFFile
        Single-block deposit with polymer categories and ``pdbx_poly_seq_scheme``.
    """
    rows = [("1", "A", "P", i + 1, name) for i, name in enumerate(_SEQUENCE)]
    rows.append(("1", "A", "P", len(_SEQUENCE), "CSO"))
    rows += [("2", "B", "Q", i + 1, "GLY") for i in range(2)]
    scheme = {
        "asym_id": [asym for _, asym, _, _, _ in rows],
        "entity_id": [entity for entity, _, _, _, _ in rows],
        "seq_id": [str(seq) for _, _, _, seq, _ in rows],
        "mon_id": [name for _, _, _, _, name in rows],
        "pdb_seq_num": [str(seq + _AUTHOR_OFFSET) for _, _, _, seq, _ in rows],
        "auth_seq_num": [str(seq + _AUTHOR_OFFSET) for _, _, _, seq, _ in rows],
        "auth_mon_id": [name for _, _, _, _, name in rows],
        "pdb_strand_id": [strand for _, _, strand, _, _ in rows],
        "pdb_ins_code": ["."] * len(rows),
    }
    categories = {
        "entity": {"id": ["1", "2"], "type": ["polymer", "polymer"]},
        "entity_poly": {"entity_id": ["1", "2"], "pdbx_strand_id": ["P", "Q"]},
        "entity_poly_seq": {
            "entity_id": scheme["entity_id"],
            "num": scheme["seq_id"],
            "mon_id": scheme["mon_id"],
        },
        "struct_asym": {"id": ["A", "B"], "entity_id": ["1", "2"]},
        "pdbx_poly_seq_scheme": scheme,
    }
    if chem_comp_ids is not None:
        categories["chem_comp"] = {
            "id": chem_comp_ids,
            "name": [f"DEPOSITED {component_id}" for component_id in chem_comp_ids],
            "mon_nstd_flag": ["y"] * len(chem_comp_ids),  # a column the CCD does not have
        }
    reference = CIFFile()
    reference["deposit"] = CIFBlock(
        {name: CIFCategory(columns) for name, columns in categories.items()}
    )
    return reference


def _with_deposited_glycerol(reference: CIFFile) -> CIFFile:
    """Add a glycerol (entity 3, label chain C, author P 201) to a ``_reference`` deposit.

    Side effect: ``reference`` is modified in place and returned.
    """
    block = reference.block
    block["entity"] = CIFCategory(
        {"id": ["1", "2", "3"], "type": ["polymer", "polymer", "non-polymer"]}
    )
    block["struct_asym"] = CIFCategory({"id": ["A", "B", "C"], "entity_id": ["1", "2", "3"]})
    block["pdbx_nonpoly_scheme"] = CIFCategory(
        {
            "asym_id": ["C"],
            "entity_id": ["3"],
            "mon_id": ["GOL"],
            "pdb_strand_id": ["P"],
            "pdb_seq_num": ["201"],
            "pdb_ins_code": ["."],
        }
    )
    return reference


def _output(
    positions: list[int],
    extra: tuple[tuple[str, int, str], ...] = (),
    renumber: bool = False,
    bonds: tuple[tuple[int, int], ...] = (),
) -> AtomArrayStack:
    """Build a two-model output in the deposit's author numbering.

    Modeled residues are N, CA and C atoms along a line, each C a peptide bond length from the
    next residue's N, so modified residues are bonded into the chain. ``extra`` residues are
    one CA each, far from the chain.

    Parameters
    ----------
    positions : list[int]
        0-based positions in ``_SEQUENCE`` that the output models.
    extra : tuple[tuple[str, int, str], ...]
        Additional ``(chain, author number, name)`` residues, e.g. waters.
    renumber : bool
        Write the modeled residues as chain ``A`` numbered 1..n instead, as a model wrapper
        does without #414. ``extra`` residues keep their numbers, in chain ``A``.
    bonds : tuple[tuple[int, int], ...]
        Bonded pairs of output residues, by index, joining their CA atoms; ``set_structure``
        writes them to ``struct_conn``.

    Returns
    -------
    AtomArrayStack
        Output structure, before any deposit ids are resolved.
    """
    residues = [("P", p + 1 + _AUTHOR_OFFSET, _SEQUENCE[p]) for p in positions] + list(extra)
    if renumber:
        residues = [
            ("A", number, name) for number, (_, _, name) in enumerate(residues[: len(positions)], 1)
        ] + [("A", number, name) for _, number, name in extra]
    atoms = []  # (residue index, atom name, x)
    for index in range(len(residues)):
        if index < len(positions):
            atoms += [(index, name, 3.8 * index + x) for name, x in _BACKBONE_X]
        else:
            atoms.append((index, "CA", 100.0 * (index + 1)))
    residue_of_atom = np.array([index for index, _, _ in atoms])
    atom_array = AtomArray(len(atoms))
    atom_array.chain_id[:] = [residues[index][0] for index in residue_of_atom]
    atom_array.res_id[:] = [residues[index][1] for index in residue_of_atom]
    atom_array.res_name[:] = [residues[index][2] for index in residue_of_atom]
    atom_array.hetero[:] = np.isin(atom_array.res_name, list(_HETERO))
    atom_array.atom_name[:] = [name for _, name, _ in atoms]
    atom_array.element[:] = [name[0] for _, name, _ in atoms]
    atom_array.coord[:] = 0.0
    atom_array.coord[:, 0] = [x for _, _, x in atoms]
    ca_of_residue = {index: i for i, (index, name, _) in enumerate(atoms) if name == "CA"}
    bond_rows = [(ca_of_residue[i], ca_of_residue[j], BondType.SINGLE) for i, j in bonds]
    atom_array.bonds = BondList(len(atoms), np.array(bond_rows, dtype=int).reshape(-1, 3))
    return stack([atom_array, atom_array])


def _carry(
    atoms: AtomArray | AtomArrayStack, reference: CIFFile
) -> tuple[CIFFile, tuple[str, ...]]:
    """Write ``atoms`` with the deposit's label ids and categories."""
    output = CIFFile()
    deposit = Deposit.from_cif(reference)
    categories = set_deposited_structure(output, annotate_deposit_ids(atoms, deposit), deposit)
    return output, categories


def _renamed(atoms: AtomArrayStack, old: str, new: str) -> AtomArrayStack:
    """Return ``atoms`` with residue name ``old`` written as ``new``."""
    renamed = atoms.copy()
    renamed.res_name = np.where(renamed.res_name == old, new, renamed.res_name)
    return renamed


def _column(output: CIFFile, category: str, column: str) -> list[str]:
    """Return one output column as strings."""
    return output.block[category][column].as_array(str).tolist()


def _assert_label_ids_resolve(output: CIFFile) -> None:
    """Check that every atom's label chain and entity are written, one entity per chain."""
    entity_of_asym = dict(
        zip(_column(output, "struct_asym", "id"), _column(output, "struct_asym", "entity_id"))
    )
    atom_labels = set(
        zip(
            _column(output, "atom_site", "label_asym_id"),
            _column(output, "atom_site", "label_entity_id"),
            strict=True,
        )
    )
    assert {entity_id for _, entity_id in atom_labels} <= set(_column(output, "entity", "id"))
    assert all(entity_of_asym.get(asym_id) == entity_id for asym_id, entity_id in atom_labels)


def _ca_column(output: CIFFile, column: str) -> list[str]:
    """Return one ``atom_site`` column at the CA atoms, one per residue of ``_output``."""
    atom_site = output.block["atom_site"]
    is_ca = atom_site["label_atom_id"].as_array(str) == "CA"
    return atom_site[column].as_array(str)[is_ca].tolist()


def test_carry_takes_label_ids_from_deposited_scheme():
    """Author P/-2..6 maps to label A/2..10, modified residues included, across both models."""
    positions = list(range(1, len(_SEQUENCE)))  # MET -3 is unmodeled
    output, categories = _carry(_output(positions), _reference())

    assert categories == (
        "entity",
        "entity_poly",
        "entity_poly_seq",
        "struct_asym",
        "pdbx_poly_seq_scheme",
    )
    assert set(_column(output, "atom_site", "auth_asym_id")) == {"P"}
    assert set(_column(output, "atom_site", "label_asym_id")) == {"A"}
    assert set(_column(output, "atom_site", "label_entity_id")) == {"1"}
    assert _ca_column(output, "label_seq_id") == [str(p + 1) for p in positions] * 2
    assert _column(output, "entity", "id") == ["1"]
    assert _column(output, "struct_asym", "id") == ["A"]

    scheme_auth = dict(
        zip(
            zip(
                _column(output, "pdbx_poly_seq_scheme", "asym_id"),
                _column(output, "pdbx_poly_seq_scheme", "seq_id"),
            ),
            _column(output, "pdbx_poly_seq_scheme", "auth_seq_num"),
        )
    )
    atom_rows = zip(
        _column(output, "atom_site", "label_asym_id"),
        _column(output, "atom_site", "label_seq_id"),
        _column(output, "atom_site", "auth_seq_id"),
    )
    assert all(scheme_auth[(asym, seq)] == auth for asym, seq, auth in atom_rows)
    assert scheme_auth[("A", "1")] == "?"


def test_carry_maps_gap_beside_repeat_by_number():
    """A HIS missing from the tag is ambiguous by sequence but exact by author number."""
    positions = [2, 3, 5, 6]  # HIS HIS _ HIS MSE
    output, _ = _carry(_output(positions), _reference())

    assert _ca_column(output, "label_seq_id") == ["3", "4", "6", "7"] * 2


def test_annotate_rejects_residue_no_match_places():
    """A residue neither the lookup nor the alignment can place fails, naming both reasons."""
    atoms = _output([1, 2, 3])
    atoms.res_name[0] = "TRP"

    with pytest.raises(ValueError, match="author lookup: .*; sequence alignment: .*"):
        annotate_deposit_ids(atoms, Deposit.from_cif(_reference()))


def test_carry_accepts_canonical_parent_of_deposited_modified_residue():
    """A model that writes CSO where the deposit has CYS (or CYS for CSO) still maps."""
    output, _ = _carry(_renamed(_output([6, 7]), "CYS", "CSO"), _reference())

    assert _ca_column(output, "label_seq_id") == ["7", "8"] * 2


@pytest.mark.parametrize("chain", ["A", "P"])
def test_carry_falls_back_to_alignment_for_renumbered_output(chain):
    """A model-renumbered output maps onto the deposited numbering and author ids.

    The chain is the deposit's label chain A when the input was read from an RCSB CIF, or its
    author chain P when it came from a density input; both name the same deposited chain.
    """
    positions = [1, 2, 3, 4, 5, 6, 8, 9]  # skip MET -3 and CYS 4: one unambiguous placement
    atoms = _output(positions, renumber=True)
    atoms.chain_id[:] = chain

    output, categories = _carry(atoms, _reference())

    assert "pdbx_poly_seq_scheme" in categories
    assert _ca_column(output, "label_seq_id") == [str(p + 1) for p in positions] * 2
    assert set(_column(output, "atom_site", "label_asym_id")) == {"A"}
    assert set(_column(output, "atom_site", "auth_asym_id")) == {"P"}
    assert _ca_column(output, "auth_seq_id") == [str(p + 1 + _AUTHOR_OFFSET) for p in positions] * 2
    assert set(_column(output, "atom_site", "label_entity_id")) == {"1"}
    assert _column(output, "struct_asym", "id") == ["A"]
    assert _column(output, "entity", "id") == ["1"]


def test_carry_aligns_residues_that_differ_only_by_insertion_code():
    """Renumbered residues 2 and 2A are two sequence positions, not one."""
    positions = [1, 2, 3, 4, 5, 6, 8, 9]
    atoms = _output(positions, renumber=True)
    second_his = atoms.res_id == 3
    atoms.res_id[second_his] = 2  # the second HIS becomes 2A, beside the HIS at 2
    atoms.ins_code[second_his] = "A"

    output, _ = _carry(atoms, _reference())

    assert _ca_column(output, "label_seq_id") == [str(p + 1) for p in positions] * 2


def test_alignment_rejects_a_unique_fit_beside_an_ambiguous_one():
    """A chain that fits one deposited chain exactly and another ambiguously is not placed.

    Chain B is the label of the GLY-GLY chain and, here, the author name of chain A, which
    has a single GLY.
    """
    reference = _reference()
    scheme = reference.block["pdbx_poly_seq_scheme"]
    scheme["pdb_strand_id"] = [
        "B" if asym == "A" else strand
        for asym, strand in zip(
            scheme["asym_id"].as_array(str), scheme["pdb_strand_id"].as_array(str), strict=True
        )
    ]
    atoms = _output([1], renumber=True)
    atoms.chain_id[:] = "B"
    atoms.res_id[:] = 100  # outside both numberings, so only the alignment can place it

    with pytest.raises(ValueError, match=r"chain B fits several deposited chains: \['A', 'B'\]"):
        annotate_deposit_ids(atoms, Deposit.from_cif(reference))


def test_carry_rejects_aligned_chain_naming_no_deposited_chain():
    """An aligned chain that is neither a deposited label nor author chain cannot be placed."""
    atoms = _output([1, 2, 3, 4, 5, 6, 8, 9], renumber=True)
    atoms.chain_id[:] = "Z"

    with pytest.raises(ValueError, match="Structure chain Z fits no deposited chain"):
        annotate_deposit_ids(atoms, Deposit.from_cif(_reference()))


def test_author_ids_shared_by_two_deposited_positions_are_not_looked_up():
    """If two deposited positions share author ids, those ids do not place a residue.

    Here positions 3 and 4 are both author P -1. Residues that avoid the shared ids are still
    placed by author ids.
    """
    reference = _reference()
    scheme = reference.block["pdbx_poly_seq_scheme"]
    scheme["pdb_seq_num"] = [
        "-1" if (asym, seq) == ("A", "4") else number
        for asym, seq, number in zip(
            scheme["asym_id"].as_array(str),
            scheme["seq_id"].as_array(str),
            scheme["pdb_seq_num"].as_array(str),
            strict=True,
        )
    ]
    deposit = Deposit.from_cif(reference)

    with pytest.raises(ValueError, match="author lookup: 1 residue.* deposited positions share"):
        annotate_deposit_ids(_output([2, 3, 4]), deposit)  # HIS -1, 0, 1: not alignable either
    placed = annotate_deposit_ids(_output([6, 7]), deposit)
    assert list(dict.fromkeys(placed.deposit_label_seq_id)) == ["7", "8"]


def test_deposit_rejects_author_numbers_that_are_not_integers():
    """Reading a deposit without author residue numbers fails and names the column."""
    reference = _reference()
    scheme = reference.block["pdbx_poly_seq_scheme"]
    scheme["pdb_seq_num"] = ["?"] * scheme.row_count

    with pytest.raises(ValueError, match="pdbx_poly_seq_scheme.pdb_seq_num is not an integer"):
        Deposit.from_cif(reference)


def test_carry_accepts_met_for_deposited_selenomethionine():
    """A model that writes MET where the deposit has MSE maps, and MET joins the sequence.

    The deposit's MSE row is kept and the modeled MET is added beside it as a heterogeneity
    row, so ``atom_site`` keeps its ``entity_poly_seq`` parent and ``chem_comp`` lists both.
    """
    output, _ = _carry(
        _renamed(_output([5, 6, 7]), "MSE", "MET"),
        _reference(chem_comp_ids=["CYS", "HIS", "LYR", "MET", "MSE"]),
    )

    rows = list(
        zip(
            _column(output, "entity_poly_seq", "num"),
            _column(output, "entity_poly_seq", "mon_id"),
            _column(output, "entity_poly_seq", "hetero"),
            strict=True,
        )
    )
    assert rows[5:9] == [("6", "HIS", "n"), ("7", "MSE", "y"), ("7", "MET", "y"), ("8", "CYS", "n")]
    assert len(rows) == len(_SEQUENCE) + 2  # the deposit's CSO hetero row plus the new MET row
    assert _ca_column(output, "label_seq_id") == ["6", "7", "8"] * 2
    assert {"MET", "MSE"} <= set(_column(output, "chem_comp", "id"))


def test_carry_fills_chem_comp_row_the_deposit_lacks_from_the_ccd(
    caplog: pytest.LogCaptureFixture,
):
    """A modeled MET the deposit does not list gets its chem_comp row from the CCD."""
    output, _ = _carry(
        _renamed(_output([5, 6, 7]), "MSE", "MET"),
        _reference(chem_comp_ids=["CSO", "CYS", "GLY", "HIS", "LYR", "MSE"]),
    )

    rows = {
        component: (name, flag)
        for component, name, flag in zip(
            _column(output, "chem_comp", "id"),
            _column(output, "chem_comp", "name"),
            _column(output, "chem_comp", "mon_nstd_flag"),
            strict=True,
        )
    }
    assert sorted(rows) == ["CSO", "CYS", "GLY", "HIS", "LYR", "MET", "MSE"]
    assert rows["MET"] == ("METHIONINE", "?")  # the CCD has no mon_nstd_flag
    assert rows["MSE"] == ("DEPOSITED MSE", "y")  # the deposit's row is kept as it is
    assert "lacks chem_comp rows" not in caplog.text


def test_carry_copies_deposited_chem_comp_rows(caplog: pytest.LogCaptureFixture):
    """Carry the deposited chem_comp rows, fill the rest from the CCD, warn about unknown ids."""
    output, categories = _carry(
        _output([1, 2, 8], extra=(("P", 101, "XYZ1"),)),
        _reference(chem_comp_ids=["GLY", "HIS", "TRP"]),
    )

    assert categories[-1] == "chem_comp"
    assert sorted(_column(output, "chem_comp", "id")) == [
        "CSO",
        "CYS",
        "GLY",
        "HIS",
        "LYR",
        "MET",
        "MSE",
    ]  # the carried sequence names these; TRP, which nothing names, is not carried
    deposited_names = [
        name for name in _column(output, "chem_comp", "name") if name.startswith("DEPOSITED ")
    ]
    assert deposited_names == ["DEPOSITED GLY", "DEPOSITED HIS"]
    assert "Reference CIF lacks chem_comp rows for ['XYZ1']" in caplog.text
    assert _ca_column(output, "label_seq_id") == ["2", "3", "9", "."] * 2


@pytest.mark.parametrize(
    ("positions", "ligand", "renumber"),
    [
        ([1, 2, 3], ("P", 101, "HOH"), False),  # a water numbered outside the scheme
        ([1, 2, 3], ("P", 5, "GOL"), False),  # a ligand whose number is a sequence position
        ([1, 2, 3, 4, 5, 6, 8, 9], ("P", 5, "GOL"), True),  # the same through the alignment path
    ],
)
def test_carry_keeps_polymer_beside_non_polymer(positions, ligand, renumber):
    """A ligand or water the deposit lacks keeps its author chain and gets new label ids.

    6b8x numbers its glycerols 301-303 inside chain A's 1-321, so a non-polymer row whose
    author number is also a deposited sequence position must not be read as a renamed
    residue, on either path. Its entity is numbered after the deposit's (1 and 2) and its
    label chain after the deposit's (A and B), so it cannot claim the polymer's.
    """
    atoms = _output(positions, extra=(ligand,), renumber=renumber)
    ligand_chain = atoms.chain_id[atoms.res_name == ligand[2]][0]

    output, _ = _carry(atoms, _reference())

    ligand_rows = [
        i
        for i, name in enumerate(_column(output, "atom_site", "label_comp_id"))
        if name == ligand[2]
    ]
    assert {_column(output, "atom_site", "auth_asym_id")[i] for i in ligand_rows} == {ligand_chain}
    assert {_column(output, "atom_site", "label_asym_id")[i] for i in ligand_rows} == {"C"}
    assert {_column(output, "atom_site", "label_seq_id")[i] for i in ligand_rows} == {"."}
    assert {_column(output, "atom_site", "label_entity_id")[i] for i in ligand_rows} == {"3"}
    polymer_seq = [seq for seq in _ca_column(output, "label_seq_id") if seq != "."]
    assert polymer_seq == [str(p + 1) for p in positions] * 2
    assert _column(output, "struct_asym", "id") == ["A", "C"]
    assert _column(output, "entity", "id") == ["1", "3"]
    _assert_label_ids_resolve(output)


def test_carry_gives_each_new_ligand_a_label_chain_and_waters_one_per_chain():
    """Ligands the deposit lacks get a label chain each; a chain's waters share one."""
    extra = (("P", 101, "HOH"), ("P", 102, "HOH"), ("P", 103, "GOL"), ("P", 104, "GOL"))
    output, _ = _carry(_output([1, 2, 3], extra=extra), _reference())

    label_asym = dict(
        zip(
            zip(_ca_column(output, "auth_seq_id"), _ca_column(output, "label_comp_id")),
            _ca_column(output, "label_asym_id"),
        )
    )
    assert [label_asym[(str(number), name)] for _, number, name in extra] == ["C", "C", "D", "E"]
    _assert_label_ids_resolve(output)


def test_carry_gives_another_copy_of_a_deposited_ligand_the_deposited_entity():
    """A glycerol that is not in the deposit reuses the glycerol entity on a new label chain."""
    extra = (("P", 201, "GOL"), ("P", 301, "GOL"))
    output, _ = _carry(_output([1, 2, 3], extra=extra), _with_deposited_glycerol(_reference()))

    is_glycerol = np.array(_ca_column(output, "label_comp_id")) == "GOL"
    assert np.array(_ca_column(output, "label_asym_id"))[is_glycerol].tolist() == ["C", "D"] * 2
    assert set(np.array(_ca_column(output, "label_entity_id"))[is_glycerol]) == {"3"}
    assert _column(output, "entity", "id") == ["1", "3"]
    assert _column(output, "struct_asym", "id") == ["A", "C", "D"]
    _assert_label_ids_resolve(output)


@pytest.mark.parametrize("renumber", [False, True])
def test_carry_relabels_struct_conn_partners(renumber):
    """Bond partners in struct_conn follow their atoms to the deposit's labels, on both paths."""
    positions = [1, 2, 3, 4, 5, 6, 8, 9]  # one unambiguous placement when renumbered
    # MSE (author 3) to CYS (author 6), and HIS (author -1) to the glycerol.
    output, _ = _carry(
        _output(positions, extra=(("P", 101, "GOL"),), renumber=renumber, bonds=((5, 7), (1, 8))),
        _reference(),
    )

    labels = [
        zip(
            _column(output, "struct_conn", f"ptnr{partner}_label_asym_id"),
            _column(output, "struct_conn", f"ptnr{partner}_label_seq_id"),
            strict=True,
        )
        for partner in (1, 2)
    ]
    assert set(zip(*labels, strict=True)) == {
        (("A", "7"), ("A", "10")),
        (("A", "3"), ("C", ".")),
    }
    atom_rows = set(
        zip(
            *(
                _column(output, "atom_site", f"label_{name}")
                for name in ("asym_id", "comp_id", "seq_id", "atom_id")
            ),
            strict=True,
        )
    )
    for partner in (1, 2):
        keys = zip(
            *(
                _column(output, "struct_conn", f"ptnr{partner}_label_{name}")
                for name in ("asym_id", "comp_id", "seq_id", "atom_id")
            ),
            strict=True,
        )
        assert all(key in atom_rows for key in keys)


def _read_by_author(path: Path) -> AtomArray:
    """Read a CIF's first model and altloc by author ids, keeping its label ids as annotations."""
    return get_structure(
        CIFFile.read(str(path)),
        model=1,
        altloc="first",
        use_author_fields=True,
        extra_fields=["b_factor", "occupancy", "label_asym_id", "label_seq_id", "label_entity_id"],
    )


def _as_label_read(atoms: AtomArray) -> AtomArray:
    """Name chains and number polymer residues by label ids, as atomworks reads an RCSB CIF.

    Atomworks keeps author numbers for non-polymer residues and insertion codes for all.
    """
    label_read = atoms.copy()
    polymer = label_read.label_seq_id != "."
    label_read.chain_id = label_read.label_asym_id
    label_read.res_id[polymer] = label_read.label_seq_id[polymer].astype(int)
    return label_read


def _renumbered(atoms: AtomArray) -> AtomArray:
    """Number each chain's polymer residues 1..n without insertion codes, as a model does."""
    renumbered = atoms.copy()
    residue = get_residue_positions(renumbered, np.arange(renumbered.array_length()))
    polymer = renumbered.label_seq_id != "."
    for chain in np.unique(renumbered.chain_id):
        rows = polymer & (renumbered.chain_id == chain)
        renumbered.res_id[rows] = np.unique(residue[rows], return_inverse=True)[1] + 1
        renumbered.ins_code[rows] = ""
    return renumbered


_DEPOSIT_READS = {
    "author": lambda atoms: atoms,
    "label": _as_label_read,
    "author-renumbered": _renumbered,
    "label-renumbered": lambda atoms: _renumbered(_as_label_read(atoms)),
}


@pytest.mark.parametrize(
    ("deposit", "structure", "read"),
    [
        # 1VME: two chains of one entity, label = author + 12. 1PPB: author chains L/H are
        # label chains A/B, numbered with insertion codes (1H ... 1A, 1).
        *(
            pytest.param(deposit, deposit, read, id=f"{deposit.split('/')[0]}-{name}")
            for deposit in ("1vme/1vme_rcsb.cif", "1PPB/1ppb_rcsb.cif")
            for name, read in _DEPOSIT_READS.items()
        ),
        *(
            pytest.param(deposit, structure, _DEPOSIT_READS["author"], id=structure.split("/")[1])
            for deposit, structure in (
                ("1vme/1vme_rcsb.cif", "1vme/1VME_single_001_density_input.cif"),
                ("6NI6/6ni6_rcsb.cif", "6NI6/6NI6_single_001_density_input.cif"),
                ("2YL0/2yl0_rcsb.cif", "2YL0/2YL0_single_001_density_input.cif"),
            )
        ),
    ],
)
def test_carry_writes_deposited_ids(resources_dir: Path, deposit, structure, read):
    """Real data: residues and ligands take their deposited label ids and keep their author ids.

    Inputs are RCSB CIFs read by label or author ids, renumbered as a model does or not, or
    density inputs (author values in both columns). Each output row the deposit lists is
    checked against the input atom it was written from: its author ids must be that atom's,
    and its label ids the deposit's for those author ids.
    """
    deposited = _read_by_author(resources_dir / deposit)
    deposited_labels = {
        (chain, str(number), insertion_code): (asym, seq, entity)
        for chain, number, insertion_code, asym, seq, entity in zip(
            deposited.chain_id,
            deposited.res_id,
            deposited.ins_code,
            deposited.label_asym_id,
            deposited.label_seq_id,
            deposited.label_entity_id,
            strict=True,
        )
    }
    atoms = _read_by_author(resources_dir / structure)
    author_ids = list(zip(atoms.chain_id, atoms.res_id.astype(str), atoms.ins_code, strict=True))
    output, _ = _carry(read(atoms), CIFFile.read(str(resources_dir / deposit)))

    atom_site = output.block["atom_site"]
    written = zip(
        *(
            atom_site[column].as_array(str)
            for column in (
                "auth_asym_id",
                "auth_seq_id",
                "pdbx_PDB_ins_code",
                "label_asym_id",
                "label_seq_id",
                "label_entity_id",
            )
        ),
        strict=True,
    )
    listed = [key in deposited_labels for key in author_ids]
    expected = [(*key, *deposited_labels[key]) for key, keep in zip(author_ids, listed) if keep]
    actual = [
        (chain, number, "" if code == "." else code, *labels)
        for (chain, number, code, *labels), keep in zip(written, listed, strict=True)
        if keep
    ]
    assert expected
    assert actual == expected
    ligand_asyms = {asym for *_, asym, seq, _ in expected if seq == "."}
    if ligand_asyms:
        assert set(_column(output, "pdbx_nonpoly_scheme", "asym_id")) == ligand_asyms
        assert ligand_asyms <= set(_column(output, "struct_asym", "id"))
    _assert_label_ids_resolve(output)


# The eight N-terminal residues of 1VME's deposited sequence that its experiment never resolved.
_1VME_UNRESOLVED = ["MET", "GLY", "SER", "ASP", "LYS", "ILE", "HIS", "HIS"]


@pytest.mark.parametrize(
    ("deposit", "structure", "read", "chain", "added", "dropped"),
    [
        pytest.param(
            "1vme/1vme_rcsb.cif",
            "1vme/1VME_single_001_density_input.cif",
            _DEPOSIT_READS["author"],
            "A",
            _1VME_UNRESOLVED,
            0,
            id="1VME-density-input",
        ),
        pytest.param(
            "1vme/1vme_rcsb.cif",
            "1vme/1vme_rcsb.cif",
            _as_label_read,
            "A",
            _1VME_UNRESOLVED,
            0,
            id="1VME-label",
        ),
        # 1PPB resolves all of chain L, so the input drops its first three residues (1H, 1G,
        # 1F). Relabeling numbers them -2..0, which no lookup finds, so they are aligned.
        pytest.param(
            "1PPB/1ppb_rcsb.cif",
            "1PPB/1ppb_rcsb.cif",
            _DEPOSIT_READS["author"],
            "L",
            [],
            3,
            id="1PPB-author",
        ),
    ],
)
@pytest.mark.parametrize("relabel_by_deposit", [False, True])
def test_saved_cif_numbers_model_added_residues_from_the_deposit(
    resources_dir: Path,
    tmp_path: Path,
    deposit,
    structure,
    read,
    chain,
    added,
    dropped,
    relabel_by_deposit,
):
    """Residues a model builds from the full sequence take their deposited ids when saved.

    The model is the input chain plus ``added`` residues before it (one CA each); the input
    lacks those and its first ``dropped`` residues. The saved CIF must give all of them the
    deposited scheme's sequence positions and author ids, and fill the scheme's author
    numbers for them, whether relabeling places them in the deposit or saving does.
    """
    atoms = read(_read_by_author(resources_dir / structure))
    chain_atoms = atoms[(atoms.chain_id == chain) & filter_amino_acids(atoms)]
    residue = get_residue_positions(chain_atoms, np.arange(chain_atoms.array_length()))
    struct = chain_atoms[residue >= dropped]
    built = chain_atoms[chain_atoms.atom_name == "CA"][: len(added)]
    built.res_id = np.arange(len(added)) - 1000  # apart from the chain's own numbers
    built.res_name[:] = added
    built.hetero[:] = False  # copied from the chain's first CAs, which may be MSE
    model = built + chain_atoms
    model.res_id = get_residue_positions(model, np.arange(model.array_length())) + 1
    model.ins_code[:] = ""
    reference = Deposit.from_cif(CIFFile.read(str(resources_dir / deposit)))
    path = tmp_path / "refined.cif"

    relabeled = relabel_model_residues(
        model,
        struct,
        AtomReconciler.from_arrays(model, struct),
        reference if relabel_by_deposit else None,
    )
    saved = relabeled if relabel_by_deposit else annotate_deposit_ids(relabeled, reference)
    _write_structure_cif(path, saved, reference)

    scheme = reference.block["pdbx_poly_seq_scheme"]
    expected = [
        (seq, number, code)
        for seq, number, code, asym, strand in zip(
            scheme["seq_id"].as_array(str),
            scheme["pdb_seq_num"].as_array(str),
            scheme["pdb_ins_code"].as_array(str),
            scheme["asym_id"].as_array(str),
            scheme["pdb_strand_id"].as_array(str),
            strict=True,
        )
        if chain in (asym, strand)
    ][: len(added) + dropped]
    written = CIFFile.read(str(path)).block
    atom_site = written["atom_site"]
    residues = list(
        dict.fromkeys(
            zip(
                atom_site["label_seq_id"].as_array(str),
                atom_site["auth_seq_id"].as_array(str),
                atom_site["pdbx_PDB_ins_code"].as_array(str),
                strict=True,
            )
        )
    )
    assert residues[: len(expected)] == expected
    carried = dict(
        zip(
            written["pdbx_poly_seq_scheme"]["seq_id"].as_array(str),
            written["pdbx_poly_seq_scheme"]["auth_seq_num"].as_array(str),
            strict=True,
        )
    )
    assert all(carried[seq] == number for seq, number, _ in expected)


@pytest.mark.parametrize(
    ("deposit", "chain", "dropped"),
    [
        # Thrombin's autolysis loop: the built residues need insertion codes 149A-149E.
        pytest.param("1PPB/1ppb_rcsb.cif", "H", [(149, c) for c in "ABCDE"], id="1PPB-149A-E"),
        # A built GLY at 1F numbered from its neighbor would be written as the resolved GLY 2.
        pytest.param("1PPB/1ppb_rcsb.cif", "L", [(1, "F")], id="1PPB-1F"),
        # Gaps inside runs of identical residues: the His-tag and LEU 8-9.
        pytest.param("1vme/1vme_rcsb.cif", "A", [(-2, "")], id="1VME-HIS-2"),
        pytest.param("6NI6/6ni6_rcsb.cif", "A", [(9, "")], id="6NI6-LEU9"),
        # Complete chain with insertion codes (1H ... 1A, 1): nothing to build.
        pytest.param("1PPB/1ppb_rcsb.cif", "L", [], id="1PPB-complete"),
    ],
)
def test_saved_cif_places_residues_built_inside_gaps(
    resources_dir: Path, tmp_path: Path, deposit, chain, dropped
):
    """Residues the model builds inside the input's gaps take their deposited ids when saved.

    The model is the chain numbered 1..n without insertion codes, as a wrapper numbers it,
    and the input is the author-numbered chain without ``dropped`` residues. Every saved
    residue, resolved or built, must carry the deposit's label number and author number and
    insertion code.
    """
    atoms = _read_by_author(resources_dir / deposit)
    chain_atoms = atoms[(atoms.chain_id == chain) & filter_amino_acids(atoms)]
    # One residue per position, as a model builds: keep the first of a microheterogeneity pair.
    keys = list(zip(chain_atoms.res_id.tolist(), chain_atoms.ins_code.tolist(), strict=True))
    first_name = {}
    for key, name in zip(keys, chain_atoms.res_name, strict=True):
        first_name.setdefault(key, name)
    chain_atoms = chain_atoms[
        [first_name[key] == name for key, name in zip(keys, chain_atoms.res_name, strict=True)]
    ]
    struct = chain_atoms[
        [key not in dropped for key in zip(chain_atoms.res_id.tolist(), chain_atoms.ins_code)]
    ]
    model = chain_atoms.copy()
    model.res_id = get_residue_positions(model, np.arange(model.array_length())) + 1
    model.ins_code[:] = ""
    reference = Deposit.from_cif(CIFFile.read(str(resources_dir / deposit)))
    path = tmp_path / "refined.cif"

    relabeled = relabel_model_residues(
        model, struct, AtomReconciler.from_arrays(model, struct), reference
    )
    _write_structure_cif(path, relabeled, reference)

    def residues(seq_ids, numbers, codes) -> list[tuple[str, str, str]]:
        return list(dict.fromkeys(zip(seq_ids, numbers, codes, strict=True)))

    atom_site = CIFFile.read(str(path)).block["atom_site"]
    assert residues(
        atom_site["label_seq_id"].as_array(str),
        atom_site["auth_seq_id"].as_array(str),
        atom_site["pdbx_PDB_ins_code"].as_array(str),
    ) == residues(
        chain_atoms.label_seq_id,
        chain_atoms.res_id.astype(str),
        np.where(chain_atoms.ins_code == "", ".", chain_atoms.ins_code),
    )


def test_relabel_places_each_copy_of_a_homodimer_on_its_own_deposited_chain(resources_dir: Path):
    """The model numbers both chains of 1VME from 1; each still gets its own deposited ids."""
    atoms = _read_by_author(resources_dir / "1vme" / "1vme_rcsb.cif")
    struct = atoms[np.isin(atoms.chain_id, ["A", "B"]) & filter_amino_acids(atoms)]
    model = _renumbered(struct)
    deposit = Deposit.from_cif(CIFFile.read(str(resources_dir / "1vme" / "1vme_rcsb.cif")))

    relabeled = relabel_model_residues(
        model, struct, AtomReconciler.from_arrays(model, struct), deposit
    )

    np.testing.assert_array_equal(relabeled.chain_id, struct.chain_id)
    np.testing.assert_array_equal(relabeled.res_id, struct.res_id)
    np.testing.assert_array_equal(relabeled.deposit_label_asym_id, struct.label_asym_id)
    np.testing.assert_array_equal(relabeled.deposit_label_seq_id, struct.label_seq_id)


def test_relabel_keeps_input_labels_when_a_built_residue_contradicts_the_deposit(
    resources_dir: Path, caplog: pytest.LogCaptureFixture
):
    """A built residue is not placed where the deposited sequence lists a different monomer."""
    atoms = _read_by_author(resources_dir / "1vme" / "1vme_rcsb.cif")
    chain_atoms = atoms[(atoms.chain_id == "A") & filter_amino_acids(atoms)]
    struct = chain_atoms[chain_atoms.res_id != -2]
    model = chain_atoms.copy()
    model.res_name[model.res_id == -2] = "TRP"  # the deposit has HIS there
    model.res_id = get_residue_positions(model, np.arange(model.array_length())) + 1
    model.ins_code[:] = ""
    reference = Deposit.from_cif(CIFFile.read(str(resources_dir / "1vme" / "1vme_rcsb.cif")))

    relabeled = relabel_model_residues(
        model, struct, AtomReconciler.from_arrays(model, struct), reference
    )

    assert not set(DEPOSIT_LABEL_ANNOTATIONS) & set(relabeled.get_annotation_categories())
    assert "lands on deposited ['HIS']" in caplog.text


@pytest.mark.parametrize("dense_input_numbering", [False, True])
def test_relabel_without_deposit_never_repeats_a_residue_label(
    resources_dir: Path, dense_input_numbering: bool
):
    """Residues the built in loops get unique labels.

    The input lacks two residues inside 1VME chain A. When its numbering skips them, the built
    residues take the skipped numbers. When modeled residues are numbered continuously (no gaps),
    (``dense_input_numbering``, which PDB-REDO and phenix.refine write into ``label_seq_id``), there
    are no free numbers, so the chain gets renumbered from the model.
    """
    atoms = _read_by_author(resources_dir / "1vme" / "1vme_rcsb.cif")
    chain_atoms = atoms[(atoms.chain_id == "A") & filter_amino_acids(atoms)]
    residue = get_residue_positions(chain_atoms, np.arange(chain_atoms.array_length()))
    struct = chain_atoms[~np.isin(residue, [5, 6])]
    if dense_input_numbering:
        struct.res_id = get_residue_positions(struct, np.arange(struct.array_length())) + 1
    model = chain_atoms.copy()
    model.res_id = residue + 1

    relabeled = relabel_model_residues(model, struct, AtomReconciler.from_arrays(model, struct))

    starts = get_residue_starts(relabeled)
    labels = list(zip(relabeled.chain_id[starts], relabeled.res_id[starts], strict=True))
    assert len(set(labels)) == len(labels)
    expected = model.res_id if dense_input_numbering else chain_atoms.res_id
    np.testing.assert_array_equal(relabeled.res_id, expected)


def test_ligand_matches_its_author_chain_before_a_label_chain_of_the_same_name():
    """Two glycerols numbered 201: author chain C (label D) and label chain C (author P).

    A ligand in chain C is the first one. Without recorded author ids the name could be either
    chain, and the author reading wins, as we do for polymer residues.
    """
    reference = _with_deposited_glycerol(_reference())
    reference.block["struct_asym"] = CIFCategory(
        {"id": ["A", "B", "C", "D"], "entity_id": ["1", "2", "3", "3"]}
    )
    reference.block["pdbx_nonpoly_scheme"] = CIFCategory(
        {
            "asym_id": ["C", "D"],
            "entity_id": ["3", "3"],
            "mon_id": ["GOL", "GOL"],
            "pdb_strand_id": ["P", "C"],
            "pdb_seq_num": ["201", "201"],
            "pdb_ins_code": [".", "."],
        }
    )

    annotated = annotate_deposit_ids(
        _output([1, 2, 3], extra=(("C", 201, "GOL"),)), Deposit.from_cif(reference)
    )

    assert annotated.deposit_label_asym_id[annotated.res_name == "GOL"].tolist() == ["D"]


def _with_free_amino_acid(chain: str, renumber: bool) -> AtomArray:
    """Build ``_output`` with a free HIS ligand (``HETATM``, one atom) numbered 101 in ``chain``.

    The deposited sequence contains HIS, so only the missing backbone bond tells the ligand
    from a modified residue.
    """
    atoms = _output([1, 2, 3, 4, 5, 6, 8, 9], extra=((chain, 101, "HIS"),), renumber=renumber)[0]
    atoms.hetero[atoms.res_id == 101] = True
    return atoms


@pytest.mark.parametrize(
    ("chain", "renumber"),
    [("P", False), ("L", False), ("A", True)],
    ids=["beside-chain", "own-chain", "renumbered"],
)
def test_free_amino_acid_stays_a_ligand(chain, renumber):
    """A free HIS is not placed in the sequence, whether the input or a model is placed."""
    atoms = _with_free_amino_acid(chain, renumber)
    deposit = Deposit.from_cif(_reference())
    every_atom = np.arange(atoms.array_length())

    for placed in (
        annotate_deposit_ids(atoms, deposit),
        place_in_deposit(atoms, atoms, every_atom, every_atom, deposit),
    ):
        is_ligand = placed.res_id == 101
        assert set(placed.deposit_label_seq_id[is_ligand]) == {"."}
        assert set(placed.deposit_label_seq_id[~is_ligand]) == {
            str(p + 1) for p in [1, 2, 3, 4, 5, 6, 8, 9]
        }


def test_modified_residue_without_observed_neighbors_takes_its_deposited_position():
    """An MSE with no backbone neighbor is placed by its ids, since the deposit sequences it."""
    atoms = _output([2, 6])[0]  # HIS -1, MSE 3
    atoms.coord[atoms.res_name == "MSE"] += 50.0  # its neighbors are unobserved
    deposit = Deposit.from_cif(_reference())
    every_atom = np.arange(atoms.array_length())

    for placed in (
        annotate_deposit_ids(atoms, deposit),
        place_in_deposit(atoms, atoms, every_atom, every_atom, deposit),
    ):
        assert list(dict.fromkeys(placed.deposit_label_seq_id)) == ["3", "7"]


def test_model_written_as_atom_records_keeps_its_ligand():
    """A model that writes every residue as ATOM still leaves the input's ligand unsequenced."""
    struct = _output([1, 2, 3], extra=(("P", 101, "GOL"),))[0]
    model = struct.copy()
    model.hetero[:] = False
    every_atom = np.arange(struct.array_length())

    placed = place_in_deposit(model, struct, every_atom, every_atom, Deposit.from_cif(_reference()))

    assert set(placed.deposit_label_seq_id[placed.res_name == "GOL"]) == {"."}
    assert list(dict.fromkeys(placed.deposit_label_seq_id[placed.res_name != "GOL"])) == [
        "2",
        "3",
        "4",
    ]


def test_model_ligand_without_an_input_partner_stays_a_ligand():
    """The polymer keeps its deposited ids if the model has a ligand that is not in the input."""
    model = _output([1, 2, 3], extra=(("P", 101, "GOL"),))[0]
    struct = model[model.res_name != "GOL"]
    matched = np.arange(struct.array_length())  # the glycerol atom comes last in the model

    placed = place_in_deposit(model, struct, matched, matched, Deposit.from_cif(_reference()))

    assert set(placed.deposit_label_seq_id[placed.res_name == "GOL"]) == {"."}
    assert list(dict.fromkeys(placed.deposit_label_seq_id[placed.res_name != "GOL"])) == [
        "2",
        "3",
        "4",
    ]


def test_model_chain_without_an_input_partner_is_not_placed():
    """A chain with no residue matched to the input cannot be placed."""
    struct = _output([1, 2, 3])[0]
    no_atoms = np.array([], dtype=int)

    with pytest.raises(ValueError, match="Chain P has no residue placed in the deposit"):
        place_in_deposit(struct, struct, no_atoms, no_atoms, Deposit.from_cif(_reference()))


def test_residue_built_past_the_end_of_the_deposited_chain_is_not_placed():
    """A residue built past the last deposited position cannot be placed."""
    model = _output([8, 9, 9])[0]  # LYR 5, CYS 6 and a third residue
    model.res_id[-3:] = 7  # one past the deposited C-terminus
    struct = model[:-3]
    matched = np.arange(struct.array_length())

    with pytest.raises(ValueError, match="CYS P 7 lies outside deposited chain A"):
        place_in_deposit(model, struct, matched, matched, Deposit.from_cif(_reference()))


def test_carry_rejects_two_residues_at_one_deposited_position():
    """Two residues a match gives one deposited position fail instead of sharing its ids."""
    atoms = _output([2, 3, 3, 4])  # HIS HIS HIS HIS, the middle two both author 0

    with pytest.raises(ValueError, match="name several residues"):
        annotate_deposit_ids(atoms, Deposit.from_cif(_reference()))


def test_carry_accepts_two_monomers_at_a_microheterogeneous_position():
    """CYS and CSO are both deposited at position 10, so two residues can share it."""
    atoms = _output([8, 9, 9])[0]  # LYR 5, then two residues at author 6
    atoms.res_name[-3:] = "CSO"
    atoms.hetero[-3:] = True

    placed = annotate_deposit_ids(atoms, Deposit.from_cif(_reference()))

    assert placed.deposit_label_seq_id[placed.atom_name == "CA"].tolist() == ["9", "10", "10"]


def test_carry_accepts_altlocs_of_one_residue_at_one_position():
    """Two alternate conformations of a residue share a deposited position."""
    atoms = _output([2, 3, 3, 4])[0]  # the middle two are both HIS at author 0
    atoms.set_annotation("altloc_id", np.repeat(["", "A", "B", ""], 3))

    placed = annotate_deposit_ids(atoms, Deposit.from_cif(_reference()))

    assert placed.deposit_label_seq_id[placed.atom_name == "CA"].tolist() == ["3", "4", "4", "5"]


def test_alignment_reports_ambiguous_placement():
    """Three of the tag's four histidines fit in several equally good places; say so."""
    atoms = _output([2, 3, 4], renumber=True)

    with pytest.raises(ValueError, match="several equally good ways \\(chain A around position"):
        annotate_deposit_ids(atoms, Deposit.from_cif(_reference()))


@pytest.mark.parametrize("name", ["CYS", "CSO"])
def test_alignment_accepts_any_deposited_alternative_at_a_position(name):
    """A position deposited with two monomers matches either."""
    positions = [5, 6, 7, 8, 9]  # HIS MSE CYS LYR CYS/CSO
    atoms = _output(positions, renumber=True)
    atoms.res_name[atoms.res_id == len(positions)] = name

    output, _ = _carry(atoms, _reference())

    assert _ca_column(output, "label_seq_id") == [str(p + 1) for p in positions] * 2


def test_save_everything_writes_cifs_when_entity_carry_fails(
    resources_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """A failed entity carry warns but never costs a completed run its coordinates."""
    structure_path = resources_dir / "1vme" / "1VME_single_001_density_input.cif"
    atom_array = load_any(
        structure_path,
        altloc="first",
        extra_fields=["occupancy", "b_factor", "atom_id"],
    )
    if isinstance(atom_array, AtomArrayStack):
        atom_array = atom_array[0]
    coords = torch.from_numpy(np.stack([atom_array.coord, atom_array.coord])).float()
    # A reference whose sequence cannot match the output, so the carry fails.
    reference = CIFFile.read(str(resources_dir / "1vme" / "1vme_rcsb.cif"))
    for category in ("entity_poly_seq", "pdbx_poly_seq_scheme"):
        rows = reference.block[category]
        rows["mon_id"] = np.full(rows.row_count, "ZZZ")

    args = GuidanceConfig(
        protein="1vme_0.5occA_0.5occB",
        structure=structure_path,
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path="dummy",
        output_dir=str(tmp_path),
    )
    deposit = Deposit.from_cif(reference)
    save_everything(
        args,
        losses=[],
        template_atom_array=saving_template({"asym_unit": atom_array}, {}, deposit),
        traj_denoised=[coords],
        traj_next_step=[coords],
        final_state=coords,
        deposit=deposit,
    )

    assert "without polymer entity categories" in caplog.text
    assert "this is a bug" not in caplog.text
    for output_path in (
        tmp_path / "refined.cif",
        tmp_path / "trajectory" / "denoised" / "trajectory_0.cif",
        tmp_path / "trajectory" / "next_step" / "trajectory_0.cif",
    ):
        block = CIFFile.read(str(output_path)).block
        atom_ids = block["atom_site"]["id"].as_array(int)
        assert np.array_equal(atom_ids, np.arange(1, len(atom_ids) + 1))
        assert "entity_poly_seq" not in block


def test_writer_logs_an_unexpected_error_as_a_bug_and_still_writes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    """An unexpected error is logged as a bug, and the atoms are still saved."""
    deposit = Deposit.from_cif(_reference())
    atoms = annotate_deposit_ids(_output([1, 2, 3]), deposit)

    def failing_writer(*args, **kwargs):
        """Fail the way a programming error would."""
        raise RuntimeError("unexpected")

    monkeypatch.setattr(guidance_script_utils, "set_deposited_structure", failing_writer)
    output_path = tmp_path / "refined.cif"

    _write_structure_cif(output_path, atoms, deposit)

    assert "this is a bug" in caplog.text
    block = CIFFile.read(str(output_path)).block
    assert block["atom_site"].row_count == 2 * atoms.array_length()
    assert "entity_poly_seq" not in block


def _swapped_homodimer() -> CIFFile:
    """Build a deposit of two copies of one chain whose label and author names are swapped.

    Label chain A is author chain B and label chain B is author chain A. Author numbers equal
    the label sequence positions. So a residue's ids are valid as author ids and as label
    ids, but the two readings name different chains.
    """
    rows = [
        (asym, strand, position + 1, name)
        for asym, strand in (("A", "B"), ("B", "A"))
        for position, name in enumerate(_SEQUENCE)
    ]
    numbers = [str(number) for _, _, number, _ in rows]
    names = [name for _, _, _, name in rows]
    categories = {
        "entity": {"id": ["1"], "type": ["polymer"]},
        "entity_poly": {"entity_id": ["1"], "pdbx_strand_id": ["B,A"]},
        "entity_poly_seq": {
            "entity_id": ["1"] * len(_SEQUENCE),
            "num": numbers[: len(_SEQUENCE)],
            "mon_id": _SEQUENCE,
        },
        "struct_asym": {"id": ["A", "B"], "entity_id": ["1", "1"]},
        "pdbx_poly_seq_scheme": {
            "asym_id": [asym for asym, _, _, _ in rows],
            "entity_id": ["1"] * len(rows),
            "seq_id": numbers,
            "mon_id": names,
            "pdb_seq_num": numbers,
            "auth_seq_num": numbers,
            "auth_mon_id": names,
            "pdb_strand_id": [strand for _, strand, _, _ in rows],
            "pdb_ins_code": ["."] * len(rows),
        },
    }
    reference = CIFFile()
    reference["deposit"] = CIFBlock(
        {name: CIFCategory(columns) for name, columns in categories.items()}
    )
    return reference


def test_recorded_author_ids_settle_which_copy_of_a_homodimer_a_chain_is(
    caplog: pytest.LogCaptureFixture,
):
    """With its recorded author ids, label chain A is placed on label chain A.

    Without them, its ids are tried as author ids first, and those name the other copy. We
    log a warning, because its label ids name label chain A.
    """
    deposit = Deposit.from_cif(_swapped_homodimer())
    label_read = _output([1, 2, 3])[0]  # GLY HIS HIS
    label_read.chain_id[:] = "A"
    label_read.res_id = label_read.res_id - _AUTHOR_OFFSET  # sequence positions 2, 3, 4
    recorded = label_read.copy()
    recorded.set_annotation("auth_asym_id", np.full(recorded.array_length(), "B"))
    recorded.set_annotation("auth_seq_id", recorded.res_id.copy())

    assert set(annotate_deposit_ids(recorded, deposit).deposit_label_asym_id) == {"A"}
    assert "read as author ids and as label ids" not in caplog.text
    assert set(annotate_deposit_ids(label_read, deposit).deposit_label_asym_id) == {"B"}
    assert "read as author ids and as label ids" in caplog.text


def test_loaded_guidance_input_is_placed_by_the_author_ids_its_file_records(resources_dir: Path):
    """An RCSB mmCIF, loaded by label ids, is written back with the entry's author ids."""
    path = resources_dir / "1vme" / "1vme_rcsb.cif"
    loaded = load_guidance_structure(path)["asym_unit"]
    loaded = loaded[0] if isinstance(loaded, AtomArrayStack) else loaded
    polymer = loaded[filter_amino_acids(loaded)]

    placed = annotate_deposit_ids(polymer, Deposit.from_cif(CIFFile.read(str(path))))

    np.testing.assert_array_equal(placed.chain_id, polymer.auth_asym_id)
    np.testing.assert_array_equal(placed.res_id, np.asarray(polymer.auth_seq_id).astype(int))
    np.testing.assert_array_equal(placed.deposit_label_asym_id, polymer.chain_id)
    np.testing.assert_array_equal(placed.deposit_label_seq_id, polymer.res_id.astype(str))


def _modelled_residues_only(reference: CIFFile, dense_author_numbers: bool = False) -> CIFFile:
    """Rewrite a single-chain deposit the way PDB-REDO and phenix.refine write their output.

    ``entity_poly_seq`` and ``pdbx_poly_seq_scheme`` keep only the modelled residues, and the
    label sequence numbers run 1..n over them. Author numbers keep their gaps unless
    ``dense_author_numbers``.

    Side effect: ``reference`` is modified in place and returned.
    """
    block = reference.block
    scheme = {name: column.as_array(str) for name, column in block["pdbx_poly_seq_scheme"].items()}
    poly_seq = {name: column.as_array(str) for name, column in block["entity_poly_seq"].items()}
    modelled = np.isin(scheme["pdb_seq_num"], block["atom_site"]["auth_seq_id"].as_array(str))
    dense = np.arange(1, modelled.sum() + 1).astype(str)
    scheme = {name: values[modelled] for name, values in scheme.items()}
    scheme["seq_id"] = scheme["ndb_seq_num"] = dense
    if dense_author_numbers:
        scheme["pdb_seq_num"] = scheme["auth_seq_num"] = dense
    block["pdbx_poly_seq_scheme"] = CIFCategory(scheme)
    block["entity_poly_seq"] = CIFCategory(
        {**{name: values[modelled] for name, values in poly_seq.items()}, "num": dense}
    )
    return reference


def test_with_sequences_restores_the_positions_a_refinement_output_leaves_out(
    resources_dir: Path, seq_5i09_deposited: str
):
    """Extending a modelled-residues-only 5I09 deposit gives back the full deposited sequence.

    The deposit lists 386 residues, 20 of them unmodelled (both termini and two loops). With
    those rows removed and the label numbers closed up, the full sequence and the author
    numbers must put every residue back at its deposited label and author number.
    """
    path = resources_dir / "5I09" / "5I09_prediction.cif"
    deposited = Deposit.from_cif(CIFFile.read(str(path)))
    modelled_only = Deposit.from_cif(_modelled_residues_only(CIFFile.read(str(path))))
    assert len(modelled_only.scheme) == 366

    extended = modelled_only.with_sequences({"A": seq_5i09_deposited})

    assert extended.scheme == deposited.scheme
    for column in ("num", "mon_id"):
        np.testing.assert_array_equal(
            extended.block["entity_poly_seq"][column].as_array(str),
            deposited.block["entity_poly_seq"][column].as_array(str),
        )
    assert deposited.with_sequences({"A": seq_5i09_deposited}) is deposited


def test_with_sequences_rejects_a_deposit_whose_author_numbers_leave_no_room(
    resources_dir: Path, seq_5i09_deposited: str
):
    """Author numbers without gaps cannot say where the loops are, or number their residues."""
    reference = CIFFile.read(str(resources_dir / "5I09" / "5I09_prediction.cif"))
    modelled_only = Deposit.from_cif(_modelled_residues_only(reference, dense_author_numbers=True))

    with pytest.raises(DepositMismatchError):
        modelled_only.with_sequences({"A": seq_5i09_deposited})


def test_with_sequences_reserves_ligand_author_numbers():
    """A free serine on author chain Q must not become the next polymer residue."""
    reference = _reference()
    reference.block["pdbx_nonpoly_scheme"] = CIFCategory(
        {
            "asym_id": ["C"],
            "entity_id": ["3"],
            "mon_id": ["SER"],
            "pdb_strand_id": ["Q"],
            "pdb_seq_num": ["-1"],
            "pdb_ins_code": ["."],
        }
    )
    deposit = Deposit.from_cif(reference)
    with pytest.raises(DepositMismatchError, match="no free author number"):
        deposit.with_sequences({"B": "GGS"})


def test_with_sequences_preserves_interleaved_alternatives():
    """Both CYS and CSO move together even when another entity separates their rows."""
    reference = _reference()
    for category in ("entity_poly_seq", "pdbx_poly_seq_scheme"):
        columns = reference.block[category]
        order = [*range(10), 11, 10, 12]
        reference.block[category] = CIFCategory(
            {name: column.as_array(str)[order] for name, column in columns.items()}
        )
    deposit = Deposit.from_cif(reference)
    extended = deposit.with_sequences({"A": "AMGHHHHMCKC"})
    assert extended.chain_positions["B"] == deposit.chain_positions["B"]
    for category, number in (("entity_poly_seq", "num"), ("pdbx_poly_seq_scheme", "seq_id")):
        columns = extended.block[category]
        alternatives = columns[number].as_array(str) == "11"
        assert columns["mon_id"].as_array(str)[alternatives].tolist() == ["CYS", "CSO"]
        assert deposit.block[category][number].as_array(str)[[9, 10, 11]].tolist() == [
            "10",
            "1",
            "10",
        ]


def test_with_sequences_extends_each_copy_of_an_entity():
    """Copies share sequence positions but retain their own author chains."""
    deposit = Deposit.from_cif(_swapped_homodimer())
    extended = deposit.with_sequences({"A": "MGHHHHMCKCS"})
    assert extended.chain_positions["A"][-1].author_key == ("B", "11", "")
    assert extended.chain_positions["B"][-1].author_key == ("A", "11", "")
    with pytest.raises(DepositMismatchError, match="different sequences"):
        deposit.with_sequences({"A": "MGHHHHMCKCS", "B": "MGHHHHMCKCA"})


@pytest.mark.parametrize("missing_chain", ["A", "B"])
def test_with_sequences_rejects_inconsistent_scheme(missing_chain):
    """A missing scheme row cannot silently change shared entity numbering."""
    reference = _swapped_homodimer()
    scheme = reference.block["pdbx_poly_seq_scheme"]
    keep = (scheme["asym_id"].as_array(str) != missing_chain) | (
        scheme["seq_id"].as_array(str) != "1"
    )
    reference.block["pdbx_poly_seq_scheme"] = CIFCategory(
        {name: column.as_array(str)[keep] for name, column in scheme.items()}
    )
    with pytest.raises(DepositMismatchError, match="fit the full sequence differently"):
        Deposit.from_cif(reference).with_sequences({"A": "MGHHHHMCKCS"})


def test_with_sequences_rejects_missing_entity_position():
    """An entity residue absent from the only chain has no label number to carry over."""
    reference = _reference()
    scheme = reference.block["pdbx_poly_seq_scheme"]
    reference.block["pdbx_poly_seq_scheme"] = CIFCategory(
        {name: column.as_array(str)[:-1] for name, column in scheme.items()}
    )
    with pytest.raises(DepositMismatchError, match="lacks a chain position"):
        Deposit.from_cif(reference).with_sequences({"B": "GS"})


@pytest.mark.parametrize("sequence, reason", [("GGG", "several ways"), ("GAS", "does not fit")])
def test_invalid_override_keeps_deposited_sequence(
    sequence, reason, caplog: pytest.LogCaptureFixture
):
    """Guidance warns and keeps the deposit when the two glycines fit twice or not at all."""
    deposit = Deposit.from_cif(_reference())
    structure = {
        "chain_info": {
            "B": {
                "chain_type": ChainType.POLYPEPTIDE_L,
                "processed_entity_canonical_sequence": sequence,
            },
            "C": {"chain_type": ChainType.NON_POLYMER},
        }
    }
    assert guidance_script_utils._with_override_sequences(deposit, structure) is deposit
    assert "Keeping the deposited sequence" in caplog.text
    assert reason in caplog.text
