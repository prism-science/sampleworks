"""Tests for regrouping HETATM residues that atomworks would put in the wrong chain."""

import numpy as np
import pytest
from atomworks import parse
from atomworks.enums import ChainType
from biotite.structure import AtomArray, AtomArrayStack, concatenate, get_residue_starts
from biotite.structure.io.pdbx import CIFFile
from sampleworks.utils.atom_array_utils import save_structure_to_cif
from sampleworks.utils.structure_parsing import (
    find_polymer_linked_hetero_residues,
    PARSE_OPTIONS,
    parse_structure,
    PolymerLinkedResidue,
    regroup_hetero_chains,
    split_hetero_chain_molecules,
)

from tests.utils.atom_array_builders import (
    hetero_residue,
    load_peptide_with_hetero_mse,
    write_pdb_with_misgrouped_hetatms,
)


@pytest.fixture(scope="module")
def peptide_with_mse(resources_dir) -> AtomArray:
    """Chain A residues 140-160 of 1VME, which hold MSE 146 and MSE 156 flagged HETATM."""
    return load_peptide_with_hetero_mse(resources_dir)


def _residue_start(atoms: AtomArray, res_id: int) -> int:
    """Index of the first atom of residue ``res_id``."""
    return int(np.flatnonzero(atoms.res_id == res_id)[0])


def _moved_to_chain(atoms: AtomArray, res_ids: list[int], chain_id: str) -> AtomArray:
    """Copy of ``atoms`` with residues ``res_ids`` in ``chain_id`` and no ``BondList``."""
    moved = atoms.copy()
    moved.chain_id[np.isin(moved.res_id, res_ids)] = chain_id
    moved.bonds = None
    return moved


def test_bonded_mse_is_found_from_the_bond_list(peptide_with_mse):
    """MSE peptide-bonded into chain A is assigned to chain A."""
    linked = find_polymer_linked_hetero_residues(peptide_with_mse)

    assert linked == [
        PolymerLinkedResidue(_residue_start(peptide_with_mse, 146), "A"),
        PolymerLinkedResidue(_residue_start(peptide_with_mse, 156), "A"),
    ]


def test_unbonded_mse_in_another_chain_is_found_by_distance(peptide_with_mse):
    """Without inter-residue bonds, peptide-bond distance places MSE back in chain A."""
    atoms = _moved_to_chain(peptide_with_mse, [146, 156], "B")

    linked = find_polymer_linked_hetero_residues(atoms)

    assert [residue.polymer_chain_id for residue in linked] == ["A", "A"]
    assert set(atoms.res_id[[residue.residue_start for residue in linked]]) == {146, 156}


def test_hetero_run_links_through_its_neighbours(peptide_with_mse):
    """A HETATM residue bonded only to other HETATM amino acids still joins the chain."""
    atoms = peptide_with_mse.copy()
    atoms.hetero[np.isin(atoms.res_id, [145, 146, 147])] = True

    linked = find_polymer_linked_hetero_residues(atoms)

    assert set(atoms.res_id[[residue.residue_start for residue in linked]]) == {145, 146, 147, 156}


def test_non_amino_acid_hetero_residue_is_not_moved(peptide_with_mse):
    """A bonded HETATM residue whose CCD type is not amino-acid-like stays a ligand."""
    atoms = peptide_with_mse.copy()
    atoms.res_name[atoms.res_id == 146] = "ACE"

    linked = find_polymer_linked_hetero_residues(atoms)

    assert atoms.res_id[[residue.residue_start for residue in linked]].tolist() == [156]


def test_distant_mse_is_not_moved(peptide_with_mse):
    """An unbonded MSE far from the chain is left where it is."""
    atoms = _moved_to_chain(peptide_with_mse, [146], "B")
    atoms.coord[atoms.res_id == 146] += 50.0

    linked = find_polymer_linked_hetero_residues(atoms)

    assert atoms.res_id[[residue.residue_start for residue in linked]].tolist() == [156]


def _residue_chains(atoms: AtomArray | AtomArrayStack) -> dict[int, str]:
    """Chain ID of every residue, keyed by ``res_id``."""
    starts = get_residue_starts(atoms)
    return dict(zip(atoms.res_id[starts].tolist(), atoms.chain_id[starts].tolist()))


def test_ions_and_ligand_sharing_a_chain_are_split():
    """Two NA and an MRD under one chain ID become three chains."""
    atoms = concatenate(
        [
            hetero_residue("NA", "B", 101, 0.0),
            hetero_residue("NA", "B", 102, 10.0),
            hetero_residue("MRD", "B", 103, 20.0),
        ]
    )

    split = split_hetero_chain_molecules(atoms)

    chains = _residue_chains(split.atoms)
    assert chains[101] == "B"
    assert len(set(chains.values())) == 3
    assert split.split_chain_ids == ["B"]


@pytest.mark.parametrize("keep_bonds", [True, False])
def test_ligand_split_across_residue_records_stays_one_molecule(keep_bonds):
    """Residues joined by a covalent bond, or failing that by bond distance, stay together."""
    ligand = hetero_residue("MRD", "B", 103, 0.0)
    ligand.res_id[len(ligand) // 2 :] = 104
    if not keep_bonds:
        ligand.bonds = None
    atoms = concatenate([ligand, hetero_residue("NA", "B", 101, 10.0)])

    split = split_hetero_chain_molecules(atoms)

    chains = _residue_chains(split.atoms)
    assert chains[103] == chains[104] != chains[101]


def test_polymer_chain_with_hetero_residues_is_left_alone(peptide_with_mse):
    """Ions under a protein chain ID stay put; atomworks types that chain by its residues."""
    atoms = concatenate(
        [
            peptide_with_mse,
            hetero_residue("NA", "A", 201, 30.0),
            hetero_residue("NA", "A", 202, 40.0),
        ]
    )

    split = split_hetero_chain_molecules(atoms)

    assert set(split.atoms.chain_id) == {"A"}
    assert split.split_chain_ids == []


def test_single_ligand_chain_is_unchanged():
    """An all-HETATM chain holding one molecule keeps its chain ID."""
    atoms = hetero_residue("MRD", "B", 103, 0.0)

    split = split_hetero_chain_molecules(atoms)

    assert set(split.atoms.chain_id) == {"B"}
    assert split.split_chain_ids == []


def _cif_style_misassigned(peptide_with_mse: AtomArray) -> AtomArray:
    """Chain A without its MSE, then MSE and two NA under chain B, with no bonds."""
    is_mse = peptide_with_mse.res_name == "MSE"
    hetero_chain = peptide_with_mse[is_mse]
    hetero_chain.chain_id[:] = "B"
    atoms = concatenate(
        [
            peptide_with_mse[~is_mse],
            hetero_chain,
            hetero_residue("NA", "B", 101, 30.0),
            hetero_residue("NA", "B", 102, 40.0),
        ]
    )
    atoms.bonds = None
    atoms.set_annotation("label_entity_id", np.where(atoms.chain_id == "A", "1", "2"))
    return atoms


def test_cif_style_hetero_chain_is_regrouped(peptide_with_mse):
    """MSE rejoins chain A in residue order, and the two NA get a chain each."""
    regrouped = regroup_hetero_chains(_cif_style_misassigned(peptide_with_mse))

    atoms = regrouped.atoms
    chain_a = atoms[atoms.chain_id == "A"]
    assert chain_a.res_id[get_residue_starts(chain_a)].tolist() == list(range(140, 161))
    assert not chain_a.hetero.any()
    assert np.all(np.diff(np.flatnonzero(atoms.chain_id == "A")) == 1)
    chains = _residue_chains(atoms)
    assert len({chains[101], chains[102], "A"}) == 3
    assert regrouped.moved_residues == [("B", "MSE", 146), ("B", "MSE", 156)]
    assert regrouped.changed
    assert "label_entity_id" not in atoms.get_annotation_categories()


def test_hetero_amino_acid_already_in_its_chain_is_not_moved(peptide_with_mse):
    """MSE flagged HETATM inside chain A, as in RCSB mmCIF files, needs no regrouping."""
    regrouped = regroup_hetero_chains(peptide_with_mse)

    assert regrouped.moved_residues == []
    assert not regrouped.changed
    assert np.array_equal(regrouped.atoms.chain_id, peptide_with_mse.chain_id)


def test_well_formed_structure_is_not_changed(peptide_with_mse):
    """A protein chain without HETATM residues and a one-ligand chain need no regrouping."""
    protein = peptide_with_mse.copy()
    protein.hetero[:] = False
    atoms = concatenate([protein, hetero_residue("MRD", "B", 301, 30.0)])

    regrouped = regroup_hetero_chains(atoms)

    assert not regrouped.changed
    assert np.array_equal(regrouped.atoms.chain_id, atoms.chain_id)


def _assert_mse_in_chain_a_and_ions_apart(structure: dict) -> None:
    """Chain A is the 21-residue peptide with both MSE, and each NA has its own chain."""
    chain_info = structure["chain_info"]
    assert chain_info["A"]["chain_type"] == ChainType.POLYPEPTIDE_L
    sequence = chain_info["A"]["processed_entity_canonical_sequence"]
    assert len(sequence) == 21
    assert sequence[146 - 140] == sequence[156 - 140] == "M"
    atoms = structure["asym_unit"][0]
    ion_chains = set(atoms.chain_id[atoms.res_name == "NA"])
    assert len(ion_chains) == 2
    assert all(
        chain_info[chain_id]["chain_type"] == ChainType.NON_POLYMER for chain_id in ion_chains
    )


def test_parse_structure_regroups_pdb_hetatm_records(peptide_with_mse, tmp_path):
    """HETATM MSE and ions filed under chain A of a PDB file are parsed as atomworks should."""
    path = write_pdb_with_misgrouped_hetatms(peptide_with_mse, tmp_path / "misgrouped.pdb")

    _assert_mse_in_chain_a_and_ions_apart(parse_structure(path))


def test_parse_structure_regroups_cif_hetero_chain(peptide_with_mse, tmp_path):
    """MSE and ions sharing a label_asym_id in an mmCIF file are regrouped."""
    path = save_structure_to_cif(_cif_style_misassigned(peptide_with_mse), tmp_path / "x.cif")

    _assert_mse_in_chain_a_and_ions_apart(parse_structure(path))


def test_parse_structure_matches_parse_for_well_formed_file(resources_dir):
    """A file atomworks already groups correctly is parsed exactly as before."""
    path = resources_dir / "1vme" / "1VME_single_001_density_input.cif"

    regrouped = parse_structure(path)["asym_unit"]
    expected = parse(path, **PARSE_OPTIONS)["asym_unit"]

    for annotation in ("chain_id", "res_id", "res_name", "atom_name"):
        assert np.array_equal(
            regrouped.get_annotation(annotation), expected.get_annotation(annotation)
        )
    assert np.array_equal(regrouped.coord, expected.coord, equal_nan=True)


def _misgroup_chain_a_hetatms(source: CIFFile) -> CIFFile:
    """Put every non-water HETATM of author chain A under one label chain, as some writers do.

    Side effect: ``source``'s ``atom_site`` is rewritten in place and returned.
    """
    atom_site = source.block["atom_site"]
    is_misgrouped = (
        (atom_site["group_PDB"].as_array(str) == "HETATM")
        & (atom_site["auth_asym_id"].as_array(str) == "A")
        & (atom_site["label_comp_id"].as_array(str) != "HOH")
    )
    for column, value in (("label_asym_id", "C"), ("label_seq_id", "."), ("label_entity_id", "2")):
        values = atom_site[column].as_array(str)
        atom_site[column] = np.where(is_misgrouped, value, values)
    return source


def test_parse_structure_rebuilds_misgrouped_deposited_cif(resources_dir, tmp_path):
    """A deposited mmCIF with misgrouped HETATMs parses like the deposit it came from."""
    deposited = resources_dir / "1vme" / "1vme_rcsb.cif"
    misgrouped = tmp_path / "1vme_misgrouped.cif"
    _misgroup_chain_a_hetatms(CIFFile.read(deposited)).write(misgrouped)

    rebuilt = parse_structure(misgrouped)
    expected = parse(deposited, **PARSE_OPTIONS)

    for annotation in ("chain_id", "res_id", "res_name", "atom_name"):
        assert np.array_equal(
            rebuilt["asym_unit"].get_annotation(annotation),
            expected["asym_unit"].get_annotation(annotation),
        )
    assert rebuilt["chain_info"].keys() == expected["chain_info"].keys()
    polymer_chains = {
        k: v for k, v in expected["chain_info"].items() if v["chain_type"].is_polymer()
    }
    for chain_id, info in polymer_chains.items():
        assert (
            rebuilt["chain_info"][chain_id]["processed_entity_canonical_sequence"]
            == info["processed_entity_canonical_sequence"]
        )
    assert rebuilt["metadata"]["resolution"] == expected["metadata"]["resolution"]
