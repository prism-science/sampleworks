"""Tests for regrouping HETATM residues that atomworks would put in the wrong chain."""

import numpy as np
import pytest
from atomworks.io.utils.io_utils import load_any
from biotite.structure import AtomArray, AtomArrayStack, concatenate, get_residue_starts
from biotite.structure.info import residue
from sampleworks.utils.structure_parsing import (
    find_polymer_linked_hetero_residues,
    PolymerLinkedResidue,
    regroup_hetero_chains,
    split_hetero_chain_molecules,
)


@pytest.fixture(scope="module")
def peptide_with_mse(resources_dir) -> AtomArray:
    """Chain A residues 140-160 of 1VME, which hold MSE 146 and MSE 156 flagged HETATM."""
    atoms = load_any(
        resources_dir / "1vme" / "1VME_single_001_density_input.cif", model=1, altloc="first"
    )
    atoms = atoms[(atoms.chain_id == "A") & (atoms.res_id >= 140) & (atoms.res_id <= 160)]
    atoms.hetero[:] = atoms.res_name == "MSE"
    return atoms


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


def _ligand(res_name: str, chain_id: str, res_id: int, offset: float) -> AtomArray:
    """CCD ideal coordinates of ``res_name`` as a HETATM residue, shifted by ``offset`` Angstrom."""
    atoms = residue(res_name)
    atoms.chain_id[:] = chain_id
    atoms.res_id[:] = res_id
    atoms.hetero[:] = True
    atoms.coord += offset
    return atoms


def _residue_chains(atoms: AtomArray | AtomArrayStack) -> dict[int, str]:
    """Chain ID of every residue, keyed by ``res_id``."""
    starts = get_residue_starts(atoms)
    return dict(zip(atoms.res_id[starts].tolist(), atoms.chain_id[starts].tolist()))


def test_ions_and_ligand_sharing_a_chain_are_split():
    """Two NA and an MRD under one chain ID become three chains."""
    atoms = concatenate(
        [
            _ligand("NA", "B", 101, 0.0),
            _ligand("NA", "B", 102, 10.0),
            _ligand("MRD", "B", 103, 20.0),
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
    ligand = _ligand("MRD", "B", 103, 0.0)
    ligand.res_id[len(ligand) // 2 :] = 104
    if not keep_bonds:
        ligand.bonds = None
    atoms = concatenate([ligand, _ligand("NA", "B", 101, 10.0)])

    split = split_hetero_chain_molecules(atoms)

    chains = _residue_chains(split.atoms)
    assert chains[103] == chains[104] != chains[101]


def test_polymer_chain_with_hetero_residues_is_left_alone(peptide_with_mse):
    """Ions under a protein chain ID stay put; atomworks types that chain by its residues."""
    atoms = concatenate(
        [peptide_with_mse, _ligand("NA", "A", 201, 30.0), _ligand("NA", "A", 202, 40.0)]
    )

    split = split_hetero_chain_molecules(atoms)

    assert set(split.atoms.chain_id) == {"A"}
    assert split.split_chain_ids == []


def test_single_ligand_chain_is_unchanged():
    """An all-HETATM chain holding one molecule keeps its chain ID."""
    atoms = _ligand("MRD", "B", 103, 0.0)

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
            _ligand("NA", "B", 101, 30.0),
            _ligand("NA", "B", 102, 40.0),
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
    atoms = concatenate([protein, _ligand("MRD", "B", 301, 30.0)])

    regrouped = regroup_hetero_chains(atoms)

    assert not regrouped.changed
    assert np.array_equal(regrouped.atoms.chain_id, atoms.chain_id)
