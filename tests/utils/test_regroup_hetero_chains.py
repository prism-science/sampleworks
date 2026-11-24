"""Tests for regrouping HETATM residues that atomworks would put in the wrong chain."""

import numpy as np
import pytest
from atomworks.io.utils.io_utils import load_any
from biotite.structure import AtomArray
from sampleworks.utils.structure_parsing import (
    find_polymer_linked_hetero_residues,
    PolymerLinkedResidue,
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
