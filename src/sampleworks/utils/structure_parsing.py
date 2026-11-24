"""Put HETATM residues in the chains atomworks should see."""

from collections import defaultdict
from typing import cast, NamedTuple

import numpy as np
from atomworks.constants import AA_LIKE_CHEM_TYPES, WATER_LIKE_CCDS
from atomworks.io.utils.ccd import get_chem_comp_type
from atomworks.io.utils.chain import create_chain_id_generator
from biotite.structure import (
    AtomArray,
    AtomArrayStack,
    BondList,
    CellList,
    connect_via_distances,
    get_molecule_indices,
    get_residue_positions,
    get_residue_starts,
)
from jaxtyping import Int


# Angstrom; above every bond length in biotite's covalent distance table.
COVALENT_SEARCH_RADIUS = 2.5


class PolymerLinkedResidue(NamedTuple):
    """A HETATM residue that is peptide-bonded into a polymer chain.

    Attributes
    ----------
    residue_start : int
        Index of the residue's first atom.
    polymer_chain_id : str
        Chain of the polymer the residue is bonded into.
    """

    residue_start: int
    polymer_chain_id: str


def _distance_linked_atom_pairs(
    atom_array: AtomArray, residue_index: Int[np.ndarray, " atoms"]
) -> Int[np.ndarray, "pairs 2"]:
    """Return atom pairs across two residues, one of them HETATM, in covalent distance.

    Each nearby residue pair is merged into one residue and handed to biotite's
    ``connect_via_distances``, whose element-pair ranges only apply within a residue.

    Parameters
    ----------
    atom_array : AtomArray
        Atoms with a ``hetero`` annotation.
    residue_index : np.ndarray
        Residue ordinal of each atom.

    Returns
    -------
    np.ndarray
        Atom index pairs, one row per link.
    """
    hetero_atoms = np.flatnonzero(atom_array.hetero)
    if len(hetero_atoms) == 0:
        return np.empty((0, 2), dtype=np.int64)
    cell_list = CellList(atom_array, cell_size=COVALENT_SEARCH_RADIUS)
    neighbours = cell_list.get_atoms(atom_array.coord[hetero_atoms], radius=COVALENT_SEARCH_RADIUS)
    query_atoms = np.repeat(hetero_atoms, neighbours.shape[1])
    neighbours = neighbours.ravel()
    is_neighbour = neighbours >= 0  # get_atoms pads each row with -1
    residue_pairs = np.sort(
        residue_index[np.stack([query_atoms[is_neighbour], neighbours[is_neighbour]], axis=1)],
        axis=1,
    )
    residue_pairs = np.unique(residue_pairs[residue_pairs[:, 0] != residue_pairs[:, 1]], axis=0)

    links = [np.empty((0, 2), dtype=np.int64)]
    for residue_pair in residue_pairs:
        pair_atom_indices = np.flatnonzero(np.isin(residue_index, residue_pair))
        merged = atom_array[pair_atom_indices]
        for annotation in ("chain_id", "res_id", "ins_code", "res_name"):
            merged.get_annotation(annotation)[:] = merged.get_annotation(annotation)[0]
        bonds = pair_atom_indices[connect_via_distances(merged).as_array()[:, :2]]
        links.append(bonds[residue_index[bonds[:, 0]] != residue_index[bonds[:, 1]]])
    return np.concatenate(links)


def _linked_atom_pairs(atom_array: AtomArray) -> Int[np.ndarray, "pairs 2"]:
    """Return the atom pairs covalently linked across two residues.

    A pair is linked when the ``BondList`` bonds it or, as a fallback for files that
    omit inter-residue bonds (no ``struct_conn``), when it involves a HETATM residue
    and biotite's element-pair covalent distance ranges place it in bonding distance.

    Parameters
    ----------
    atom_array : AtomArray
        Atoms with a ``hetero`` annotation, with or without a ``BondList``.

    Returns
    -------
    np.ndarray
        Atom index pairs, one row per link; a link may appear twice.
    """
    residue_index = get_residue_positions(atom_array, np.arange(atom_array.array_length()))
    pairs = _distance_linked_atom_pairs(atom_array, residue_index)
    if atom_array.bonds is not None:
        pairs = np.concatenate([atom_array.bonds.as_array()[:, :2], pairs])
    return pairs[residue_index[pairs[:, 0]] != residue_index[pairs[:, 1]]]


def find_polymer_linked_hetero_residues(atom_array: AtomArray) -> list[PolymerLinkedResidue]:
    """Find HETATM amino acids that are peptide-bonded into a polymer chain.

    A file can leave a modified amino acid such as selenomethionine (MSE) outside its
    protein chain, and atomworks' PDB parser moves every HETATM residue there. A residue
    qualifies when its CCD type is amino-acid-like and its backbone ``C`` or ``N`` is
    linked (see :func:`_linked_atom_pairs`) to the ``N`` or ``C`` of a non-HETATM
    residue, or of another qualifying residue.

    shortcut: modified nucleotides (O3'-P links) are not detected; add them when one shows up.

    Parameters
    ----------
    atom_array : AtomArray
        Atoms with a ``hetero`` annotation.

    Returns
    -------
    list[PolymerLinkedResidue]
        Qualifying residues in atom order.
    """
    hetero = np.asarray(atom_array.hetero)
    atom_names = np.asarray(atom_array.atom_name)
    chain_ids = np.asarray(atom_array.chain_id)
    residue_starts = get_residue_starts(atom_array)
    residue_index = get_residue_positions(atom_array, np.arange(atom_array.array_length()))
    residue_is_hetero = hetero[residue_starts]
    residue_names = np.asarray(atom_array.res_name)[residue_starts]
    is_candidate = residue_is_hetero & np.array(
        [get_chem_comp_type(name) in AA_LIKE_CHEM_TYPES for name in residue_names], dtype=bool
    )

    pairs = _linked_atom_pairs(atom_array)
    pair_names = atom_names[pairs]
    pairs = pairs[
        ((pair_names[:, 0] == "C") & (pair_names[:, 1] == "N"))
        | ((pair_names[:, 0] == "N") & (pair_names[:, 1] == "C"))
    ]
    residue_pairs = residue_index[pairs]
    residue_pairs = np.concatenate([residue_pairs, residue_pairs[:, ::-1]])
    partner_atoms = np.concatenate([pairs[:, 1], pairs[:, 0]])

    polymer_chain_of: dict[int, str] = {}
    found_new = True
    while found_new:
        found_new = False
        for (residue, partner), partner_atom in zip(residue_pairs, partner_atoms):
            if not is_candidate[residue] or residue in polymer_chain_of:
                continue
            if not residue_is_hetero[partner]:
                polymer_chain_of[residue] = str(chain_ids[partner_atom])
            elif partner in polymer_chain_of:
                polymer_chain_of[residue] = polymer_chain_of[partner]
            else:
                continue
            found_new = True
    return [
        PolymerLinkedResidue(int(residue_starts[residue]), chain_id)
        for residue, chain_id in sorted(polymer_chain_of.items())
    ]


class HeteroChainSplit(NamedTuple):
    """Atoms after :func:`split_hetero_chain_molecules`.

    Attributes
    ----------
    atoms : AtomArray | AtomArrayStack
        Copy of the input with HETATM molecules on their own chains.
    split_chain_ids : list[str]
        Input all-HETATM chains that held more than one molecule.
    """

    atoms: AtomArray | AtomArrayStack
    split_chain_ids: list[str]


def _hetero_molecules(
    atom_array: AtomArray, residue_index: Int[np.ndarray, " atoms"]
) -> list[Int[np.ndarray, " residues"]]:
    """Group a structure's non-water HETATM residues into covalently linked molecules.

    Parameters
    ----------
    atom_array : AtomArray
        Atoms with a ``hetero`` annotation.
    residue_index : np.ndarray
        Residue ordinal of each atom.

    Returns
    -------
    list[np.ndarray]
        Residue ordinals of each molecule; a molecule never spans two chains.
    """
    residue_starts = get_residue_starts(atom_array)
    is_ligand_residue = np.asarray(atom_array.hetero)[residue_starts] & ~np.isin(
        np.asarray(atom_array.res_name)[residue_starts], WATER_LIKE_CCDS
    )
    residue_chain_ids = np.asarray(atom_array.chain_id)[residue_starts]
    residue_pairs = residue_index[_linked_atom_pairs(atom_array)]
    residue_pairs = residue_pairs[
        is_ligand_residue[residue_pairs].all(axis=1)
        & (residue_chain_ids[residue_pairs[:, 0]] == residue_chain_ids[residue_pairs[:, 1]])
    ]
    residue_graph = BondList(len(residue_starts), residue_pairs)
    return [
        molecule
        for molecule in get_molecule_indices(residue_graph)
        if is_ligand_residue[molecule[0]]
    ]


def split_hetero_chain_molecules(atoms: AtomArray | AtomArrayStack) -> HeteroChainSplit:
    """Give each covalently linked HETATM molecule its own chain.

    Atomworks reads an all-HETATM chain as one ligand, so ions and ligands a file puts
    under a shared chain ID become a single multi-residue ligand. Molecules are found
    from the ``BondList``, with the distance fallback of :func:`_linked_atom_pairs`. The
    first molecule keeps the chain ID, and waters stay with it; chains that hold polymer
    residues are left alone.

    Parameters
    ----------
    atoms : AtomArray | AtomArrayStack
        Atoms with a ``hetero`` annotation; links are read from the first model.

    Returns
    -------
    HeteroChainSplit
        The relabelled copy and the chains that were split.
    """
    first_model = atoms if isinstance(atoms, AtomArray) else cast(AtomArray, atoms[0])
    chain_ids = np.asarray(first_model.chain_id)
    hetero_chain_ids = set(chain_ids.tolist()) - set(chain_ids[~np.asarray(first_model.hetero)])
    residue_index = get_residue_positions(first_model, np.arange(first_model.array_length()))
    new_chain_ids = create_chain_id_generator(unavailable_chain_ids=np.unique(chain_ids).tolist())
    updated_chain_ids = chain_ids.astype(object)

    molecules_by_chain: dict[str, list[np.ndarray]] = defaultdict(list)
    for molecule in _hetero_molecules(first_model, residue_index):
        chain_id = str(chain_ids[residue_index == molecule[0]][0])
        if chain_id in hetero_chain_ids:
            molecules_by_chain[chain_id].append(molecule)
    for molecules in molecules_by_chain.values():
        for molecule in molecules[1:]:
            updated_chain_ids[np.isin(residue_index, molecule)] = next(new_chain_ids)

    split = atoms.copy()
    split.set_annotation("chain_id", updated_chain_ids.astype(str))
    split_chain_ids = [chain_id for chain_id, found in molecules_by_chain.items() if len(found) > 1]
    return HeteroChainSplit(split, split_chain_ids)
