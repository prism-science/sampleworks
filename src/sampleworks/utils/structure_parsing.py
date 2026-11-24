"""Parse structure files with atomworks, with HETATM residues in the chains they belong to."""

import io
from collections import defaultdict
from pathlib import Path
from typing import Any, cast, NamedTuple

import numpy as np
from atomworks import parse
from atomworks.constants import AA_LIKE_CHEM_TYPES, WATER_LIKE_CCDS
from atomworks.io.parser import parse_atom_array
from atomworks.io.transforms.atom_array import ensure_atom_array_stack
from atomworks.io.transforms.categories import get_metadata_from_category
from atomworks.io.utils.ccd import get_chem_comp_type
from atomworks.io.utils.chain import create_chain_id_generator
from atomworks.io.utils.io_utils import infer_pdb_file_type, load_any, read_any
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
from biotite.structure.io.pdbx import CIFFile
from jaxtyping import Int
from loguru import logger

from sampleworks.utils.deposit_ids import annotate_deposit_ids, Deposit, set_deposited_structure


# atomworks parser options used by parse_structure.
PARSE_OPTIONS: dict[str, Any] = {
    "hydrogen_policy": "remove",
    "add_missing_atoms": False,
    "add_bond_types_from_struct_conn": ["covale", "disulf"],
    "ccd_mirror_path": None,
}
# atom_site columns atomworks' own parser loads from each file type.
CIF_EXTRA_FIELDS = ["label_entity_id", "auth_seq_id", "atom_id", "b_factor", "occupancy", "charge"]
PDB_EXTRA_FIELDS = ["b_factor", "occupancy", "charge", "atom_id"]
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


class RegroupedChains(NamedTuple):
    """Atoms after :func:`regroup_hetero_chains`.

    Attributes
    ----------
    atoms : AtomArray | AtomArrayStack
        Regrouped copy of the input.
    moved_residues : list[tuple[str, str, int]]
        ``(chain_id, res_name, res_id)`` of each HETATM residue moved into a polymer
        chain, as it was labelled in the input.
    split_chain_ids : list[str]
        Input chains whose HETATM residues were split into several chains.
    """

    atoms: AtomArray | AtomArrayStack
    moved_residues: list[tuple[str, str, int]]
    split_chain_ids: list[str]

    @property
    def changed(self) -> bool:
        """Whether atomworks would have grouped any residue differently."""
        return bool(self.moved_residues or self.split_chain_ids)


def _order_with_sorted_chains(
    chain_ids: np.ndarray, res_ids: np.ndarray, sorted_chain_ids: set[str]
) -> np.ndarray:
    """Atom order that makes every chain contiguous and sorts some by residue number.

    Parameters
    ----------
    chain_ids : np.ndarray
        Chain ID of each atom.
    res_ids : np.ndarray
        Residue number of each atom.
    sorted_chain_ids : set[str]
        Chains to sort by residue number; others keep their atom order.

    Returns
    -------
    np.ndarray
        Permutation keeping chains in order of first appearance. The sort is stable, so
        insertion-code residues and the atoms within a residue keep their order.
    """
    chain_rank = {chain_id: rank for rank, chain_id in enumerate(dict.fromkeys(chain_ids.tolist()))}
    atom_chain_rank = np.array([chain_rank[chain_id] for chain_id in chain_ids])
    is_sorted_chain = np.isin(chain_ids, list(sorted_chain_ids))
    within_chain = np.where(is_sorted_chain, res_ids, np.arange(len(chain_ids)))
    return np.lexsort((within_chain, atom_chain_rank))


def regroup_hetero_chains(atoms: AtomArray | AtomArrayStack) -> RegroupedChains:
    """Put HETATM residues in the chains atomworks should see, before it parses them.

    HETATM amino acids peptide-bonded into the polymer of another chain (see
    :func:`find_polymer_linked_hetero_residues`) join that chain as ordinary residues,
    placed by residue number, then each remaining all-HETATM chain is split into one
    chain per molecule (see :func:`split_hetero_chain_molecules`). When anything
    changed, ``label_entity_id`` is dropped so atomworks re-derives entities rather than
    trusting the file's.

    Parameters
    ----------
    atoms : AtomArray | AtomArrayStack
        Atoms with a ``hetero`` annotation; links are read from the first model.

    Returns
    -------
    RegroupedChains
        The regrouped copy and what was changed.
    """
    first_model = atoms if isinstance(atoms, AtomArray) else cast(AtomArray, atoms[0])
    residue_index = get_residue_positions(first_model, np.arange(first_model.array_length()))
    regrouped = atoms.copy()
    moved_residues = []
    chains_gaining_residues: set[str] = set()
    for linked in find_polymer_linked_hetero_residues(first_model):
        start = linked.residue_start
        if first_model.chain_id[start] == linked.polymer_chain_id:
            continue  # already in its polymer chain
        moved_residues.append(
            (
                str(first_model.chain_id[start]),
                str(first_model.res_name[start]),
                int(first_model.res_id[start]),
            )
        )
        chains_gaining_residues.add(linked.polymer_chain_id)
        in_residue = residue_index == residue_index[start]
        regrouped.chain_id[in_residue] = linked.polymer_chain_id
        regrouped.hetero[in_residue] = False

    split = split_hetero_chain_molecules(regrouped)
    regrouped = split.atoms
    if chains_gaining_residues:
        order = _order_with_sorted_chains(
            np.asarray(regrouped.chain_id), np.asarray(regrouped.res_id), chains_gaining_residues
        )
        regrouped = regrouped[order] if isinstance(regrouped, AtomArray) else regrouped[:, order]
    result = RegroupedChains(regrouped, moved_residues, split.split_chain_ids)
    if result.changed and "label_entity_id" in regrouped.get_annotation_categories():
        regrouped.del_annotation("label_entity_id")
    return result


def _load_for_regrouping(path: Path, extra_fields: list[str] | None) -> AtomArrayStack:
    """Load a structure file with the annotations and bonds atomworks' parser reads.

    Parameters
    ----------
    path : Path
        PDB or mmCIF file.
    extra_fields : list[str] | None
        Additional mmCIF ``atom_site`` columns; PDB files have none to add.

    Returns
    -------
    AtomArrayStack
        All models, with chains as atomworks builds them: in a PDB file each chain's
        HETATM residues move to one new chain, as atomworks' PDB parser does before it
        types chains. mmCIF residues are numbered by ``auth_seq_id``, because a
        non-polymer's ``label_seq_id`` is blank and cannot place it within a chain, and
        carry an ``auth_asym_id`` annotation.
    """
    is_pdb = infer_pdb_file_type(path) == "pdb"
    cif_fields = [*CIF_EXTRA_FIELDS, "auth_asym_id", *(extra_fields or [])]
    fields = PDB_EXTRA_FIELDS if is_pdb else list(dict.fromkeys(cif_fields))
    atoms = ensure_atom_array_stack(load_any(path, extra_fields=fields, altloc="first"))
    if not is_pdb:
        atoms.res_id = np.asarray(atoms.auth_seq_id).astype(np.asarray(atoms.res_id).dtype)
        return atoms

    # Mirrors atomworks' _parse_from_pdb; drop once atomworks keeps HETATM molecules apart.
    chain_ids = np.asarray(atoms.chain_id).copy()
    hetero = np.asarray(atoms.hetero)
    new_chain_ids = create_chain_id_generator(unavailable_chain_ids=np.unique(chain_ids).tolist())
    for chain_id in np.unique(chain_ids):
        in_chain = chain_ids == chain_id
        if hetero[in_chain].any() and not hetero[in_chain].all():
            atoms.chain_id[in_chain & hetero] = next(new_chain_ids)
    return atoms


def _deposit_in(path: Path) -> Deposit | None:
    """Read the deposited chain, entity and sequence categories of an mmCIF file.

    Parameters
    ----------
    path : Path
        PDB or mmCIF file.

    Returns
    -------
    Deposit | None
        The deposit, or None for a PDB file or an mmCIF without ``entity_poly_seq`` and
        ``pdbx_poly_seq_scheme``, which has no deposited sequence to keep.
    """
    if infer_pdb_file_type(path) == "pdb":
        return None
    try:
        return Deposit.from_cif(cast(CIFFile, read_any(path)))
    except ValueError:  # raised when the polymer categories are missing
        return None


def _parse_with_deposit(
    atoms: AtomArrayStack, deposit: Deposit, path: Path, extra_fields: list[str] | None
) -> dict[str, Any]:
    """Write regrouped atoms with their deposited ids and categories, then parse that.

    Residues are placed in the deposit by their author ids, so atomworks reads label chains,
    label numbering and the deposited sequences, as it does for a well-formed file.

    Parameters
    ----------
    atoms : AtomArrayStack
        Regrouped atoms from :func:`_load_for_regrouping`, numbered by author numbering.
    deposit : Deposit
        Deposited categories of the file the atoms came from.
    path : Path
        The file, for its metadata fallback ID.
    extra_fields : list[str] | None
        ``atom_site`` columns to load as annotations, as for :func:`parse_structure`.

    Returns
    -------
    dict[str, Any]
        Parsed atomworks structure, with the file's metadata.

    Raises
    ------
    ValueError
        If a residue cannot be placed in the deposit.
    """
    by_author = atoms.copy()
    by_author.set_annotation("chain_id", np.asarray(atoms.auth_asym_id))
    rebuilt = CIFFile()
    set_deposited_structure(rebuilt, annotate_deposit_ids(by_author, deposit), deposit)
    buffer = io.StringIO()
    rebuilt.write(buffer)
    buffer.seek(0)
    structure = parse(buffer, file_type="cif", **PARSE_OPTIONS, extra_fields=extra_fields)
    structure["metadata"].update(get_metadata_from_category(deposit.block, fallback_id=path.stem))
    return structure


def parse_structure(path: str | Path, extra_fields: list[str] | None = None) -> dict[str, Any]:
    """Parse a structure with the options used by Sampleworks production kwargs in
    guidance.

    HETATM residues are first regrouped as :func:`regroup_hetero_chains` describes. If
    that changes anything, an mmCIF with deposited sequence categories is rewritten with
    its deposited ids and categories and parsed again, so its chains, label numbering and
    sequences are those of the deposit; other files are parsed from the regrouped atoms
    and keep author numbering.

    Parameters
    ----------
    path : str | Path
        Path to a PDB or mmCIF structure file.
    extra_fields : list[str] | None
        ``atom_site`` columns to load as annotations on top of atomworks' defaults
        (which already include ``auth_seq_id``), e.g. ``["auth_asym_id"]``.

    Returns
    -------
    dict[str, Any]
        Parsed Atomworks structure and metadata, including ``"asym_unit"`` and
        ``"chain_info"``.

    Raises
    ------
    ValueError
        If regrouping changed an mmCIF whose residues cannot be placed in its deposit.
    """
    path = Path(path)
    regrouped = regroup_hetero_chains(_load_for_regrouping(path, extra_fields))
    if not regrouped.changed:
        return parse(path, **PARSE_OPTIONS, extra_fields=extra_fields)

    logger.warning(
        f"{path.name}: atomworks would misgroup HETATM residues; moved "
        f"{regrouped.moved_residues} (chain, residue name, residue number) into their "
        f"polymer chains and split the HETATM molecules of chains {regrouped.split_chain_ids} "
        f"into separate chains."
    )
    atoms = ensure_atom_array_stack(regrouped.atoms)
    deposit = _deposit_in(path)
    if deposit is not None:
        return _parse_with_deposit(atoms, deposit, path, extra_fields)
    structure = parse_atom_array(atoms, **PARSE_OPTIONS)
    structure["metadata"]["id"] = path.stem.lower()
    return structure
