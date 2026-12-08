"""Write model outputs with the chain, residue, and entity ids of the PDB entry they came from.

Model wrappers often renumber residues, build residues the input lacks, and drop entity
metadata, so an output written as-is cannot be compared residue by residue with the deposited
mmCIF (the entry as deposited in the PDB). This module finds each residue in the deposited
mmCIF and writes the output with the deposited author ids (``auth_asym_id``, ``auth_seq_id``,
``pdbx_PDB_ins_code``), the label ids (``label_asym_id``, ``label_seq_id``,
``label_entity_id``, the PDB numbering of chains, sequence positions and entities), and the
categories that describe its chains, entities and ligands.
"""

from collections import Counter
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Self, TypeVar

import numpy as np
from atomworks.constants import STANDARD_AA
from atomworks.io.transforms.categories import category_to_dict
from atomworks.io.utils.chain import create_chain_id_generator
from biotite.sequence import ProteinSequence
from biotite.structure import (
    AtomArray,
    AtomArrayStack,
    CellList,
    get_residue_positions,
    get_residue_starts,
    spread_residue_wise,
)
from biotite.structure.info import get_from_ccd
from biotite.structure.io.pdbx import set_structure
from biotite.structure.io.pdbx.cif import CIFBlock, CIFCategory, CIFFile
from loguru import logger

from sampleworks.utils.atom_array_utils import closest_canonical_amino_acid
from sampleworks.utils.atom_reconciler import chain_residues
from sampleworks.utils.cif_utils import add_category_to_cif
from sampleworks.utils.sequence import align_to_sequence


_Structure = TypeVar("_Structure", AtomArray, AtomArrayStack)

# mmCIF category names, spelled once: a mistyped key would silently skip a category instead of
# raising.
_ATOM_SITE = "atom_site"
_ENTITY = "entity"
_ENTITY_POLY = "entity_poly"
_ENTITY_POLY_SEQ = "entity_poly_seq"
_STRUCT_ASYM = "struct_asym"
_PDBX_POLY_SEQ_SCHEME = "pdbx_poly_seq_scheme"
_CHEM_COMP = "chem_comp"
_STRUCT_CONN = "struct_conn"
_PDBX_NONPOLY_SCHEME = "pdbx_nonpoly_scheme"
# The dictionary's value for an item that does not apply, e.g. label_seq_id of a ligand atom.
_INAPPLICABLE = "."
# entity_poly_seq.hetero marks positions with more than one monomer; absent, it defaults to no.
_HETERO = "hetero"
_HETERO_YES = "y"
_HETERO_NO = "n"
_WATER = "HOH"

# Atom pairs that link consecutive polymer residues: peptide C-N and nucleic acid O3'-P.
_BACKBONE_LINKS = (("C", "N"), ("O3'", "P"))
# Bond length range in angstroms, as in biotite's check_backbone_continuity.
_MIN_BOND_LENGTH = 1.2
_MAX_BOND_LENGTH = 1.8

_POLYMER_ENTITY_CATEGORIES = (
    _ENTITY,
    _ENTITY_POLY,
    _ENTITY_POLY_SEQ,
    _STRUCT_ASYM,
    _PDBX_POLY_SEQ_SCHEME,
)


def _canonical_monomer(name: str) -> str:
    """Return the canonical name used for conservative sequence matching.

    Parameters
    ----------
    name : str
        Three-letter monomer name.

    Returns
    -------
    str
        Canonical parent amino acid (e.g. ``MSE -> MET``, ``CSO -> CYS``), or ``name`` itself
        when it is not an amino acid.
    """
    return closest_canonical_amino_acid(name) or name


def _rows_where(category: CIFCategory, column_name: str, values: set[str]) -> dict[str, list[str]]:
    """Select category rows whose key column is one of ``values``, keeping their order.

    Parameters
    ----------
    category : CIFCategory
        Source CIF category.
    column_name : str
        Name of the column used to select rows.
    values : set[str]
        Values to keep.

    Returns
    -------
    dict[str, list[str]]
        Selected rows represented as column lists.
    """
    mask = np.isin(category[column_name].as_array(str), list(values))
    return {name: list(np.asarray(category[name].as_array(str))[mask]) for name in category}


def _blank_to_empty(values: np.ndarray) -> np.ndarray:
    """Map CIF null markers (``.``/``?``) to empty strings so insertion codes compare equal."""
    return np.where(np.isin(values, [".", "?"]), "", values)


class DepositMismatchError(ValueError):
    """Raised when a structure does not fit the deposited mmCIF."""


_Label = tuple[str, str, str]  # deposited (label_asym_id, label_seq_id, label_entity_id)

# Deposited label ids of each atom; the deposit_ prefix keeps them apart from label_*
# annotations that readers load from an input file.
DEPOSIT_LABEL_ANNOTATIONS = (
    "deposit_label_asym_id",
    "deposit_label_seq_id",
    "deposit_label_entity_id",
)
# Row of pdbx_nonpoly_scheme matched to each atom; -1 when no deposited ligand or water matches.
_DEPOSIT_NONPOLY_ROW = "deposit_nonpoly_row"


@dataclass(frozen=True)
class _PolySeqSchemePosition:
    """One deposited polymer position: the ``pdbx_poly_seq_scheme`` row(s) of one residue.

    Fields are named after the ``pdbx_poly_seq_scheme`` columns. A residue at this position
    takes ``asym_id``, ``seq_id`` and ``entity_id`` as its ``label_asym_id``, ``label_seq_id``
    and ``label_entity_id``, and ``pdb_strand_id``, ``pdb_seq_num`` and ``pdb_ins_code`` as its
    ``auth_asym_id``, ``auth_seq_id`` and ``pdbx_PDB_ins_code``.

    Attributes
    ----------
    asym_id, entity_id : str
        Label chain and entity.
    seq_id : str
        Position in the ``entity_poly_seq`` of the entity (its ``num``), counting from 1. Label
        numbering has no insertion codes; only author numbering does.
    pdb_strand_id, pdb_seq_num, pdb_ins_code : str
        Author chain, residue number and insertion code (``""`` when absent).
    monomers : frozenset[str]
        Canonical names of the monomers allowed here. A microheterogeneity site (e.g.
        CYS/CSO) has one scheme row per monomer, all merged into this position.
    """

    asym_id: str
    seq_id: str
    entity_id: str
    pdb_strand_id: str
    pdb_seq_num: str
    pdb_ins_code: str
    monomers: frozenset[str]

    @property
    def label(self) -> _Label:
        """``(label_asym_id, label_seq_id, label_entity_id)`` of the position."""
        return (self.asym_id, self.seq_id, self.entity_id)

    @property
    def author_key(self) -> tuple[str, str, str]:
        """``(auth_asym_id, auth_seq_id, pdbx_PDB_ins_code)`` of the position."""
        return (self.pdb_strand_id, self.pdb_seq_num, self.pdb_ins_code)

    def with_monomer(self, name: str) -> Self:
        """Return a copy that also allows monomer ``name``.

        Parameters
        ----------
        name : str
            Monomer name; it is stored canonicalized (``MSE -> MET``).

        Returns
        -------
        Self
            The position with ``name`` added to ``monomers``.
        """
        return replace(self, monomers=self.monomers | {_canonical_monomer(name)})


def _scheme_positions(block: CIFBlock) -> tuple[_PolySeqSchemePosition, ...]:
    """List every polymer position in the deposited ``pdbx_poly_seq_scheme``, in row order.

    Positions the deposited model leaves unobserved are included.

    Parameters
    ----------
    block : CIFBlock
        Block of the deposited mmCIF, with ``pdbx_poly_seq_scheme``.

    Returns
    -------
    tuple[_PolySeqSchemePosition, ...]
        One entry per ``(asym_id, seq_id)``; microheterogeneity rows merge into ``monomers``.
    """
    scheme = category_to_dict(block, _PDBX_POLY_SEQ_SCHEME)
    positions: dict[tuple[str, str], _PolySeqSchemePosition] = {}
    for asym, seq, entity, strand, number, ins_code, monomer in zip(
        scheme["asym_id"],
        scheme["seq_id"],
        scheme["entity_id"],
        scheme["pdb_strand_id"],
        scheme["pdb_seq_num"],
        _blank_to_empty(scheme["pdb_ins_code"]),
        scheme["mon_id"],
        strict=True,
    ):
        position = positions.get((asym, seq)) or _PolySeqSchemePosition(
            asym, seq, entity, strand, number, ins_code, frozenset()
        )
        positions[(asym, seq)] = position.with_monomer(monomer)
    return tuple(positions.values())


def _fit_chain_to_sequence(
    positions: tuple[_PolySeqSchemePosition, ...], names: list[str]
) -> np.ndarray:
    """Find where each deposited position of one chain lies in a longer sequence.

    The deposited author numbers place the gaps (``align_to_sequence``).

    Parameters
    ----------
    positions : tuple[_PolySeqSchemePosition, ...]
        Deposited positions of the chain, in scheme order.
    names : list[str]
        Full sequence as residue names.

    Returns
    -------
    np.ndarray
        0-based index in ``names`` of each position, increasing, shape ``(len(positions),)``.

    Raises
    ------
    DepositMismatchError
        If a position matches no residue of the sequence, or the chain fits in several
        equally good ways.
    """
    indices, ambiguous_at = align_to_sequence(
        [position.monomers for position in positions],
        names,
        np.array([int(position.pdb_seq_num) for position in positions]),
        np.array([position.pdb_ins_code for position in positions]),
    )
    asym_id = positions[0].asym_id
    if np.any(indices < 0):
        raise DepositMismatchError(f"Deposited chain {asym_id} does not fit the full sequence")
    if ambiguous_at is not None:
        raise DepositMismatchError(
            f"Deposited chain {asym_id} fits the full sequence in several ways around "
            f"position {ambiguous_at + 1}"
        )
    return indices


def _added_scheme_rows(
    positions: tuple[_PolySeqSchemePosition, ...],
    indices: np.ndarray,
    names: list[str],
    taken: set[tuple[str, str, str]],
) -> list[dict[str, str]]:
    """Build ``pdbx_poly_seq_scheme`` rows for the residues a deposited chain does not list.

    An added residue takes the author number counted from the deposited residue before it,
    or from the first deposited residue when none precedes it. So residues inside a loop that
    the author numbering skips take the skipped numbers.

    Parameters
    ----------
    positions : tuple[_PolySeqSchemePosition, ...]
        Deposited positions of the chain, in scheme order.
    indices : np.ndarray
        0-based index of each position in the full sequence (``_fit_chain_to_sequence``).
    names : list[str]
        Full sequence as residue names.
    taken : set[tuple[str, str, str]]
        Author chain, number and insertion code of each polymer residue, ligand and water.
        Updated in place so later chains cannot reuse newly assigned numbers.

    Returns
    -------
    list[dict[str, str]]
        One row per sequence index that no position has, as column -> value.

    Raises
    ------
    DepositMismatchError
        If an added residue would take the author number of another residue of the chain.
    """
    first = positions[0]
    rows = []
    for index in sorted(set(range(len(names))) - set(indices.tolist())):
        anchor = max(np.searchsorted(indices, index) - 1, 0)
        author_number = int(positions[anchor].pdb_seq_num)  # pdb_seq_num is a str in the CIF
        number = str(author_number + index - indices[anchor])
        author_key = (first.pdb_strand_id, number, "")
        if author_key in taken:
            raise DepositMismatchError(
                f"Deposited chain {first.asym_id} has no free author number for {names[index]} "
                f"at sequence position {index + 1}"
            )
        taken.add(author_key)
        rows.append(
            {
                "asym_id": first.asym_id,
                "entity_id": first.entity_id,
                "seq_id": str(index + 1),
                "ndb_seq_num": str(index + 1),
                "mon_id": names[index],
                "pdb_strand_id": first.pdb_strand_id,
                "pdb_seq_num": number,
                "pdb_ins_code": ".",  # No insertion code for an added residue.
                _HETERO: _HETERO_NO,
            }
        )
    return rows


def _resequenced_rows(
    columns: dict[str, list[str]],
    id_column: str,
    group_id: str,
    number_column: str,
    new_number: dict[str, str],
    added_rows: list[dict[str, str]],
) -> dict[str, list[str]]:
    """Renumber the rows of one chain or entity and add rows to it, in sequence order.

    Parameters
    ----------
    columns : dict[str, list[str]]
        Each column of an mmCIF contains one string per category row.
    id_column : str
        ``asym_id`` in ``pdbx_poly_seq_scheme`` or ``entity_id`` in ``entity_poly_seq``.
    group_id : str
        Chain or entity to extend. Rows need not be contiguous.
    number_column : str
        ``seq_id`` in the chain scheme or ``num`` in the entity sequence.
    new_number : dict[str, str]
        Old sequence number -> new sequence number.
    added_rows : list[dict[str, str]]
        Rows to add, as column -> value. Columns the category lacks are dropped, and columns a
        row lacks are ``?``.

    Returns
    -------
    dict[str, list[str]]
        The columns, with the group's rows where its first row was.
    """
    first = columns[id_column].index(group_id)
    selected_rows = []  # these are rows in the CIF that belong to the chain or entity
    other_rows = []
    for values in zip(*columns.values(), strict=True):
        row = dict(zip(columns, values, strict=True))
        if row[id_column] != group_id:
            other_rows.append(row)
            continue
        row[number_column] = new_number[row[number_column]]
        if number_column == "seq_id" and "ndb_seq_num" in row:
            row["ndb_seq_num"] = row["seq_id"]
        selected_rows.append(row)

    for added in added_rows:
        # ? is the default value for missing fields in the CIF
        selected_rows.append({name: added.get(name, "?") for name in columns})
    # Stable sorting keeps alternative monomers at a position in deposited order.
    selected_rows.sort(key=lambda row: int(row[number_column]))
    output_rows = other_rows[:first] + selected_rows + other_rows[first:]
    return {name: [row[name] for row in output_rows] for name in columns}


@dataclass(frozen=True)
class Deposit:
    """A deposited mmCIF, read once and reused to label many output structures.

    Attributes
    ----------
    block : CIFBlock
        Data block of the deposited mmCIF; its chain, entity and ligand categories are copied
        into outputs.
    monomers : frozenset[str]
        Canonical names of the monomers listed in ``entity_poly_seq``, used to tell modified
        residues from ligands.
    scheme : tuple[_PolySeqSchemePosition, ...]
        Polymer positions from ``pdbx_poly_seq_scheme``, in row order (``_scheme_positions``).
    nonpoly : dict[str, Any]
        Columns of ``pdbx_nonpoly_scheme``, which lists the deposited ligands and waters; empty
        when the file has none.
    """

    block: CIFBlock
    monomers: frozenset[str]
    scheme: tuple[_PolySeqSchemePosition, ...]
    nonpoly: dict[str, Any]

    @cached_property
    def chain_positions(self) -> dict[str, tuple[_PolySeqSchemePosition, ...]]:
        """Map each deposited chain (``asym_id``) to its polymer positions in ``scheme`` order."""
        chains: dict[str, list[_PolySeqSchemePosition]] = {}
        for position in self.scheme:
            chains.setdefault(position.asym_id, []).append(position)
        return {asym_id: tuple(positions) for asym_id, positions in chains.items()}

    @classmethod
    def from_cif(cls, reference: CIFFile) -> Self:
        """Read a deposited mmCIF, checking that it has the polymer categories labeling needs.

        Parameters
        ----------
        reference : CIFFile
            Deposited mmCIF, e.g. as downloaded from RCSB.

        Returns
        -------
        Self
            The deposited mmCIF, ready to label outputs.

        Raises
        ------
        ValueError
            If the file has no block or several blocks, lacks ``entity``, ``entity_poly``,
            ``entity_poly_seq``, ``struct_asym`` or ``pdbx_poly_seq_scheme``, or gives an
            author residue number (``pdb_seq_num``) that is not an integer.
        """
        block = reference.block
        missing = [name for name in _POLYMER_ENTITY_CATEGORIES if name not in block]
        if missing:
            raise ValueError(f"Reference CIF lacks required categories: {missing}")
        for name in (_PDBX_POLY_SEQ_SCHEME, _PDBX_NONPOLY_SCHEME):
            numbers = block[name]["pdb_seq_num"].as_array(str) if name in block else []
            not_integers = sorted({str(n) for n in numbers if not n.lstrip("-").isdigit()})
            if not_integers:
                raise ValueError(
                    f"Reference CIF {name}.pdb_seq_num is not an integer, e.g. {not_integers[:3]}"
                )
        monomers = frozenset(
            _canonical_monomer(str(name))
            for name in block[_ENTITY_POLY_SEQ]["mon_id"].as_array(str)
        )
        return cls(
            block, monomers, _scheme_positions(block), category_to_dict(block, _PDBX_NONPOLY_SCHEME)
        )

    def with_sequences(self, sequences: dict[str, str]) -> Self:
        """Return the deposit with its protein sequences extended to the given full sequences.

        A refinement output (phenix.refine, PDB-REDO) lists only the modelled residues in
        ``entity_poly_seq`` and ``pdbx_poly_seq_scheme``, so it has no position for a residue
        that a model builds from the full sequence. For each chain given a sequence longer
        than its deposited one, the deposited residues are placed in that sequence by their
        author numbers (``_fit_chain_to_sequence``), rows are added for the rest
        (``_added_scheme_rows``), and the label sequence numbers are renumbered. Deposited
        residues keep their author ids. Every chain of the entity is extended.

        Parameters
        ----------
        sequences : dict[str, str]
            Label chain (``asym_id``) -> full one-letter sequence. Chains the deposit lacks,
            and sequences no longer than the deposited one, are ignored.

        Returns
        -------
        Self
            The extended deposit, or this deposit when no chain needs extending.

        Raises
        ------
        DepositMismatchError
            If chains of one entity are given different sequences, a deposited chain does not
            fit its sequence in exactly one way, chains of one entity fit it differently, or
            an added residue has no free author number.
        """
        chains = self.chain_positions
        entity_of = {asym_id: positions[0].entity_id for asym_id, positions in chains.items()}
        full_sequences: dict[str, str] = {}  # entity_id -> one-letter sequence
        for asym_id, sequence in sequences.items():
            if asym_id in chains and len(sequence) > len(chains[asym_id]):
                if full_sequences.setdefault(entity_of[asym_id], sequence) != sequence:
                    raise DepositMismatchError(
                        f"Chains of deposited entity {entity_of[asym_id]} are given different "
                        "sequences"
                    )
        if not full_sequences:
            return self

        taken = {position.author_key for position in self.scheme}
        if self.nonpoly:
            taken.update(
                zip(
                    self.nonpoly["pdb_strand_id"],
                    self.nonpoly["pdb_seq_num"],
                    _blank_to_empty(self.nonpoly["pdb_ins_code"]),
                    strict=True,
                )
            )
        # Share untouched categories; replace the three sequence categories with fresh columns.
        block = CIFBlock({name: self.block[name] for name in self.block})
        scheme, poly_seq, entity_poly = (
            {column: list(values) for column, values in category_to_dict(block, name).items()}
            for name in (_PDBX_POLY_SEQ_SCHEME, _ENTITY_POLY_SEQ, _ENTITY_POLY)
        )
        for entity_id, sequence in full_sequences.items():
            names = [ProteinSequence.convert_letter_1to3(letter) for letter in sequence]
            new_number: dict[str, str] = {}  # deposited seq_id -> seq_id in the full sequence
            for asym_id in (asym_id for asym_id in chains if entity_of[asym_id] == entity_id):
                indices = _fit_chain_to_sequence(chains[asym_id], names)
                chain_number = {
                    position.seq_id: str(index + 1)
                    for position, index in zip(chains[asym_id], indices, strict=True)
                }
                # Copies share entity_poly_seq numbering even when different atoms are observed.
                if new_number and chain_number != new_number:
                    raise DepositMismatchError(
                        f"Chains of deposited entity {entity_id} fit the full sequence differently"
                    )
                new_number = chain_number
                scheme = _resequenced_rows(
                    scheme,
                    "asym_id",
                    asym_id,
                    "seq_id",
                    new_number,
                    _added_scheme_rows(chains[asym_id], indices, names, taken),
                )
            # The one-letter sequence uses the first monomer; both tables retain all alternatives.
            deposited_name: dict[str, str] = {}
            for entity, number, name in zip(
                poly_seq["entity_id"], poly_seq["num"], poly_seq["mon_id"], strict=True
            ):
                if entity == entity_id:
                    if number not in new_number:
                        raise DepositMismatchError(
                            f"Entity {entity_id} lacks a chain position for residue {number}"
                        )
                    deposited_name.setdefault(new_number[number], name)
            numbers = [str(index + 1) for index in range(len(names))]
            poly_seq = _resequenced_rows(
                poly_seq,
                "entity_id",
                entity_id,
                "num",
                new_number,
                [
                    {"entity_id": entity_id, "num": number, "mon_id": name, _HETERO: _HETERO_NO}
                    for number, name in zip(numbers, names, strict=True)
                    if number not in deposited_name
                ],
            )
            # Non-standard monomers are spelled out in the one-letter code, e.g. "(MSE)".
            spelled = "".join(
                f"({deposited_name[number]})"
                if deposited_name.get(number, name) not in STANDARD_AA
                else letter
                for number, name, letter in zip(numbers, names, sequence, strict=True)
            )
            row = entity_poly["entity_id"].index(entity_id)
            for column, value in (
                ("pdbx_seq_one_letter_code", spelled),
                ("pdbx_seq_one_letter_code_can", sequence),
            ):
                if column in entity_poly:
                    entity_poly[column][row] = value
        block[_PDBX_POLY_SEQ_SCHEME] = CIFCategory(scheme)
        block[_ENTITY_POLY_SEQ] = CIFCategory(poly_seq)
        block[_ENTITY_POLY] = CIFCategory(entity_poly)
        monomers = frozenset(_canonical_monomer(name) for name in poly_seq["mon_id"])
        return replace(self, block=block, monomers=monomers, scheme=_scheme_positions(block))


def _residue_atoms(atom_array: AtomArray | AtomArrayStack) -> AtomArray | AtomArrayStack:
    """Return the first atom of each residue, whose annotations describe the residue.

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure to describe.

    Returns
    -------
    AtomArray | AtomArrayStack
        One atom per residue, in residue order.
    """
    return atom_array[..., get_residue_starts(atom_array)]


def _backbone_linked(atom_array: AtomArray | AtomArrayStack) -> np.ndarray:
    """Find the residues bonded to a given residue in the same chain through the backbone.

    A residue is linked when its ``C`` lies within bond length of the ``N`` of another
    residue in its chain, or its ``N`` within bond length of another residue's ``C`` (``O3'``
    and ``P`` for nucleic acids). Distances come from the first model, and atoms with
    non-finite coordinates are skipped.

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure to inspect.

    Returns
    -------
    np.ndarray
        Whether each residue is linked, shape ``(n_residues,)``.
    """
    frame = atom_array[0] if isinstance(atom_array, AtomArrayStack) else atom_array
    residue_of_atom = get_residue_positions(frame, np.arange(frame.array_length()))
    finite = np.isfinite(frame.coord).all(axis=-1)
    linked = np.zeros(len(get_residue_starts(frame)), dtype=bool)
    for head_name, tail_name in _BACKBONE_LINKS:
        heads = np.flatnonzero((frame.atom_name == head_name) & finite)
        tails = np.flatnonzero((frame.atom_name == tail_name) & finite)
        if heads.size == 0 or tails.size == 0:
            continue
        cell_list = CellList(frame.coord[tails], cell_size=_MAX_BOND_LENGTH)
        candidates = cell_list.get_atoms(frame.coord[heads], radius=_MAX_BOND_LENGTH)
        head_of_pair, tail_column = np.nonzero(candidates >= 0)  # -1 pads the candidate lists
        head = heads[head_of_pair]
        tail = tails[candidates[head_of_pair, tail_column]]
        distance = np.linalg.norm(frame.coord[head] - frame.coord[tail], axis=-1)
        bonded = (
            (distance >= _MIN_BOND_LENGTH)
            & (residue_of_atom[head] != residue_of_atom[tail])
            & (frame.chain_id[head] == frame.chain_id[tail])
        )
        linked[residue_of_atom[head[bonded]]] = True
        linked[residue_of_atom[tail[bonded]]] = True
    return linked


def _recorded_author_ids(
    residue_atoms: AtomArray | AtomArrayStack,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the author chain and residue number that the input file recorded per residue.

    Atomworks loads an mmCIF by label ids and keeps the author ids as the ``auth_asym_id``
    and ``auth_seq_id`` annotations. A PDB file, or a structure built in memory, has neither.

    Parameters
    ----------
    residue_atoms : AtomArray | AtomArrayStack
        One atom per residue (``_residue_atoms``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray] | None
        ``auth_asym_id`` and ``auth_seq_id`` as strings, each of shape ``(n_residues,)``, or
        ``None`` when either annotation is missing.
    """
    if not {"auth_asym_id", "auth_seq_id"} <= set(residue_atoms.get_annotation_categories()):
        return None
    return (
        np.asarray(residue_atoms.auth_asym_id).astype(str),
        np.asarray(residue_atoms.auth_seq_id).astype(str),
    )


def _polymer_residues(atom_array: AtomArray | AtomArrayStack, deposit: Deposit) -> np.ndarray:
    """Decide which residues of a structure belong to a polymer chain.

    A residue is polymer when it is written as ``ATOM``, or when it is a ``HETATM`` whose
    canonical name is listed in the deposited ``entity_poly_seq`` and that is bonded to its
    chain through the backbone (``_backbone_linked``) (e.g. like a modified residue such as MSE is).
    A free amino acid (a GLU ligand beside a chain containing GLU) has a listed name but no
    such bond, so it stays a ligand. A modified residue whose neighbors are both unobserved
    has no bond to test: we still link it to the chain when its ids name a position in the
    deposited sequence (``_positions_by_lookup``), but the sequence alignment does not link it.

    Only input structures are classified this way: model wrappers may write every residue as
    ``ATOM``, so model residues follow the input residues they were matched to
    (``place_in_deposit``).

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure to describe.
    deposit : Deposit
        Deposited mmCIF the residues will be placed in.

    Returns
    -------
    np.ndarray
        Whether each residue is polymer, shape ``(n_residues,)``.
    """
    residue_atoms = _residue_atoms(atom_array)
    listed = np.array(
        [_canonical_monomer(str(name)) in deposit.monomers for name in residue_atoms.res_name],
        dtype=bool,
    )
    return ~residue_atoms.hetero | (listed & _backbone_linked(atom_array))


def _positions_by_lookup(
    keys: list[tuple[str, ...]],
    lookup: dict[tuple[str, ...], _PolySeqSchemePosition],
    residue_atoms: AtomArray | AtomArrayStack,
    polymer: np.ndarray,
) -> list[_PolySeqSchemePosition | None]:
    """Place residues by looking up a key for each residue among the deposited positions.

    The key holds the author ids or the label ids of the residue
    (``_resolve_deposit_positions``).

    Parameters
    ----------
    keys : list[tuple[str, ...]]
        Lookup key of each residue.
    lookup : dict[tuple[str, ...], _PolySeqSchemePosition]
        Deposited positions, by the same kind of key.
    residue_atoms : AtomArray | AtomArrayStack
        One atom per residue that ``keys`` describe (``_residue_atoms``).
    polymer : np.ndarray
        Whether each residue is polymer (``_polymer_residues``), shape ``(n_residues,)``. A
        ``HETATM`` residues that match a deposited sequence position are considered polymer.

    Returns
    -------
    list[_PolySeqSchemePosition | None]
        Deposited position of each residue, ``None`` for ligands and waters.

    Raises
    ------
    DepositMismatchError
        If a polymer residue has no position or its name is not among the monomers of its
        sequence position, or no residue is placed.
    """
    sequenced = np.array(
        [
            key in lookup and _canonical_monomer(str(name)) in lookup[key].monomers
            for key, name in zip(keys, residue_atoms.res_name, strict=True)
        ],
        dtype=bool,
    )
    polymer = polymer | sequenced
    unmatched = {key for key, is_polymer in zip(keys, polymer) if is_polymer and key not in lookup}
    if unmatched:
        raise DepositMismatchError(
            f"{len(unmatched)} residue(s) have no deposited pdbx_poly_seq_scheme row, "
            f"e.g. {sorted(unmatched)[:3]}"
        )
    renamed = {
        (key, name)
        for key, name, is_polymer in zip(keys, residue_atoms.res_name, polymer)
        if is_polymer and _canonical_monomer(name) not in lookup[key].monomers
    }
    if renamed:
        raise DepositMismatchError(
            f"Residue names disagree with the deposit, e.g. {sorted(renamed)[:3]}"
        )
    positions = [lookup[key] if is_polymer else None for key, is_polymer in zip(keys, polymer)]
    if not any(positions):
        raise DepositMismatchError("Structure has no polymer residues")
    return positions


def _fit_deposited_chain(
    chain: str,
    observed: list[frozenset[str]],
    chain_positions: dict[str, tuple[_PolySeqSchemePosition, ...]],
) -> tuple[str, np.ndarray]:
    """Find the deposited chain that has this chain's name and contains its sequence.

    Parameters
    ----------
    chain : str
        Name of the chain in the structure.
    observed : list[frozenset[str]]
        Canonical monomer names of each of its residues, in order.
    chain_positions : dict[str, tuple[_PolySeqSchemePosition, ...]]
        Deposited positions of each chain (``Deposit.chain_positions``).

    Returns
    -------
    tuple[str, np.ndarray]
        ``asym_id`` of the deposited chain, and the index in that chain of each residue, shape
        ``(n_residues,)``.

    Raises
    ------
    DepositMismatchError
        If the chain fits no deposited chain of its name, fits several, or fits one in several
        equally good ways.
    """
    fits: dict[str, np.ndarray] = {}  # asym_id -> index in its chain of each residue
    ambiguous: dict[str, str] = {}  # asym_id -> deposited position we're unsure about
    for asym_id, deposited in chain_positions.items():
        # A chain name can be the label id of one deposited chain and the author id of
        # another, so both are tried.
        if chain not in (asym_id, deposited[0].pdb_strand_id):
            continue
        # Residue numbers may not follow the deposited numbering; align by name only.
        indices, ambiguous_at = align_to_sequence(
            observed, [position.monomers for position in deposited], None, None
        )
        if np.any(indices < 0):  # -1: no embedding in this chain
            continue
        if ambiguous_at is None:
            fits[asym_id] = indices
        else:
            ambiguous[asym_id] = deposited[ambiguous_at].seq_id
    # A chain fit ambiguously still contains the sequence, so it competes with a unique fit.
    candidates = sorted({*fits, *ambiguous})
    if not candidates:
        raise DepositMismatchError(
            f"Structure chain {chain} fits no deposited chain with that label or author name"
        )
    if len(candidates) > 1:
        raise DepositMismatchError(
            f"Structure chain {chain} fits several deposited chains: {candidates}"
        )
    (asym_id,) = candidates
    if asym_id in ambiguous:
        raise DepositMismatchError(
            f"Structure chain {chain} fits the deposited sequence in several equally good ways "
            f"(chain {asym_id} around position {ambiguous[asym_id]}): a gap inside a run of "
            "repeated residues cannot be placed from the sequence alone"
        )
    return asym_id, fits[asym_id]


def _positions_by_alignment(
    residue_atoms: AtomArray | AtomArrayStack,
    polymer: np.ndarray,
    chain_positions: dict[str, tuple[_PolySeqSchemePosition, ...]],
) -> list[_PolySeqSchemePosition | None]:
    """Place residues by aligning the sequence of each chain to a deposited chain.

    Used when residues follow neither the deposited author numbering nor the label numbering,
    e.g. a model that numbers from 1. Each chain is aligned to the deposited chains whose
    ``asym_id`` or ``pdb_strand_id`` in ``pdbx_poly_seq_scheme`` equals its name, and must fit
    exactly one (``_fit_deposited_chain``). Either id can appear, depending on whether the
    input was read by label or author ids. Names are compared after canonicalizing
    (``MSE -> MET``), and any monomer of a microheterogeneity site (several monomers at one
    position) matches.

    Chains are aligned one at a time, not pooled per entity: a model numbers each chain from 1,
    so two copies of one entity observed over different ranges share numbers but not residues.

    Parameters
    ----------
    residue_atoms : AtomArray | AtomArrayStack
        One atom per residue to place (``_residue_atoms``).
    polymer : np.ndarray
        Whether each residue is polymer (``_polymer_residues``), shape ``(n_residues,)``.
    chain_positions : dict[str, tuple[_PolySeqSchemePosition, ...]]
        Deposited positions of each chain (``Deposit.chain_positions``).

    Returns
    -------
    list[_PolySeqSchemePosition | None]
        Deposited position of each residue, ``None`` for ligands and waters.

    Raises
    ------
    DepositMismatchError
        If no chain has polymer residues, a chain does not fit exactly one deposited chain in
        one way (``_fit_deposited_chain``), a residue has a name that the deposit does not
        list at its position, or two chains fit the same deposited chain.
    """
    positions: list[_PolySeqSchemePosition | None] = [None] * residue_atoms.array_length()
    chain_of_asym_id: dict[str, str] = {}  # deposited asym_id -> chain of the structure
    for chain in dict.fromkeys(residue_atoms.chain_id):
        rows = np.flatnonzero((residue_atoms.chain_id == chain) & polymer)
        if rows.size == 0:
            continue  # ligands and waters
        residues = chain_residues(residue_atoms[..., rows])
        asym_id, indices = _fit_deposited_chain(str(chain), residues.names, chain_positions)
        if asym_id in chain_of_asym_id:
            raise DepositMismatchError(
                f"Structure chains {chain_of_asym_id[asym_id]} and {chain} both fit deposited "
                f"chain {asym_id}"
            )
        chain_of_asym_id[asym_id] = str(chain)
        for row, residue in zip(rows, residues.residue_of_atom, strict=True):
            position = chain_positions[asym_id][indices[residue]]
            # Each atom's residue name must be one that the deposit lists at that position.
            if _canonical_monomer(str(residue_atoms.res_name[row])) not in position.monomers:
                raise DepositMismatchError(
                    f"Structure chain {chain} has conflicting names for residue "
                    f"{residues.labels[residue]}"
                )
            positions[row] = position
    if not chain_of_asym_id:
        raise DepositMismatchError("Structure has no polymer chains")
    return positions


def _one_residue_per_position(
    positions: list[_PolySeqSchemePosition | None], atom_array: AtomArray | AtomArrayStack
) -> None:
    """Check that no two residues were given the same deposited position and monomer.

    A match can give one position to two residues it cannot tell apart, such as a residue the
    model built that is numbered like an observed one; their atoms then share position, monomer
    and atom name. Different monomers at one position (microheterogeneity, such as a CYS/CSO
    site) are allowed, and so are altlocs.

    Parameters
    ----------
    positions : list[_PolySeqSchemePosition | None]
        Deposited position of each residue of ``atom_array``.
    atom_array : AtomArray | AtomArrayStack
        The placed structure.

    Raises
    ------
    DepositMismatchError
        If two atoms share a position, monomer, atom name and altloc.
    """
    residue_of_atom = get_residue_positions(atom_array, np.arange(atom_array.array_length()))
    altloc_ids = (
        atom_array.altloc_id
        if "altloc_id" in atom_array.get_annotation_categories()
        else np.full(atom_array.array_length(), "")
    )
    atoms = Counter(
        (positions[residue].label, name, atom_name, altloc_id)
        for residue, name, atom_name, altloc_id in zip(
            residue_of_atom, atom_array.res_name, atom_array.atom_name, altloc_ids, strict=True
        )
        if positions[residue] is not None
    )
    shared = sorted({atom[:2] for atom, count in atoms.items() if count > 1})
    if shared:
        raise DepositMismatchError(
            f"{len(shared)} deposited position(s) name several residues, e.g. {shared[:3]}"
        )


def _resolve_deposit_positions(
    atom_array: AtomArray | AtomArrayStack, deposit: Deposit
) -> list[_PolySeqSchemePosition | None]:
    """Find the deposited polymer position of each residue in a structure.

    If the input file recorded author ids (``_recorded_author_ids``), they are tried first.
    Then three methods are tried in turn: ``(chain_id, res_id, ins_code)`` as deposited author
    ids, ``(chain_id, res_id)`` as deposited label chain and sequence position, then sequence
    alignment (``_positions_by_alignment``). The first that places every polymer residue, with
    no two at one position (``_one_residue_per_position``), is used.

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure to place.
    deposit : Deposit
        Deposited mmCIF to place it in.

    Returns
    -------
    list[_PolySeqSchemePosition | None]
        Deposited position of each residue, ``None`` for ligands and waters.

    Raises
    ------
    DepositMismatchError
        If no method places every polymer residue; the message gives the reason each failed.
        The author lookup fails when several deposited positions share a residue's author
        ids, because the ids then do not identify one position.

    Notes
    -----
    A PDB file or a structure built in memory has no recorded author ids, so which ids its
    residues carry is inferred. Author ids are tried first, so residues whose label ids also
    read as valid author ids, with matching names, are placed by author ids. If their label ids
    place them at other positions, we log a warning.
    """
    residue_atoms = _residue_atoms(atom_array)
    polymer = _polymer_residues(atom_array, deposit)
    chain_ids, res_ids = residue_atoms.chain_id, residue_atoms.res_id.astype(str)
    scheme = deposit.scheme
    author_positions = {position.author_key: position for position in scheme}
    times_deposited = Counter(position.author_key for position in scheme)

    def by_author_ids(
        chains: np.ndarray, numbers: np.ndarray
    ) -> list[_PolySeqSchemePosition | None]:
        """Place residues by reading ``(chain, number, ins_code)`` as deposited author ids."""
        keys = list(zip(chains, numbers, residue_atoms.ins_code, strict=True))
        shared = sorted({key for key in keys if times_deposited[key] > 1})
        if shared:
            raise DepositMismatchError(
                f"{len(shared)} residue(s) have author ids that several deposited positions "
                f"share, e.g. {shared[:3]}"
            )
        return _positions_by_lookup(keys, author_positions, residue_atoms, polymer)

    def by_label_ids() -> list[_PolySeqSchemePosition | None]:
        """Place residues by reading ``(chain, number)`` as deposited label ids."""
        keys = list(zip(chain_ids, res_ids, strict=True))
        label_positions = {(p.asym_id, p.seq_id): p for p in scheme}
        return _positions_by_lookup(keys, label_positions, residue_atoms, polymer)

    methods: list[tuple[str, Callable[[], list[_PolySeqSchemePosition | None]]]] = [
        ("author lookup", lambda: by_author_ids(chain_ids, res_ids)),
        ("label lookup", by_label_ids),
        (
            "sequence alignment",
            lambda: _positions_by_alignment(residue_atoms, polymer, deposit.chain_positions),
        ),
    ]
    recorded = _recorded_author_ids(residue_atoms)
    if recorded is not None:
        methods.insert(0, ("recorded author ids", lambda: by_author_ids(*recorded)))
    errors: list[str] = []
    for name, place in methods:
        try:
            positions = place()
            _one_residue_per_position(positions, atom_array)
        except DepositMismatchError as error:
            errors.append(f"{name}: {error}")
            continue
        if name == "author lookup":
            with suppress(DepositMismatchError):
                label_positions = by_label_ids()
                _one_residue_per_position(label_positions, atom_array)
                if label_positions != positions:
                    logger.warning(
                        "The residue ids place the structure at different deposited positions "
                        "when read as author ids and as label ids. This happens when the author "
                        "and label chain names of a homo-oligomer are permuted. Placing it by "
                        "author ids."
                    )
        return positions
    raise DepositMismatchError("; ".join(errors))


def _walk_deposited_positions(
    atom_array: AtomArray | AtomArrayStack,
    known: list[_PolySeqSchemePosition | None],
    polymer: np.ndarray,
    deposit: Deposit,
) -> list[_PolySeqSchemePosition | None]:
    """Place polymer residues that have no position by counting from a placed neighbor.

    Models build residues the input lacks, such as unobserved loops and termini. A residue ``k``
    polymer residues after the closest placed residue before it in its chain (or ``k`` before
    the first placed one, when none precedes it) takes the position ``k`` rows away in the
    ``pdbx_poly_seq_scheme`` of that deposited chain. Counting rows rather than residue numbers
    follows the deposited numbering through gaps and insertion codes (149A-149E in thrombin).

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure that ``known`` describes, e.g. a model with built residues.
    known : list[_PolySeqSchemePosition | None]
        Deposited position of each residue, ``None`` where unknown.
    polymer : np.ndarray
        Whether each residue is polymer, shape ``(n_residues,)``; only these are placed.
    deposit : Deposit
        Deposited mmCIF that ``known`` refers to.

    Returns
    -------
    list[_PolySeqSchemePosition | None]
        Deposited position of each residue, ``None`` for ligands and waters.

    Raises
    ------
    DepositMismatchError
        If a chain has no placed residue, a counted position falls outside the deposited chain
        or lists a different monomer, or two residues share a position
        (``_one_residue_per_position``).
    """
    residue_atoms = _residue_atoms(atom_array)
    chain_positions = deposit.chain_positions
    index_of = {
        (position.asym_id, position.seq_id): index
        for positions in chain_positions.values()
        for index, position in enumerate(positions)
    }
    positions = list(known)
    for chain in dict.fromkeys(residue_atoms.chain_id):
        rows = np.flatnonzero((residue_atoms.chain_id == chain) & polymer)
        if rows.size == 0:
            continue  # ligands and waters
        placed = np.flatnonzero([positions[row] is not None for row in rows])  # ranks in rows
        if placed.size == 0:
            raise DepositMismatchError(f"Chain {chain} has no residue placed in the deposit")
        nearest = placed[
            np.clip(np.searchsorted(placed, np.arange(rows.size), "right") - 1, 0, None)
        ]
        for rank, (row, anchor_rank) in enumerate(zip(rows, nearest, strict=True)):
            if positions[row] is not None:
                continue
            anchor = positions[rows[anchor_rank]]
            assert anchor is not None
            deposited = chain_positions[anchor.asym_id]
            index = index_of[(anchor.asym_id, anchor.seq_id)] + rank - anchor_rank
            name = str(residue_atoms.res_name[row])
            residue = f"{name} {chain} {residue_atoms.res_id[row]}{residue_atoms.ins_code[row]}"
            if not 0 <= index < len(deposited):
                raise DepositMismatchError(
                    f"{residue} lies outside deposited chain {anchor.asym_id}"
                )
            if _canonical_monomer(name) not in deposited[index].monomers:
                raise DepositMismatchError(
                    f"{residue} lands on deposited {sorted(deposited[index].monomers)} at "
                    f"{anchor.asym_id} {deposited[index].seq_id}"
                )
            positions[row] = deposited[index]
    _one_residue_per_position(positions, atom_array)
    return positions


def _match_deposited_ligands(
    residue_atoms: AtomArray | AtomArrayStack,
    positions: list[_PolySeqSchemePosition | None],
    nonpoly: dict[str, Any],
) -> dict[int, int]:
    """Find the deposited ``pdbx_nonpoly_scheme`` row of each ligand and water.

    A residue without a polymer position matches a row when its ``res_id``, ``ins_code`` and
    ``res_name`` equal ``pdb_seq_num``, ``pdb_ins_code`` and ``mon_id`` in that row, and its
    ``chain_id`` equals ``pdb_strand_id`` or, when no row matches that way, ``asym_id``
    (inputs may carry either). Residues without a match, such as a ligand missing from the
    deposited mmCIF, are left out.

    If the input file recorded author ids (``_recorded_author_ids``), they are used in place
    of ``chain_id`` and ``res_id``, and are matched to ``pdb_strand_id`` only.

    Parameters
    ----------
    residue_atoms : AtomArray | AtomArrayStack
        One atom per residue to match (``_residue_atoms``).
    positions : list[_PolySeqSchemePosition | None]
        Deposited polymer position of each residue; only residues without one are matched.
    nonpoly : dict[str, Any]
        Columns of the deposited ``pdbx_nonpoly_scheme``, empty when there is none.

    Returns
    -------
    dict[int, int]
        Residue index -> row index in ``pdbx_nonpoly_scheme``.

    Raises
    ------
    DepositMismatchError
        If a residue matches several scheme rows.
    """
    if not nonpoly:
        return {}
    # (chain, number, code, monomer) -> rows, with the chain read as author or as label chain
    by_strand: dict[tuple[str, ...], set[int]] = {}
    by_asym: dict[tuple[str, ...], set[int]] = {}
    for index, (asym, strand, number, code, monomer) in enumerate(
        zip(
            nonpoly["asym_id"],
            nonpoly["pdb_strand_id"],
            nonpoly["pdb_seq_num"],
            _blank_to_empty(nonpoly["pdb_ins_code"]),
            nonpoly["mon_id"],
            strict=True,
        )
    ):
        by_strand.setdefault((strand, number, code, monomer), set()).add(index)
        by_asym.setdefault((asym, number, code, monomer), set()).add(index)
    recorded = _recorded_author_ids(residue_atoms)
    if recorded is not None:
        by_asym = {}  # recorded ids are author ids, so they never name a label chain
    chains, numbers = recorded or (residue_atoms.chain_id, residue_atoms.res_id.astype(str))
    ligands: dict[int, int] = {}
    for residue, (position, *key) in enumerate(
        zip(
            positions,
            chains,
            numbers,
            residue_atoms.ins_code,
            residue_atoms.res_name,
            strict=True,
        )
    ):
        matches = set()
        if position is None:
            matches = by_strand.get(tuple(key)) or by_asym.get(tuple(key), set())
        if len(matches) > 1:
            raise DepositMismatchError(
                f"{key[3]} {key[0]} {key[1]}{key[2]} names several deposited ligands"
            )
        if matches:
            (ligands[residue],) = matches
    return ligands


def _unmatched_ligand_entity_ids(deposit: Deposit, residue_names: list[str]) -> dict[str, str]:
    """Choose the entity id of each ligand or water that matches no deposited residue.

    An entity is one chemically distinct molecule. So another copy of a deposited component
    (a second glycerol) reuses the deposited entity of that component. A component that is
    not in the deposit gets a new entity, numbered after the highest deposited one.

    Parameters
    ----------
    deposit : Deposit
        Deposited mmCIF.
    residue_names : list[str]
        Names of the ligands and waters that match no ``pdbx_nonpoly_scheme`` row.

    Returns
    -------
    dict[str, str]
        Residue name -> entity id.
    """
    deposited_entity = dict(
        zip(deposit.nonpoly.get("mon_id", []), deposit.nonpoly.get("entity_id", []), strict=True)
    )
    entity_ids = [int(entity_id) for entity_id in deposit.block[_ENTITY]["id"].as_array(str)]
    first_new = max(entity_ids, default=0) + 1
    new_names = sorted(set(residue_names) - set(deposited_entity))
    return {
        **{
            name: str(deposited_entity[name]) for name in set(residue_names) & set(deposited_entity)
        },
        **{name: str(first_new + i) for i, name in enumerate(new_names)},
    }


def place_in_deposit(
    model_atom_array: AtomArray,
    input_atom_array: AtomArray,
    model_indices: np.ndarray,
    input_indices: np.ndarray,
    deposit: Deposit,
) -> AtomArray:
    """Give a model's residues the chain, residue and entity IDs they have in the deposited mmCIF.

    The deposited mmCIF is the PDB entry file as it was submitted, with its own IDs. A structure
    prediction model often numbers its residues differently from that file, and it can build
    residues the input file does not have. So the model's own numbers cannot be used directly.

    To address this, we:

    1. Find each residue of the input file in the deposited mmCIF.
    2. Give each model residue that shares atoms with an input residue
       the IDs of that input residue.
    3. Give each residue the model built the IDs that follow its neighbors
       along the deposited chain.

    A model residue that matches an input ligand stays a ligand, even if the model marks it
    differently (its ``hetero`` flag).

    A model residue is also treated as a ligand if it shares no atom with the input and its
    name is not in the deposited sequence, e.g. a ligand that was filtered out of the input.
    It keeps its own chain and number (``annotate_deposit_ids``).

    Parameters
    ----------
    model_atom_array : AtomArray
        Model topology, ``n_model`` atoms.
    input_atom_array : AtomArray
        Input topology the model was matched to, ``n_input`` atoms.
    model_indices, input_indices : np.ndarray
        Matched atoms as indices into each array, shape ``(n_common,)`` (``AtomReconciler``).
    deposit : Deposit
        Deposited mmCIF the input came from.

    Returns
    -------
    AtomArray
        Annotated copy of ``model_atom_array`` (``annotate_deposit_ids``).

    Raises
    ------
    DepositMismatchError
        If the input or a model residue cannot be placed. One example is a free amino acid
        that shares no atom with the input. Its name is in the deposited sequence, so it is
        treated as a polymer residue that the model built.

    Notes
    -----
    A model residue whose atoms match two input residues takes the position of the first,
    without checking that the two agree; ``_one_residue_per_position`` catches only a
    resulting clash.
    """
    input_positions = _resolve_deposit_positions(input_atom_array, deposit)
    model_residue = get_residue_positions(model_atom_array, model_indices)  # (n_common,)
    input_residue = get_residue_positions(input_atom_array, input_indices)  # (n_common,)
    n_model_residues = len(get_residue_starts(model_atom_array))
    known: list[_PolySeqSchemePosition | None] = [None] * n_model_residues
    for residue, matched in zip(model_residue, input_residue, strict=True):
        known[residue] = known[residue] or input_positions[matched]
    input_ligand = np.array([position is None for position in input_positions])
    model_polymer = np.ones(n_model_residues, dtype=bool)
    model_polymer[model_residue[input_ligand[input_residue]]] = False
    unmatched = np.ones(n_model_residues, dtype=bool)
    unmatched[model_residue] = False
    in_sequence = np.array(
        [
            _canonical_monomer(str(name)) in deposit.monomers
            for name in _residue_atoms(model_atom_array).res_name
        ],
        dtype=bool,
    )
    model_polymer[unmatched & ~in_sequence] = False
    positions = _walk_deposited_positions(model_atom_array, known, model_polymer, deposit)
    return annotate_deposit_ids(model_atom_array, deposit, positions)


def annotate_deposit_ids(
    atom_array: _Structure,
    deposit: Deposit,
    positions: list[_PolySeqSchemePosition | None] | None = None,
) -> _Structure:
    """Return a copy of a structure relabeled with the deposited ids of its residues.

    Placing residues can take a sequence alignment, so annotate once and reuse the copy for
    every frame written with ``set_deposited_structure``.

    - A polymer residue takes the author ids of its deposited position as ``chain_id``,
      ``res_id`` and ``ins_code``, and the label ids as the ``DEPOSIT_LABEL_ANNOTATIONS``.
    - A ligand or water listed in the deposited ``pdbx_nonpoly_scheme``
      (``_match_deposited_ligands``) takes the ids of that row the same way, and the row index
      as the ``deposit_nonpoly_row`` annotation.
    - Any other ligand or water keeps its author ids and gets a label chain the deposit does
      not use, one per ligand residue and one for the waters of each author chain. It reuses
      the deposited entity of its component. If the component is not in the deposit, it gets
      a new entity (``_unmatched_ligand_entity_ids``).

    Residues outside the polymer have no sequence position (``.``).

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure to annotate.
    deposit : Deposit
        Deposited mmCIF to place it in.
    positions : list[_PolySeqSchemePosition | None] | None
        Deposited position of each residue; found with ``_resolve_deposit_positions`` when
        omitted.

    Returns
    -------
    AtomArray | AtomArrayStack
        Annotated copy.

    Raises
    ------
    DepositMismatchError
        If ``positions`` is omitted and the residues cannot be placed, or a residue matches
        several deposited ligands.
    """
    if positions is None:
        positions = _resolve_deposit_positions(atom_array, deposit)
    reference_block = deposit.block
    residue_atoms = _residue_atoms(atom_array)
    nonpoly = deposit.nonpoly
    ligands = _match_deposited_ligands(residue_atoms, positions, nonpoly)
    new_entity_ids = _unmatched_ligand_entity_ids(
        deposit,
        [
            str(name)
            for residue, (position, name) in enumerate(zip(positions, residue_atoms.res_name))
            if position is None and residue not in ligands
        ],
    )
    new_asym_ids = create_chain_id_generator(
        reference_block[_STRUCT_ASYM]["id"].as_array(str).tolist()
    )
    # (author chain, residue index or -1 for all waters of the chain) -> new label chain
    new_asym_of: dict[tuple[str, int], str] = {}
    # (author chain, number, insertion code), (label asym, seq, entity) per residue
    residue_ids: list[tuple[tuple[str, int, str], _Label]] = []
    for residue, (position, chain, number, code, name) in enumerate(
        zip(
            positions,
            residue_atoms.chain_id,
            residue_atoms.res_id,
            residue_atoms.ins_code,
            residue_atoms.res_name,
            strict=True,
        )
    ):
        if position is not None:
            author = (position.pdb_strand_id, int(position.pdb_seq_num), position.pdb_ins_code)
            residue_ids.append((author, position.label))
        elif residue in ligands:
            row = ligands[residue]
            author = (
                str(nonpoly["pdb_strand_id"][row]),
                int(nonpoly["pdb_seq_num"][row]),
                str(_blank_to_empty(nonpoly["pdb_ins_code"])[row]),
            )
            label = (str(nonpoly["asym_id"][row]), _INAPPLICABLE, str(nonpoly["entity_id"][row]))
            residue_ids.append((author, label))
        else:
            # PDB entries give each ligand its own label chain and a chain's waters one.
            key = (str(chain), -1 if name == _WATER else residue)
            if key not in new_asym_of:
                new_asym_of[key] = next(new_asym_ids)
            residue_ids.append(
                (
                    (str(chain), int(number), str(code)),
                    (new_asym_of[key], _INAPPLICABLE, new_entity_ids[str(name)]),
                )
            )
    annotated = atom_array.copy()
    for index, name in enumerate(("chain_id", "res_id", "ins_code")):
        values = np.array([author[index] for author, _ in residue_ids])
        annotated.set_annotation(
            name,
            spread_residue_wise(atom_array, values).astype(atom_array.get_annotation(name).dtype),
        )
    for index, name in enumerate(DEPOSIT_LABEL_ANNOTATIONS):
        values = np.array([label[index] for _, label in residue_ids])
        annotated.set_annotation(name, spread_residue_wise(atom_array, values))
    nonpoly_rows = np.array([ligands.get(residue, -1) for residue in range(len(residue_ids))])
    annotated.set_annotation(_DEPOSIT_NONPOLY_ROW, spread_residue_wise(atom_array, nonpoly_rows))
    return annotated


def _carried_categories(
    reference_block: CIFBlock,
    polymer_labels: set[_Label],
    nonpoly: dict[str, Any],
    ligand_rows: list[int],
    ligand_entity_ids: set[str],
) -> dict[str, dict[str, list[str]]]:
    """Select the deposited rows that describe the chains, entities and ligands in an output.

    Rows of ``entity``, ``entity_poly`` and ``entity_poly_seq`` are kept for the polymer
    entities in ``polymer_labels``, and rows of ``struct_asym`` and ``pdbx_poly_seq_scheme``
    for their chains. Ligands in ``ligand_rows`` keep their rows of ``pdbx_nonpoly_scheme``
    and ``struct_asym``. Rows of ``entity`` are kept for ``ligand_entity_ids``. In
    ``pdbx_poly_seq_scheme``, ``auth_seq_num`` and ``auth_mon_id`` are ``?`` at positions the
    output does not model.

    Parameters
    ----------
    reference_block : CIFBlock
        Block of the deposited mmCIF.
    polymer_labels : set[_Label]
        Deposited label ids of the polymer residues in the output.
    nonpoly : dict[str, Any]
        Columns of the deposited ``pdbx_nonpoly_scheme``, empty when there is none.
    ligand_rows : list[int]
        Sorted rows of ``pdbx_nonpoly_scheme`` matched to ligands and waters in the output.
    ligand_entity_ids : set[str]
        Entity ids of the ligands and waters in the output. Ids that are not in the deposit
        are ignored.

    Returns
    -------
    dict[str, dict[str, list[str]]]
        Category name -> columns to write.
    """
    asym_ids = {asym_id for asym_id, _, _ in polymer_labels}
    entity_ids = {entity_id for _, _, entity_id in polymer_labels}
    ligand_asym_ids = {str(nonpoly["asym_id"][row]) for row in ligand_rows}
    categories = {
        name: _rows_where(reference_block[name], column, ids_to_keep)
        for name, column, ids_to_keep in (
            (_ENTITY, "id", entity_ids | ligand_entity_ids),
            (_ENTITY_POLY, "entity_id", entity_ids),
            (_ENTITY_POLY_SEQ, "entity_id", entity_ids),
            (_STRUCT_ASYM, "id", asym_ids | ligand_asym_ids),
            (_PDBX_POLY_SEQ_SCHEME, "asym_id", asym_ids),
        )
    }
    if ligand_rows:
        categories[_PDBX_NONPOLY_SCHEME] = {
            column: list(values[ligand_rows]) for column, values in nonpoly.items()
        }
    carried_scheme = categories[_PDBX_POLY_SEQ_SCHEME]
    modeled = {(asym_id, seq_id) for asym_id, seq_id, _ in polymer_labels}
    has_coords = [
        row in modeled
        for row in zip(carried_scheme["asym_id"], carried_scheme["seq_id"], strict=True)
    ]
    for column, source in (("auth_seq_num", "pdb_seq_num"), ("auth_mon_id", "mon_id")):
        carried_scheme[column] = [
            value if present else "?"
            for value, present in zip(carried_scheme[source], has_coords, strict=True)
        ]
    return categories


def _add_modeled_monomers(
    entity_poly_seq: dict[str, list[str]],
    atom_site: CIFCategory,
    labels: list[_Label | None],
) -> None:
    """Add ``entity_poly_seq`` rows for modeled monomers that the deposited sequence lacks.

    Residue matching accepts the canonical parent of a modified residue (MET where the
    deposited sequence has MSE, CYS where it has CSO). mmCIF requires every polymer
    ``atom_site`` row to match an ``entity_poly_seq`` row on ``(entity_id, num, mon_id)``, so
    the modeled monomer is recorded as microheterogeneity (two monomers at one sequence
    position): a row with the modeled name is inserted after the deposited row, and both are
    marked ``hetero = y``.

    Side effect: ``entity_poly_seq`` is modified in place, gaining a ``hetero`` column if it has
    none. Nothing changes when every modeled name is already listed.

    Parameters
    ----------
    entity_poly_seq : dict[str, list[str]]
        Columns of the ``entity_poly_seq`` being written.
    atom_site : CIFCategory
        Output ``atom_site``.
    labels : list[_Label | None]
        Deposited label ids of each ``atom_site`` row, ``None`` for ligand and water atoms.
    """
    keys = list(zip(entity_poly_seq["entity_id"], entity_poly_seq["num"], strict=True))
    deposited = set(zip(keys, entity_poly_seq["mon_id"], strict=True))
    modeled = {
        ((label[2], label[1]), str(name))
        for label, name in zip(labels, atom_site["label_comp_id"].as_array(str), strict=True)
        if label is not None
    }
    added = sorted(modeled - deposited)
    if not added:
        return
    if _HETERO not in entity_poly_seq:
        entity_poly_seq[_HETERO] = [_HETERO_NO] * len(keys)
    last_row = {key: index for index, key in enumerate(keys)}  # the later row wins
    source_rows = np.array([last_row[key] for key, _ in added])
    hetero_keys = {key for key, _ in added}
    is_hetero = np.array([key in hetero_keys for key in keys])
    for column, values in entity_poly_seq.items():
        column_values = np.asarray(values, dtype=object)
        if column == _HETERO:
            column_values = np.where(is_hetero, _HETERO_YES, column_values)
            new_values = np.full(len(added), _HETERO_YES, dtype=object)
        elif column == "mon_id":
            new_values = np.array([mon_id for _, mon_id in added], dtype=object)
        else:
            new_values = column_values[source_rows]
        entity_poly_seq[column] = list(np.insert(column_values, source_rows + 1, new_values))


def _add_new_ligand_rows(
    categories: dict[str, dict[str, list[str]]], atom_array: AtomArray | AtomArrayStack
) -> None:
    """Add ``entity`` and ``struct_asym`` rows for ligands and waters the deposit doesn't have.

    These residues carry the entity and label chain ids ``annotate_deposit_ids`` gave them.
    Each one gets a ``struct_asym`` row. An ``entity`` row is added only if the entity is not
    in the deposit. Columns other than ``id``, ``type`` and ``entity_id`` are unknown (``?``).

    Parameters
    ----------
    categories : dict[str, dict[str, list[str]]]
        Categories to write (``_carried_categories``). Side effect: rows are appended to its
        ``entity`` and ``struct_asym``.
    atom_array : AtomArray | AtomArrayStack
        Structure annotated by ``annotate_deposit_ids``.
    """
    residue_atoms = _residue_atoms(atom_array)
    new = (residue_atoms.get_annotation(_DEPOSIT_NONPOLY_ROW) == -1) & (
        residue_atoms.get_annotation("deposit_label_seq_id") == _INAPPLICABLE
    )
    entity_type: dict[str, str] = {}  # entity id -> type
    entity_of_asym: dict[str, str] = {}  # label chain -> entity id
    for asym_id, entity_id, name in zip(
        residue_atoms.get_annotation("deposit_label_asym_id")[new],
        residue_atoms.get_annotation("deposit_label_entity_id")[new],
        residue_atoms.res_name[new],
        strict=True,
    ):
        entity_type[str(entity_id)] = "water" if name == _WATER else "non-polymer"
        entity_of_asym[str(asym_id)] = str(entity_id)
    new_entities = [entity for entity in entity_type if entity not in categories[_ENTITY]["id"]]
    _append_rows(
        categories[_ENTITY],
        {"id": new_entities, "type": [entity_type[entity] for entity in new_entities]},
    )
    _append_rows(
        categories[_STRUCT_ASYM],
        {"id": list(entity_of_asym), "entity_id": list(entity_of_asym.values())},
    )


def _append_rows(columns: dict[str, list[str]], rows: dict[str, list[str]]) -> None:
    """Append rows to a category, writing ``?`` in the columns that aren't in ``rows``.

    Parameters
    ----------
    columns : dict[str, list[str]]
        Category columns. Side effect: extended in place, with any new column added.
    rows : dict[str, list[str]]
        Columns of the rows to append, all of one length.
    """
    n_existing = len(next(iter(columns.values()), []))
    n_new = len(next(iter(rows.values()), []))
    for name in [*columns, *(name for name in rows if name not in columns)]:
        columns[name] = [*columns.get(name, ["?"] * n_existing), *rows.get(name, ["?"] * n_new)]


def _carried_chem_comp(chem_comp: CIFCategory, components: set[str]) -> dict[str, list[str]]:
    """Collect a ``chem_comp`` row for each component, from the deposited mmCIF or the CCD.

    Components missing from the deposited ``chem_comp`` (MET beside a deposited MSE) take
    their row from the CCD bundled with biotite, limited to the deposited columns; columns the
    CCD lacks are ``?``. Components the CCD lacks too are left out with a warning.

    Parameters
    ----------
    chem_comp : CIFCategory
        Deposited ``chem_comp``.
    components : set[str]
        Component names that need a row.

    Returns
    -------
    dict[str, list[str]]
        ``chem_comp`` columns: deposited rows first, then rows from the CCD.
    """
    chem_comp_rows = _rows_where(chem_comp, "id", components)
    unlisted_components = sorted(map(str, components - set(chem_comp_rows["id"])))
    unknown_components = []
    for component in unlisted_components:
        ccd_row = get_from_ccd(_CHEM_COMP, component)
        if ccd_row is None:
            unknown_components.append(component)
            continue
        for column, values in chem_comp_rows.items():
            values.append(ccd_row[column].as_array(str)[0] if column in ccd_row else "?")
    if unknown_components:
        logger.warning(
            f"Reference CIF lacks chem_comp rows for {unknown_components}, and so does the "
            "CCD; carrying the rows found"
        )
    return chem_comp_rows


def _relabeled_struct_conn_partners(
    struct_conn: CIFCategory, relabel: dict[tuple[str, str, str, str], tuple[str, str]]
) -> dict[str, np.ndarray]:
    """Point ``struct_conn`` bond partners at the deposited label ids of their residues.

    ``set_structure`` names each partner by the label ids it wrote to ``atom_site``, so
    partners are found by ``(label_asym_id, label_seq_id, insertion code, label_comp_id)``.

    Parameters
    ----------
    struct_conn : CIFCategory
        ``struct_conn`` as ``set_structure`` wrote it.
    relabel : dict[tuple[str, str, str, str], tuple[str, str]]
        Maps each residue, by the ids ``set_structure`` wrote, to its deposited
        ``(label_asym_id, label_seq_id)``.

    Returns
    -------
    dict[str, np.ndarray]
        New ``ptnr1_*`` and ``ptnr2_*`` columns for ``label_asym_id`` and ``label_seq_id``.

    Raises
    ------
    DepositMismatchError
        If a bond partner is not a residue in ``relabel``.
    """
    partner_labels: dict[str, np.ndarray] = {}
    for partner in (1, 2):
        partners = list(
            zip(
                struct_conn[f"ptnr{partner}_label_asym_id"].as_array(str),
                struct_conn[f"ptnr{partner}_label_seq_id"].as_array(str),
                _blank_to_empty(struct_conn[f"pdbx_ptnr{partner}_PDB_ins_code"].as_array(str)),
                struct_conn[f"ptnr{partner}_label_comp_id"].as_array(str),
                strict=True,
            )
        )
        unwritten = sorted({key for key in partners if key not in relabel})
        if unwritten:
            raise DepositMismatchError(
                f"struct_conn bonds name residues that are not written, e.g. {unwritten[:3]}"
            )
        asym_ids, seq_ids = zip(*(relabel[key] for key in partners), strict=True)
        partner_labels[f"ptnr{partner}_label_asym_id"] = np.array(asym_ids)
        partner_labels[f"ptnr{partner}_label_seq_id"] = np.array(seq_ids)
    return partner_labels


def set_deposited_structure(
    cif_file: CIFFile, atom_array: AtomArray | AtomArrayStack, deposit: Deposit
) -> tuple[str, ...]:
    """Write a structure to a CIF with the chain, residue and entity ids of its PDB entry.

    The written file can be compared residue by residue with the deposited mmCIF and carries
    the chain, entity and ligand metadata of the entry. ``set_structure`` writes the atoms of a
    structure annotated by ``annotate_deposit_ids``, with the deposited author ids it stored in
    ``chain_id``, ``res_id`` and ``ins_code``; then

    - ``label_asym_id``, ``label_seq_id`` and ``label_entity_id`` in ``atom_site`` are set to
      the deposited ids, and ``struct_conn`` bond partners are updated to match;
    - the deposited rows for the chains, entities and ligands present are copied
      (``_carried_categories``), and ligands the deposit lacks get new ``entity`` and
      ``struct_asym`` rows (``_add_new_ligand_rows``);
    - a modeled monomer that differs from the deposited one at its position (MET for MSE) is
      added to ``entity_poly_seq`` (``_add_modeled_monomers``);
    - when the deposited mmCIF has ``chem_comp``, a row is copied for every component in the
      output (``_carried_chem_comp``).

    Parameters
    ----------
    cif_file : CIFFile
        Output CIF. Side effect: the structure and categories are written into it. If this
        function raises, ``cif_file`` may be partly written and should be discarded.
    atom_array : AtomArray | AtomArrayStack
        Structure annotated by ``annotate_deposit_ids``.
    deposit : Deposit
        Deposited mmCIF used for the annotations.

    Returns
    -------
    tuple[str, ...]
        Names of the categories copied from the deposited mmCIF.

    Raises
    ------
    ValueError
        If ``atom_array`` lacks the annotations ``annotate_deposit_ids`` sets.
    DepositMismatchError
        If ``atom_array`` has no deposited polymer residue, or a ``struct_conn`` bond partner
        is not a written residue.
    """
    missing = {*DEPOSIT_LABEL_ANNOTATIONS, _DEPOSIT_NONPOLY_ROW} - set(
        atom_array.get_annotation_categories()
    )
    if missing:
        raise ValueError(f"Atom array lacks deposit annotations {sorted(missing)}")
    reference_block = deposit.block
    set_structure(cif_file, atom_array)
    block = cif_file.block
    atom_site = block[_ATOM_SITE]
    models = atom_site.row_count // atom_array.array_length()
    asym_ids, seq_ids, entity_ids = (
        np.tile(atom_array.get_annotation(name).astype(str), models)
        for name in DEPOSIT_LABEL_ANNOTATIONS
    )
    labels: list[_Label | None] = [
        None if seq == _INAPPLICABLE else (asym, seq, entity)
        for asym, seq, entity in zip(asym_ids, seq_ids, entity_ids, strict=True)
    ]
    polymer_labels = {label for label in labels if label is not None}
    if not polymer_labels:
        raise DepositMismatchError("Output has no deposited polymer residues")

    ligand_rows = sorted(set(atom_array.get_annotation(_DEPOSIT_NONPOLY_ROW).tolist()) - {-1})

    # Copy the deposited rows for the chains and ligands present, plus monomers the model adds.
    ligand_entity_ids = {
        entity for seq, entity in zip(seq_ids, entity_ids, strict=True) if seq == _INAPPLICABLE
    }
    categories = _carried_categories(
        reference_block, polymer_labels, deposit.nonpoly, ligand_rows, ligand_entity_ids
    )
    _add_new_ligand_rows(categories, atom_array)
    _add_modeled_monomers(categories[_ENTITY_POLY_SEQ], atom_site, labels)
    if _CHEM_COMP in reference_block:
        components = set(atom_site["label_comp_id"].as_array(str))
        components |= set(categories[_ENTITY_POLY_SEQ]["mon_id"])
        categories[_CHEM_COMP] = _carried_chem_comp(reference_block[_CHEM_COMP], components)

    # set_structure named struct_conn partners by its own label ids; point them at deposited ones.
    if _STRUCT_CONN in block:
        written = zip(
            atom_site["label_asym_id"].as_array(str),
            atom_site["label_seq_id"].as_array(str),
            _blank_to_empty(atom_site["pdbx_PDB_ins_code"].as_array(str)),
            atom_site["label_comp_id"].as_array(str),
            strict=True,
        )
        relabel = dict(zip(written, zip(asym_ids, seq_ids, strict=True), strict=True))
        for column, values in _relabeled_struct_conn_partners(block[_STRUCT_CONN], relabel).items():
            block[_STRUCT_CONN][column] = values

    atom_site["label_asym_id"] = asym_ids
    atom_site["label_seq_id"] = seq_ids
    atom_site["label_entity_id"] = entity_ids
    for name, data in categories.items():
        add_category_to_cif(cif_file, data, name, overwrite=True)
    return tuple(categories)
