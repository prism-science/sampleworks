"""Write model outputs with the chain, residue, and entity ids of the PDB entry they came from.

Model wrappers often renumber residues and drop entity metadata, so an output written as-is
cannot be compared residue by residue with the deposited mmCIF (the entry as deposited in the
PDB). This module finds each residue in the deposited mmCIF and writes the output with the
deposited label ids (``label_asym_id``, ``label_seq_id`` and ``label_entity_id``, the PDB
numbering of chains, sequence positions and entities) and the categories that describe its
polymer chains.
"""

from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, NamedTuple, Self, TypeVar

import numpy as np
from atomworks.io.transforms.categories import category_to_dict
from biotite.structure import (
    AtomArray,
    AtomArrayStack,
    get_residue_positions,
    get_residue_starts,
    spread_residue_wise,
)
from biotite.structure.info import get_from_ccd
from biotite.structure.io.pdbx import set_structure
from biotite.structure.io.pdbx.cif import CIFBlock, CIFCategory, CIFFile
from loguru import logger

from sampleworks.utils.atom_array_utils import closest_canonical_amino_acid
from sampleworks.utils.cif_utils import add_category_to_cif
from sampleworks.utils.sequence import align_to_sequence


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


_Label = tuple[str, str, str]  # deposited (label_asym_id, label_seq_id, label_entity_id)

# Deposited label ids of each atom; the deposit_ prefix keeps them apart from label_*
# annotations that readers load from an input file.
DEPOSIT_LABEL_ANNOTATIONS = (
    "deposit_label_asym_id",
    "deposit_label_seq_id",
    "deposit_label_entity_id",
)
# Each atom's deposited pdbx_nonpoly_scheme row, -1 outside the deposit's ligands and waters.
_DEPOSIT_NONPOLY_ROW = "deposit_nonpoly_row"


@dataclass(frozen=True)
class _PolySeqSchemePosition:
    """One deposited polymer position: the ``pdbx_poly_seq_scheme`` row(s) of one residue.

    Fields are named after the scheme's columns. A residue at this position takes ``asym_id``,
    ``seq_id`` and ``entity_id`` as its ``label_asym_id``, ``label_seq_id`` and
    ``label_entity_id``, and ``pdb_strand_id``, ``pdb_seq_num`` and ``pdb_ins_code`` as its
    ``auth_asym_id``, ``auth_seq_id`` and ``pdbx_PDB_ins_code``.

    Attributes
    ----------
    asym_id, entity_id : str
        Label chain and entity.
    seq_id : str
        Position in the entity's ``entity_poly_seq`` (its ``num``), counting from 1. It has
        no insertion code; only author numbering does.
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
    """List every deposited polymer position, resolved or not, in scheme order.

    Parameters
    ----------
    block : CIFBlock
        Deposited block with ``pdbx_poly_seq_scheme``.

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


@dataclass(frozen=True)
class Deposit:
    """A deposited mmCIF, read once and reused to label many output structures.

    Attributes
    ----------
    block : CIFBlock
        Data block of the deposited mmCIF; its polymer categories are copied into outputs.
    monomers : frozenset[str]
        Canonical names of the monomers listed in ``entity_poly_seq``, used to tell modified
        residues from ligands.
    scheme : tuple[_PolySeqSchemePosition, ...]
        Its polymer positions in ``pdbx_poly_seq_scheme`` order (``_scheme_positions``).
    nonpoly : dict[str, Any]
        Its ``pdbx_nonpoly_scheme`` columns, empty when it has none.
    """

    block: CIFBlock
    monomers: frozenset[str]
    scheme: tuple[_PolySeqSchemePosition, ...]
    nonpoly: dict[str, Any]

    @cached_property
    def chain_positions(self) -> dict[str, tuple[_PolySeqSchemePosition, ...]]:
        """Polymer positions of each deposited chain in ``scheme`` order, by ``asym_id``."""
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


_Structure = TypeVar("_Structure", AtomArray, AtomArrayStack)


class _Residues(NamedTuple):
    """Annotations of each residue in an atom array, used to find it in the deposited mmCIF.

    Every field has shape ``(n_residues,)``.

    Attributes
    ----------
    chain_id, res_id, ins_code, res_name : np.ndarray
        Residue annotations, with ``res_id`` as strings.
    hetero : np.ndarray
        Whether the residue is written as ``HETATM``.
    polymer : np.ndarray
        Whether the residue belongs to a polymer chain.
    """

    chain_id: np.ndarray
    res_id: np.ndarray
    ins_code: np.ndarray
    res_name: np.ndarray
    hetero: np.ndarray
    polymer: np.ndarray


def _residues(atom_array: AtomArray | AtomArrayStack, deposit: Deposit) -> _Residues:
    """Collect the annotations of each residue and decide which residues are polymer.

    A residue is polymer when it is written as ``ATOM``, or when it is a ``HETATM`` whose
    canonical name is listed in the deposited ``entity_poly_seq`` (a modified residue such as
    MSE). Membership is decided by name, not residue number, because ligand numbers can fall
    inside the sequence range of a chain.

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure to describe.
    deposit : Deposit
        Deposited mmCIF the residues will be placed in.

    Returns
    -------
    _Residues
        One entry per residue, in residue order.
    """
    starts = get_residue_starts(atom_array)
    res_name = atom_array.res_name[starts]
    hetero = atom_array.hetero[starts]
    listed = np.array(
        [_canonical_monomer(str(name)) in deposit.monomers for name in res_name], dtype=bool
    )
    return _Residues(
        chain_id=atom_array.chain_id[starts],
        res_id=atom_array.res_id[starts].astype(str),
        ins_code=atom_array.ins_code[starts],
        res_name=res_name,
        hetero=hetero,
        polymer=~hetero | listed,
    )


def _positions_by_lookup(
    keys: list[tuple[str, ...]],
    lookup: dict[tuple[str, ...], _PolySeqSchemePosition],
    residues: _Residues,
) -> list[_PolySeqSchemePosition | None]:
    """Place residues by looking their keys up among the deposited positions.

    Parameters
    ----------
    keys : list[tuple[str, ...]]
        Lookup key per residue.
    lookup : dict[tuple[str, ...], _PolySeqSchemePosition]
        Deposited positions by key.
    residues : _Residues
        The residues ``keys`` describe.

    Returns
    -------
    list[_PolySeqSchemePosition | None]
        Deposited position per residue, ``None`` for residues outside the scheme (e.g.
        ligands).

    Raises
    ------
    ValueError
        If a non-``HETATM`` residue has no position, a residue's name is not one of its
        position's monomers, or no residue is placed.
    """
    unmatched = {
        key for key, hetero in zip(keys, residues.hetero) if not hetero and key not in lookup
    }
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} residue(s) have no deposited pdbx_poly_seq_scheme row, "
            f"e.g. {sorted(unmatched)[:3]}"
        )
    renamed = {
        (key, name)
        for key, name, polymer in zip(keys, residues.res_name, residues.polymer)
        if polymer and key in lookup and _canonical_monomer(name) not in lookup[key].monomers
    }
    if renamed:
        raise ValueError(f"Residue names disagree with the deposit, e.g. {sorted(renamed)[:3]}")
    positions = [
        lookup.get(key) if polymer else None for key, polymer in zip(keys, residues.polymer)
    ]
    if not any(positions):
        raise ValueError("Output has no polymer residues")
    return positions


def _positions_by_alignment(
    residues: _Residues, scheme: tuple[_PolySeqSchemePosition, ...]
) -> list[_PolySeqSchemePosition | None]:
    """Place residues by aligning each chain's sequence to a deposited chain's.

    The fallback when the residues keep neither the deposit's author nor its label numbering,
    e.g. a model that numbers from 1. Each chain is aligned to the deposited chains whose
    ``pdbx_poly_seq_scheme.asym_id`` or ``pdb_strand_id`` equals its name, and must fit exactly
    one. Either id can appear: an input read from an RCSB CIF brings label chain ids, a density
    input author ones. Names are compared after canonicalizing (``MSE -> MET``), and any
    monomer of a microheterogeneity site (several monomers at one position) matches.

    Chains are taken one by one, not merged per entity: a model numbers each chain from 1, so
    two copies of one entity resolved over different ranges share numbers but not residues.

    Parameters
    ----------
    residues : _Residues
        Residues to place.
    scheme : tuple[_PolySeqSchemePosition, ...]
        Deposited positions (``Deposit.scheme``).

    Returns
    -------
    list[_PolySeqSchemePosition | None]
        Deposited position per residue, ``None`` for non-polymer residues.

    Raises
    ------
    ValueError
        If no chain has polymer residues, a chain has conflicting names for one residue, fits
        a deposited chain in several equally good ways, does not fit exactly one deposited
        chain of its name, or two chains fit the same one.
    """
    chain_positions: dict[str, list[_PolySeqSchemePosition]] = {}  # asym_id -> scheme order
    for position in scheme:
        chain_positions.setdefault(position.asym_id, []).append(position)
    positions: list[_PolySeqSchemePosition | None] = [None] * len(residues.chain_id)
    output_chain_by_asym_id: dict[str, str] = {}
    for chain in dict.fromkeys(residues.chain_id):
        rows = np.flatnonzero((residues.chain_id == chain) & residues.polymer)
        if rows.size == 0:
            continue  # ligands and waters
        names: dict[tuple[int, str], str] = {}  # (number, insertion code) -> name
        for row in rows:
            key = (int(residues.res_id[row]), str(residues.ins_code[row]))
            if key in names and names[key] != residues.res_name[row]:
                raise ValueError(f"Output chain {chain} has conflicting names for residue {key}")
            names[key] = str(residues.res_name[row])
        # Stable: residues sharing a number keep their order (14, 14A, 14B; thrombin's 1H ... 1).
        sequence_keys = sorted(names, key=lambda key: key[0])
        observed = [_canonical_monomer(names[key]) for key in sequence_keys]
        fits: dict[str, np.ndarray] = {}  # asym_id -> index in its chain of each residue
        ambiguous: list[str] = []
        for asym_id, deposited in chain_positions.items():
            # The name is ambiguous when it is one copy's label id and another's author id.
            if chain not in (asym_id, deposited[0].pdb_strand_id):
                continue
            # Output numbering says nothing about the deposit's gaps.
            indices, ambiguous_at = align_to_sequence(
                observed, [position.monomers for position in deposited], None, None
            )
            if np.any(indices < 0):  # -1: no embedding in this chain
                continue
            if ambiguous_at is None:
                fits[asym_id] = indices
            else:
                ambiguous.append(
                    f"chain {asym_id} around position {deposited[ambiguous_at].seq_id}"
                )
        if not fits and ambiguous:
            raise ValueError(
                f"Output chain {chain} fits the deposited sequence in several equally good ways "
                f"({'; '.join(ambiguous)}): a gap inside a run of repeated residues cannot be "
                "placed from the sequence alone"
            )
        if len(fits) != 1:
            raise ValueError(
                f"Output chain {chain} names deposited chains {sorted(fits)} that contain its "
                "sequence, not exactly one"
            )
        ((asym_id, indices),) = fits.items()
        if asym_id in output_chain_by_asym_id:
            raise ValueError(
                f"Output chains {output_chain_by_asym_id[asym_id]} and {chain} both name "
                f"chain {asym_id}"
            )
        output_chain_by_asym_id[asym_id] = str(chain)
        position_of = dict(
            zip(sequence_keys, (chain_positions[asym_id][index] for index in indices), strict=True)
        )
        for row in rows:
            positions[row] = position_of[(int(residues.res_id[row]), str(residues.ins_code[row]))]
    if not output_chain_by_asym_id:
        raise ValueError("Output has no polymer chains")
    return positions


def _one_residue_per_position(
    positions: list[_PolySeqSchemePosition | None], atom_array: AtomArray | AtomArrayStack
) -> list[_PolySeqSchemePosition | None]:
    """Check that no two residues take the same deposited position and monomer.

    Two residues a match cannot tell apart (e.g. one the model built, numbered like a resolved
    one) give one position and monomer to two atoms of the same name. Different monomers at
    one position are the deposit's microheterogeneity (a CYS/CSO site) and are allowed, as are
    altlocs.

    Parameters
    ----------
    positions : list[_PolySeqSchemePosition | None]
        Deposited position per residue of ``atom_array``.
    atom_array : AtomArray | AtomArrayStack
        The placed structure.

    Raises
    ------
    ValueError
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
        raise ValueError(
            f"{len(shared)} deposited position(s) name several residues, e.g. {shared[:3]}"
        )
    return positions


def _resolve_deposit_positions(
    atom_array: AtomArray | AtomArrayStack, deposit: Deposit
) -> list[_PolySeqSchemePosition | None]:
    """Find each residue's deposited ``pdbx_poly_seq_scheme`` position.

    Three matches are tried in turn: ``(chain_id, res_id, ins_code)`` as the deposit's author
    ids, ``(chain_id, res_id)`` as its label chain and position, then sequence alignment
    (``_positions_by_alignment``). The first that places every polymer residue, and no two at
    one position (``_one_residue_per_position``), wins.

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure to place.
    deposit : Deposit
        Deposited mmCIF to place it in.

    Returns
    -------
    list[_PolySeqSchemePosition | None]
        Deposited position per residue, ``None`` for non-polymer residues.

    Raises
    ------
    ValueError
        If no match places every residue; the message gives each one's reason.

    Notes
    -----
    Which ids the residues carry is inferred, not recorded: inputs are loaded without saying
    whether they were read by label or author ids. Author ids are tried first, so residues
    whose label ids also read as valid author ids, with matching names, are placed by author
    ids.
    """
    residues = _residues(atom_array, deposit)
    scheme = deposit.scheme
    errors: list[str] = []
    try:
        keys = list(zip(residues.chain_id, residues.res_id, residues.ins_code, strict=True))
        author_keys = Counter(position.author_key for position in scheme)
        shared = sorted({key for key in keys if author_keys[key] > 1})
        if shared:
            raise ValueError(
                f"{len(shared)} residue(s) have author ids that several deposited positions "
                f"share, e.g. {shared[:3]}"
            )
        positions = _positions_by_lookup(keys, {p.author_key: p for p in scheme}, residues)
        return _one_residue_per_position(positions, atom_array)
    except ValueError as error:
        errors.append(f"author lookup: {error}")
    try:
        keys = list(zip(residues.chain_id, residues.res_id, strict=True))
        positions = _positions_by_lookup(keys, {(p.asym_id, p.seq_id): p for p in scheme}, residues)
        return _one_residue_per_position(positions, atom_array)
    except ValueError as error:
        errors.append(f"label lookup: {error}")
    try:
        positions = _positions_by_alignment(residues, scheme)
        return _one_residue_per_position(positions, atom_array)
    except ValueError as error:
        errors.append(f"sequence alignment: {error}")
    raise ValueError("; ".join(errors))


def _walk_deposited_positions(
    atom_array: AtomArray | AtomArrayStack,
    known: list[_PolySeqSchemePosition | None],
    deposit: Deposit,
) -> list[_PolySeqSchemePosition | None]:
    """Place each polymer residue without a position from the nearest placed one in its chain.

    A residue ``k`` polymer residues from the nearest placed residue of its chain (before it,
    else after) takes the position ``k`` steps from that residue's in its deposited chain's
    ``pdbx_poly_seq_scheme`` order. That order follows the deposit's numbering through skips
    and insertion codes (thrombin's 149A-149E), which counting residue numbers does not.

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure whose residues ``known`` describes, e.g. a model with built residues.
    known : list[_PolySeqSchemePosition | None]
        Deposited position per residue, ``None`` where unknown.
    deposit : Deposit
        The deposit to place them in.

    Returns
    -------
    list[_PolySeqSchemePosition | None]
        Deposited position per residue, ``None`` for non-polymer residues.

    Raises
    ------
    ValueError
        If a chain has no placed residue, a residue would fall outside its deposited chain or
        names a monomer its position does not list, or two residues share a position
        (``_one_residue_per_position``).
    """
    residues = _residues(atom_array, deposit)
    chain_positions: dict[str, list[_PolySeqSchemePosition]] = {}  # asym_id -> scheme order
    for position in deposit.scheme:
        chain_positions.setdefault(position.asym_id, []).append(position)
    index_of = {
        (position.asym_id, position.seq_id): index
        for positions in chain_positions.values()
        for index, position in enumerate(positions)
    }
    positions = list(known)
    for chain in dict.fromkeys(residues.chain_id):
        rows = np.flatnonzero((residues.chain_id == chain) & residues.polymer)
        if rows.size == 0:
            continue  # ligands and waters
        placed = np.flatnonzero([positions[row] is not None for row in rows])  # ranks in rows
        if placed.size == 0:
            raise ValueError(f"Chain {chain} has no residue placed in the deposit")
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
            name = str(residues.res_name[row])
            residue = f"{name} {chain} {residues.res_id[row]}{residues.ins_code[row]}"
            if not 0 <= index < len(deposited):
                raise ValueError(f"{residue} lies outside deposited chain {anchor.asym_id}")
            if _canonical_monomer(name) not in deposited[index].monomers:
                raise ValueError(
                    f"{residue} lands on deposited {sorted(deposited[index].monomers)} at "
                    f"{anchor.asym_id} {deposited[index].seq_id}"
                )
            positions[row] = deposited[index]
    _one_residue_per_position(positions, atom_array)
    return positions


def _match_deposited_ligands(
    residues: _Residues, positions: list[_PolySeqSchemePosition | None], nonpoly: dict[str, Any]
) -> dict[int, int]:
    """Match residues without a polymer position to the deposit's ``pdbx_nonpoly_scheme`` rows.

    A residue matches a scheme row when its ``res_id``, ``ins_code`` and ``res_name`` equal the
    row's ``pdb_seq_num``, ``pdb_ins_code`` and ``mon_id``, and its ``chain_id`` is the row's
    ``asym_id`` or ``pdb_strand_id`` (the input may carry either). Residues without a match,
    such as a ligand the deposit lacks, are left out.

    Parameters
    ----------
    residues : _Residues
        Residues to match.
    positions : list[_PolySeqSchemePosition | None]
        Deposited polymer position per residue; only residues without one are matched.
    nonpoly : dict[str, Any]
        Deposited ``pdbx_nonpoly_scheme`` columns, empty when the deposit has none.

    Returns
    -------
    dict[int, int]
        Residue index -> ``pdbx_nonpoly_scheme`` row index.

    Raises
    ------
    ValueError
        If a residue matches several scheme rows.
    """
    if not nonpoly:
        return {}
    candidates: dict[tuple[str, ...], set[int]] = {}  # (chain, number, code, monomer) -> rows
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
        for chain in (asym, strand):
            candidates.setdefault((chain, number, code, monomer), set()).add(index)
    ligands: dict[int, int] = {}
    for residue, (position, *key) in enumerate(
        zip(
            positions,
            residues.chain_id,
            residues.res_id,
            residues.ins_code,
            residues.res_name,
            strict=True,
        )
    ):
        matches = candidates.get(tuple(key), set()) if position is None else set()
        if len(matches) > 1:
            raise ValueError(f"{key[3]} {key[0]} {key[1]}{key[2]} names several deposited ligands")
        if matches:
            (ligands[residue],) = matches
    return ligands


def _new_entity_ids(reference_block: CIFBlock, residue_names: list[str]) -> dict[str, str]:
    """Number one new entity per residue name, after the deposit's highest entity id.

    Parameters
    ----------
    reference_block : CIFBlock
        Deposited block with ``entity``.
    residue_names : list[str]
        Names of residues the deposit does not list.

    Returns
    -------
    dict[str, str]
        Residue name -> new entity id.
    """
    deposited = [int(entity_id) for entity_id in reference_block[_ENTITY]["id"].as_array(str)]
    first = max(deposited, default=0) + 1
    return {name: str(first + i) for i, name in enumerate(sorted(set(residue_names)))}


def place_in_deposit(
    model_atom_array: AtomArray,
    input_atom_array: AtomArray,
    model_indices: np.ndarray,
    input_indices: np.ndarray,
    deposit: Deposit,
) -> AtomArray:
    """Annotate a model with deposited ids through the input it was matched to.

    The input's residues are placed in the deposit (``_resolve_deposit_positions``), each model
    residue with a matched atom takes its input residue's position, and the residues the model
    built are placed from their neighbors along the deposited chain
    (``_walk_deposited_positions``).

    Parameters
    ----------
    model_atom_array : AtomArray
        Model topology, ``n_model`` atoms.
    input_atom_array : AtomArray
        Input topology the model was matched to, ``n_input`` atoms.
    model_indices, input_indices : np.ndarray
        Matched atoms, ``(n_common,)`` indices into each array (``AtomReconciler``).
    deposit : Deposit
        The deposit the input came from.

    Returns
    -------
    AtomArray
        Annotated copy of ``model_atom_array`` (``annotate_deposit_ids``).

    Raises
    ------
    ValueError
        If the input cannot be placed, or a model residue cannot.

    Notes
    -----
    A model residue whose atoms match two input residues takes the position of the first,
    without checking that the two agree; only the one-residue-per-position check
    (``_one_residue_per_position``) would catch a resulting clash.
    """
    input_positions = _resolve_deposit_positions(input_atom_array, deposit)
    model_residue = get_residue_positions(model_atom_array, model_indices)  # (n_common,)
    input_residue = get_residue_positions(input_atom_array, input_indices)  # (n_common,)
    known: list[_PolySeqSchemePosition | None] = [None] * len(get_residue_starts(model_atom_array))
    for residue, matched in zip(model_residue, input_residue, strict=True):
        # A model residue matched to atoms of two input residues keeps the first one's position.
        known[residue] = known[residue] or input_positions[matched]
    positions = _walk_deposited_positions(model_atom_array, known, deposit)
    return annotate_deposit_ids(model_atom_array, deposit, positions)


def annotate_deposit_ids(
    atom_array: _Structure,
    deposit: Deposit,
    positions: list[_PolySeqSchemePosition | None] | None = None,
) -> _Structure:
    """Return a copy of ``atom_array`` carrying each residue's deposited ids.

    A polymer residue takes its position's author ids as ``chain_id``, ``res_id`` and
    ``ins_code``, and its label ids as the ``DEPOSIT_LABEL_ANNOTATIONS``. A ligand or water the
    deposit's ``pdbx_nonpoly_scheme`` lists (``_match_deposited_ligands``) takes that row's ids
    the same way, and its row as ``_DEPOSIT_NONPOLY_ROW``. Any other residue keeps its ids under
    a new entity per residue name (``_new_entity_ids``), so it cannot claim a deposited entity.
    Residues outside the polymer have no sequence position (``.``).

    Parameters
    ----------
    atom_array : AtomArray | AtomArrayStack
        Structure to annotate.
    deposit : Deposit
        The deposit to place them in.
    positions : list[_PolySeqSchemePosition | None] | None
        Deposited position per residue; found with ``_resolve_deposit_positions`` when omitted.

    Returns
    -------
    AtomArray | AtomArrayStack
        Annotated copy.

    Raises
    ------
    ValueError
        If ``positions`` is omitted and the residues cannot be placed, or a ligand matches
        several deposited ones.
    """
    if positions is None:
        positions = _resolve_deposit_positions(atom_array, deposit)
    reference_block = deposit.block
    residues = _residues(atom_array, deposit)
    nonpoly = deposit.nonpoly
    ligands = _match_deposited_ligands(residues, positions, nonpoly)
    new_entity_ids = _new_entity_ids(
        reference_block,
        [
            str(name)
            for residue, (position, name) in enumerate(zip(positions, residues.res_name))
            if position is None and residue not in ligands
        ],
    )
    # (author chain, number, insertion code), (label asym, seq, entity) per residue
    residue_ids: list[tuple[tuple[str, int, str], _Label]] = []
    for residue, (position, chain, number, code, name) in enumerate(
        zip(
            positions,
            residues.chain_id,
            residues.res_id,
            residues.ins_code,
            residues.res_name,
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
            residue_ids.append(
                (
                    (str(chain), int(number), str(code)),
                    (str(chain), _INAPPLICABLE, new_entity_ids[str(name)]),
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
) -> dict[str, dict[str, list[str]]]:
    """Select the deposited rows that describe the chains, entities and ligands in an output.

    ``entity``, ``entity_poly`` and ``entity_poly_seq`` rows are kept for the entities in
    ``polymer_labels``, and ``struct_asym`` and ``pdbx_poly_seq_scheme`` rows for its chains;
    ``entity`` and ``struct_asym`` also for the ligands, whose ``pdbx_nonpoly_scheme`` rows are
    kept too. The scheme's ``auth_seq_num`` and ``auth_mon_id`` are filled at modeled
    positions and ``?`` elsewhere.

    Parameters
    ----------
    reference_block : CIFBlock
        Block of the deposited mmCIF.
    polymer_labels : set[_Label]
        Deposited labels of the output's polymer residues.
    nonpoly : dict[str, Any]
        Deposited ``pdbx_nonpoly_scheme`` columns, empty when the deposit has none.
    ligand_rows : list[int]
        Sorted ``pdbx_nonpoly_scheme`` rows of the output's deposited ligands.

    Returns
    -------
    dict[str, dict[str, list[str]]]
        Category name -> carried columns.
    """
    asym_ids = {asym_id for asym_id, _, _ in polymer_labels}
    entity_ids = {entity_id for _, _, entity_id in polymer_labels}
    ligand_asym_ids = {str(nonpoly["asym_id"][row]) for row in ligand_rows}
    ligand_entity_ids = {str(nonpoly["entity_id"][row]) for row in ligand_rows}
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
    KeyError
        If a bond partner is not a residue in ``relabel``.
    """
    partner_labels: dict[str, np.ndarray] = {}
    for partner in (1, 2):
        partners = zip(
            struct_conn[f"ptnr{partner}_label_asym_id"].as_array(str),
            struct_conn[f"ptnr{partner}_label_seq_id"].as_array(str),
            _blank_to_empty(struct_conn[f"pdbx_ptnr{partner}_PDB_ins_code"].as_array(str)),
            struct_conn[f"ptnr{partner}_label_comp_id"].as_array(str),
            strict=True,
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
    the polymer metadata of the entry. ``set_structure`` writes the atoms of a structure
    annotated by ``annotate_deposit_ids``; then

    - ``label_asym_id``, ``label_seq_id`` and ``label_entity_id`` in ``atom_site`` are set to
      the deposited ids, and ``struct_conn`` bond partners are updated to match;
    - the deposited rows for the chains, entities and ligands present are copied
      (``_carried_categories``);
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
        If ``atom_array`` lacks the ``DEPOSIT_LABEL_ANNOTATIONS`` or has no deposited polymer
        residue.
    KeyError
        If a ``struct_conn`` bond partner is not a written residue.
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
        raise ValueError("Output has no deposited polymer residues")

    ligand_rows = sorted(set(atom_array.get_annotation(_DEPOSIT_NONPOLY_ROW).tolist()) - {-1})

    # Copy the deposited rows for the chains present, plus monomers the model adds.
    categories = _carried_categories(reference_block, polymer_labels, deposit.nonpoly, ligand_rows)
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
