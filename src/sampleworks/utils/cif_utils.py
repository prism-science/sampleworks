import re
import tempfile
from collections import OrderedDict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from atomworks.io.utils.io_utils import load_any
from biotite.structure import AtomArrayStack
from biotite.structure.io.pdbx.cif import CIFCategory, CIFFile
from loguru import logger

from sampleworks.utils.atom_array_utils import (
    BLANK_ALTLOC_IDS,
    find_all_altloc_ids,
    load_with_author_numbering,
    model_conformer_ids,
    save_structure_to_cif,
    select_altloc,
)


# Extended PDB IDs use `pdb_` plus eight alphanumerics. Legacy IDs have four
# alphanumerics and start with a digit, which excludes folder names such as `TEST`.
RCSB_ID_PATTERN = re.compile(r"pdb_[A-Za-z0-9]{8}|[0-9][A-Za-z0-9]{3}")

_ATOM_SITE = "atom_site"


def find_altloc_selections(
    cif_file: Path | str,
    altloc_label: str = "label_alt_id",
    min_span: int = 5,
) -> tuple[list[str], list[str]]:
    """Find alternative location selections in a CIF file.

    Individual spans at least ``min_span`` residues long are returned as selection strings.
    A final union of the selection strings is returned and saved to a separate CSV by
    ``scripts/eval/find_altloc_selections.py``, one union per chain.

    The selections are in author numbering (``load_with_author_numbering``), like the selections
    the synthetic generators and the evaluation scripts apply.

    A multi-model ensemble that keeps altloc annotation is treated as one conformer per model.
    This means that atoms with non-blank altloc ID in the first model conceptually corresponds
    to altloc A atoms. Its spans are the contiguous runs of residues with non-blank altlocs.

    Parameters
    ----------
    cif_file : Path | str
        Path to the CIF file.
    altloc_label : str
        Label for alternative location identifier. Default is ``'label_alt_id'``.
        If you don't know it, search for ``"_atom_site"`` in your CIF file to identify it.
    min_span : int
        Minimum number of consecutive residues to consider an altloc selection.
        Spans of altlocs shorter than this are not returned as spans, but ARE included in
        the unions.

    Returns
    -------
    spans : list[str]
        One old-style selection per altloc span at least ``min_span`` residues long.
    unions : list[str]
        One atomworks-style selection per chain, covering every residue with an altloc in
        that chain regardless of span length.

    Examples
    --------
    For RCSB PDB entry 5SOP, this should return spans like
    ``['chain A and resi 125-137', ...]`` and unions like
    ``["chain_id == 'A' and ((res_id >= 3 and res_id <= 6) or ...)"]``.
    """
    cif_file = Path(cif_file)
    logger.info(f"Finding altloc selections for {cif_file}")
    structure = load_with_author_numbering(cif_file, extra_fields=["occupancy", altloc_label])

    # our other methods rely on the annotation "altloc_id" being present, so we'll add it here.
    structure.set_annotation("altloc_id", structure.get_annotation(altloc_label))

    altlocs = OrderedDict()
    if isinstance(structure, AtomArrayStack) and structure.stack_depth() > 1:
        # Multi-model ensemble: one conformer per model with altloc annotation. Atoms share the
        # altloc annotation across models (e.g. an atom cannot have blank altloc in model 1 but
        # altloc "X" in model 2).
        altk_mask = ~np.isin(structure.altloc_id, list(BLANK_ALTLOC_IDS))
        residues = sorted(
            set(zip(structure.chain_id[altk_mask], structure.res_id[altk_mask].tolist()))
        )
        for model_id in model_conformer_ids(structure.stack_depth()):
            altlocs[model_id] = residues
    else:
        for altloc_id in find_all_altloc_ids(structure):
            altk = select_altloc(structure, altloc_id=altloc_id)
            unique_altk = set((ch, res) for ch, res in zip(altk.chain_id, altk.res_id, strict=True))
            # probably unnecessary but making sure these are consistently ordered
            # FIXME? This is a little clunky. Perhaps should be hierarchical by chain then altloc?
            #   At some point though we'll do altloc selections using correlations/contacts
            #   so this is probably not a big deal.
            altlocs[altloc_id] = sorted(list(unique_altk))

    altloc_spans = list(find_consecutive_residues(altlocs))
    # FIXME use new style selection https://github.com/prism-science/sampleworks/issues/56
    # old style, more compact, selection
    spans = [
        f"chain {span.chain_id} and resi {span.start}-{span.end}"
        for span in altloc_spans
        if span.end - span.start >= min_span - 1
    ]
    return spans, chain_selections(altloc_spans)


class ResidueSpan(NamedTuple):
    """A run of consecutive residues of one chain that carry the same altloc identifiers.

    Attributes
    ----------
    chain_id
        Chain of the residues.
    start
        Residue number of the first residue.
    end
        Residue number of the last residue.
    altloc_ids
        Altloc identifiers that every residue of the run carries.
    ins_code
        ``None`` for residue numbers that are used without insertion codes. Otherwise the
        span is the one residue with this insertion code, which is ``""`` for the residue
        without a code at a residue number that other residues use with one.
    """

    chain_id: str
    start: int
    end: int
    altloc_ids: set
    ins_code: str | None = None


def chain_selections(spans: Iterable[ResidueSpan]) -> list[str]:
    """Write one atomworks selection per chain that selects the residues of the given spans.

    Parameters
    ----------
    spans
        Runs of consecutive residues, as ``find_consecutive_residues`` yields them.

    Returns
    -------
    list[str]
        One selection per chain, such as
        ``chain_id == 'A' and ((res_id >= 3 and res_id <= 6) or (res_id == 38))``.
    """
    clauses_by_chain: dict[str, list[str]] = {}
    for span in spans:
        if span.ins_code is not None:
            clause = f"(res_id == {span.start} and ins_code == '{span.ins_code}')"
        elif span.start == span.end:
            clause = f"(res_id == {span.start})"
        else:
            clause = f"(res_id >= {span.start} and res_id <= {span.end})"
        clauses_by_chain.setdefault(span.chain_id, []).append(clause)
    return [
        f"chain_id == '{chain}' and ({' or '.join(clauses)})"
        for chain, clauses in clauses_by_chain.items()
    ]


def find_consecutive_residues(
    altlocs: Mapping[Hashable, Sequence[tuple]],  # Ex: {'A': [('X', 1), ('X', 2), ('X', 3)]}
    allow_single: bool = False,
) -> Iterable[ResidueSpan]:
    """Find and yield spans of consecutive residues with the same set of altloc identifiers.

    This function processes a dictionary mapping alternate location identifiers (altlocs)
    to (chain_id, residue_id) tuples having that altloc. For each chain_id in the structure,
    it yields spans of consecutive residues when membership in altlocs changes
    or where a break in residue numbering occurs. The yielded spans include information about
    the chain, start residue, end residue, and the corresponding membership.

    A residue number that is used with an insertion code is never part of a longer span,
    because a range of residue numbers would select every residue with that number. Each
    residue at such a number is yielded as its own span with its insertion code.

    Parameters
    ----------
    altlocs : Mapping[Hashable, Sequence[tuple]]
        A dictionary where keys are alternate location identifiers and values are
        lists of tuples representing chain identifiers (str) and residue IDs (int),
        optionally followed by the insertion code (str) of the residue.
    allow_single : bool
        If True, also yield spans of residues that carry a single altloc identifier.
        By default only residues with two or more identifiers are yielded.

    Yields
    ------
    ResidueSpan
        The chain, start residue ID, end residue ID, a set of alternate location
        identifiers representing the membership in the span, and the insertion code.
        Spans are ordered by chain and then by residue ID.

    Examples
    --------
    For RCSB PDB entry 5SOP, this should yield::

        [('A', 3, 6, {'A', 'B'}),
         ('A', 10, 12, {'A', 'B'}),
         ('A', 20, 26, {'A', 'B'}),
         ('A', 28, 31, {'A', 'B'}),
         ('A', 38, 38, {'A', 'B'}),
         ('A', 42, 42, {'A', 'B'}),
         ('A', 44, 59, {'A', 'B'}),
         ('A', 87, 88, {'A', 'B'}),
         ('A', 97, 108, {'A', 'B'}),
         ('A', 113, 113, {'A', 'B'}),
         ('A', 125, 137, {'A', 'B', 'C'}),
         ('A', 138, 141, {'A', 'B'}),
         ('A', 155, 169, {'A', 'B'})]
    """
    # TODO create test cases from 5SOP and 7Z0E, low priority since this isn't a critical function
    #   and will likely change in the future anyway.
    #   https://github.com/prism-science/sampleworks/issues/111

    min_altlocs = 1 if allow_single else 2
    for chain in sorted({residue[0] for residues in altlocs.values() for residue in residues}):
        # (residue ID, insertion code) -> altloc identifiers that the residue carries
        membership: dict[tuple[int, str], set] = {}
        for altloc_id, residues in altlocs.items():
            for chain_id, res_id, *ins_code in residues:
                if chain_id == chain:
                    membership.setdefault((res_id, "".join(ins_code)), set()).add(altloc_id)
        numbers_with_code = {res_id for res_id, ins_code in membership if ins_code}

        # Yield spans when membership changes or there is a break in the residue number
        open_span = None
        for (res_id, ins_code), altloc_ids in sorted(membership.items(), key=lambda item: item[0]):
            has_code = res_id in numbers_with_code
            if (
                open_span is not None
                and open_span.ins_code is None
                and not has_code
                and res_id - open_span.end == 1
                and altloc_ids == open_span.altloc_ids
            ):
                open_span = open_span._replace(end=res_id)
                continue
            if open_span is not None:
                yield open_span
            open_span = None
            if len(altloc_ids) >= min_altlocs:
                span_code = ins_code if has_code else None
                open_span = ResidueSpan(chain, res_id, res_id, altloc_ids, span_code)
        if open_span is not None:
            yield open_span


def resolve_mixed_hetatm_atom_altlocs(cif_path: Path | str) -> Path:
    """Pre-process a CIF file where ATOM and HETATM records with different residue names
    share the same (chain, residue) position via different altloc IDs.

    This occurs when a residue has a modified form (e.g. CSO, cysteic acid) as some
    altlocs and the canonical form (e.g. CYS) as another altloc at the same sequence
    position. Atomworks treats these as two sequential residues rather than alternates,
    inserting a spurious extra residue into the sequence fed to Boltz2.

    Should Atomworks fix the underlying issue in the future, we should remove this method.

    The fix: for each affected position, remove the HETATM (modified) records and keep
    only the ATOM (canonical) records. Also cleans up the ``_struct_conn`` covale bonds
    referencing the removed residues, since ``save_structure_to_cif`` only writes
    ``_atom_site``.

    A warning is logged for every affected (chain, residue) position.

    Parameters
    ----------
    cif_path
        Path to the input CIF file.

    Returns
    -------
    Path
        Path to a fixed temporary CIF file if any positions were modified, or the
        original ``cif_path`` unchanged if no issues were found.
    """
    cif_path = Path(cif_path)
    atom_array = load_any(cif_path, altloc="all", extra_fields=["occupancy", "b_factor"])
    if isinstance(atom_array, AtomArrayStack):
        atom_array = atom_array[0]

    chain_id = atom_array.chain_id
    res_id = atom_array.res_id
    res_name = atom_array.res_name
    hetero = atom_array.hetero

    keep_mask = np.ones(len(atom_array), dtype=bool)
    found_any = False

    for chain in np.unique(chain_id):
        for rid in np.unique(res_id[chain_id == chain]):
            pos_mask = (chain_id == chain) & (res_id == rid)
            has_no_hetatm = np.any(~hetero[pos_mask])
            has_hetatm = np.any(hetero[pos_mask])

            if not (has_no_hetatm and has_hetatm):
                # there are either only HETATM or only ATOM records at this position, or none at all
                continue

            atom_res_names = np.unique(res_name[pos_mask & ~hetero])
            hetatm_res_names = np.unique(res_name[pos_mask & hetero])

            if set(atom_res_names) == set(hetatm_res_names):
                continue  # Same residue name on both — not the case we're fixing

            logger.warning(
                f"Chain {chain}, residue {rid}: found mixed ATOM {list(atom_res_names)} "
                f"and HETATM {list(hetatm_res_names)} records with different residue names "
                f"at the same sequence position. Removing HETATM records to prevent "
                f"atomworks from inserting a duplicate residue into the Boltz2 input sequence."
            )
            keep_mask[pos_mask & hetero] = False
            found_any = True

    if not found_any:
        return cif_path

    fixed_array = atom_array[keep_mask]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".cif", prefix="sampleworks_fixed_cif_", delete=False
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        save_structure_to_cif(fixed_array, tmp_path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError as error:
            logger.warning(
                f"Failed to remove temporary CIF after save failure: {tmp_path}: {error}"
            )
        raise

    logger.info(f"Wrote altloc-fixed CIF to temporary file: {tmp_path}")
    return tmp_path


def renumber_atom_site_ids(cif_file: CIFFile) -> None:
    """Renumber ``_atom_site.id`` values across all models in place.

    ``set_structure()`` copies and tiles an ``atom_id`` annotation for multi-model
    structures, which can produce duplicate category keys. Call this function after
    ``set_structure()`` on a single-block CIF file.

    Parameters
    ----------
    cif_file : CIFFile
        Single-block CIF file whose ``atom_site`` category is modified in place.
    """
    category = cif_file.block[_ATOM_SITE]
    category["id"] = np.arange(1, category.row_count + 1)


def add_category_to_cif(
    ciffile: CIFFile,
    data: dict[str, Any],
    category_name: str,
    overwrite: bool = False,
    block_name: str | None = None,
) -> None:
    """Add a custom category in-place to a CIFFile.

    Parameters
    ----------
    ciffile : CIFFile
        The CIF file object to modify.
    data : dict[str, Any]
        Dictionary with column names as keys and column data as values.
    category_name : str
        Name of the category to add (e.g., "custom_data").
    overwrite : bool, optional
        If False and the category already exists, raise RuntimeError. Default is False.
    block_name : str | None, optional
        Name of the block to add the category to. If None, check that there is only
        one block and add to that block. Default is None.

    Raises
    ------
    RuntimeError
        If category already exists and overwrite is False.
    ValueError
        If block_name is None but the file has multiple blocks, or if the specified
        block_name does not exist.

    Examples
    --------
    >>> from biotite.structure.io.pdbx.cif import CIFFile
    >>> ciffile = CIFFile.read("example.cif")  # assuming it contains a single block
    >>> data = {"id": [1, 2, 3], "value": ["a", "b", "c"]}
    >>> add_category_to_cif(ciffile, data, "my_custom_data")
    >>> print(ciffile.block["my_custom_data"].serialize())
    loop_
    _my_custom_data.id
    _my_custom_data.value
    1 a
    2 b
    3 c
    >>> data = {"sampleworks_version": "0.4.0", "pdb_id": "1L63"}
    >>> add_category_to_cif(ciffile, data, "sampleworks_metadata")
    >>> print(ciffile.block["sampleworks_metadata"].serialize())
    _sampleworks_metadata.sampleworks_version 0.4.0
    _sampleworks_metadata.pdb_id              1L63
    """
    # Determine which block to use
    if block_name is None:
        # CIFFile is a Mapping, so inherits .keys(), which ultimately iterates over blocks
        blocks = list(ciffile.keys())
        if len(blocks) == 0:
            raise ValueError("CIFFile has no blocks. Cannot add category.")
        elif len(blocks) > 1:
            raise ValueError(
                f"CIFFile has multiple blocks: {blocks}. Please specify block_name parameter."
            )
        block = ciffile[blocks[0]]
    else:
        if block_name not in ciffile:
            raise ValueError(f"Block '{block_name}' not found in CIFFile.")
        block = ciffile[block_name]

    # Check if a category with name category_name already exists
    if category_name in block and not overwrite:
        raise RuntimeError(
            f"Category '{category_name}' already exists in block with value: {block[category_name]}"
        )

    # Create and add the category--remove any None values, CIF requires non-null values
    category = CIFCategory(
        columns={k: _normalize_nulls(v) for k, v in data.items()}, name=category_name
    )
    block[category_name] = category


def _normalize_nulls(value: Any) -> Any:
    if isinstance(value, Iterable) and not isinstance(value, str | bytes):
        return ["?" if item is None else item for item in value]
    return "?" if value is None else value
