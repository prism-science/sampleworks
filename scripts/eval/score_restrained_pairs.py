"""Measure the restrained residue pairs in a guided ensemble against both deposited states.

A coevolutionary restraint asks for a residue pair that is far apart in the deposited state
(state A, the guidance input) to come into contact. For the synthetic A/B targets the
alternative state is known, so the question a run has to answer is whether the pair closed,
and whether it closed to roughly where state B puts it rather than past it.

Pairs are matched between structures by chain and residue id, not by position in the file,
because a predictor may drop or add residues relative to the deposit.

Usage::

    python scripts/eval/score_restrained_pairs.py contacts.json merged_AB.cif ensemble.cif [...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from atomworks.io.utils.io_utils import load_any


CONTACT_DISTANCE = 8.0
"""Angstrom below which a CB pair counts as in contact."""

CLOSURE_TOLERANCE = 0.5
"""Angstrom a pair must shrink by, relative to state A, to count as having closed at all."""


class BetaCarbons(NamedTuple):
    """Per-model CB positions (CA for glycine) and the residue each column belongs to."""

    residue_keys: list[str]
    coords: np.ndarray  # (n_models, n_residues, 3)
    residue_names: list[str]


def beta_carbons(structure_path: str | Path) -> BetaCarbons:
    """CB coordinates of every model in a structure, one column per residue.

    Glycine has no CB, so its CA stands in, which is what the Potts contact definition uses.

    Parameters
    ----------
    structure_path : str or Path
        An mmCIF or PDB file; multi-model files give one row per model.

    Returns
    -------
    BetaCarbons
        Residue keys of the form ``"<chain>:<res_id>"`` and coordinates shaped
        ``(n_models, n_residues, 3)``.
    """
    stack = load_any(str(structure_path), model=None)
    coords = np.asarray(stack.coord)
    if coords.ndim == 2:  # single-model file: give it a model axis
        coords = coords[None]
        first_model = stack
    else:
        first_model = stack[0]

    residue_keys = np.char.add(
        np.char.add(first_model.chain_id.astype(str), ":"),
        first_model.res_id.astype(str),
    )
    is_beta_carbon = first_model.atom_name == "CB"
    is_alpha_carbon = first_model.atom_name == "CA"

    kept_keys: list[str] = []
    kept_atoms: list[int] = []
    for key in dict.fromkeys(residue_keys):
        in_residue = residue_keys == key
        chosen = np.flatnonzero(in_residue & is_beta_carbon)
        if chosen.size == 0:
            chosen = np.flatnonzero(in_residue & is_alpha_carbon)
        if chosen.size:
            kept_keys.append(str(key))
            kept_atoms.append(int(chosen[0]))
    atom_indices = np.asarray(kept_atoms)
    kept_names = [str(name) for name in first_model.res_name[atom_indices]]
    return BetaCarbons(kept_keys, coords[:, atom_indices, :], kept_names)


class RestrainedPair(NamedTuple):
    """One attractive restraint, resolved to residues and measured in both deposited states."""

    key_i: str
    key_j: str
    distance_in_state_a: float
    distance_in_state_b: float
    lower: float
    upper: float


def resolve_pairs(contacts_path: Path, merged: BetaCarbons) -> list[RestrainedPair]:
    """Turn the restraint file's residue indices into residue keys and reference distances."""
    spec = json.loads(contacts_path.read_text())
    index_base = int(spec.get("index_base", 1))
    state_a, state_b = merged.coords[0], merged.coords[1]

    pairs: list[RestrainedPair] = []
    for restraint in spec.get("attractive", []):
        i = int(restraint["i"]) - index_base
        j = int(restraint["j"]) - index_base
        pairs.append(
            RestrainedPair(
                merged.residue_keys[i],
                merged.residue_keys[j],
                float(np.linalg.norm(state_a[i] - state_a[j])),
                float(np.linalg.norm(state_b[i] - state_b[j])),
                float(restraint.get("lower", 3.5)),
                float(restraint.get("upper", CONTACT_DISTANCE)),
            )
        )
    return pairs


def report_ensemble(label: str, ensemble: BetaCarbons, pairs: list[RestrainedPair]) -> None:
    """Print each restrained pair's spread across ensemble members against states A and B."""
    column_of = {key: n for n, key in enumerate(ensemble.residue_keys)}
    print()
    print(f"== {label}  members={ensemble.coords.shape[0]}")
    for pair in pairs:
        if pair.key_i not in column_of or pair.key_j not in column_of:
            print(f"   {pair.key_i}-{pair.key_j}: residue absent from this model")
            continue
        distances = np.linalg.norm(
            ensemble.coords[:, column_of[pair.key_i], :]
            - ensemble.coords[:, column_of[pair.key_j], :],
            axis=-1,
        )
        closed = int((distances < pair.distance_in_state_a - CLOSURE_TOLERANCE).sum())
        in_contact = int((distances < CONTACT_DISTANCE).sum())
        name = f"{pair.key_i}-{pair.key_j}"
        print(
            f"   {name:14s} A={pair.distance_in_state_a:6.2f} B={pair.distance_in_state_b:6.2f}"
            f"   ens median={np.median(distances):6.2f}"
            f" min={distances.min():6.2f} max={distances.max():6.2f}"
            f"   closed={closed}/{len(distances)} contact={in_contact}/{len(distances)}"
        )


def main() -> None:
    """Score every given ensemble against the restraints and the known alternative state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contacts_json", type=Path)
    parser.add_argument("merged_structure", type=Path, help="two-model A/B reference")
    parser.add_argument("ensembles", type=Path, nargs="+")
    parser.add_argument(
        "--label-from",
        default="",
        help="substring of each ensemble path; the text after it, up to the next '/6DUR', "
        "is used as that ensemble's label",
    )
    args = parser.parse_args()

    merged = beta_carbons(args.merged_structure)
    if merged.coords.shape[0] < 2:
        raise SystemExit("merged structure has fewer than two models")

    pairs = resolve_pairs(args.contacts_json, merged)
    print(f"{len(pairs)} attractive restraints, reference states from {args.merged_structure.name}")
    print()
    print(f"{'pair':16s} {'A':>7s} {'B':>7s} {'band':>12s}")
    for pair in pairs:
        band = f"{pair.lower}-{pair.upper}"
        name = f"{pair.key_i}-{pair.key_j}"
        print(
            f"{name:16s} {pair.distance_in_state_a:7.2f} "
            f"{pair.distance_in_state_b:7.2f} {band:>12s}"
        )

    for path in args.ensembles:
        label = str(path)
        if args.label_from and args.label_from in label:
            label = label.split(args.label_from, 1)[1].split("/6DUR")[0]
        report_ensemble(label, beta_carbons(path), pairs)


if __name__ == "__main__":
    main()
