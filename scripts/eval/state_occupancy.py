"""Ask which deposited conformer each ensemble member resembles, contact by contact.

A two-state restraint set holds contacts exclusive to each deposited conformer. A member that
satisfies the first state's exclusive contacts and not the second's is in the first state, and
the other way round; an ensemble has split when different members fall on different sides.

Checking this directly matters because an ensemble-coupled loss can reach zero without any
member reaching the second state: the r^-6 reduction is dominated by whichever member is
closest, so a restraint can read as satisfied when one member is merely near it by chance.
The loss value cannot tell those apart. Counting satisfied exclusive contacts per member can.

Usage::

    python scripts/eval/state_occupancy.py merged_AB.cif ensemble.cif [ensemble.cif ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_restrained_pairs import beta_carbons  # noqa: E402

CONTACT_DISTANCE = 8.0
"""Angstrom below which a CB pair (CA for glycine) counts as in contact."""

WELL_SEPARATED = 11.0
"""Angstrom beyond which a pair counts as clearly not in contact in the other state."""

MIN_SEQUENCE_SEPARATION = 5
"""Pairs closer than this along the chain are local structure, not folding information."""


def exclusive_pairs(
    state_one: np.ndarray, state_two: np.ndarray, cutoff: float, separated: float, gap: int
) -> np.ndarray:
    """Index pairs in contact in ``state_one`` and clearly apart in ``state_two``."""
    rows, cols = np.triu_indices(state_one.shape[0], k=gap)
    distance_one = np.linalg.norm(state_one[rows] - state_one[cols], axis=-1)
    distance_two = np.linalg.norm(state_two[rows] - state_two[cols], axis=-1)
    selected = (distance_one < cutoff) & (distance_two > separated)
    return np.stack([rows[selected], cols[selected]], axis=-1)


def satisfied_fraction(coords: np.ndarray, pairs: np.ndarray, cutoff: float) -> float:
    """Fraction of ``pairs`` that are in contact in one structure."""
    if len(pairs) == 0:
        return float("nan")
    distances = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=-1)
    return float((distances < cutoff).mean())


def main() -> None:
    """Report, per member, how much of each state's exclusive contact set it satisfies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merged_structure", type=Path, help="two-model A/B reference")
    parser.add_argument("ensembles", type=Path, nargs="+")
    parser.add_argument("--chain", default="A")
    parser.add_argument("--cutoff", type=float, default=CONTACT_DISTANCE)
    parser.add_argument("--separated", type=float, default=WELL_SEPARATED)
    parser.add_argument("--min-separation", type=int, default=MIN_SEQUENCE_SEPARATION)
    parser.add_argument("--label-from", default="")
    args = parser.parse_args()

    merged = beta_carbons(args.merged_structure)
    prefix = f"{args.chain}:"
    columns = [n for n, key in enumerate(merged.residue_keys) if key.startswith(prefix)]
    state_a = merged.coords[0][columns]
    state_b = merged.coords[1][columns]

    only_a = exclusive_pairs(
        state_a, state_b, args.cutoff, args.separated, args.min_separation
    )
    only_b = exclusive_pairs(
        state_b, state_a, args.cutoff, args.separated, args.min_separation
    )
    print(f"{len(only_a)} contacts exclusive to state A, {len(only_b)} exclusive to state B")
    print(
        f"deposit check -- state A satisfies A-only {satisfied_fraction(state_a, only_a, args.cutoff):.2f} "
        f"and B-only {satisfied_fraction(state_a, only_b, args.cutoff):.2f}; "
        f"state B satisfies A-only {satisfied_fraction(state_b, only_a, args.cutoff):.2f} "
        f"and B-only {satisfied_fraction(state_b, only_b, args.cutoff):.2f}"
    )

    for path in args.ensembles:
        label = str(path)
        if args.label_from and args.label_from in label:
            label = label.split(args.label_from, 1)[1].split("/5SOP")[0].split("/6DUR")[0]
        ensemble = beta_carbons(path)
        member_columns = [
            n for n, key in enumerate(ensemble.residue_keys) if key.startswith(prefix)
        ]
        print()
        print(f"== {label}  members={ensemble.coords.shape[0]}")
        for member in range(ensemble.coords.shape[0]):
            coords = ensemble.coords[member][member_columns]
            in_a = satisfied_fraction(coords, only_a, args.cutoff)
            in_b = satisfied_fraction(coords, only_b, args.cutoff)
            leans = "A" if in_a > in_b else "B" if in_b > in_a else "-"
            print(f"   member {member}: A-only {in_a:.2f}  B-only {in_b:.2f}   leans {leans}")


if __name__ == "__main__":
    main()
