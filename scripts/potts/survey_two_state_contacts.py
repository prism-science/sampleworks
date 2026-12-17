"""Find targets whose two deposited conformers each hold contacts the other lacks.

A positive control for ensemble guidance needs a target where no single conformer satisfies
every restraint. Contacts exclusive to one state are not enough on their own: if they all
belong to the same conformer, that conformer satisfies the whole set and a correct ensemble
loss would return one state. Both directions have to be non-empty.

This ranks a directory of targets by how well they meet that condition, so a control can be
chosen on evidence rather than on which target was already at hand.

Usage::

    python scripts/potts/survey_two_state_contacts.py /path/to/synthetic_data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from score_restrained_pairs import beta_carbons  # noqa: E402


CONTACT_DISTANCE = 8.0
"""Angstrom below which a CB pair (CA for glycine) counts as in contact."""

WELL_SEPARATED = 11.0
"""Angstrom beyond which a pair counts as clearly not in contact in the other state."""

MIN_SEQUENCE_SEPARATION = 5
"""Pairs closer than this along the chain are local structure, not folding information."""


def count_exclusive(
    state_one: np.ndarray,
    state_two: np.ndarray,
    cutoff: float,
    separated: float,
    min_separation: int,
) -> int:
    """How many pairs are in contact in ``state_one`` and clearly apart in ``state_two``."""
    n_residues = state_one.shape[0]
    rows, cols = np.triu_indices(n_residues, k=min_separation)
    distance_one = np.linalg.norm(state_one[rows] - state_one[cols], axis=-1)
    distance_two = np.linalg.norm(state_two[rows] - state_two[cols], axis=-1)
    return int(((distance_one < cutoff) & (distance_two > separated)).sum())


def main() -> None:
    """Rank targets by the weaker of their two exclusive-contact counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synthetic_root", type=Path)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--cutoff", type=float, default=CONTACT_DISTANCE)
    parser.add_argument("--separated", type=float, default=WELL_SEPARATED)
    parser.add_argument("--min-separation", type=int, default=MIN_SEQUENCE_SEPARATION)
    args = parser.parse_args()

    prefix = f"{args.chain}:"
    rows: list[tuple[str, int, int]] = []
    unreadable: list[str] = []
    for target_dir in sorted(p for p in args.synthetic_root.iterdir() if p.is_dir()):
        merged = list(target_dir.glob("*merged_AB_ensemble_sf_input.cif"))
        if not merged:
            continue
        try:
            states = beta_carbons(merged[0])
        except Exception:  # a target whose file cannot be parsed should not stop the survey
            unreadable.append(target_dir.name)
            continue
        if states.coords.shape[0] < 2:
            continue
        columns = [n for n, key in enumerate(states.residue_keys) if key.startswith(prefix)]
        if not columns:
            continue
        state_a = states.coords[0][columns]
        state_b = states.coords[1][columns]
        rows.append(
            (
                target_dir.name,
                count_exclusive(state_a, state_b, args.cutoff, args.separated, args.min_separation),
                count_exclusive(state_b, state_a, args.cutoff, args.separated, args.min_separation),
            )
        )

    rows.sort(key=lambda row: (-min(row[1], row[2]), -(row[1] + row[2])))
    print(f"contact < {args.cutoff} A in one state, > {args.separated} A in the other")
    print(f"{'target':8s} {'A-only':>7s} {'B-only':>7s} {'weaker':>7s}")
    for name, a_only, b_only in rows:
        print(f"{name:8s} {a_only:7d} {b_only:7d} {min(a_only, b_only):7d}")

    usable = [row for row in rows if row[1] > 0 and row[2] > 0]
    print()
    print(f"{len(usable)} of {len(rows)} targets have exclusive contacts in both directions")
    if usable:
        best = usable[0]
        print(f"best control: {best[0]} ({best[1]} A-only, {best[2]} B-only)")
    else:
        print("none usable as a two-state positive control at these thresholds")
    if unreadable:
        print(f"unreadable: {', '.join(unreadable)}")


if __name__ == "__main__":
    main()
