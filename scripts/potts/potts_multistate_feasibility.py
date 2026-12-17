"""Ask whether a Potts model's predicted contacts need more than one structure to satisfy.

A coevolutionary contact prediction is a set of residue pairs believed to touch. For a protein
with a single fold, one structure accounts for essentially all of them. For a protein that
visits two conformations, some predicted pairs touch only in one state and some only in the
other, and no single structure can satisfy both groups at once. That second case is the
premise of ensemble guidance from contact restraints: without it, a correct ensemble loss has
no reason to produce more than one state.

This script measures which case a target is in, using the two deposited conformers as ground
truth, and costs nothing but a file read.

Usage::

    python scripts/potts/potts_multistate_feasibility.py potts.npz merged_AB.cif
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

MIN_SEQUENCE_SEPARATION = 5
"""Pairs closer than this along the chain are local structure, not folding information."""


def ranked_pairs(
    coupling: np.ndarray, how_many: int, min_separation: int
) -> list[tuple[int, int, float]]:
    """The most strongly coupled residue pairs, strongest first.

    Parameters
    ----------
    coupling : ndarray, shape (n_positions, n_positions)
        A symmetric coupling-strength matrix, normally the APC-corrected Frobenius norm.
    how_many : int
        Number of pairs to return.
    min_separation : int
        Minimum separation along the sequence; closer pairs are discarded.

    Returns
    -------
    list of (i, j, strength)
        Zero-based position indices with i < j.
    """
    n = coupling.shape[0]
    rows, cols = np.triu_indices(n, k=min_separation)
    strengths = coupling[rows, cols]
    order = np.argsort(strengths)[::-1][:how_many]
    return [(int(rows[k]), int(cols[k]), float(strengths[k])) for k in order]


def main() -> None:
    """Classify each predicted contact by which deposited state can satisfy it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("potts_npz", type=Path)
    parser.add_argument("merged_structure", type=Path, help="two-model A/B reference")
    parser.add_argument(
        "--top",
        type=int,
        default=0,
        help="How many top-ranked pairs to score; 0 means one per residue (top-L)",
    )
    parser.add_argument("--cutoff", type=float, default=CONTACT_DISTANCE)
    parser.add_argument("--min-separation", type=int, default=MIN_SEQUENCE_SEPARATION)
    parser.add_argument(
        "--matrix",
        default="apc",
        help="Which array in the npz to rank by (apc, frob or zscore)",
    )
    args = parser.parse_args()

    model = np.load(args.potts_npz, allow_pickle=True)
    coupling = model[args.matrix]
    n_positions = coupling.shape[0]

    merged = beta_carbons(args.merged_structure)
    if merged.coords.shape[0] < 2:
        raise SystemExit("merged structure has fewer than two models")
    # The Potts model is indexed by alignment position; the deposited structure by residue.
    # They line up only if the model was built from this chain's full sequence.
    chain_a = [n for n, key in enumerate(merged.residue_keys) if key.startswith("A:")]
    if len(chain_a) != n_positions:
        raise SystemExit(
            f"Potts model has {n_positions} positions but chain A has {len(chain_a)} residues; "
            "the model was not built from this chain's sequence, so positions cannot be mapped."
        )

    state_a = merged.coords[0][chain_a]
    state_b = merged.coords[1][chain_a]
    how_many = args.top or n_positions
    pairs = ranked_pairs(coupling, how_many, args.min_separation)

    counts = {"both": 0, "A only": 0, "B only": 0, "neither": 0}
    b_only: list[tuple[int, int, float, float, float]] = []
    for i, j, strength in pairs:
        d_a = float(np.linalg.norm(state_a[i] - state_a[j]))
        d_b = float(np.linalg.norm(state_b[i] - state_b[j]))
        in_a, in_b = d_a < args.cutoff, d_b < args.cutoff
        if in_a and in_b:
            counts["both"] += 1
        elif in_a:
            counts["A only"] += 1
        elif in_b:
            counts["B only"] += 1
            b_only.append((i + 1, j + 1, strength, d_a, d_b))
        else:
            counts["neither"] += 1

    print(
        f"{len(pairs)} top pairs by {args.matrix}, |i-j| >= {args.min_separation}, "
        f"contact < {args.cutoff} A"
    )
    for label, count in counts.items():
        print(f"  satisfied by {label:8s} {count:4d}  ({100 * count / len(pairs):.1f}%)")

    exclusive = counts["A only"] + counts["B only"]
    print()
    print(
        f"mutually exclusive (one state but not the other): {exclusive} "
        f"({100 * exclusive / len(pairs):.1f}%)"
    )
    print(f"of which reachable only from state B: {counts['B only']}")
    if b_only:
        print()
        print("B-only pairs (residue numbers, strength, distance in A, distance in B):")
        for i, j, strength, d_a, d_b in sorted(b_only, key=lambda r: -r[2])[:20]:
            print(f"  {i:4d}-{j:4d}  {strength:7.3f}  {d_a:7.2f}  {d_b:7.2f}")


if __name__ == "__main__":
    main()
