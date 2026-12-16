"""Measure how far predicted coevolutionary restraints ask residues to move.

``validate_dca_contacts.py`` answers a yes/no question: does an attractive restraint
reach contact in the known alternative state? This script asks the quantitative one
behind it. For every attractive restraint it records the CB-CB distance in state A
(how far apart the pair the restraint wants to join currently is) and the signed
change in that distance between the two altloc states (whether the deposited
alternative conformer moves the pair together or apart).

A restraint is only informative if state B closes a meaningful part of the gap, so
the per-pair change is compared against a null drawn from the same structure: pairs
picked at random with the same state A separation. Backbone motion between altlocs
moves almost every pair a little, and the null says how much of the observed change
is that background rather than the restraint pointing somewhere real.

Usage::

    python scripts/potts/analyze_restraint_displacement.py \
        --potts-root /mnt/.../potts \
        --structure-root /mnt/.../multi_model_outputs \
        --targets 1VME 2BWD ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_dca_contacts import CONTACT_DISTANCE, beta_carbons_per_model

NULL_SAMPLE_SIZE = 2000
"""Random pairs drawn per target to describe background altloc motion."""

SEPARATION_TOLERANCE = 2.0
"""Angstrom window on state A separation for matching a null pair to a restraint."""


class TargetSummary(NamedTuple):
    """Per-target aggregate of restraint separations and altloc displacement."""

    target: str
    n_restraints: int
    median_distance_a: float
    min_distance_a: float
    median_change: float
    best_change: float
    median_null_change: float
    n_closing_over_1a: int
    n_reaching_contact: int
    max_backbone_shift: float


def pair_distances(
    coords: np.ndarray, i: np.ndarray, j: np.ndarray
) -> np.ndarray:
    """CB-CB distances for index arrays ``i`` and ``j``, shaped (n_pairs,)."""
    return np.linalg.norm(coords[i] - coords[j], axis=-1)


def null_change_for_separations(
    state_a: np.ndarray,
    state_b: np.ndarray,
    separations: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Distance change of random pairs matched to each restraint's separation.

    Returns one sampled change per entry of ``separations``; entries with no random
    pair inside ``SEPARATION_TOLERANCE`` of the target separation yield NaN.
    """
    n_residues = state_a.shape[0]
    i = rng.integers(0, n_residues, NULL_SAMPLE_SIZE)
    j = rng.integers(0, n_residues, NULL_SAMPLE_SIZE)
    keep = i != j
    i, j = i[keep], j[keep]
    sampled_a = pair_distances(state_a, i, j)
    sampled_change = pair_distances(state_b, i, j) - sampled_a

    matched = np.full(separations.shape, np.nan)
    for index, separation in enumerate(separations):
        close_enough = np.abs(sampled_a - separation) < SEPARATION_TOLERANCE
        if close_enough.any():
            matched[index] = float(np.median(sampled_change[close_enough]))
    return matched


def summarize_target(
    target: str, contacts_path: Path, structure_path: Path, rng: np.random.Generator
) -> tuple[TargetSummary, np.ndarray, np.ndarray]:
    """Aggregate one target; also returns its per-restraint separations and changes."""
    spec = json.loads(contacts_path.read_text())
    index_base = int(spec.get("index_base", 1))
    models = beta_carbons_per_model(structure_path)
    state_a, state_b = models[0], models[1]
    n_residues = state_a.shape[0]

    i_indices, j_indices = [], []
    for entry in spec.get("attractive", []):
        i = int(entry["i"]) - index_base
        j = int(entry["j"]) - index_base
        if 0 <= i < n_residues and 0 <= j < n_residues:
            i_indices.append(i)
            j_indices.append(j)
    i_array = np.asarray(i_indices, dtype=int)
    j_array = np.asarray(j_indices, dtype=int)

    distance_a = pair_distances(state_a, i_array, j_array)
    distance_b = pair_distances(state_b, i_array, j_array)
    change = distance_b - distance_a
    null_change = null_change_for_separations(state_a, state_b, distance_a, rng)
    backbone_shift = np.linalg.norm(state_b - state_a, axis=-1)

    weights = np.asarray(
        [float(e.get("weight", 1.0)) for e in spec.get("attractive", [])][: i_array.size]
    )

    summary = TargetSummary(
        target=target,
        n_restraints=int(i_array.size),
        median_distance_a=float(np.median(distance_a)),
        min_distance_a=float(distance_a.min()),
        median_change=float(np.median(change)),
        best_change=float(change.min()),
        median_null_change=float(np.nanmedian(null_change)),
        n_closing_over_1a=int((change < -1.0).sum()),
        n_reaching_contact=int((distance_b < CONTACT_DISTANCE).sum()),
        max_backbone_shift=float(backbone_shift.max()),
    )
    return summary, distance_a, change, weights


def main() -> None:
    """Report restraint separations and altloc displacement for every target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--potts-root", type=Path, required=True)
    parser.add_argument("--structure-root", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    summaries: list[TargetSummary] = []
    all_separations: list[np.ndarray] = []
    all_changes: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []

    for target in args.targets:
        contacts_path = args.potts_root / target / "contacts.json"
        structure_path = args.structure_root / f"{target}_merged_AB_ensemble.cif"
        if not contacts_path.exists() or not structure_path.exists():
            print(f"{target}: missing inputs, skipped", file=sys.stderr)
            continue
        summary, separations, changes, weights = summarize_target(
            target, contacts_path, structure_path, rng
        )
        summaries.append(summary)
        all_separations.append(separations)
        all_changes.append(changes)
        all_weights.append(weights)

    header = (
        f"{'target':8} {'n':>3} {'medDa':>7} {'minDa':>7} {'medDlt':>7} "
        f"{'bestDlt':>8} {'nullDlt':>8} {'close>1A':>9} {'contact':>8} {'maxBB':>6}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.target:8} {s.n_restraints:3d} {s.median_distance_a:7.1f} "
            f"{s.min_distance_a:7.1f} {s.median_change:+7.2f} {s.best_change:+8.2f} "
            f"{s.median_null_change:+8.2f} {s.n_closing_over_1a:9d} "
            f"{s.n_reaching_contact:8d} {s.max_backbone_shift:6.1f}"
        )

    separations = np.concatenate(all_separations)
    changes = np.concatenate(all_changes)
    print(
        f"\npooled over {len(summaries)} targets, {separations.size} restraints\n"
        f"  state A separation: median {np.median(separations):.1f} A, "
        f"10th pct {np.percentile(separations, 10):.1f} A, "
        f"max {separations.max():.1f} A\n"
        f"  gap to contact: median {np.median(separations) - CONTACT_DISTANCE:.1f} A\n"
        f"  change A->B: median {np.median(changes):+.2f} A, "
        f"{int((changes < 0).sum())}/{changes.size} shrink, "
        f"{int((changes < -1.0).sum())}/{changes.size} shrink by over 1 A\n"
        f"  largest single closure: {changes.min():+.2f} A"
    )

    weights = np.concatenate(all_weights)
    distant = separations > 12.0
    for label, mask in (("near miss (<=12 A apart)", ~distant), ("distant (>12 A)", distant)):
        if not mask.any():
            continue
        subset = changes[mask]
        print(
            f"  {label}: n={int(mask.sum())}, median change {np.median(subset):+.2f} A, "
            f"{int((subset < -1.0).sum())} close by over 1 A"
        )
    if weights.size > 2:
        correlation = float(np.corrcoef(weights, changes)[0, 1])
        print(
            f"  coupling strength vs closure: r = {correlation:+.3f} "
            "(negative would mean stronger couplings close more)"
        )


if __name__ == "__main__":
    main()
