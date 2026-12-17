"""Build flat-bottom restraints that no single conformer can satisfy.

This writes the restraint set an NMR experiment would yield if it were recorded on a sample
interconverting between two known conformations: every contact present in either state is
reported, with no label saying which state it came from. Some pairs touch only in the first
state and some only in the second, so a single structure cannot satisfy the set and a correct
ensemble loss must populate both states to score well.

It is a positive control for the loss, not an experiment about any real restraint source: the
two states come from a deposited structure with alternate conformers, so the answer is known
before the run starts. Use it to tell "the ensemble loss does not recover two states" apart
from "this restraint source carries no two-state information", which a run against predicted
restraints alone cannot distinguish.

Usage::

    python scripts/potts/build_two_state_restraints.py merged_AB.cif restraints.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from biotite.sequence import ProteinSequence


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from score_restrained_pairs import beta_carbons  # noqa: E402


CONTACT_DISTANCE = 8.0
"""Angstrom below which a CB pair (CA for glycine) counts as in contact."""

MIN_SEQUENCE_SEPARATION = 5
"""Pairs closer than this along the chain are local structure, not folding information."""

WELL_SEPARATED = 11.0
"""Angstrom beyond which a pair counts as clearly not in contact in the other state."""


def one_letter(residue_name: str) -> str:
    """One-letter code for a residue name, ``X`` for anything the CCD alphabet lacks."""
    try:
        return ProteinSequence.convert_letter_3to1(residue_name)
    except KeyError:
        return "X"


def state_exclusive_pairs(
    state_one: np.ndarray,
    state_two: np.ndarray,
    cutoff: float,
    separated: float,
    min_separation: int,
) -> list[tuple[int, int]]:
    """Pairs in contact in ``state_one`` and clearly apart in ``state_two``.

    Parameters
    ----------
    state_one, state_two : ndarray, shape (n_residues, 3)
        CB coordinates of the two conformers, residue for residue.
    cutoff : float
        Contact distance in the state that has the contact.
    separated : float
        Distance the pair must exceed in the other state, kept above ``cutoff`` so that
        pairs sitting on the boundary are not reported as state-specific.
    min_separation : int
        Minimum separation along the sequence.

    Returns
    -------
    list of (i, j)
        Zero-based residue indices with i < j.
    """
    n_residues = state_one.shape[0]
    rows, cols = np.triu_indices(n_residues, k=min_separation)
    distance_one = np.linalg.norm(state_one[rows] - state_one[cols], axis=-1)
    distance_two = np.linalg.norm(state_two[rows] - state_two[cols], axis=-1)
    selected = (distance_one < cutoff) & (distance_two > separated)
    return [(int(i), int(j)) for i, j in zip(rows[selected], cols[selected])]


def shared_pairs(
    state_one: np.ndarray, state_two: np.ndarray, cutoff: float, min_separation: int
) -> list[tuple[int, int]]:
    """Pairs in contact in both conformers: the fold's common core."""
    n_residues = state_one.shape[0]
    rows, cols = np.triu_indices(n_residues, k=min_separation)
    distance_one = np.linalg.norm(state_one[rows] - state_one[cols], axis=-1)
    distance_two = np.linalg.norm(state_two[rows] - state_two[cols], axis=-1)
    selected = (distance_one < cutoff) & (distance_two < cutoff)
    return [(int(i), int(j)) for i, j in zip(rows[selected], cols[selected])]


def main() -> None:
    """Write the merged two-state restraint set and report what went into it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merged_structure", type=Path, help="two-model A/B reference")
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--cutoff", type=float, default=CONTACT_DISTANCE)
    parser.add_argument("--separated", type=float, default=WELL_SEPARATED)
    parser.add_argument("--min-separation", type=int, default=MIN_SEQUENCE_SEPARATION)
    parser.add_argument(
        "--shared-core",
        type=int,
        default=0,
        help="How many of the contacts common to both states to include, evenly spaced; "
        "0 includes none, so only state-specific restraints are written",
    )
    args = parser.parse_args()

    merged = beta_carbons(args.merged_structure)
    if merged.coords.shape[0] < 2:
        raise SystemExit("merged structure has fewer than two models")

    prefix = f"{args.chain}:"
    columns = [n for n, key in enumerate(merged.residue_keys) if key.startswith(prefix)]
    if not columns:
        raise SystemExit(f"no residues on chain {args.chain}")
    state_a = merged.coords[0][columns]
    state_b = merged.coords[1][columns]

    only_a = state_exclusive_pairs(
        state_a, state_b, args.cutoff, args.separated, args.min_separation
    )
    only_b = state_exclusive_pairs(
        state_b, state_a, args.cutoff, args.separated, args.min_separation
    )
    core = shared_pairs(state_a, state_b, args.cutoff, args.min_separation)
    if args.shared_core and core:
        step = max(1, len(core) // args.shared_core)
        core = core[::step][: args.shared_core]
    else:
        core = []

    restraints = [
        {"i": i + 1, "j": j + 1, "upper": args.cutoff, "weight": 1.0}
        for i, j in sorted(set(only_a) | set(only_b) | set(core))
    ]
    if not restraints:
        raise SystemExit(
            "no state-specific contacts found: the two conformers do not differ enough at "
            f"a {args.cutoff} A cutoff for this to be a two-state restraint set."
        )

    # The residue indices count along this chain's polymer residues, so the loss checks the
    # model it is scoring has that same sequence before trusting them.
    sequence = "".join(one_letter(merged.residue_names[column]) for column in columns)
    spec = {
        "atom_type": "CB",
        "index_base": 1,
        "source": str(args.merged_structure),
        "restraints": restraints,
    }
    if set(sequence) != {"X"}:
        spec["sequence"] = sequence
    args.output_json.write_text(json.dumps(spec, indent=2))

    print(f"wrote {len(restraints)} restraints to {args.output_json}")
    print(f"  contacts only in state A: {len(set(only_a))}")
    print(f"  contacts only in state B: {len(set(only_b))}")
    print(f"  shared-core contacts included: {len(core)}")
    # Contacts exclusive to one state do not make a two-state set on their own: if every
    # exclusive contact belongs to the same conformer, that conformer satisfies all of them
    # at once and an ensemble has no reason to populate the other one.
    if only_a and only_b:
        print(
            "No single conformer satisfies this set: each state holds contacts the other "
            "lacks, so it is a usable positive control."
        )
    else:
        held = "A" if only_a else "B" if only_b else "neither"
        print(
            f"WARNING: all state-specific contacts belong to state {held}, so that one "
            "conformer satisfies every restraint. This is NOT a two-state set and an "
            "ensemble loss would be right to return a single state. Try another target, "
            "or a larger --separated."
        )


if __name__ == "__main__":
    main()
