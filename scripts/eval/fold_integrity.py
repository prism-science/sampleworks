"""Check that a generated ensemble is still a folded chain.

Guidance with no experimental data term has nothing holding the chain together except the
model prior and whatever geometry restraint is in the loss, so a restraint set can be
satisfied by a structure that is no longer a protein. These are the cheapest checks that
catch that: a chain whose consecutive alpha carbons are the right distance apart and whose
radius of gyration matches the deposit is at least still folded, whatever else is wrong.

Usage::

    python scripts/eval/fold_integrity.py reference.cif ensemble.cif [ensemble.cif ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from atomworks.io.utils.io_utils import load_any


PEPTIDE_CA_DISTANCE = 3.8
"""Angstrom between consecutive alpha carbons in a peptide bond."""

CA_TOLERANCE = 0.5
"""Angstrom a consecutive alpha-carbon distance may deviate before it counts as broken."""

BROKEN_FRACTION = 0.05
"""Fraction of a chain's steps that may be broken before the member counts as distorted.

A handful of broken steps is normal: a deposited structure has gaps where residues were not
modelled, and consecutive residues either side of a gap are not peptide-bonded. A member
whose chain has genuinely come apart breaks most of its steps, not a few.
"""

RG_TOLERANCE = 0.15
"""Fractional departure from the deposit's radius of gyration that counts as distorted."""


def alpha_carbons(structure_path: str | Path) -> np.ndarray:
    """Alpha-carbon coordinates of every model, shaped ``(n_models, n_residues, 3)``."""
    stack = load_any(str(structure_path), model=None)
    coords = np.asarray(stack.coord)
    if coords.ndim == 2:
        coords = coords[None]
        first_model = stack
    else:
        first_model = stack[0]
    is_alpha = first_model.atom_name == "CA"
    return coords[:, np.flatnonzero(is_alpha), :]


def radius_of_gyration(coords: np.ndarray) -> float:
    """Radius of gyration of one model's alpha carbons, in Angstrom."""
    centred = coords - coords.mean(axis=0)
    return float(np.sqrt((centred**2).sum(axis=-1).mean()))


def report(label: str, coords: np.ndarray, reference_rg: float) -> None:
    """Print per-member chain breaks and radius of gyration against the reference."""
    print()
    print(f"== {label}  members={coords.shape[0]}")
    for member in range(coords.shape[0]):
        positions = coords[member]
        steps = np.linalg.norm(positions[1:] - positions[:-1], axis=-1)
        broken = int((np.abs(steps - PEPTIDE_CA_DISTANCE) > CA_TOLERANCE).sum())
        rg = radius_of_gyration(positions)
        distorted = (
            broken > len(steps) * BROKEN_FRACTION
            or abs(rg - reference_rg) > reference_rg * RG_TOLERANCE
        )
        flag = "  <-- distorted" if distorted else ""
        print(
            f"   member {member}: broken CA-CA steps {broken:4d}/{len(steps)}  "
            f"Rg {rg:6.2f} (deposit {reference_rg:.2f}){flag}"
        )


def main() -> None:
    """Compare every given ensemble's chain geometry with the deposited structure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="deposited structure to compare against")
    parser.add_argument("ensembles", type=Path, nargs="+")
    parser.add_argument("--label-from", default="")
    args = parser.parse_args()

    reference_rg = radius_of_gyration(alpha_carbons(args.reference)[0])
    for path in args.ensembles:
        label = str(path)
        if args.label_from and args.label_from in label:
            label = label.split(args.label_from, 1)[1].split("/6DUR")[0].split("/5SOP")[0]
        report(label, alpha_carbons(path), reference_rg)


if __name__ == "__main__":
    main()
