"""Build a coevolutionary contact restraint file for one synthetic A/B target.

Fits a Potts (plmDCA) model to a natural multiple sequence alignment of the target
and partitions its strong couplings against the deposited state A: couplings already
satisfied in state A become repulsive restraints ("peel"), and strong couplings that
state A leaves unsatisfied become attractive restraints ("push") toward the
alternative state. The output JSON is the ``contacts_path`` input of the
``dca_contacts`` loss.

The alignment comes from the public ColabFold MMseqs2 server, which the query
sequence is sent to; every target here is a deposited PDB entry, so the sequence is
already public. Alignments and fitted models are cached per target and reused.

The published cutoffs (a pair more than 12 A apart in state A, coupling z >= 3.5)
were chosen for transporters and fold-switchers, whose two states differ by a domain
rearrangement. Targets whose states differ more modestly need a smaller separation
cutoff to yield any restraint at all; ``--far-in-state-a`` sets it.

Usage::

    python scripts/potts/build_dca_contacts.py 6DUR \
        --structure .../6DUR_altlocA_occ1_b20.cif \
        --out-dir /mnt/.../potts/6DUR --far-in-state-a 8.0
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

COLABFOLD_HOST = "https://api.colabfold.com"
REQUEST_HEADERS = {"User-Agent": "sampleworks-potts/1.0"}

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}


def post_json(path: str, form: dict[str, str]) -> dict:
    """POST a form to the ColabFold server and decode its JSON reply."""
    encoded = urllib.parse.urlencode(form).encode("utf-8")
    request = urllib.request.Request(
        f"{COLABFOLD_HOST}{path}", data=encoded, headers=REQUEST_HEADERS, method="POST"
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def get_bytes(path: str) -> bytes:
    """GET a path from the ColabFold server."""
    request = urllib.request.Request(
        f"{COLABFOLD_HOST}{path}", headers=REQUEST_HEADERS, method="GET"
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


def count_sequences(a3m_path: Path) -> int:
    """Number of sequences in an a3m alignment."""
    with a3m_path.open() as handle:
        return sum(1 for line in handle if line.startswith(">"))


def fetch_alignment(sequence: str, out_dir: Path) -> Path:
    """Fetch (or reuse) a combined UniRef plus environmental alignment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    combined_path = out_dir / "combined.a3m"
    if combined_path.exists() and count_sequences(combined_path) >= 5:
        return combined_path

    submission = post_json("/ticket/msa", {"q": f">query\n{sequence}\n", "mode": "all"})
    while submission.get("status") == "RATELIMIT":
        time.sleep(25)
        submission = post_json("/ticket/msa", {"q": f">query\n{sequence}\n", "mode": "all"})
    ticket_id = submission["id"]

    while True:
        status = json.loads(get_bytes(f"/ticket/{ticket_id}").decode("utf-8")).get("status")
        if status == "COMPLETE":
            break
        if status in ("ERROR", "MAINTENANCE"):
            raise RuntimeError(f"ColabFold alignment failed: {status}")
        time.sleep(5)

    with tarfile.open(fileobj=io.BytesIO(get_bytes(f"/result/download/{ticket_id}")), mode="r:gz") as archive:
        archive.extractall(out_dir)

    uniref_path = out_dir / "uniref.a3m"
    chunks = [uniref_path.read_text().replace("\x00", "").rstrip() + "\n"]
    environmental = sorted(out_dir.glob("bfd*.a3m")) + sorted(out_dir.glob("colabfold_envdb*.a3m"))
    for env_path in environmental:
        lines = env_path.read_text().replace("\x00", "").splitlines()
        if len(lines) > 2 and lines[0].startswith(">"):
            chunks.append("\n".join(lines[2:]).rstrip() + "\n")
    combined_path.write_text("".join(chunks))
    return combined_path


def sequence_from_structure(structure_path: Path, chain_id: str | None) -> tuple[str, np.ndarray]:
    """One-letter sequence and CB coordinates (CA for glycine) of one chain."""
    from structure_metrics import load_structure_ca_cb

    sequence, _, beta_carbons, _ = load_structure_ca_cb(structure_path, chain_id)
    return sequence, np.asarray(beta_carbons, dtype=np.float64)


def fill_missing_coordinates(beta_carbons: np.ndarray, length: int) -> np.ndarray:
    """Pad or trim CB coordinates to ``length``, filling gaps from the nearest residue.

    The extractor indexes couplings by alignment column, so it needs one coordinate per
    column even where the deposited model has no density for a residue.
    """
    filled = np.full((length, 3), np.nan, dtype=np.float64)
    for index, position in enumerate(beta_carbons[:length]):
        filled[index] = position
    resolved = np.flatnonzero(~np.isnan(filled[:, 0]))
    if resolved.size == 0:
        raise ValueError("structure has no usable CB or CA coordinates")
    for index in range(length):
        if np.isnan(filled[index, 0]):
            filled[index] = filled[resolved[np.argmin(np.abs(resolved - index))]]
    return filled


def write_contacts(
    target: str,
    conflict: dict,
    out_path: Path,
    attractive_bounds: tuple[float, float],
    repulsive_lower: float,
    sequence: str,
) -> int:
    """Write the attractive and repulsive restraint pairs as the loss's JSON input.

    ``sequence`` is the one-letter sequence the pair indices count along, recorded so the
    loss can tell that the structure it is asked to restrain is the one these pairs were
    derived from. Structure predictors renumber residues and model ones the input leaves
    out, and without this every index would still resolve, just to the wrong residue.
    """
    lower, upper = attractive_bounds
    spec = {
        "atom_type": "CB",
        "index_base": 1,
        "source": f"{target}_state_a_anchored_potts",
        "sequence": sequence,
        "attractive": [
            {"i": c["i"], "j": c["j"], "lower": lower, "upper": upper, "weight": max(0.5, float(c["z"]))}
            for c in conflict["S_B"]
        ],
        "repulsive": [
            {"i": c["i"], "j": c["j"], "lower": repulsive_lower, "weight": max(0.5, float(c["z"]))}
            for c in conflict["S_A"]
        ],
    }
    out_path.write_text(json.dumps(spec, indent=2))
    return len(spec["attractive"])


def main() -> None:
    """Fit the Potts model for one target and write its contact restraints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("--structure", type=Path, required=True, help="State A mmCIF")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--potts-src", type=Path, required=True, help="potts-conformers src directory")
    parser.add_argument("--chain", default=None)
    parser.add_argument("--far-in-state-a", type=float, default=12.0)
    parser.add_argument("--coupling-z", type=float, default=3.5)
    parser.add_argument("--max-attractive", type=int, default=20)
    parser.add_argument("--max-repulsive", type=int, default=20)
    args = parser.parse_args()

    sys.path.insert(0, str(args.potts_src))
    from dca_potts import fit_potts_plmdca, read_a3m
    from v2_conflict_extractor import extract_v2_blind_conflicts

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sequence, beta_carbons = sequence_from_structure(args.structure, args.chain)
    print(f"[{args.target}] state A: {len(sequence)} residues", flush=True)

    alignment_path = fetch_alignment(sequence, args.out_dir / "msa")
    alignment = read_a3m(alignment_path, max_seqs=8000, max_gap_frac=0.5)
    print(
        f"[{args.target}] alignment: {alignment.aligned.shape[0]} sequences, "
        f"{alignment.aligned.shape[1]} columns, meff {alignment.meff:.1f}",
        flush=True,
    )

    potts_path = args.out_dir / "potts.npz"
    if potts_path.exists():
        potts = dict(np.load(potts_path))
    else:
        potts = fit_potts_plmdca(alignment)
        np.savez_compressed(potts_path, **{k: v for k, v in potts.items() if isinstance(v, np.ndarray)})

    zscore = np.asarray(potts["zscore"])
    coordinates = fill_missing_coordinates(beta_carbons, zscore.shape[0])

    conflict = extract_v2_blind_conflicts(
        alignment,
        zscore,
        coordinates,
        unsat_dist_cutoff=args.far_in_state_a,
        sb_z_cutoff=args.coupling_z,
        max_sb=args.max_attractive,
        max_sa=args.max_repulsive,
    )

    n_attractive = write_contacts(
        args.target,
        conflict,
        args.out_dir / "contacts.json",
        attractive_bounds=(3.5, 8.0),
        repulsive_lower=11.5,
        sequence=sequence,
    )
    (args.out_dir / "meta.json").write_text(
        json.dumps(
            {
                "target": args.target,
                "n_sequences": int(alignment.aligned.shape[0]),
                "meff": float(alignment.meff),
                "far_in_state_a": args.far_in_state_a,
                "coupling_z": args.coupling_z,
                "has_coherent_alternative_state": conflict["has_coherent_sb"],
                "n_raw_unsatisfied": conflict["n_raw_unsat"],
                "n_attractive": n_attractive,
                "n_repulsive": len(conflict["S_A"]),
                "S_B": conflict["S_B"],
                "S_A": conflict["S_A"],
            },
            indent=2,
        )
    )
    print(
        f"[{args.target}] coherent alternative state: {conflict['has_coherent_sb']}; "
        f"{n_attractive} attractive, {len(conflict['S_A'])} repulsive restraints",
        flush=True,
    )


if __name__ == "__main__":
    main()
