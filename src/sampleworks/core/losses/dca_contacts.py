"""Differentiable pairwise DCA / coevolutionary contact-restraint loss.

Steers generative biomolecular models toward conformations satisfying a set of
attractive contacts (e.g., unsatisfied DCA couplings from an alternative state)
while optionally pushing away from conflicting contacts of the dominant state.
Pairwise distances are SE(3)-invariant, so this loss does not require coordinate
alignment to an input reference structure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import biotite.structure as struc
import numpy as np
import torch
from biotite.sequence import ProteinSequence
from jaxtyping import Float, Int
from loguru import logger
from torch import Tensor


MAX_SKIPPED_FRACTION = 0.25
"""Fraction of requested pairs that may name absent residues before this is an error."""


if TYPE_CHECKING:
    from biotite.structure import AtomArray

    from sampleworks.core.losses.options import DCAContactsOptions
    from sampleworks.core.losses.protocol import LossInputs
    from sampleworks.core.losses.registry import LossBuildContext


def _polymer_residue_atom_lookup(
    atom_array: AtomArray,
    atom_type: str = "CB",
) -> dict[tuple[str, int], int]:
    """Map ``(chain_id, 0_based_polymer_ordinal)`` to model atom index.

    Indexes polymer residues sequentially per chain (excluding hetero/ligand
    atoms) so residue indices remain consistent across predictors that renumber
    ``res_id`` differently. Falls back to ``CA`` when ``CB`` is absent (e.g.
    glycine).
    """
    polymer_mask = struc.filter_amino_acids(atom_array)
    if not np.any(polymer_mask):
        polymer_mask = ~atom_array.hetero

    residue_starts = struc.get_residue_starts(atom_array, add_exclusive_stop=True)
    chain_counters: dict[str, int] = {}
    lookup: dict[tuple[str, int], int] = {}
    preferred = atom_type.upper()

    for start, stop in zip(residue_starts[:-1], residue_starts[1:]):
        if not np.any(polymer_mask[start:stop]):
            continue
        chain_id = str(atom_array.chain_id[start])
        ordinal = chain_counters.get(chain_id, 0)
        chain_counters[chain_id] = ordinal + 1

        names = atom_array.atom_name[start:stop]
        match_pref = np.flatnonzero(names == preferred)
        if len(match_pref) > 0:
            atom_idx = int(start + match_pref[0])
        else:
            match_ca = np.flatnonzero(names == "CA")
            if len(match_ca) == 0:
                continue
            atom_idx = int(start + match_ca[0])
        lookup[(chain_id, ordinal)] = atom_idx

    return lookup


def _one_letter(residue_name: str) -> str:
    """One-letter code for a residue name, ``X`` for anything the CCD alphabet lacks."""
    try:
        return ProteinSequence.convert_letter_3to1(residue_name)
    except KeyError:
        return "X"


def _check_sequence_matches(
    spec: dict,
    atom_array: AtomArray,
    lookup: dict[tuple[str, int], int],
    chain_id: str,
    loss_name: str = "dca_contacts",
) -> None:
    """Fail if the model's residues are not the ones the pair indices count along.

    Pair indices are ordinals into the sequence the Potts model was fitted to, which is
    the deposited structure's. A predictor that models residues the deposit leaves out,
    or that drops some, shifts every later ordinal, and the pairs would still resolve --
    onto the wrong residues. Comparing the recorded sequence to the model's catches that.

    Restraint files written before the sequence was recorded carry none, and are passed
    with a warning rather than rejected.

    Raises
    ------
    ValueError
        If the model's residues disagree with the recorded sequence.
    """
    reference = str(spec.get("sequence", ""))
    if not reference:
        logger.warning(
            f"{loss_name}: this restraints file records no sequence, so there is no check "
            "that the model's residues are the ones its pair indices count along. Rebuild "
            "it with the script under scripts/potts/ that writes it to get that check."
        )
        return

    ordinals = sorted(ordinal for chain, ordinal in lookup if chain == chain_id)
    model_sequence = "".join(
        _one_letter(str(atom_array.res_name[lookup[(chain_id, o)]])) for o in ordinals
    )
    # A residue either side reads as X, which matches anything, so a modified residue named
    # differently by the predictor and the deposit is not a mismatch.
    if len(model_sequence) == len(reference) and all(
        model == ref or "X" in (model, ref)
        for model, ref in zip(model_sequence, reference, strict=True)
    ):
        return

    if len(model_sequence) != len(reference):
        raise ValueError(
            f"{loss_name}: the restraints were built for a {len(reference)}-residue chain "
            f"but chain {chain_id} of the model has {len(model_sequence)}. Its pair indices "
            "would land on the wrong residues."
        )
    n_differing = sum(
        model != ref and "X" not in (model, ref)
        for model, ref in zip(model_sequence, reference, strict=True)
    )
    raise ValueError(
        f"{loss_name}: chain {chain_id} of the model differs from the sequence the "
        f"restraints were built for at {n_differing} of {len(reference)} positions. Its "
        "pair indices would land on the wrong residues."
    )


class DCAContactsLossFunction:
    """Flat-bottom pairwise distance loss over attractive and repulsive contacts.

    Parameters
    ----------
    contacts_path
        Path to a JSON file specifying ``attractive`` and optional ``repulsive``
        residue pairs.
    attractive_weight
        Global multiplier on attractive contact penalties.
    repulsive_weight
        Global multiplier on repulsive contact penalties.
    loss_power
        Exponent (1 or 2) applied to the flat-bottom distance violation.
    """

    def __init__(
        self,
        contacts_path: str | Path,
        attractive_weight: float = 1.0,
        repulsive_weight: float = 0.5,
        loss_power: int = 2,
        stop_progress: float = 1.0,
        _progress_scale: float = 1.0,
    ) -> None:
        self.contacts_path = Path(contacts_path)
        self.attractive_weight = float(attractive_weight)
        self.repulsive_weight = float(repulsive_weight)
        self.loss_power = int(loss_power)
        self.stop_progress = float(stop_progress)
        self._progress_scale = float(_progress_scale)

        if not self.contacts_path.exists():
            raise FileNotFoundError(f"DCA contacts file not found: {self.contacts_path}")
        self._spec = json.loads(self.contacts_path.read_text())

        self._pairs: Int[Tensor, "n_pairs 2"] | None = None
        self._lower: Float[Tensor, " n_pairs"] | None = None
        self._upper: Float[Tensor, " n_pairs"] | None = None
        self._weights: Float[Tensor, " n_pairs"] | None = None

    def at_progress(self, progress: float) -> DCAContactsLossFunction:
        """Anneal DCA contact guidance smoothly to zero by ``stop_progress``."""
        if self.stop_progress >= 1.0:
            return self
        ramp_start = max(0.0, self.stop_progress - 0.15)
        if progress <= ramp_start:
            scale = 1.0
        elif progress >= self.stop_progress:
            scale = 0.0
        else:
            scale = (self.stop_progress - progress) / max(self.stop_progress - ramp_start, 1e-6)
        clone = object.__new__(DCAContactsLossFunction)
        clone.__dict__.update(self.__dict__)
        clone._progress_scale = float(scale)
        return clone

    def prepare(self, loss_inputs: LossInputs, *, device: torch.device | str = "cpu") -> None:
        """Resolve residue-pair contacts onto ``loss_inputs.atom_array`` indices."""
        atom_array = loss_inputs.atom_array
        if atom_array is None:
            raise ValueError("dca_contacts needs LossInputs built with an atom array.")

        atom_type = str(self._spec.get("atom_type", "CB"))
        index_base = int(self._spec.get("index_base", 1))
        lookup = _polymer_residue_atom_lookup(atom_array, atom_type=atom_type)
        available_chains = sorted({ch for ch, _ in lookup})
        if not available_chains:
            raise ValueError("dca_contacts found no polymer residues in model atom array.")
        default_chain = available_chains[0]
        _check_sequence_matches(self._spec, atom_array, lookup, default_chain)

        pairs: list[tuple[int, int]] = []
        lowers: list[float] = []
        uppers: list[float] = []
        weights: list[float] = []

        def add_entries(entries: list[dict], kind: str, global_w: float) -> int:
            if global_w <= 0.0:
                return 0
            added = 0
            for item in entries:
                ch_i = str(item.get("chain_i", default_chain))
                ch_j = str(item.get("chain_j", default_chain))
                if (ch_i, 0) not in lookup:
                    ch_i = default_chain
                if (ch_j, 0) not in lookup:
                    ch_j = default_chain
                idx_i = int(item["i"]) - index_base
                idx_j = int(item["j"]) - index_base
                if (ch_i, idx_i) not in lookup or (ch_j, idx_j) not in lookup:
                    continue
                atom_i = lookup[(ch_i, idx_i)]
                atom_j = lookup[(ch_j, idx_j)]
                if atom_i == atom_j:
                    continue
                w = float(item.get("weight", 1.0)) * global_w
                if kind == "attractive":
                    lo = float(item.get("lower", 3.2))
                    hi = float(item.get("upper", 8.0))
                else:
                    lo = float(item.get("lower", 11.0))
                    hi = float("inf")
                pairs.append((atom_i, atom_j))
                lowers.append(lo)
                uppers.append(hi)
                weights.append(w)
                added += 1
            return added

        n_att = add_entries(self._spec.get("attractive", []), "attractive", self.attractive_weight)
        n_rep = add_entries(self._spec.get("repulsive", []), "repulsive", self.repulsive_weight)
        if not pairs:
            raise ValueError(f"dca_contacts resolved 0 valid atom pairs from {self.contacts_path}.")

        # Entries naming a residue the model does not have are skipped above. A few of those
        # mean missing density; most of them mean the restraints were built against a
        # different sequence, which silently reduces the restraint set to whichever pairs
        # happen to resolve, so guidance would run on a target nobody chose.
        n_requested = sum(
            len(self._spec.get(kind, []))
            for kind, weight in (
                ("attractive", self.attractive_weight),
                ("repulsive", self.repulsive_weight),
            )
            if weight > 0.0
        )
        n_skipped = n_requested - (n_att + n_rep)
        if n_skipped > n_requested * MAX_SKIPPED_FRACTION:
            raise ValueError(
                f"{self.contacts_path} names {n_requested} residue pairs but only "
                f"{n_att + n_rep} resolve against the model's residues. The restraints were "
                "most likely built for a different sequence or chain."
            )
        if n_skipped:
            logger.warning(
                f"dca_contacts: {n_skipped} of {n_requested} pairs name residues the model "
                "does not have, and are dropped."
            )

        logger.info(
            f"dca_contacts: prepared {n_att} attractive + {n_rep} repulsive pairs "
            f"(atom_type={atom_type}, power={self.loss_power}) on chain {default_chain}"
        )
        self._pairs = torch.as_tensor(pairs, dtype=torch.long, device=device)
        self._lower = torch.as_tensor(lowers, dtype=torch.float32, device=device)
        self._upper = torch.as_tensor(uppers, dtype=torch.float32, device=device)
        w_t = torch.as_tensor(weights, dtype=torch.float32, device=device)
        self._weights = w_t / w_t.sum().clamp(min=1e-8)

    def __call__(
        self,
        coordinates: Float[Tensor, "batch n_atoms 3"],
        elements: Int[Tensor, "batch n_atoms"],
        b_factors: Float[Tensor, "batch n_atoms"],
        occupancies: Float[Tensor, "batch n_atoms"],
    ) -> Float[Tensor, ""]:
        """Compute weighted flat-bottom distance violation over configured pairs."""
        del elements, b_factors, occupancies
        if (
            self._pairs is None
            or self._lower is None
            or self._upper is None
            or self._weights is None
        ):
            raise RuntimeError("Call prepare() before scoring with dca_contacts.")

        diff = coordinates[..., self._pairs[:, 0], :] - coordinates[..., self._pairs[:, 1], :]
        distances = (diff.pow(2).sum(dim=-1) + 1e-8).sqrt()  # [..., n_pairs]

        too_short = (self._lower - distances).clamp(min=0.0)
        too_long = (distances - self._upper).clamp(min=0.0)
        violation = too_short + too_long
        if self.loss_power == 2:
            violation = violation.pow(2)

        per_member = (violation * self._weights).sum(dim=-1)
        return per_member.mean() * self._progress_scale


def build_dca_contacts_loss(
    options: DCAContactsOptions, context: LossBuildContext
) -> DCAContactsLossFunction:
    """Build :class:`DCAContactsLossFunction` from its configured options."""
    del context
    if not options.contacts_path:
        raise ValueError("dca_contacts requires --contacts-path.")
    return DCAContactsLossFunction(
        contacts_path=options.contacts_path,
        attractive_weight=options.attractive_weight,
        repulsive_weight=options.repulsive_weight,
        loss_power=options.loss_power,
        stop_progress=options.stop_progress,
    )
