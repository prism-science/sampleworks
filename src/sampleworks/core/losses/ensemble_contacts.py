"""Flat-bottom distance restraints scored across a whole ensemble rather than per structure.

A flat-bottom upper-bound restraint says two residues are within some distance and says
nothing about how far within: zero penalty inside the bound, a rising penalty outside it.
Nuclear Overhauser effect (NOE) restraints from NMR are the common case, and coevolutionary
contact predictions take the same form.

The reason this is a separate loss from :mod:`sampleworks.core.losses.dca_contacts` is how it
reduces across ensemble members. Scoring each member and averaging asks every member to
satisfy every restraint, so an ensemble guided that way converges on a single compromise
structure. When the restraints come from a sample of molecules that interconvert between
conformations, that compromise is not a structure the sample ever adopts: the measurement is a
population average, and some restraints are satisfied by one conformation and others by
another. Reducing with the NMR convention, the r^-6 average over members, instead asks only
that *enough of the ensemble* be close, which lets the ensemble split into the states the
restraints actually imply.

Restraints are a plain list of residue pairs with an upper bound and a weight, with no
attractive/repulsive distinction and no per-pair lower bound, so any source of "these two are
within X" evidence can drive this loss. Pairwise distances are SE(3)-invariant, so no
alignment to a reference structure is needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from jaxtyping import Float, Int
from loguru import logger
from torch import Tensor

from sampleworks.core.losses.dca_contacts import (
    _check_sequence_matches,
    _polymer_residue_atom_lookup,
)


MAX_SKIPPED_FRACTION = 0.25
"""Fraction of requested restraints that may name absent residues before this is an error."""

MIN_DISTANCE = 0.5
"""Angstrom floor on a pair distance before inversion, so r^-6 cannot overflow."""

REDUCTIONS = ("r6", "kth", "mean")
"""How a restraint's per-member distances become the one distance that is penalised."""


if TYPE_CHECKING:
    from sampleworks.core.losses.options import EnsembleContactsOptions
    from sampleworks.core.losses.protocol import LossInputs
    from sampleworks.core.losses.registry import LossBuildContext


class EnsembleContactsLossFunction:
    """Flat-bottom upper-bound distance restraints reduced across ensemble members.

    Parameters
    ----------
    restraints_path
        JSON file with a ``restraints`` list of ``{"i", "j", "upper", "weight"}`` entries,
        residue indices counted along each chain's polymer residues. ``index_base``,
        ``atom_type`` and ``sequence`` are read from the top level when present.
    reduction
        How each restraint's per-member distances collapse to one distance. ``r6`` is the
        NMR ensemble convention, ``(mean_m d_m^-6)^(-1/6)``, dominated by the closest
        members, which is what allows different members to satisfy different restraints.
        ``kth`` penalises the ``min_satisfying_members``-th smallest distance, so that many
        members must satisfy the restraint. ``mean`` scores each member separately and
        averages, which asks every member to satisfy everything.
    min_satisfying_members
        How many members must satisfy a restraint under the ``kth`` reduction. Ignored by
        the other reductions.
    lower_bound
        A single steric floor applied to every restraint, in Angstrom; 0 disables it.
    loss_power
        Exponent (1 or 2) applied to the flat-bottom distance violation.
    stop_progress
        Guided-step progress by which the restraints anneal off; 1.0 keeps them throughout.
    """

    def __init__(
        self,
        restraints_path: str | Path,
        reduction: str = "r6",
        min_satisfying_members: int = 1,
        lower_bound: float = 0.0,
        loss_power: int = 2,
        stop_progress: float = 1.0,
        _progress_scale: float = 1.0,
    ) -> None:
        self.restraints_path = Path(restraints_path)
        self.reduction = str(reduction)
        self.min_satisfying_members = int(min_satisfying_members)
        self.lower_bound = float(lower_bound)
        self.loss_power = int(loss_power)
        self.stop_progress = float(stop_progress)
        self._progress_scale = float(_progress_scale)

        if self.reduction not in REDUCTIONS:
            raise ValueError(f"reduction must be one of {REDUCTIONS}; got {self.reduction!r}.")
        if not self.restraints_path.exists():
            raise FileNotFoundError(f"Restraints file not found: {self.restraints_path}")
        self._spec = json.loads(self.restraints_path.read_text())

        self._pairs: Int[Tensor, "n_restraints 2"] | None = None
        self._upper: Float[Tensor, " n_restraints"] | None = None
        self._weights: Float[Tensor, " n_restraints"] | None = None

    def at_progress(self, progress: float) -> EnsembleContactsLossFunction:
        """Anneal the restraints smoothly to zero by ``stop_progress``."""
        if self.stop_progress >= 1.0:
            return self
        ramp_start = max(0.0, self.stop_progress - 0.15)
        if progress <= ramp_start:
            scale = 1.0
        elif progress >= self.stop_progress:
            scale = 0.0
        else:
            scale = (self.stop_progress - progress) / max(self.stop_progress - ramp_start, 1e-6)
        clone = object.__new__(EnsembleContactsLossFunction)
        clone.__dict__.update(self.__dict__)
        clone._progress_scale = float(scale)
        return clone

    def prepare(self, loss_inputs: LossInputs, *, device: torch.device | str = "cpu") -> None:
        """Resolve restraint residue pairs onto ``loss_inputs.atom_array`` atom indices."""
        atom_array = loss_inputs.atom_array
        if atom_array is None:
            raise ValueError("ensemble_contacts needs LossInputs built with an atom array.")

        atom_type = str(self._spec.get("atom_type", "CB"))
        index_base = int(self._spec.get("index_base", 1))
        lookup = _polymer_residue_atom_lookup(atom_array, atom_type=atom_type)
        available_chains = sorted({chain for chain, _ in lookup})
        if not available_chains:
            raise ValueError("ensemble_contacts found no polymer residues in model atom array.")
        default_chain = available_chains[0]
        _check_sequence_matches(
            self._spec, atom_array, lookup, default_chain, loss_name="ensemble_contacts"
        )

        entries = self._spec.get("restraints", [])
        if not entries:
            raise ValueError(f"{self.restraints_path} contains no 'restraints' entries.")

        pairs: list[tuple[int, int]] = []
        uppers: list[float] = []
        weights: list[float] = []
        for item in entries:
            chain_i = str(item.get("chain_i", default_chain))
            chain_j = str(item.get("chain_j", default_chain))
            if (chain_i, 0) not in lookup:
                chain_i = default_chain
            if (chain_j, 0) not in lookup:
                chain_j = default_chain
            index_i = int(item["i"]) - index_base
            index_j = int(item["j"]) - index_base
            if (chain_i, index_i) not in lookup or (chain_j, index_j) not in lookup:
                continue
            atom_i = lookup[(chain_i, index_i)]
            atom_j = lookup[(chain_j, index_j)]
            if atom_i == atom_j:
                continue
            pairs.append((atom_i, atom_j))
            uppers.append(float(item.get("upper", 8.0)))
            weights.append(float(item.get("weight", 1.0)))

        if not pairs:
            raise ValueError(
                f"ensemble_contacts resolved 0 valid atom pairs from {self.restraints_path}."
            )
        # Entries naming a residue the model does not have are skipped above. A few of those
        # mean missing density; many of them mean the restraints were built against a
        # different sequence, which would silently shrink the restraint set to whichever
        # pairs happen to resolve, so guidance would run on a target nobody chose.
        n_skipped = len(entries) - len(pairs)
        if n_skipped > len(entries) * MAX_SKIPPED_FRACTION:
            raise ValueError(
                f"{self.restraints_path} names {len(entries)} residue pairs but only "
                f"{len(pairs)} resolve against the model's residues. The restraints were "
                "most likely built for a different sequence or chain."
            )
        if n_skipped:
            logger.warning(
                f"ensemble_contacts: {n_skipped} of {len(entries)} pairs name residues the "
                "model does not have, and are dropped."
            )

        logger.info(
            f"ensemble_contacts: prepared {len(pairs)} restraints (atom_type={atom_type}, "
            f"reduction={self.reduction}, power={self.loss_power}) on chain {default_chain}"
        )
        self._pairs = torch.as_tensor(pairs, dtype=torch.long, device=device)
        self._upper = torch.as_tensor(uppers, dtype=torch.float32, device=device)
        weight_tensor = torch.as_tensor(weights, dtype=torch.float32, device=device)
        # Normalised so the loss is a weighted mean violation and its scale does not grow
        # with the number of restraints, which keeps one guidance step size usable across
        # restraint sets of very different size.
        self._weights = weight_tensor / weight_tensor.sum().clamp(min=1e-8)

    def _flat_bottom(self, distances: Float[Tensor, ...]) -> Float[Tensor, ...]:
        """Penalty outside the restraint bounds, exactly zero inside them."""
        assert self._upper is not None
        violation = (distances - self._upper).clamp(min=0.0)
        if self.lower_bound > 0.0:
            violation = violation + (self.lower_bound - distances).clamp(min=0.0)
        if self.loss_power == 2:
            violation = violation.pow(2)
        return violation

    def _reduce_across_members(
        self, distances: Float[Tensor, "members n_restraints"]
    ) -> Float[Tensor, " n_restraints"]:
        """Collapse each restraint's per-member distances to the one distance penalised."""
        if self.reduction == "r6":
            inverse_sixth = distances.clamp(min=MIN_DISTANCE).pow(-6).mean(dim=0)
            return inverse_sixth.pow(-1.0 / 6.0)
        # kth: the k-th closest member must satisfy the restraint, so k members are held to
        # it rather than whichever single one happens to be nearest.
        k = max(1, min(self.min_satisfying_members, distances.shape[0]))
        return distances.kthvalue(k, dim=0).values

    def __call__(
        self,
        coordinates: Float[Tensor, "batch n_atoms 3"],
        elements: Int[Tensor, "batch n_atoms"],
        b_factors: Float[Tensor, "batch n_atoms"],
        occupancies: Float[Tensor, "batch n_atoms"],
    ) -> Float[Tensor, ""]:
        """Weighted flat-bottom violation, reduced across the ensemble."""
        del elements, b_factors, occupancies
        if self._pairs is None or self._upper is None or self._weights is None:
            raise RuntimeError("Call prepare() before scoring with ensemble_contacts.")

        if coordinates.ndim == 2:  # a lone structure still counts as a one-member ensemble
            coordinates = coordinates.unsqueeze(0)

        difference = coordinates[:, self._pairs[:, 0], :] - coordinates[:, self._pairs[:, 1], :]
        distances = (difference.pow(2).sum(dim=-1) + 1e-8).sqrt()  # [members, n_restraints]

        if self.reduction == "mean":
            per_member = (self._flat_bottom(distances) * self._weights).sum(dim=-1)
            return per_member.mean() * self._progress_scale

        effective = self._reduce_across_members(distances)
        return (self._flat_bottom(effective) * self._weights).sum() * self._progress_scale


def build_ensemble_contacts_loss(
    options: EnsembleContactsOptions, context: LossBuildContext
) -> EnsembleContactsLossFunction:
    """Build :class:`EnsembleContactsLossFunction` from its configured options."""
    del context
    if not options.restraints_path:
        raise ValueError("ensemble_contacts requires --restraints-path.")
    return EnsembleContactsLossFunction(
        restraints_path=options.restraints_path,
        reduction=options.reduction,
        min_satisfying_members=options.min_satisfying_members,
        lower_bound=options.lower_bound,
        loss_power=options.loss_power,
        stop_progress=options.stop_progress,
    )
