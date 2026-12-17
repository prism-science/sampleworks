from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable, TYPE_CHECKING

import einx
import numpy as np
import torch
from jaxtyping import Float, Int

from sampleworks.utils.elements import elements_to_scattering_indices


if TYPE_CHECKING:
    from biotite.structure import AtomArray, AtomArrayStack


@dataclass
class LossInputs:
    """Extracted inputs for loss function computation.

    Contains all the information needed to call a LossFunctionProtocol,
    extracted from an atom array. This allows the caller to extract inputs
    once and pass them to scale() methods without redundant extraction.

    The atom array passed to :meth:`from_atom_array` must already be clean:
    all coordinates finite and all occupancies non-negative.  Wrappers are
    responsible for ensuring this (e.g. replacing NaN coordinates with
    noise and setting occupancy to 1.0 for model-operated atoms).

    ``atom_array`` is the topology the tensors follow: the array they were built
    from, kept for its per-atom identity (chain, residue, atom name, element,
    altloc). It is never mutated, and its own ``coord``, ``b_factor`` and
    ``occupancy`` are not authoritative; the tensors are. :meth:`to_atom_array`
    combines the two for a forward model that needs an ``AtomArray`` (see
    :class:`PreparableLossFunctionProtocol`).
    """

    elements: Int[torch.Tensor, "*batch n_atoms"]
    b_factors: Float[torch.Tensor, "*batch n_atoms"]
    occupancies: Float[torch.Tensor, "*batch n_atoms"]
    input_coords: Float[torch.Tensor, "*batch n_atoms 3"]
    atom_array: AtomArray | None = None

    @classmethod
    def from_atom_array(
        cls,
        atom_array: AtomArray | AtomArrayStack,
        ensemble_size: int,
        num_particles: int = 1,
        device: torch.device | str = "cpu",
    ) -> LossInputs:
        """Construct LossInputs from a Biotite AtomArray.

        The atom array must contain only valid atoms (finite coordinates,
        non-negative occupancy).  Callers are responsible for filtering
        beforehand; no masking is applied here.

        Parameters
        ----------
        atom_array
            Biotite AtomArray or AtomArrayStack containing structure data.
            Must have not NaN coordinates and positive occupancy.
        ensemble_size
            Number of ensemble members (batch dimension).
        num_particles
            Number of particles for FK steering (default 1 for pure guidance).
        device
            PyTorch device to place tensors on.

        Returns
        -------
        LossInputs
            Dataclass containing all inputs needed for loss function computation,
            with ``atom_array`` set to the topology they were built from (the first
            model of an ``AtomArrayStack``).
        """
        # input validation: ensure atom_array has required annotations and valid values
        if not hasattr(atom_array, "element"):
            raise ValueError("Atom array must have 'element' annotation.")
        if not hasattr(atom_array, "b_factor"):
            raise ValueError("Atom array must have 'b_factor' annotation.")
        if np.any(np.isnan(atom_array.b_factor)):
            raise ValueError(
                "Atom array contains NaN B-factors. Wrappers must replace NaN "
                "B-factors before constructing LossInputs (e.g., with a default of 20.0)."
            )
        if np.any(np.isnan(atom_array.coord)):
            raise ValueError("Atom array contains NaN coordinates.")
        if np.any((atom_array.occupancy < 0) | (atom_array.occupancy > 1)):
            raise ValueError("Atom array contains invalid occupancy values.")

        elements_list = elements_to_scattering_indices(atom_array.element)

        total_batch_size = num_particles * ensemble_size if num_particles > 1 else ensemble_size

        # ensure contiguous arrays for safe conversion to PyTorch tensors
        coords_np = np.ascontiguousarray(np.asarray(atom_array.coord))
        coords_t = torch.from_numpy(coords_np).to(dtype=torch.float32)

        # If we have multiple particles (e.g. in FK Steering), we need to tile the elements and
        # b_factors across the particle dimension.
        if num_particles > 1:
            elements = einx.rearrange(
                "n -> p e n",
                torch.tensor(elements_list, dtype=torch.long),
                p=num_particles,
                e=ensemble_size,
            )
            b_factors = einx.rearrange(
                "n -> p e n",
                torch.Tensor(atom_array.b_factor),
                p=num_particles,
                e=ensemble_size,
            )
            # TODO: eventually this should be configurable
            occupancies = torch.ones_like(b_factors) / ensemble_size
            input_coords = einx.rearrange(
                "... -> b ...",
                coords_t,
                b=total_batch_size,
            )
        else:
            elements = einx.rearrange(
                "n -> b n", torch.tensor(elements_list, dtype=torch.long), b=ensemble_size
            )
            b_factors = einx.rearrange(
                "n -> b n",
                torch.Tensor(atom_array.b_factor),
                b=ensemble_size,
            )
            occupancies = torch.ones_like(b_factors) / ensemble_size
            input_coords = einx.rearrange(
                "... -> e ...",
                coords_t,
                e=ensemble_size,
            )

        if isinstance(device, str):
            device = torch.device(device)

        # Keep the topology the tensors follow. A stack shares one topology across
        # its models, so its first model stands for it.
        from biotite.structure import AtomArrayStack

        topology = atom_array[0] if isinstance(atom_array, AtomArrayStack) else atom_array

        return cls(
            elements=elements.to(device),
            b_factors=b_factors.to(device),
            occupancies=occupancies.to(device),
            input_coords=input_coords.to(device),
            atom_array=topology,
        )

    def to_atom_array(self, template: AtomArray | None = None) -> AtomArray:
        """Build the single-conformer reference atom array these inputs describe.

        For a loss's ``prepare()``. A forward model that fixes its topology up
        front (SFcalculator, for one) needs an ``AtomArray`` carrying the model
        atom identities *and* the reconciled reference coordinates and B-factors
        that ``__call__`` will see, not the model template's placeholders.
        SFcalculator estimates the solvent fraction from atom positions at
        construction, so the coordinates matter there.

        Coordinates and B-factors are taken from batch element 0; the pipeline
        builds them identical across the batch. Occupancy is set to 1.0 for every
        atom because this is a topology, not an ensemble.

        Parameters
        ----------
        template
            Atom array supplying the topology. Defaults to ``self.atom_array``.
            Copied, never mutated.

        Returns
        -------
        AtomArray
            Copy of the template with ``coord``, ``b_factor`` and ``occupancy``
            overwritten from these inputs.

        Raises
        ------
        ValueError
            If no template is available, or its atom count differs from these
            inputs.
        """
        if template is None:
            template = self.atom_array
        if template is None:
            raise ValueError(
                "These LossInputs carry no atom array; pass `template` or build them with "
                "LossInputs.from_atom_array."
            )
        n_atoms = self.b_factors.shape[-1]
        if template.array_length() != n_atoms:
            raise ValueError(
                f"template has {template.array_length()} atoms, but these LossInputs "
                f"describe {n_atoms}; pass the atom array the inputs were built from."
            )

        atom_array = template.copy()
        # Biotite annotations are numpy: collapse the leading batch dims, take element 0,
        # and move to CPU (`np.asarray` inside `set_annotation` raises for CUDA tensors).
        atom_array.coord = (
            self.input_coords.reshape(-1, n_atoms, 3)[0]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .numpy()
        )
        atom_array.set_annotation(
            "b_factor",
            self.b_factors.reshape(-1, n_atoms)[0]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .numpy(),
        )
        atom_array.set_annotation("occupancy", np.ones(n_atoms, dtype=np.float32))
        return atom_array


@runtime_checkable
class LossFunctionProtocol(Protocol):
    """Protocol for loss functions used in guided sampling.

    Any callable that computes a scalar loss from atomic coordinates
    and properties can implement this protocol.

    Sign convention: the returned scalar is **minimized**. Lower is better, so
    every implementation is a loss or a penalty, and a term naturally written as
    a score to maximize must negate itself. Guidance backpropagates the value as
    a loss and Feynman-Kac steering selects particles with ``argmin``, so a
    sign-inverted term steers away from the data rather than towards it. Weighted
    combinations (:class:`~sampleworks.core.losses.composite.CompositeLoss`)
    are only meaningful when every term agrees on this.
    """

    def __call__(
        self,
        coordinates: Float[torch.Tensor, "batch n_atoms 3"],
        elements: Int[torch.Tensor, "batch n_atoms"],
        b_factors: Float[torch.Tensor, "batch n_atoms"],
        occupancies: Float[torch.Tensor, "batch n_atoms"],
    ) -> Float[torch.Tensor, ""]:
        """Compute loss value from atomic coordinates and properties.

        Parameters
        ----------
        coordinates
            Atomic coordinates, shape [batch, n_atoms, 3]
        elements
            Atomic element indices, shape [batch, n_atoms]
        b_factors
            Per-atom B-factors, shape [batch, n_atoms]
        occupancies
            Per-atom occupancies, shape [batch, n_atoms]

        Returns
        -------
        Float[torch.Tensor, ""]
            Scalar loss value
        """
        ...


@runtime_checkable
class PreparableLossFunctionProtocol(LossFunctionProtocol, Protocol):
    """Protocol for loss functions that must be bound to their loss inputs first.

    A loss whose forward model depends on the atom ordering itself — element
    symbols, residue identity, a unit cell — cannot be fully built from the input
    file: the generative model may add, drop or reorder atoms relative to the
    deposited structure (see ``utils/atom_reconciler.py``). Such losses are
    constructed in two phases: ``__init__`` takes the up-front configuration, and
    :meth:`prepare` binds the loss to the :class:`LossInputs` once sampling has
    built them. Those are the same inputs every subsequent ``__call__`` is fed, so
    what the loss is prepared against and what it scores cannot diverge. Their
    ``atom_array`` carries the model topology; :meth:`LossInputs.to_atom_array`
    rebuilds a reference ``AtomArray`` (model identities, reconciled coordinates
    and B-factors) for forward models that need one.
    """

    def prepare(self, loss_inputs: LossInputs, *, device: torch.device | str = "cpu") -> None:
        """Bind this loss to the inputs its ``__call__`` will receive.

        Mutates the loss in place and returns nothing. Implementations must be
        re-runnable, so a caller can prepare the same loss again for different
        inputs or a different device, and must not write to ``loss_inputs`` or
        its ``atom_array``.

        Parameters
        ----------
        loss_inputs
            Inputs built for the sampled coordinates (model atom space), as
            returned by ``SampleworksProcessedStructure.to_loss_inputs``.
        device
            PyTorch device the prepared state is placed on.
        """
        ...


def prepare_loss_if_needed(
    loss_function: LossFunctionProtocol,
    loss_inputs: LossInputs,
    *,
    device: torch.device | str = "cpu",
) -> None:
    """Prepare ``loss_function`` against ``loss_inputs`` when it asks to be prepared.

    Losses that do not implement :class:`PreparableLossFunctionProtocol` are
    left untouched, so callers can apply this unconditionally.

    Parameters
    ----------
    loss
        Loss function about to be used for guidance.
    loss_inputs
        Inputs the loss's ``__call__`` will be fed; ``loss_inputs.atom_array``
        is the model-order topology the coordinates follow.
    device
        PyTorch device the loss's prepared state is placed on.
    """
    if isinstance(loss_function, PreparableLossFunctionProtocol):
        loss_function.prepare(loss_inputs, device=device)


@runtime_checkable
class AccumulableLossFunctionProtocol(LossFunctionProtocol, Protocol):
    """Protocol for losses that can be scored one ensemble member at a time.

    Guidance backpropagates a single scalar through every member's denoiser forward
    at once, so peak memory grows with the ensemble: the autograd graphs of all
    members are alive together when ``backward()`` runs. A loss that splits into a
    cheap per-member part and a reduction over members lets the caller score one
    member at a time and free each graph before the next, trading a second set of
    forwards for memory that no longer scales with the ensemble.

    The split is two methods. :meth:`member_contributions` scores a *slice* of the
    ensemble and returns what that slice adds to the loss -- a density grid, a
    per-pair overlap, a scalar penalty. :meth:`reduce_contributions` takes one such
    result per slice and produces the scalar loss. The reduction may be anything: a
    sum of grids followed by a comparison against the map, a maximum over members, a
    mean. It is handed the per-slice results separately rather than pre-combined, so
    reductions that are not sums (the steric-clash term takes a maximum over members)
    still work.

    Implementations must satisfy, for any partition of the batch into slices::

        loss(coordinates, ...) == loss.reduce_contributions(
            [loss.member_contributions(coordinates[s], ...) for s in slices]
        )

    up to floating-point reassociation. ``tests/losses/test_loss_function_contract.py``
    checks this for every accumulable loss, which is what makes the memory-saving path
    safe to switch on.
    """

    def member_contributions(
        self,
        coordinates: Float[torch.Tensor, "batch n_atoms 3"],
        elements: Int[torch.Tensor, "batch n_atoms"],
        b_factors: Float[torch.Tensor, "batch n_atoms"],
        occupancies: Float[torch.Tensor, "batch n_atoms"],
    ) -> tuple[torch.Tensor, ...]:
        """Score one slice of the ensemble, before the reduction over members.

        Parameters
        ----------
        coordinates, elements, b_factors, occupancies
            As :meth:`LossFunctionProtocol.__call__`, but with a batch axis covering
            only the members in this slice.

        Returns
        -------
        tuple of torch.Tensor
            This slice's contributions, in the order :meth:`reduce_contributions`
            expects. Several tensors let a loss carry terms that reduce differently
            (a sum and a maximum, say).
        """
        ...

    def reduce_contributions(
        self, contributions: Sequence[tuple[torch.Tensor, ...]]
    ) -> Float[torch.Tensor, ""]:
        """Combine per-slice contributions into the scalar loss.

        Parameters
        ----------
        contributions
            One :meth:`member_contributions` result per slice, in batch order.

        Returns
        -------
        Float[torch.Tensor, ""]
            The scalar ``__call__`` would have returned for the whole batch.
        """
        ...


def accumulable_or_none(
    loss_function: LossFunctionProtocol,
) -> AccumulableLossFunctionProtocol | None:
    """Return ``loss_function`` when it can be scored member by member, else None.

    A ``runtime_checkable`` protocol only checks that the method names exist, which is
    enough here: the contract test is what establishes that they agree with ``__call__``.

    Parameters
    ----------
    loss_function
        Loss function guidance is about to use.

    Returns
    -------
    AccumulableLossFunctionProtocol or None
        The loss itself when it implements the accumulable protocol, otherwise None.
    """
    if not isinstance(loss_function, AccumulableLossFunctionProtocol):
        return None
    # A combination exposes the methods whatever it combines, so it reports for itself
    # whether every term it holds can be scored member by member.
    if not getattr(loss_function, "supports_accumulation", True):
        return None
    return loss_function


@runtime_checkable
class ScheduledLossFunctionProtocol(LossFunctionProtocol, Protocol):
    """Protocol for loss functions whose form depends on how far guidance has progressed.

    ``LossFunctionProtocol`` carries no time, so a loss that changes over the
    run -- a term switched on only for the last guided steps, say -- exposes the
    loss in force at each point instead. Trajectory scalers call
    :meth:`at_progress` once per guided step and score with what it returns.
    """

    def at_progress(self, progress: float) -> LossFunctionProtocol:
        """Return the loss in force at ``progress`` through the guided steps.

        Must not mutate ``self``: the returned loss is a per-step snapshot.

        Parameters
        ----------
        progress
            Position in the guided steps, 0 at the first and 1 at the last (see
            :func:`~sampleworks.core.losses.weight_schedule.guidance_progress`).
        """
        ...


def loss_at_progress(loss_function: LossFunctionProtocol, progress: float) -> LossFunctionProtocol:
    """Return the loss in force at ``progress`` when ``loss_function`` is scheduled.

    Losses that do not implement :class:`ScheduledLossFunctionProtocol` are
    returned unchanged, so callers can apply this unconditionally.

    Parameters
    ----------
    loss_function
        Loss function the run guides with.
    progress
        Position in the guided steps, 0 at the first and 1 at the last.

    Returns
    -------
    LossFunctionProtocol
        The loss to score this step with.
    """
    if isinstance(loss_function, ScheduledLossFunctionProtocol):
        return loss_function.at_progress(progress)
    return loss_function
