from collections.abc import Sequence
from typing import Any, cast

import gemmi
import numpy as np
import torch
from biotite.structure import AtomArray, AtomArrayStack
from jaxtyping import ArrayLike, Float, Int
from loguru import logger

from sampleworks.core.forward_models.xray.real_space_density import (
    DifferentiableTransformer,
    scale_map,
    use_cuda_density_kernels,
    XMap_torch,
)
from sampleworks.core.forward_models.xray.real_space_density_deps.qfit.sf import (
    ATOM_STRUCTURE_FACTORS,
    ELECTRON_SCATTERING_FACTORS,
    ELEMENT_TO_SCATTERING_INDEX,
)
from sampleworks.core.forward_models.xray.real_space_density_deps.qfit.volume import (
    XMap,
)
from sampleworks.core.losses.options import (
    ELECTRON_SCATTERING_TABLES,
    RealSpaceDensityOptions,
    SCATTERING_TABLES,
    XRAY_SCATTERING_TABLES,
)
from sampleworks.core.losses.protocol import LossInputs
from sampleworks.core.losses.registry import LossBuildContext
from sampleworks.utils.elements import elements_to_scattering_indices
from sampleworks.utils.torch_utils import try_gpu


def neutral_gemmi_elements() -> dict[str, gemmi.Element]:
    """Map each scattering-index symbol to the neutral gemmi element it scatters as.

    gemmi's IT92 and C4322 tables cover neutral atoms only, so the charge suffix is
    dropped (``Fe2+`` scatters as ``Fe``). Symbols gemmi does not recognize -- the
    ``'?'`` placeholder and qFit's valence pseudo-elements -- are left out and fall
    to the caller's zero-fill.

    Returns
    -------
    dict[str, gemmi.Element]
        Neutral gemmi element for every recognized key of
        :data:`ELEMENT_TO_SCATTERING_INDEX`.
    """
    elements = {}
    for element in ELEMENT_TO_SCATTERING_INDEX:
        gemmi_element = gemmi.Element(element.rstrip("+-0123456789"))
        if gemmi_element.atomic_number != 0:
            elements[element] = gemmi_element
    return elements


def it92_structure_factors() -> dict[str, list[list[float]]]:
    """IT92 X-ray scattering coefficients from gemmi, laid out like ATOM_STRUCTURE_FACTORS.

    IT92 is four Gaussians plus a constant. The constant takes the sixth ``a``
    slot and the fifth pair is zero, which is how the six-term integrand already
    reads a row, so no change downstream.

    Returns
    -------
    dict[str, list[list[float]]]
        ``[a, b]`` coefficient rows, each of length 6, keyed by element symbol.
    """
    factors = {}
    for element, gemmi_element in neutral_gemmi_elements().items():
        it92 = gemmi_element.it92
        factors[element] = [[*it92.a, 0.0, it92.c], [*it92.b, 0.0, 0.0]]
    return factors


def c4322_structure_factors() -> dict[str, list[list[float]]]:
    """C4322 electron scattering coefficients from gemmi, laid out like the Peng table.

    C4322 (International Tables Vol. C, Table 4.3.2.2) is five Gaussians with no
    constant term, the same layout as ELECTRON_SCATTERING_FACTORS (Peng et al. 1996),
    which is what the em branch of the density integrand reads.

    Returns
    -------
    dict[str, list[list[float]]]
        ``[a, b]`` coefficient rows, each of length 5, keyed by element symbol.
    """
    factors = {}
    for element, gemmi_element in neutral_gemmi_elements().items():
        c4322 = gemmi_element.c4322
        factors[element] = [list(c4322.a), list(c4322.b)]
    return factors


def resolve_scattering_table(em_mode: bool, scattering_table: str | None) -> str:
    """Pick the scattering table for a mode, and reject a table that does not fit it.

    Parameters
    ----------
    em_mode
        Whether electron scattering factors are wanted.
    scattering_table
        One of :data:`SCATTERING_TABLES`, or ``None`` for the mode's default:
        ``"electron"`` with ``em_mode``, ``"wk1995"`` otherwise.

    Returns
    -------
    str
        The table name to use.

    Raises
    ------
    ValueError
        If the name is unknown, or an X-ray table is paired with ``em_mode`` or an
        electron table without it.
    """
    if scattering_table is None:
        return "electron" if em_mode else "wk1995"
    if scattering_table not in SCATTERING_TABLES:
        raise ValueError(
            f"Unknown scattering_table {scattering_table!r}; use one of {SCATTERING_TABLES}."
        )
    if em_mode and scattering_table in XRAY_SCATTERING_TABLES:
        raise ValueError(
            f"scattering_table={scattering_table!r} is an X-ray table and cannot be used "
            f"with em_mode; use one of {ELECTRON_SCATTERING_TABLES}."
        )
    if not em_mode and scattering_table in ELECTRON_SCATTERING_TABLES:
        raise ValueError(
            f"scattering_table={scattering_table!r} needs em_mode; "
            f"use one of {XRAY_SCATTERING_TABLES}."
        )
    return scattering_table


def setup_scattering_params(
    em_mode: bool, device: torch.device, scattering_table: str | None = None
) -> torch.Tensor:
    """Set up atomic scattering parameters for density calculation.

    The returned tensor is indexed by the values in
    :data:`ELEMENT_TO_SCATTERING_INDEX`

    Any element without a tabulated scattering factor is left as zeros and logged
    as it indicates an unrecognised element in the input

    Parameters
    ----------
    em_mode
        If ``True``, use electron scattering factors for cryo-EM. If
        ``False``, use X-ray scattering factors.
    device
        PyTorch device that should own the returned lookup tensor.
    scattering_table
        Table name as in Phenix: ``"wk1995"`` (Waasmaier & Kirfel 1995, the qFit
        table above), ``"it1992"`` (International Tables for Crystallography
        Vol. C, Table 6.1.1.4, read from gemmi), ``"electron"`` (Peng et al.
        1996, built in) or ``"c4322"`` (International Tables Vol. C, Table
        4.3.2.2, read from gemmi). ``None`` takes the mode's default,
        ``"electron"`` for ``em_mode`` and ``"wk1995"`` otherwise; see
        :func:`resolve_scattering_table`.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(n_indices, n_coeffs, 2)`` containing scattering
        coefficients.

    Raises
    ------
    ValueError
        If ``scattering_table`` is unknown or does not match ``em_mode``.
    """
    scattering_table = resolve_scattering_table(em_mode, scattering_table)
    if scattering_table == "it1992":
        structure_factors = it92_structure_factors()
    elif scattering_table == "electron":
        structure_factors = ELECTRON_SCATTERING_FACTORS
    elif scattering_table == "c4322":
        structure_factors = c4322_structure_factors()
    else:
        structure_factors = ATOM_STRUCTURE_FACTORS
    n_coeffs = len(structure_factors["C"][0])
    n_elements = max(ELEMENT_TO_SCATTERING_INDEX.values()) + 1
    scattering_tensor = torch.zeros((n_elements, n_coeffs, 2), dtype=torch.float32, device=device)

    for element, idx in ELEMENT_TO_SCATTERING_INDEX.items():
        if element not in structure_factors or element == "?":
            logger.warning(
                f"Element '{element}' (scattering index {idx}) has no tabulated "
                "scattering factors and will contribute zero density. This indicates "
                "the scattering factor table is incomplete for this element."
            )
            continue
        factor_tensor = torch.tensor(
            structure_factors[element], dtype=torch.float32, device=device
        ).T
        scattering_tensor[idx] = factor_tensor

    return scattering_tensor


def extract_density_inputs_from_atomarray(
    atom_array_or_stack: AtomArray | AtomArrayStack, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract and prepare atomic data for density calculation.

    Filters out atoms with invalid coordinates or zero occupancy, converts
    element names to atomic numbers, and handles NaN B-factors.

    For :class:`~biotite.structure.AtomArrayStack` inputs, coordinates from all
    models are used (one per batch entry) with shared element types,
    B-factors, and occupancy annotations. Note that this does mean that the occupancy
    values may sum to greater than 1 - we log a warning in this case but keep the provided
    occupancies unchanged.

    Parameters
    ----------
    atom_array_or_stack : AtomArray | AtomArrayStack
        Structure to extract data from. May be a single
        :class:`~biotite.structure.AtomArray` or a multi-model
        :class:`~biotite.structure.AtomArrayStack`.
    device : torch.device-like
        PyTorch device to place tensors on

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        Tuple of (coordinates, elements, b_factors, occupancies) as PyTorch
        tensors. For a single ``AtomArray`` the shapes are
        ``(1, n_atoms, 3)``, ``(1, n_atoms)``, ``(1, n_atoms)``,
        ``(1, n_atoms)``. For an ``AtomArrayStack`` with *M* models the batch
        dimension is *M* instead of 1.
    """

    is_stack = isinstance(atom_array_or_stack, AtomArrayStack)

    coords = cast(np.ndarray[Any, np.dtype[np.float64]], atom_array_or_stack.coord)
    occupancy = cast(np.ndarray[Any, np.dtype[np.float64]], atom_array_or_stack.occupancy)
    b_factor = cast(np.ndarray[Any, np.dtype[np.float64]], atom_array_or_stack.b_factor)
    elements = cast(np.ndarray[Any, np.dtype[np.str_]], atom_array_or_stack.element)

    if is_stack:
        # coords is (batch, n_atoms, 3), annotations are (n_atoms,)
        n_models = coords.shape[0]
        n_total = coords.shape[1]
        # NOTE: an atom is invalid if ANY model has non-finite coordinates currently
        invalid_coords_mask = ~np.isfinite(coords).all(axis=-1).all(axis=0)
    else:
        n_models = 1
        n_total = len(coords)
        invalid_coords_mask = ~np.isfinite(coords).all(axis=-1)

    zero_occ_mask = occupancy <= 0
    valid_mask = ~invalid_coords_mask & ~zero_occ_mask

    n_invalid_coords = int(invalid_coords_mask.sum())
    n_zero_occ = int((zero_occ_mask & ~invalid_coords_mask).sum())
    n_valid = int(valid_mask.sum())

    if n_invalid_coords > 0 or n_zero_occ > 0:
        logger.info(
            f"Filtered {n_invalid_coords + n_zero_occ} atoms: "
            f"{n_invalid_coords} with invalid coords, {n_zero_occ} with zero occupancy "
            f"({n_valid}/{n_total} atoms remaining)"
        )

    # TODO can we use [..., valid_mask] here?
    if is_stack:
        valid_coords = coords[:, valid_mask]
    else:
        valid_coords = coords[valid_mask]

    valid_elements = elements[valid_mask]
    valid_b_factor = b_factor[valid_mask]
    valid_occupancy = occupancy[valid_mask]

    if is_stack:
        if not np.all(valid_occupancy * n_models <= 1.0):
            logger.warning(
                f"AtomArrayStack with {n_models} models: occupancy values sum to > 1 for "
                f"some atoms (max sum {valid_occupancy.max() * n_models:.4f}). This may lead to "
                "higher density values than expected under "
                f"uniform model weighting (expected {1 / n_models:.4f}). Keeping "
                "provided occupancies unchanged."
            )

    coords_tensor = torch.from_numpy(valid_coords.copy()).to(device, dtype=torch.float32)
    element_indices = elements_to_scattering_indices(valid_elements)
    elements_tensor = torch.tensor(element_indices, device=device, dtype=torch.long)
    b_factors_tensor = torch.from_numpy(valid_b_factor.copy()).to(device, dtype=torch.float32)

    nan_b_factor_mask = torch.isnan(b_factors_tensor)
    num_nan_b_factors = int(nan_b_factor_mask.sum().item())
    if num_nan_b_factors > 0:
        logger.warning(
            f"{num_nan_b_factors} atoms have NaN B-factors; assigning default B-factor of 20.0"
        )
    b_factors_tensor = torch.where(
        nan_b_factor_mask,
        torch.tensor(20.0, device=device),
        b_factors_tensor,
    )
    occupancies_tensor = torch.from_numpy(valid_occupancy.copy()).to(device, dtype=torch.float32)

    if is_stack:
        # coords_tensor is already (n_models, n_valid, 3)
        # Expand shared annotations to (n_models, n_valid)
        elements_tensor = elements_tensor.unsqueeze(0).expand(n_models, -1)
        b_factors_tensor = b_factors_tensor.unsqueeze(0).expand(n_models, -1)
        occupancies_tensor = occupancies_tensor.unsqueeze(0).expand(n_models, -1)
    else:
        coords_tensor = coords_tensor.unsqueeze(0)
        elements_tensor = elements_tensor.unsqueeze(0)
        b_factors_tensor = b_factors_tensor.unsqueeze(0)
        occupancies_tensor = occupancies_tensor.unsqueeze(0)

    return coords_tensor, elements_tensor, b_factors_tensor, occupancies_tensor


class RealSpaceLossFunction:
    def __init__(
        self,
        xmap: XMap,
        scattering_params: torch.Tensor,
        selection: ArrayLike | torch.Tensor,
        em: bool = False,
        loss_order: int = 2,
        device: torch.device | None = None,
        allow_torch_fallback: bool = False,
    ):
        """Hardcoded loss function for now, L1 or L2 loss for fitting real space
        electron density.

        TODO: decide whether these should take in structure or take in
        coords, bfactors, etc. separately. Leaning towards separate, as then
        the functions will be pure and we can do grad w.r.t. input."""

        if device is None:
            device = try_gpu()

        self.transformer = DifferentiableTransformer(
            xmap=XMap_torch(xmap, device=device),
            scattering_params=scattering_params,
            em=em,
            device=device,
            use_cuda_kernels=use_cuda_density_kernels(
                device, allow_torch_fallback=allow_torch_fallback
            ),
        )

        # TODO: selection doesn't do anything right now
        self.selection = (
            selection
            if torch.is_tensor(selection)
            else torch.tensor(selection).to(device=device, dtype=torch.bool)
        )
        self.device = device
        if loss_order == 1:
            self.loss = torch.nn.L1Loss()
        elif loss_order == 2:
            self.loss = torch.nn.MSELoss()
        else:
            raise ValueError("Invalid loss_order, must be 1 or 2")

        # Set by prepare(); None means every call finds the unique pairs itself.
        self._unique_combinations: Float[torch.Tensor, "n_unique 2"] | None = None
        self._inverse_indices: Int[torch.Tensor, "*batch n_atoms"] | None = None

    def prepare(self, loss_inputs: LossInputs, *, device: torch.device | str = "cpu") -> None:
        """Find the unique (element, B-factor) pairs of the loss inputs once.

        An atom's density depends only on its element and B-factor, so the forward
        model integrates each unique pair once and indexes the result back onto the
        atoms. Finding the pairs here instead of on every call takes ``torch.unique``,
        whose output shape depends on the data, out of ``__call__``, so a prepared
        loss runs under ``torch.vmap``. Preparing is optional: an unprepared loss
        finds the pairs on every call.

        Parameters
        ----------
        loss_inputs
            Inputs every later ``__call__`` is fed. Only ``elements`` and
            ``b_factors`` are read.
        device
            PyTorch device the unique pairs and their inverse indices are placed on.
        """
        elements = loss_inputs.elements
        combined = torch.stack([elements.reshape(-1), loss_inputs.b_factors.reshape(-1)], dim=1)
        unique_combinations, inverse_indices = torch.unique(combined, dim=0, return_inverse=True)
        self._unique_combinations = unique_combinations.to(device)
        self._inverse_indices = inverse_indices.reshape(elements.shape).to(device)

    def structure_to_loss_input(
        self, structure: dict
    ) -> dict[str, Float[torch.Tensor, "..."] | Int[torch.Tensor, "..."]]:
        coordinates, elements, b_factors, occupancies = extract_density_inputs_from_atomarray(
            structure["asym_unit"], self.device
        )

        return {
            "coordinates": coordinates,
            "elements": elements,
            "b_factors": b_factors,
            "occupancies": occupancies,
        }

    def __call__(
        self,
        coordinates: Float[torch.Tensor, "batch n_atoms 3"],
        elements: Int[torch.Tensor, "batch n_atoms"],
        b_factors: Float[torch.Tensor, "batch n_atoms"],
        occupancies: Float[torch.Tensor, "batch n_atoms"],
    ) -> Float[torch.Tensor, ""]:
        """Pure function for computing loss. Call .backward() on this to get gradients
        w.r.t. input.

        Parameters
        ----------
        coordinates: Float[torch.Tensor, "batch n_atoms 3"]
            Atomic coordinates
        elements: Int[torch.Tensor, "batch n_atoms"]
            Atomic elements. After :meth:`prepare`, these and ``b_factors`` must be
            the ones it was given; their unique pairs are not looked up again.
        b_factors: Float[torch.Tensor, "batch n_atoms"]
            Per-atom B-factor
        occupancies: Float[torch.Tensor, "batch n_atoms"]
            Per-atom occupancies

        Returns
        -------
        torch.Tensor
            Loss value

        Raises
        ------
        ValueError
            If the loss was prepared for inputs of a different shape.
        """
        return self.reduce_contributions(
            [self.member_contributions(coordinates, elements, b_factors, occupancies)]
        )

    def member_contributions(
        self,
        coordinates: Float[torch.Tensor, "batch n_atoms 3"],
        elements: Int[torch.Tensor, "batch n_atoms"],
        b_factors: Float[torch.Tensor, "batch n_atoms"],
        occupancies: Float[torch.Tensor, "batch n_atoms"],
    ) -> tuple[torch.Tensor, ...]:
        """Density this slice of the ensemble scatters onto the map grid.

        Occupancies already carry the ``1 / ensemble_size`` weighting, so the grids of
        a partitioned ensemble sum to the grid of the whole one. See
        :class:`~sampleworks.core.losses.protocol.AccumulableLossFunctionProtocol`.

        Parameters
        ----------
        coordinates, elements, b_factors, occupancies
            As :meth:`__call__`, with a batch axis covering only this slice.

        Returns
        -------
        tuple of torch.Tensor
            One grid, shaped like the target map.

        Raises
        ------
        ValueError
            If the per-atom shape differs from the one :meth:`prepare` was given, or
            the slice has more members than the prepared batch.
        """
        inverse_indices = self._slice_inverse_indices(elements)
        return (
            self.transformer(
                coordinates=coordinates,
                elements=elements,
                b_factors=b_factors,
                occupancies=occupancies,
                unique_combinations=self._unique_combinations,
                inverse_indices=inverse_indices,
            ).sum(0),  # sum over the batch dimension: members share one map
        )

    def reduce_contributions(
        self, contributions: Sequence[tuple[torch.Tensor, ...]]
    ) -> Float[torch.Tensor, ""]:
        """Score the summed model density against the target map.

        Parameters
        ----------
        contributions
            One :meth:`member_contributions` result per slice of the ensemble.

        Returns
        -------
        Float[torch.Tensor, ""]
            Real-space agreement between the ensemble's density and the map.
        """
        density = contributions[0][0]
        for (grid,) in contributions[1:]:
            density = density + grid
        return self.loss(density, self.transformer.xmap.array)

    def _slice_inverse_indices(
        self, elements: Int[torch.Tensor, "batch n_atoms"]
    ) -> torch.Tensor | None:
        """Return the prepared scattering-factor lookup for a batch of ``elements`` rows.

        :meth:`prepare` builds one row per ensemble member. The pipeline gives every
        member the same elements and B-factors (``LossInputs.from_atom_array`` broadcasts
        one atom array across the batch), so the rows are identical and a slice of the
        ensemble takes the first rows of the lookup.

        Parameters
        ----------
        elements
            Atomic element indices for the slice being scored.

        Returns
        -------
        torch.Tensor or None
            The matching rows, or None when the loss was never prepared.

        Raises
        ------
        ValueError
            If the per-atom shape differs from the prepared one, or the slice has more
            members than the prepared batch.
        """
        if self._inverse_indices is None:
            return None
        prepared = self._inverse_indices
        if elements.shape[1:] != prepared.shape[1:]:
            raise ValueError(
                f"elements has shape {tuple(elements.shape)} but prepare() was given loss "
                f"inputs of shape {tuple(prepared.shape)}. Call prepare() with "
                "the loss inputs the loss is evaluated on."
            )
        if elements.shape[0] > prepared.shape[0]:
            raise ValueError(
                f"elements has shape {tuple(elements.shape)} but prepare() was given loss "
                f"inputs of shape {tuple(prepared.shape)}. Call prepare() with "
                "the loss inputs the loss is evaluated on."
            )
        return prepared[: elements.shape[0]]


def build_real_space_density_loss(
    options: RealSpaceDensityOptions, context: LossBuildContext
) -> RealSpaceLossFunction:
    """Build the real-space density loss from its configured options.

    Parameters
    ----------
    options
        Density loss options: map path, resolution, loss order, and which
        scattering factors to use.
    context
        Run-level inputs; the parsed input structure and the target device.

    Returns
    -------
    RealSpaceLossFunction
        Loss scoring the model against the given map.

    Raises
    ------
    ValueError
        If the map or the resolution is missing.
    """
    if options.density is None:
        raise ValueError(
            "The real_space_density loss needs a density map. Pass --density, or set "
            "loss_options.density in a --loss-config file."
        )
    if options.resolution is None:
        raise ValueError(
            "The real_space_density loss needs a map resolution. Pass --resolution, or "
            "set loss_options.resolution in a --loss-config file."
        )

    device = torch.device(context.device) if isinstance(context.device, str) else context.device

    logger.debug(f"Loading density map from {options.density}")
    xmap = XMap.fromfile(options.density, resolution=options.resolution)
    # The forward model places symmetry copies on the map's own grid, so a cropped map must
    # be expanded to the unit cell. P1 maps are left as they are: canonical_unit_cell drops
    # the origin that cryo-EM maps carry, and the identity operation needs no expansion.
    if len(xmap.unit_cell.space_group.symop_list) > 1 and not xmap.is_canonical_unit_cell():
        xmap = xmap.canonical_unit_cell()

    logger.debug("Setting up scattering parameters")
    atom_array = context.structure["asym_unit"]
    scattering_params = setup_scattering_params(
        em_mode=options.em, device=device, scattering_table=options.scattering_table
    )

    selection_mask = atom_array.occupancy > 0
    logger.info(f"Selected {selection_mask.sum()} atoms with occupancy > 0")

    loss = RealSpaceLossFunction(
        xmap,
        scattering_params,
        selection_mask,
        em=options.em,
        loss_order=options.loss_order,
        device=device,
        allow_torch_fallback=options.allow_torch_fallback,
    )

    # Experimental maps come in arbitrary units (sigma-scaled X-ray, raw cryo-EM) while the
    # transformer computes absolute density. Scale the target map to the input structure's
    # computed density, as qFit does, so the loss fits the map's shape rather than its level.
    inputs = loss.structure_to_loss_input(context.structure)
    target = loss.transformer.xmap.array
    with torch.no_grad():
        model_density = loss.transformer(**inputs).sum(0).to(target.dtype)
        mask = loss.transformer.create_mask(inputs["coordinates"].reshape(-1, 3), radius=2.0)
        loss.transformer.xmap.array = scale_map(target, model_density, mask)
    logger.info(
        f"Scaled target map to the input structure's computed density within 2 A of its atoms: "
        f"masked std {target[mask].std():.3g} -> {loss.transformer.xmap.array[mask].std():.3g}"
    )
    return loss
