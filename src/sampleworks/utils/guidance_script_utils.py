from __future__ import annotations

import json
import os
import pickle
import traceback
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from atomworks.io.transforms.atom_array import ensure_atom_array_stack
from biotite import DeserializationError, InvalidFileError
from biotite.database import RequestError
from biotite.database.rcsb import fetch
from biotite.structure import (
    AtomArray,
    AtomArrayStack,
    get_residue_positions,
    get_residue_starts,
    stack,
)
from biotite.structure.io.pdbx import CIFFile, set_structure
from loguru import logger

from sampleworks.core.losses.config import build_loss
from sampleworks.core.losses.registry import LossBuildContext
from sampleworks.core.samplers.edm import AF3EDMSampler, EDMSamplerConfig
from sampleworks.core.samplers.schedule import NoiseScheduleConfig
from sampleworks.core.scalers.fk_steering import FKSteering
from sampleworks.core.scalers.latent_optimization import LatentOptimization  # IT-opt wiring (added)
from sampleworks.core.scalers.protocol import StepScalerProtocol
from sampleworks.core.scalers.pure_guidance import PureGuidance
from sampleworks.core.scalers.step_scalers import (
    DataSpaceDPSScaler,
    NoiseSpaceDPSScaler,
    NoScalingScaler,
)
from sampleworks.eval.occupancy_utils import (
    extract_protein_and_occupancy,
    rcsb_id_from_protein_name,
)
from sampleworks.utils.atom_array_utils import parse_structure
from sampleworks.utils.atom_reconciler import AtomReconciler
from sampleworks.utils.cif_utils import (
    add_category_to_cif,
    renumber_atom_site_ids,
    resolve_mixed_hetatm_atom_altlocs,
)
from sampleworks.utils.deposit_ids import (
    annotate_deposit_ids,
    Deposit,
    DEPOSIT_LABEL_ANNOTATIONS,
    DepositMismatchError,
    place_in_deposit,
    set_deposited_structure,
)
from sampleworks.utils.guidance_constants import (
    GuidanceType,
    StructurePredictor,
)
from sampleworks.utils.guidance_script_arguments import (
    _resolve_checkpoint,
    GuidanceConfig,
    JobResult,
    validate_model_checkpoint,
)
from sampleworks.utils.msa import MSAManager
from sampleworks.utils.sequence import apply_sequence_override, infer_sequence_override


# The following imports aren't compatible with each other and are supported in separate
# hatch/pixi envs
try:
    from sampleworks.models.boltz.wrapper import Boltz1Wrapper, Boltz2Wrapper
except ImportError:
    Boltz1Wrapper = None  # ty:ignore[invalid-assignment]
    logger.warning("Failed to import Boltz, hopefully you're running a different model")
try:
    from sampleworks.models.protenix.wrapper import ProtenixWrapper
except ImportError:
    ProtenixWrapper = None  # ty:ignore[invalid-assignment]
    logger.warning("Failed to import Protenix, hopefully you're running a different model")
try:
    from sampleworks.models.rf3.wrapper import RF3Wrapper
except ImportError:
    RF3Wrapper = None  # ty:ignore[invalid-assignment]
    logger.warning("Failed to import RF3, hopefully you're running a different model")
try:
    from sampleworks.models.protpardelle.wrapper import ProtpardelleWrapper
except (ImportError, OSError):  # OSError can arise from a missing model_params directory
    ProtpardelleWrapper = None  # ty:ignore[invalid-assignment]
    logger.warning(
        "Failed to import Protpardelle, hopefully you're running a different model. "
        "If you intended to use Protpardelle, please additionally check that the "
        "model_params directory exists. You may need to set the environment variable "
        "PROTPARDELLE_MODEL_PARAMS."
    )
try:
    from sampleworks.models.bioemu2.wrapper import BioEmu2Wrapper
except ImportError:
    BioEmu2Wrapper = None  # ty:ignore[invalid-assignment]
    logger.warning("Failed to import BioEmu2, hopefully you're running a different model")

from sampleworks.utils.torch_utils import try_gpu


_RCSB_CACHE = Path("~/.sampleworks/rcsb").expanduser()


def _load_deposit(protein: str, deposit_cif: Path | str | None = None) -> Deposit | None:
    """Read the deposited mmCIF of a protein, so outputs can be written with its ids.

    Parameters
    ----------
    protein : str
        Protein name: an RCSB id followed only by occupancy tokens, as
        ``rcsb_id_from_protein_name`` accepts (e.g. ``"1VME_0.5occA_0.5occB"``).
    deposit_cif : Path | str | None
        Local mmCIF to read instead of fetching the RCSB entry (``--deposit-cif``).

    Returns
    -------
    Deposit | None
        The deposited mmCIF, read from ``deposit_cif`` or else the local RCSB cache, or
        ``None`` (with a warning) when the name is not an RCSB id or the file cannot be
        fetched or read. The cache entry is populated atomically, so concurrent first-time
        fetches cannot read a truncated file.

    Raises
    ------
    OSError, InvalidFileError, ValueError
        If ``deposit_cif`` cannot be read or lacks the categories ``Deposit.from_cif`` needs.
    """
    if deposit_cif is not None:
        return Deposit.from_cif(CIFFile.read(str(deposit_cif)))
    rcsb_id = rcsb_id_from_protein_name(protein)
    if rcsb_id is None:
        logger.warning(
            f"Writing outputs without polymer entity categories: {protein!r} is not an RCSB id"
        )
        return None
    rcsb_id = rcsb_id.lower()
    try:
        _RCSB_CACHE.mkdir(parents=True, exist_ok=True)
        cached_path = _RCSB_CACHE / f"{rcsb_id}.cif"
        if not cached_path.is_file():
            # Grid-search workers share the cache directory. Fetching straight into it lets one
            # worker read another's partially written entry, so stage the download in a private
            # directory on the same filesystem and move it into place atomically.
            with TemporaryDirectory(dir=_RCSB_CACHE) as staging_dir:
                fetched_path = fetch(rcsb_id, format="cif", target_path=staging_dir)
                os.replace(fetched_path, cached_path)
        return Deposit.from_cif(CIFFile.read(str(cached_path)))
    except (
        OSError,
        RequestError,
        DeserializationError,
        InvalidFileError,
        ValueError,
        KeyError,
    ) as error:
        logger.warning(
            f"Writing outputs without polymer entity categories because the deposited "
            f"CIF for {protein!r} could not be loaded: {error}"
        )
        return None


@contextmanager
def _logging_deposit_failure(fallback: str) -> Iterator[None]:
    """Log a failure to label a structure from the deposit, without raising it.

    We don't want a failure here to fail saving coordinates after sampling. Instead we will
    write the structure without the deposit ids.

    A structure that does not fit the deposit (``DepositMismatchError``) is logged as a
    warning. Any other exception is a bug and is logged as an error with its traceback.

    Parameters
    ----------
    fallback : str
        Start of the log message: what the caller does when labelling fails.
    """
    try:
        yield
    except DepositMismatchError as error:
        logger.warning(f"{fallback}: {error}")
    except Exception:
        logger.exception(f"{fallback} because of an unexpected error; this is a bug")


def _with_override_sequences(deposit: Deposit, structure: dict[str, Any]) -> Deposit:
    """Extend a deposit that lists fewer residues than the sequence override, or warn.

    Parameters
    ----------
    deposit : Deposit
        Deposited mmCIF.
    structure : dict[str, Any]
        Input structure after ``apply_sequence_override``; its ``chain_info`` holds the
        override sequence of each protein chain.

    Returns
    -------
    Deposit
        ``deposit`` with each protein chain's sequence extended to its override
        (``Deposit.with_sequences``), or ``deposit`` itself when it cannot be extended.
    """
    sequences = {
        chain_id: info["processed_entity_canonical_sequence"]
        for chain_id, info in structure["chain_info"].items()
        if info["chain_type"].is_protein()
    }
    with _logging_deposit_failure("Keeping the deposited sequence"):
        return deposit.with_sequences(sequences)
    return deposit


def save_trajectory(
    scaler_type: str,
    trajectory,
    atom_array,
    output_dir,
    subdir_name,
    save_every=10,
    deposit: Deposit | None = None,
):
    """Dispatch trajectory serialization to the handler for the selected scaler."""
    # IT-opt wiring (changed): this condition was `== GuidanceType.PURE_GUIDANCE`; we widened it to
    # also accept LATENT_OPT. Latent optimization reuses the pure-guidance trajectory writer because
    # its final sampling pass emits a trajectory with the same [ensemble, atoms, 3] layout that
    # _save_trajectory already expects, so no separate writer is needed for it.
    if scaler_type in (GuidanceType.PURE_GUIDANCE, GuidanceType.LATENT_OPT):
        _save_trajectory(trajectory, atom_array, output_dir, subdir_name, save_every, deposit)
    elif scaler_type == GuidanceType.FK_STEERING:
        _save_fk_steering_trajectory(
            trajectory, atom_array, output_dir, subdir_name, save_every, deposit
        )
    else:  # we shouldn't ever get here, since we can't have run guidance w/o this!
        raise ValueError(f"Invalid scaler type: {scaler_type}")


def _write_coords_into_array(
    array_copy: AtomArrayStack,
    coords: np.ndarray,
) -> None:
    """**Mutates** ``array_copy.coord`` in-place with trajectory coordinates.

    Coordinates must span all atoms in the array. Wrappers are responsible
    for producing model atom arrays with valid coordinates for every atom.
    """
    n_atoms_array = array_copy.coord.shape[-2]
    n_atoms_coords = coords.shape[-2]

    if n_atoms_coords != n_atoms_array:
        raise ValueError(
            f"Trajectory coords ({n_atoms_coords} atoms) don't match "
            f"atom array ({n_atoms_array} atoms)"
        )
    array_copy.coord = coords


def relabel_model_residues(
    model_atom_array: AtomArray,
    struct_atom_array: AtomArray,
    reconciler: AtomReconciler,
    deposit: Deposit | None = None,
) -> AtomArray:
    """Give the model topology the input's residue labels and the B-factors the loss scored.

    (NOTE: "model" refers to the structure prediction output here.)

    Chain, residue number and insertion code come from the input for every model residue with a
    matched atom. Residues the input lacks (termini or gaps predicted under a sequence override)
    take the chain and numbering of the nearest matched residue in the same model chain,
    continuing consecutively. Everything else (atoms, order, names, elements, occupancy) stays
    the model's, except ``b_factor`` on matched atoms, which is the input's, as in
    ``SampleworksProcessedStructure.to_loss_inputs``.

    With ``deposit``, residues instead take their deposited ids (``place_in_deposit``), so a
    residue the model built inside a loop numbered with insertion codes (149A-149E in thrombin)
    gets the right code. If placement fails, the consecutive labels are kept and a warning is
    logged.

    Consecutive labels repeat when the input numbering doesn't have gaps where the model has
    "built" residues, like a refinement output numbered over modelled residues only. A chain with a
    repeated label is numbered by the predicted structure's own residue numbers instead,
    with a warning.

    Parameters
    ----------
    model_atom_array : AtomArray
        Model-space topology, ``n_model`` atoms.
    struct_atom_array : AtomArray
        Filtered input topology the reconciler was built against, ``n_struct`` atoms.
    reconciler : AtomReconciler
        Mapping between the two.
    deposit : Deposit | None
        Deposited mmCIF the input came from; ``None`` keeps the consecutive labels.

    Returns
    -------
    AtomArray
        Relabeled copy of ``model_atom_array``, with the ``DEPOSIT_LABEL_ANNOTATIONS`` when
        placed in ``deposit``.
    """
    model_idx = reconciler.predicted_indices.cpu().numpy()  # (n_common,)
    struct_idx = reconciler.input_indices.cpu().numpy()  # (n_common,)
    starts = get_residue_starts(model_atom_array)  # (n_residues,)
    residue_of_atom = get_residue_positions(  # (n_model,)
        model_atom_array, np.arange(len(model_atom_array))
    )
    residue_chain = model_atom_array.chain_id[starts]  # (n_residues,)
    matched = residue_of_atom[model_idx]  # (n_common,) residue of each common atom

    # (n_residues,) per-residue model -> input res_id offset, chain and insertion code
    offset = np.zeros(len(starts), dtype=int)
    offset[matched] = struct_atom_array.res_id[struct_idx] - model_atom_array.res_id[model_idx]
    chain = residue_chain.copy()
    chain[matched] = struct_atom_array.chain_id[struct_idx]
    ins_code = np.full(len(starts), "", dtype=model_atom_array.ins_code.dtype)
    ins_code[matched] = struct_atom_array.ins_code[struct_idx]

    # Residues the input lacks (chain ends, or gaps the model built) get residue numbers starting
    # from their neighbor. Those numbers can clash with the input's own numbers, and such a residue
    # can take another input chain's label. Clashing chains are renumbered below.
    for model_chain in np.unique(residue_chain):
        residues = np.flatnonzero(residue_chain == model_chain)
        known = residues[np.isin(residues, matched)]
        if known.size == 0:
            continue  # chain absent from the input: keep the model's labels
        # Unmatched residues follow the nearest matched residue before them (else after).
        nearest = known[np.clip(np.searchsorted(known, residues, side="right") - 1, 0, None)]
        offset[residues] = offset[nearest]
        chain[residues] = chain[nearest]

    model_res_id = model_atom_array.res_id[starts]  # (n_residues,)
    res_id = model_res_id + offset
    relabeled = model_atom_array.copy()
    relabeled.chain_id = chain[residue_of_atom]
    relabeled.res_id = res_id[residue_of_atom]
    relabeled.ins_code = ins_code[residue_of_atom]
    relabeled.b_factor[model_idx] = struct_atom_array.b_factor[struct_idx]
    if deposit is not None:
        with _logging_deposit_failure("Numbering model residues without the deposit"):
            return place_in_deposit(relabeled, struct_atom_array, model_idx, struct_idx, deposit)

    def duplicate_labels() -> list[tuple[str, int, str]]:
        labels = Counter(zip(chain.tolist(), res_id.tolist(), ins_code.tolist()))
        return [label for label, count in labels.items() if count > 1]

    duplicates = duplicate_labels()
    if duplicates:
        # The input numbering leaves no room for unmodeled residues that we add in the prediction.
        renumbered = np.isin(chain, sorted({label[0] for label in duplicates}))
        res_id[renumbered] = model_res_id[renumbered]
        ins_code[renumbered] = ""
        relabeled.res_id = res_id[residue_of_atom]
        relabeled.ins_code = ins_code[residue_of_atom]
        logger.warning(
            f"Continuing the input numbering on unmodeled residues repeats residue "
            f"labels, e.g. {duplicates[:3]}. Chains {sorted(set(chain[renumbered].tolist()))} "
            "are renumbered on the predicted model instead."
        )
        duplicates = duplicate_labels()
    if duplicates:
        logger.warning(
            f"Relabeled output model has duplicate residue labels {duplicates}. These residues "
            "will be merged together when the CIF is read back into an AtomArray if they are "
            "adjacent and share a residue name. Otherwise they stay separate but share residue "
            "name and number labels."
        )
    return relabeled


def _write_structure_cif(
    output_path: Path,
    atom_array: AtomArray | AtomArrayStack,
    deposit: Deposit | None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write a structure with unique atom IDs and available entity metadata.

    Parameters
    ----------
    output_path : Path
        Destination CIF path.
    atom_array : AtomArray | AtomArrayStack
        Single structure or multi-model ensemble to serialize. When it carries the
        ``DEPOSIT_LABEL_ANNOTATIONS`` (``_with_deposit_ids``), it is written with the deposit's
        label ids and polymer entity categories.
    deposit : Deposit | None
        The deposit the annotations came from.
    metadata : dict[str, Any] | None
        Optional Sampleworks metadata added to the output CIF.
    """
    cif_file = None
    annotated = set(DEPOSIT_LABEL_ANNOTATIONS) <= set(atom_array.get_annotation_categories())
    if deposit is not None and annotated:
        with _logging_deposit_failure(f"Writing {output_path} without polymer entity categories"):
            # A failed set_deposited_structure can leave rows behind, so keep the file only
            # if it succeeds.
            deposited_cif_file = CIFFile()
            set_deposited_structure(deposited_cif_file, atom_array, deposit)
            cif_file = deposited_cif_file
    if cif_file is None:
        cif_file = CIFFile()
        set_structure(cif_file, atom_array)
    renumber_atom_site_ids(cif_file)
    if metadata is not None:
        add_category_to_cif(cif_file, metadata, category_name="sampleworks")
    cif_file.write(str(output_path))


def _with_deposit_ids(atom_array: AtomArray, deposit: Deposit | None) -> AtomArray:
    """Annotate ``atom_array`` with its deposited label ids, or warn and return it unchanged.

    Parameters
    ----------
    atom_array : AtomArray
        Structure about to be saved.
    deposit : Deposit | None
        The deposit to place it in; ``None`` returns ``atom_array`` unchanged.

    Returns
    -------
    AtomArray
        Annotated copy (``annotate_deposit_ids``), or ``atom_array`` when it cannot be placed.
    """
    if deposit is not None:
        with _logging_deposit_failure("Writing outputs without polymer entity categories"):
            return annotate_deposit_ids(atom_array, deposit)
    return atom_array


def _save_trajectory(
    trajectory,
    atom_array,
    output_dir,
    subdir_name,
    save_every,
    deposit: Deposit | None = None,
):
    """Save a pure-guidance coordinate trajectory as sampled multi-model CIFs."""
    output_dir = Path(output_dir / "trajectory" / subdir_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(atom_array, AtomArrayStack):
        atom_array = atom_array[0]
    if not isinstance(atom_array, AtomArray):
        raise TypeError(
            "Can only save a trajectory of type AtomArray or "
            f"AtomArrayStack, was given {type(atom_array)}"
        )

    for i, coords in enumerate(trajectory):
        ensemble_size = coords.shape[0]
        if i % save_every != 0:
            continue
        array_copy = atom_array.copy()
        array_copy = stack([array_copy] * ensemble_size)
        _write_coords_into_array(array_copy, coords.detach().numpy())
        _write_structure_cif(output_dir / f"trajectory_{i}.cif", array_copy, deposit)


def _save_fk_steering_trajectory(
    trajectory,
    atom_array,
    output_dir,
    subdir_name,
    save_every,
    deposit: Deposit | None = None,
):
    """Save the first-particle FK-steering trajectory as sampled multi-model CIFs."""
    output_dir = Path(output_dir / "trajectory" / subdir_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(atom_array, AtomArrayStack):
        atom_array = atom_array[0]
    if not isinstance(atom_array, AtomArray):
        raise TypeError(
            "Can only save a trajectory of type AtomArray or "
            f"AtomArrayStack, was given {type(atom_array)}"
        )

    for i, coords in enumerate(trajectory):
        ensemble_size = coords.shape[1]  # first dim is the particle dim
        if i % save_every != 0:
            continue
        array_copy = atom_array.copy()
        array_copy = stack([array_copy] * ensemble_size)
        # we save only the first ensemble out of n_particles, since saving
        # each particle at every step would clog trajectory saving
        _write_coords_into_array(array_copy, coords[0].detach().numpy())
        _write_structure_cif(output_dir / f"trajectory_{i}.cif", array_copy, deposit)


def save_losses(losses, output_dir):
    """Write per-step guidance losses to ``losses.txt`` in ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "losses.txt", "w") as f:
        f.write("step,loss\n")
        for i, loss in enumerate(losses):
            if loss is not None:
                f.write(f"{i},{loss}\n")
            else:
                f.write(f"{i},NA\n")


def get_model_and_device(
    device_str: str,
    model_checkpoint_path: str | None,
    model_type: str,
    config: GuidanceConfig | None = None,
    model: Any = None,
) -> tuple[torch.device, Any]:
    """Validate a checkpoint, choose a device, and construct the model wrapper.

    Arguments:
        device_str: The device to use, e.g. "cuda:0" or "cpu".
        model_checkpoint_path: The path to the model checkpoint.
        model_type: The type of model to use.
        config: The configuration object, usually GuidanceConfig, from which extra
           model-specific settings are read, e.g. a path to a YAML config file.
        model: The model to use, if provided, helps to prevent re-loading the actual weights.

    Model-specific settings are read from ``config`` rather than passed as
    separate arguments: ``method`` is used only by the Boltz2 wrapper, and
    ``protpardelle_config_path`` only by the Protpardelle wrapper.
    """

    validated_checkpoint_path = validate_model_checkpoint(model_type, model_checkpoint_path)

    device = torch.device(device_str) if device_str else try_gpu()
    # Triton kernels (BioEmu2's cuEquivariance triangle multiplication) launch on the process's
    # current CUDA device, not the device the tensors live on, so a worker pinned to cuda:N by
    # argument alone fails with "Pointer argument cannot be accessed from Triton".
    if device.type == "cuda":
        torch.cuda.set_device(device)
    logger.debug(f"Using device: {device}")
    if model_type == StructurePredictor.PROTENIX:
        if ProtenixWrapper is None:
            raise ImportError("Protenix dependencies not installed")
        logger.debug(f"Loading Protenix model from {validated_checkpoint_path}")
        model_wrapper = ProtenixWrapper(
            checkpoint_path=validated_checkpoint_path, device=device, model=model
        )
    elif model_type == StructurePredictor.BOLTZ_1:
        if Boltz1Wrapper is None:
            raise ImportError("Boltz dependencies not installed")
        logger.debug(f"Loading Boltz1 model from {validated_checkpoint_path}")
        model_wrapper = Boltz1Wrapper(
            checkpoint_path=validated_checkpoint_path,
            use_msa_manager=True,
            device=device,
            model=model,
        )
    elif model_type == StructurePredictor.BOLTZ_2:
        if Boltz2Wrapper is None:
            raise ImportError("Boltz dependencies not installed")
        method = getattr(config, "method", None)
        if method is None:
            # TODO: make a useful error msg that includes options for method
            raise ValueError("Method must be specified for Boltz2")
        logger.debug(f"Loading Boltz2 model from {validated_checkpoint_path}")
        model_wrapper = Boltz2Wrapper(
            checkpoint_path=validated_checkpoint_path,
            use_msa_manager=True,
            device=device,
            method=method.upper(),
            model=model,
        )
    elif model_type == StructurePredictor.RF3:
        if RF3Wrapper is None:
            raise ImportError("RF3 dependencies not installed")
        logger.debug(f"Loading RF3 model from {validated_checkpoint_path}")
        model_wrapper = RF3Wrapper(
            checkpoint_path=validated_checkpoint_path,
            msa_manager=MSAManager(),
            device=device,
            model=model,
        )
    elif model_type == StructurePredictor.PROTPARDELLE:
        if ProtpardelleWrapper is None:
            raise ImportError("Protpardelle dependencies not installed")
        logger.debug(f"Loading Protpardelle model from {validated_checkpoint_path}")
        model_wrapper = ProtpardelleWrapper(
            config_path=str(Path(config.protpardelle_config_path).expanduser().resolve()),
            checkpoint_path=validated_checkpoint_path,
            device=device,
            model=model,
        )
    elif model_type == StructurePredictor.BIOEMU2:
        if BioEmu2Wrapper is None:
            raise ImportError("BioEmu2 dependencies not installed")
        logger.debug(f"Loading BioEmu2 model from {validated_checkpoint_path}")
        model_wrapper = BioEmu2Wrapper(
            checkpoint_path=validated_checkpoint_path, device=device, model=model
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # (pyright doesn't think Boltz1Wrapper etc are "Any")
    return device, model_wrapper


def load_guidance_structure(structure_path: str | Path) -> dict[str, Any]:
    """Parse the input structure for a guidance run.

    Loss-agnostic: every loss in a run scores the same structure, so it is
    loaded once here and handed to the loss builders through
    :class:`~sampleworks.core.losses.registry.LossBuildContext`.

    Parameters
    ----------
    structure_path : str | Path
        Path to the structure file (``.cif`` / ``.pdb``) to sample around.

    Returns
    -------
    dict[str, Any]
        Atomworks-parsed structure dictionary.
    """
    logger.debug(f"Loading structure from {structure_path}")
    structure_path = Path(structure_path)
    safe_structure_path = resolve_mixed_hetatm_atom_altlocs(structure_path)
    try:
        # Saving matches residues to the deposit by author chain name, which atomworks
        # only loads on request.
        structure = parse_structure(safe_structure_path, extra_fields=["auth_asym_id"])
    finally:
        # resolve_mixed_hetatm_atom_altlocs always returns a Path (pinned by
        # test_always_returns_path), so comparing Paths cannot mistake the
        # original for the temporary copy.
        if safe_structure_path != structure_path:
            try:
                safe_structure_path.unlink()
            except OSError as error:
                logger.warning(f"Failed to remove temporary CIF: {safe_structure_path}: {error}")

    return structure


def saving_template(
    input_structure: dict, guidance_metadata: dict[str, Any], deposit: Deposit | None
) -> AtomArray:
    """Return the structure to save a run's coordinates into, with deposited ids.

    If the model has its own atoms (a different atom count from the input), we save into the
    model's atoms and give them the ids of the input and the deposit
    (``relabel_model_residues``). Otherwise we save into the input's atoms with their
    deposited ids (``_with_deposit_ids``).

    Parameters
    ----------
    input_structure : dict
        Atomworks structure dict of the input; its ``"asym_unit"`` is the input's atoms.
    guidance_metadata : dict[str, Any]
        ``GuidanceOutput.metadata`` of the run. If it has ``"model_atom_array"``, it also has
        ``"struct_atom_array"`` and ``"reconciler"``.
    deposit : Deposit | None
        Deposited mmCIF to label the structure from; ``None`` leaves it unlabeled.

    Returns
    -------
    AtomArray
        One model of the structure to save. It has the ``DEPOSIT_LABEL_ANNOTATIONS`` if it
        could be placed in ``deposit``.
    """
    model_atom_array = guidance_metadata.get("model_atom_array")
    # Use model's internal atom accounting template for mismatch runs when available
    # Wrappers must guarantee model atom arrays have valid coords and occupancy.
    if model_atom_array is not None:
        return relabel_model_residues(
            model_atom_array,
            guidance_metadata["struct_atom_array"],
            guidance_metadata["reconciler"],
            deposit,
        )
    input_atom_array = ensure_atom_array_stack(input_structure["asym_unit"])[0]
    return _with_deposit_ids(input_atom_array, deposit)


def save_everything(
    args: GuidanceConfig,
    losses: list[Any],
    template_atom_array: AtomArray,
    traj_denoised: list[Any],
    traj_next_step: list[Any],
    final_state: torch.Tensor,
    *,
    deposit: Deposit | None,
) -> None:
    """Save everything: refined structure/ensemble CIF, trajectories, and losses.

    The `final_state` coordinates are written into copies of `template_atom_array` before
    saving.  Both the denoised and next-step trajectories are saved as
    multi-model CIF files (subsampled every 10 steps via ``save_trajectory``).

    Parameters
    ----------
    args : GuidanceConfig
        The arguments for the guidance run. This method directly uses args.output_dir,
        and creates that directory if it does not exist. The result of args.as_dict() is
        written to a JSON file in the same directory, and inserted into the output CIF file.
    losses : list[Any]
        Per-step loss values (may contain ``None`` entries for unguided steps).
    template_atom_array : AtomArray
        One model of the structure to save (``saving_template``), with one atom per atom of
        ``final_state``. Wrappers must give model atom arrays valid coordinates and occupancy.
    traj_denoised : list[Any]
        Denoised-prediction trajectory tensors, one per diffusion step.
    traj_next_step : list[Any]
        Next-step (noisy) trajectory tensors, one per diffusion step.
    final_state : torch.Tensor
        Final coordinates with shape ``(ensemble, atoms, 3)``.
    deposit : Deposit | None
        Deposited mmCIF (from ``_load_deposit``) whose ids and categories are written into the
        outputs; ``None`` writes outputs without them.
    """
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Saving results")
    ensemble_size = final_state.shape[0]
    atom_array = stack([template_atom_array.copy() for _ in range(ensemble_size)])
    _write_coords_into_array(atom_array, final_state.detach().cpu().numpy())

    metadata = args.as_dict()
    _write_structure_cif(
        output_dir / "refined.cif",
        atom_array,
        deposit,
        metadata,
    )

    # job_metadata.json (config + JobResult) is written by run_guidance after this returns;
    # don't duplicate it here.

    # Two calls to save_trajectory, very similar, but saving different trajectories!
    save_trajectory(
        args.guidance_type,
        traj_denoised,  # <--- the difference is here!
        template_atom_array,
        output_dir,
        "denoised",
        save_every=10,
        deposit=deposit,
    )
    save_trajectory(
        args.guidance_type,
        traj_next_step,  # <--- and here!
        template_atom_array,
        output_dir,
        "next_step",
        save_every=10,
        deposit=deposit,
    )
    save_losses(losses, output_dir)

    valid_losses = [l for l in losses if l is not None]
    if valid_losses:
        logger.info(f"\nFinal loss: {valid_losses[-1]:.6f}")
        logger.info(f"Initial loss: {valid_losses[0]:.6f}")
        logger.info(f"Loss reduction: {valid_losses[0] - valid_losses[-1]:.6f}")

    logger.info(f"\nResults saved to {output_dir}/")


#####################
# Methods for running model guidance in separate processes, avoiding reloading of the model.
#####################
# These args are passed from run_grid_search.py via GuidanceConfig.
def run_guidance(args: GuidanceConfig, model_wrapper, device) -> JobResult:
    """Wrapper around ``_run_guidance`` to redirect logs and generate a JobResult.

    Parameters
    ----------
    args : GuidanceConfig
        Configuration for the guidance run, including its ``guidance_type``.
    model_wrapper
        Loaded model wrapper instance.
    device
        Torch device to run on.

    Returns
    -------
    JobResult
        Result of the guidance run including status and timing.
    """

    log_path = args.log_path or os.path.join(args.output_dir, "run.log")
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    # just in case log_path does not go to args.output_dir, make sure the latter exists
    os.makedirs(args.output_dir, exist_ok=True)

    # separate logs for each guidance run
    handle = logger.add(
        log_path, level="INFO", filter=lambda rec: rec["extra"].get("special", False) is True
    )
    started_at = datetime.now()
    try:
        with logger.contextualize(special=True):
            _run_guidance(args, model_wrapper, device)
        logger.info("Guidance run successfully!")
        job_result = get_job_result(args, device, started_at, datetime.now(), 0, "success")
    except Exception as e:
        logger.error(f"Error running guidance: {e} consult logs ({log_path}) for real errors.")
        logger.error(traceback.format_exc())
        job_result = get_job_result(args, device, started_at, datetime.now(), 1, "failed")
    finally:
        logger.remove(handle)

    _write_job_metadata(args.output_dir, args, job_result)
    return job_result


def _three_state_resolver(value: str | bool | None, default: bool) -> bool:
    if value is None:
        return default
    return bool(value)


def _build_step_scaler(args: GuidanceConfig) -> StepScalerProtocol:
    """Build the step scaler that applies gradient-based guidance at each step.

    Parameters
    ----------
    args : GuidanceConfig
        Run configuration. Its ``guidance_type`` selects the scaler; pure guidance reads
        ``step_size`` and ``step_scaler_type`` from it, FK steering reads ``guidance_weight``.

    Returns
    -------
    StepScalerProtocol
        The step scaler. FK steering has no ``--step-scaler-type`` and always steers
        in noise space. Latent optimization steers through the latents and ignores
        the step scaler, so it gets one that applies no guidance.

    Raises
    ------
    ValueError
        If ``args.guidance_type`` is unknown, or ``step_scaler_type`` is not one of
        ``"dataspace"``, ``"noisespace"`` or ``"none"``.
    """
    guidance_type = args.guidance_type
    # TODO: unify step_size and guidance_weight, no need for both of them now
    if guidance_type == GuidanceType.PURE_GUIDANCE:
        step_size, step_scaler_type = args.step_size, args.step_scaler_type
    elif guidance_type == GuidanceType.FK_STEERING:
        step_size, step_scaler_type = args.guidance_weight, "noisespace"
    elif guidance_type == GuidanceType.LATENT_OPT:
        return NoScalingScaler()
    else:
        raise ValueError(f"Unknown guidance type: {guidance_type}")

    if step_scaler_type == "dataspace":
        return DataSpaceDPSScaler(
            step_size=step_size,
            gradient_normalization=args.gradient_normalization,
        )
    if step_scaler_type == "noisespace":
        return NoiseSpaceDPSScaler(
            step_size=step_size,
            gradient_normalization=args.gradient_normalization,
        )
    if step_scaler_type == "none":
        return NoScalingScaler()
    raise ValueError(f"Invalid step_scaler_type: {step_scaler_type}")


# "guidance_type" is also called "scaler" in many places
def _run_guidance(args: GuidanceConfig, model_wrapper, device):
    """Run one configured guidance trajectory and save its outputs."""
    guidance_type = args.guidance_type
    # Read the deposit first so that a bad --deposit-cif fails before sampling.
    deposit = _load_deposit(args.protein, args.deposit_cif)
    structure = load_guidance_structure(args.structure)
    logger.info("Creating loss function")
    loss_function = build_loss(
        args.resolved_loss_config(),
        # device comes from the global context, not the args object.
        LossBuildContext(structure=structure, device=device),
    )

    # Determine model type from wrapper class name
    wrapper_class_name = model_wrapper.__class__.__name__
    is_boltz = "Boltz" in wrapper_class_name
    is_bioemu2 = "BioEmu2" in wrapper_class_name

    sequence_override = args.sequence or infer_sequence_override(structure)
    structure = apply_sequence_override(structure, sequence_override)
    if deposit is not None and sequence_override:
        deposit = _with_override_sequences(deposit, structure)

    # Annotate structure with model-specific configuration (including recycling_steps)
    # See https://github.com/prism-science/sampleworks/issues/192 for a plan to organize this
    # better.
    recycling_steps = args.recycling_steps
    if recycling_steps is not None and recycling_steps <= 0:
        raise ValueError("recycling_steps must be > 0")
    if args.num_diffusion_steps is not None and args.num_diffusion_steps <= 0:
        raise ValueError("num_diffusion_steps must be > 0")

    edm_sampler_kwargs = {}  # i.e. use defaults.
    if "Protenix" in wrapper_class_name:
        from sampleworks.models.protenix.wrapper import annotate_structure_for_protenix

        structure = annotate_structure_for_protenix(
            structure,
            out_dir=Path(args.output_dir) / "protenix_input",
            recycling_steps=recycling_steps,
            # Disable diffusion shared-vars cache for LATENT_OPT so gradients can
            # flow to z_trunk; cached tensors can otherwise become stale.
            # Keep cache enabled for other guidance types.
            enable_diffusion_shared_vars_cache=(guidance_type != GuidanceType.LATENT_OPT),
        )
    elif "RF3" in wrapper_class_name:
        from sampleworks.models.rf3.wrapper import annotate_structure_for_rf3

        structure = annotate_structure_for_rf3(
            structure,
            recycling_steps=recycling_steps,
            msa_path=args.msa_path,
            disable_chiral_features=args.disable_chiral_features,
            track_chiral_features=args.track_chiral_features,
        )
    elif "Boltz" in wrapper_class_name:
        from sampleworks.models.boltz.wrapper import process_structure_for_boltz

        # Boltz preprocessing writes manifest/NPZ/MSA files as a side effect.
        # Keep those under the per-job output directory so concurrent grid jobs
        # for the same protein do not race on a shared metadata-derived path.
        structure = process_structure_for_boltz(
            structure,
            out_dir=args.output_dir,
            recycling_steps=recycling_steps,
        )
    elif "Protpardelle" in wrapper_class_name:
        from sampleworks.models.protpardelle.wrapper import annotate_structure_for_protpardelle

        structure = annotate_structure_for_protpardelle(structure)
        edm_sampler_kwargs = {
            "schedule": NoiseScheduleConfig(sigma_data=10.3, s_max=80, s_min=0.001),
            "gamma_0": 0.08,
            "gamma_min": 0.00,
            "step_scale": 1.0,
        }
    elif is_bioemu2:
        from sampleworks.models.bioemu2.sampler import bioemu2_edm_settings
        from sampleworks.models.bioemu2.wrapper import annotate_structure_for_bioemu2

        structure = annotate_structure_for_bioemu2(
            structure,
            mode=args.bioemu2_mode,
            msa_path=args.msa_path,
            use_msa_server=not bool(args.bioemu2_no_msa_server),
        )
        # BioEmu2's EDM settings feed the shared sampler path below, like every other model.
        edm_sampler_kwargs = bioemu2_edm_settings(model_wrapper, structure["_bioemu2_config"].mode)
    else:
        raise ValueError(f"Unknown model wrapper class: {wrapper_class_name}")

    # BioEmu2 samples with reverse-diffusion alignment, like Boltz.
    use_alignment_for_reverse_diffusion = _three_state_resolver(
        args.alignment_reverse_diffusion, is_boltz or is_bioemu2
    )

    # Create sampler with model-appropriate settings
    sampler_config = EDMSamplerConfig(
        device=str(device),
        augmentation=args.augmentation,
        align_to_input=args.align_to_input,
        alignment_reverse_diffusion=use_alignment_for_reverse_diffusion,
        **edm_sampler_kwargs,
    )
    sampler = AF3EDMSampler(config=sampler_config)

    step_scaler = _build_step_scaler(args)

    num_steps = args.num_diffusion_steps

    if guidance_type == GuidanceType.PURE_GUIDANCE:
        logger.info("Initializing pure guidance")

        guidance_t_start = args.guidance_start
        t_start = args.partial_diffusion_start

        guidance = PureGuidance(
            ensemble_size=args.ensemble_size,
            num_steps=num_steps,
            t_start=t_start,
            guidance_t_start=guidance_t_start,
        )

        logger.info(f"Running pure guidance using model with hash {model_wrapper.model.__hash__()}")
        result = guidance.sample(
            structure=structure,
            model=model_wrapper,
            sampler=sampler,
            step_scaler=step_scaler,
            loss_function=loss_function,
        )

        input_structure = result.structure
        losses = result.losses if result.losses else []
        traj_denoised = result.metadata.get("trajectory_denoised", []) if result.metadata else []
        traj_next_step = list(result.trajectory) if result.trajectory else []

    elif guidance_type == GuidanceType.FK_STEERING:
        logger.info("Initializing Feynman-Kac steering")

        guidance_start_fraction = args.guidance_start
        t_start = args.partial_diffusion_start

        guidance = FKSteering(
            ensemble_size=args.ensemble_size,
            num_steps=num_steps,
            resampling_interval=args.fk_resampling_interval,
            fk_lambda=args.fk_lambda,
            guidance_t_start=guidance_start_fraction,
            t_start=t_start,
        )

        logger.info("Running FK steering")
        result = guidance.sample(
            structure=structure,
            model=model_wrapper,
            sampler=sampler,
            step_scaler=step_scaler,
            loss_function=loss_function,
            num_particles=args.num_particles,
        )

        input_structure = result.structure
        losses = result.losses if result.losses else []
        traj_denoised = result.metadata.get("trajectory_denoised", []) if result.metadata else []
        traj_next_step = list(result.trajectory) if result.trajectory else []

    # ----- IT-opt wiring (added): the inference-time latent optimization branch (LATENT_OPT) -----
    # This branch belongs to _run_guidance() and is the entry point for latent optimization. Whereas
    # pure guidance and FK steering steer the atomic coordinates, latent optimization instead
    # optimizes the frozen model's cached trunk latents (the single representation s and/or the pair
    # representation z) against the loss, then samples with those latents held fixed. We read the
    # knobs off the config as the other branches do and hand the optimize-then-sample loop to
    # LatentOptimization.
    elif guidance_type == GuidanceType.LATENT_OPT:
        logger.info("Initializing inference-time latent optimization (IT-opt)")

        # We import the representation-name maps inside this branch so the model-adapter dependency
        # stays local to the only code that needs it. The attribute that stores each representation
        # differs per model (for example "s_trunk"/"z_trunk" on Protenix and RF3 versus "s"/"z" on
        # Boltz), so we look the names up by model instead of hard-coding them.
        from sampleworks.models.latent_adapter import (
            DEFAULT_PAIR_REP_ATTR,
            DEFAULT_SINGLE_REP_ATTR,
        )

        # The config already carries both as reverse-time fractions of the schedule, which is
        # exactly what LatentOptimization expects; 0.0 defaults to optimizing from the first step.
        guidance_t_start = args.guidance_start
        t_start = args.partial_diffusion_start
        which_latent = args.which_latent  # This is "single", "pair", or "both".
        anchor_weight = args.anchor_weight
        # GuidanceConfig exposes the model as `model_name` (not `args.model`); normalize to the
        # lowercase key the DEFAULT_*_REP_ATTR maps use (as checkpoint resolution does below).
        model_key = str(args.model_name).lower().replace("structurepredictor.", "")
        try:
            single_attr = DEFAULT_SINGLE_REP_ATTR[model_key]
            pair_attr = DEFAULT_PAIR_REP_ATTR[model_key]
        except KeyError as e:
            raise ValueError(
                "Latent optimization has no latent-attribute names registered for model "
                f"{model_key!r}."
            ) from e

        guidance = LatentOptimization(
            ensemble_size=args.ensemble_size,
            num_steps=num_steps,
            guidance_t_start=guidance_t_start,
            t_start=t_start,
            outer_steps=args.outer_steps,
            learning_rate=args.learning_rate,
            max_grad_norm=args.max_grad_norm,
            optimize_single=which_latent in ("single", "both"),
            optimize_pair=which_latent in ("pair", "both"),
            single_attr=single_attr,
            pair_attr=pair_attr,
            anchor_weight_single=anchor_weight if which_latent in ("single", "both") else 0.0,
            anchor_weight_pair=anchor_weight if which_latent in ("pair", "both") else 0.0,
        )

        logger.info(f"Running latent optimization ({which_latent}) on model {model_key}")
        # We still pass step_scaler so this call matches the signature the other guidance scalers
        # use, but LatentOptimization ignores it -- v1 steers only through the latents.
        result = guidance.sample(
            structure=structure,
            model=model_wrapper,
            sampler=sampler,
            step_scaler=step_scaler,
            loss_function=loss_function,
        )

        input_structure = result.structure
        losses = result.losses if result.losses else []
        traj_denoised = result.metadata.get("trajectory_denoised", []) if result.metadata else []
        traj_next_step = list(result.trajectory) if result.trajectory else []
    else:
        logger.error(f"Unknown guidance type: {guidance_type}")
        raise TypeError("Unknown guidance type!")

    metadata = result.metadata or {}
    save_everything(
        args,
        losses,
        saving_template(input_structure, metadata, deposit),
        traj_denoised,
        traj_next_step,
        final_state=torch.as_tensor(result.final_state),
        deposit=deposit,
    )

    if hasattr(model_wrapper, "_chiral_grad_stats") and model_wrapper._chiral_grad_stats:
        stats_path = Path(args.output_dir) / "chiral_grad_stats.json"
        with open(stats_path, "w") as f:
            json.dump(model_wrapper._chiral_grad_stats, f, indent=2)
        logger.info(f"Saved chiral gradient stats to {stats_path}")


def _write_job_metadata(
    output_dir: str | Path,
    args: GuidanceConfig,
    job_result: JobResult,
) -> None:
    """Write ``job_metadata.json`` merging GuidanceConfig and JobResult fields.

    Both :py:meth:`GuidanceConfig.as_dict` and :py:meth:`JobResult.as_dict` apply
    container-to-host path remapping, so the merged file is consistent regardless of
    where the run executed.

    Parameters
    ----------
    output_dir : str | Path
        Directory in which to write ``job_metadata.json``. Created if missing.
    args : GuidanceConfig
        Configuration used for the guidance run. Provides the base metadata payload.
    job_result : JobResult
        Completed job result. Its fields (notably ``started_at``, ``finished_at``,
        ``runtime_seconds``, ``status``, ``exit_code``) are merged on top of the
        ``GuidanceConfig`` payload.

    Notes
    -----
    ``args.protein`` is the grid-search protein name, which may carry occupancy tokens
    (``3T94_1.0occA``). ``protein`` records the RCSB id parsed from it, so evaluation can match
    protein configurations keyed by id, and ``protein_name`` keeps the full name. Names that
    are not an RCSB id plus occupancy tokens are recorded unchanged in both keys.
    """
    metadata = args.as_dict()
    metadata.update(job_result.as_dict())
    protein_name = str(args.protein)
    _, altloc_occupancies = extract_protein_and_occupancy(protein_name)
    if altloc_occupancies:
        metadata["altloc_occupancies"] = altloc_occupancies
    metadata["protein"] = rcsb_id_from_protein_name(protein_name) or protein_name
    metadata["protein_name"] = protein_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "job_metadata.json", "w") as fp:
        json.dump(metadata, fp)


def epoch_seconds(time_to_convert: datetime) -> float:
    """Convert a :class:`datetime.datetime` to seconds since the Unix epoch."""
    return (time_to_convert - datetime(1970, 1, 1)).total_seconds()


def get_job_result(
    args: GuidanceConfig,
    device: torch.device,
    started_at: datetime,
    ended_at: datetime,
    exit_code: int,
    status: str,
) -> JobResult:
    """Build the serializable result record for a completed guidance job."""
    start_time = epoch_seconds(started_at)
    end_time = epoch_seconds(ended_at)
    # Only Boltz2 has a sampling method, and only FK steering a guidance weight and
    # gradient-descent steps; other runs record None and -1 in their place.
    is_boltz2 = args.model_name == StructurePredictor.BOLTZ_2
    is_fk_steering = args.guidance_type == GuidanceType.FK_STEERING
    result = JobResult(
        protein=args.protein,
        model_name=args.model_name,
        method=args.method if is_boltz2 else None,
        scaler=args.guidance_type,
        ensemble_size=args.ensemble_size,
        gradient_weight=args.guidance_weight if is_fk_steering else -1.0,
        gd_steps=args.num_gd_steps if is_fk_steering else -1,
        status=status,
        exit_code=exit_code,
        runtime_seconds=round(end_time - start_time, 2),
        started_at=started_at.isoformat(),
        finished_at=ended_at.isoformat(),
        log_path=args.log_path or os.path.join(args.output_dir, "run.log"),
        output_dir=args.output_dir,
        loss_type=args.loss_type,
    )
    return result


def run_guidance_job_queue(job_queue_path: str) -> list[JobResult]:
    """Load a pickled job queue, reuse one model wrapper, and run all jobs."""
    with open(job_queue_path, "rb") as fp:
        job_queue: list[GuidanceConfig] = pickle.load(fp)

    template_job = job_queue[0]
    if template_job.model_checkpoint is None or template_job.model_checkpoint == "":
        # Auto-resolve from baked-in /checkpoints/ or legacy fallback paths
        model_key = str(template_job.model_name).lower().replace("structurepredictor.", "")
        resolved = _resolve_checkpoint(model_key)  # will raise if not found
        template_job.model_checkpoint = resolved
        # Propagate to all jobs in the queue
        for job in job_queue:
            job.model_checkpoint = resolved

    logger.info(f"Running {len(job_queue)} jobs, using {template_job} as a setup template")
    device, model_wrapper = get_model_and_device(
        str(template_job.device),
        template_job.model_checkpoint,
        template_job.model_name,
        config=template_job,
    )
    job_results = []
    for i, job in enumerate(job_queue):
        logger.info(f"Running job {i + 1}/{len(job_queue)}: {job}")

        job_result = run_guidance(job, model_wrapper, device)

        job_results.append(job_result)
        torch.cuda.empty_cache()  # just in case

    if hasattr(model_wrapper, "msa_manager") and model_wrapper.msa_manager is not None:
        # reports the number of API calls and cache hits
        model_wrapper.msa_manager.report_on_usage()
    else:
        logger.warning(
            "No MSA manager found, cannot report on MSA usage. "
            "(why aren't you using an MSAManager?)"
        )

    return job_results
