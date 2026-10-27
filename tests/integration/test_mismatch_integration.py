"""Integration tests for model/structure atom-count mismatch handling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from atomworks.io.transforms.atom_array import ensure_atom_array_stack
from atomworks.io.utils.io_utils import load_any
from biotite.structure import AtomArray
from sampleworks.core.losses.composite import CompositeLoss
from sampleworks.core.losses.protocol import loss_at_progress, LossInputs
from sampleworks.core.losses.weight_schedule import trajectory_progress, WeightSchedule
from sampleworks.core.samplers.edm import AF3EDMSampler, EDMSamplerConfig
from sampleworks.core.samplers.protocol import StepParams
from sampleworks.core.scalers.fk_steering import FKSteering
from sampleworks.core.scalers.pure_guidance import PureGuidance
from sampleworks.core.scalers.step_scalers import DataSpaceDPSScaler, NoiseSpaceDPSScaler
from sampleworks.utils.atom_reconciler import AtomReconciler
from sampleworks.utils.frame_transforms import apply_forward_transform
from sampleworks.utils.guidance_script_arguments import GuidanceConfig
from sampleworks.utils.guidance_script_utils import save_everything
from sampleworks.utils.structure_utils import (
    get_valid_atom_mask,
    process_structure_to_trajectory_input,
)

from tests.mocks import MismatchCase, MismatchCaseWrapper, MockFlowModelWrapper
from tests.utils.atom_array_builders import build_test_atom_array


@dataclass(frozen=True)
class StructurePreprocessExpectation:
    """Expectations for real structure preprocessing.

    Parameters
    ----------
    id
        Case identifier used as pytest ID.
    fixture_name
        Fixture name providing the parsed structure dictionary.
    expected_filtered_atoms
        Expected atom count after occupancy/NaN filtering.
    expected_hydrogen_atoms
        Expected hydrogen count after filtering.
    """

    id: str
    fixture_name: str
    expected_filtered_atoms: int
    expected_hydrogen_atoms: int


STRUCTURE_PREPROCESS_EXPECTATIONS: tuple[StructurePreprocessExpectation, ...] = (
    StructurePreprocessExpectation(
        id="1vme_cif",
        fixture_name="structure_1vme",
        expected_filtered_atoms=6462,
        expected_hydrogen_atoms=0,
    ),
    StructurePreprocessExpectation(
        id="6b8x_pdb",
        fixture_name="structure_6b8x",
        expected_filtered_atoms=2435,
        expected_hydrogen_atoms=0,
    ),
    StructurePreprocessExpectation(
        id="2yl0_pdb",
        fixture_name="structure_2yl0",
        expected_filtered_atoms=1727,
        expected_hydrogen_atoms=727,
    ),
    StructurePreprocessExpectation(
        id="2yl0_cif",
        fixture_name="structure_2yl0_density",
        expected_filtered_atoms=955,
        expected_hydrogen_atoms=0,
    ),
    StructurePreprocessExpectation(
        id="5sop_pdb",
        fixture_name="structure_5sop",
        expected_filtered_atoms=4873,
        expected_hydrogen_atoms=2444,
    ),
    StructurePreprocessExpectation(
        id="5sop_cif",
        fixture_name="structure_5sop_density",
        expected_filtered_atoms=1264,
        expected_hydrogen_atoms=0,
    ),
    StructurePreprocessExpectation(
        id="6ni6_pdb",
        fixture_name="structure_6ni6",
        expected_filtered_atoms=6812,
        expected_hydrogen_atoms=3426,
    ),
    StructurePreprocessExpectation(
        id="6ni6_cif",
        fixture_name="structure_6ni6_density",
        expected_filtered_atoms=1678,
        expected_hydrogen_atoms=0,
    ),
    StructurePreprocessExpectation(
        id="9bn8_pdb",
        fixture_name="structure_9bn8",
        expected_filtered_atoms=3330,
        expected_hydrogen_atoms=0,
    ),
    StructurePreprocessExpectation(
        id="9bn8_cif",
        fixture_name="structure_9bn8_density",
        expected_filtered_atoms=3260,
        expected_hydrogen_atoms=0,
    ),
)


ALL_MISMATCH_CASE_IDS: tuple[str, ...] = (
    "identity_no_mismatch",
    "from_2yl0",
    "from_5sop",
    "from_6ni6",
    "from_9bn8",
)


def _copy_structure_dict(structure: dict[str, Any]) -> dict[str, Any]:
    """Create a mutation-safe shallow copy of a parsed structure dictionary.

    Parameters
    ----------
    structure
        Parsed structure dictionary.

    Returns
    -------
    dict[str, Any]
        Copy whose ``"asym_unit"`` and ``"metadata"`` entries are independently mutable.
    """
    copied: dict[str, Any] = dict(structure)
    asym_unit = structure.get("asym_unit")
    if asym_unit is not None and hasattr(asym_unit, "copy"):
        copied["asym_unit"] = asym_unit.copy()
    metadata = structure.get("metadata")
    if isinstance(metadata, dict):
        copied["metadata"] = dict(metadata)
    return copied


def _build_real_case(
    *,
    id: str,
    description: str,
    model_structure: dict[str, Any],
    struct_structure: dict[str, Any],
    expected_n_common: int,
) -> MismatchCase:
    """Construct a real-structure mismatch case from parsed resources.

    Parameters
    ----------
    id
        Case identifier.
    description
        Human-readable description.
    model_structure
        Parsed structure dictionary for the model representation (CIF).
    struct_structure
        Parsed structure dictionary for the structure/input representation (PDB).
    expected_n_common
        Expected common atom count.

    Returns
    -------
    MismatchCase
        Real mismatch case with filtered atom arrays.
    """
    model_raw = cast(AtomArray, ensure_atom_array_stack(model_structure["asym_unit"])[0])
    predicted_atom_array = cast(AtomArray, model_raw[get_valid_atom_mask(model_raw)])

    struct_raw = cast(AtomArray, ensure_atom_array_stack(struct_structure["asym_unit"])[0])
    input_atom_array = cast(AtomArray, struct_raw[get_valid_atom_mask(struct_raw)])

    return MismatchCase(
        id=id,
        description=description,
        predicted_atom_array=predicted_atom_array,
        input_atom_array=input_atom_array,
        expected_n_common=expected_n_common,
        expected_has_mismatch=True,
    )


def _model_space_loss_inputs(n_model: int, batch: int = 1) -> LossInputs:
    """Construct model-space loss inputs for DPS tests.

    Parameters
    ----------
    n_model
        Number of model atoms.
    batch
        Batch size.

    Returns
    -------
    LossInputs
        Loss input bundle in model space.
    """
    return LossInputs(
        elements=torch.ones(batch, n_model),
        b_factors=torch.ones(batch, n_model) * 20.0,
        occupancies=torch.ones(batch, n_model),
        input_coords=torch.randn(batch, n_model, 3),
    )


def _preprocess(
    wrapper: MismatchCaseWrapper,
    structure: dict[str, Any],
    ensemble_size: int = 1,
):
    """Run full structure preprocessing through the public pipeline.

    Parameters
    ----------
    wrapper
        Wrapper that provides model atom array through conditioning.
    structure
        Structure dictionary with an ``"asym_unit"`` atom array.
    ensemble_size
        Number of ensemble members.

    Returns
    -------
    tuple
        ``(processed_structure, features)``.
    """
    features = wrapper.featurize(structure)
    coords = wrapper.initialize_from_prior(batch_size=ensemble_size, features=features)
    processed = process_structure_to_trajectory_input(
        structure=structure,
        coords_from_prior=coords,
        features=features,
        ensemble_size=ensemble_size,
    )
    return processed, features


def _preprocess_without_model_template(structure: dict[str, Any]):
    """Run structure preprocessing for a model that exposes no model atom array.

    Parameters
    ----------
    structure
        Parsed structure dictionary. Copied before preprocessing, so it is not mutated.

    Returns
    -------
    SampleworksProcessedStructure
        Processed structure whose atom array is the filtered input structure.
    """
    wrapper = MockFlowModelWrapper()
    features = wrapper.featurize(structure)
    return process_structure_to_trajectory_input(
        structure=_copy_structure_dict(structure),
        coords_from_prior=wrapper.initialize_from_prior(batch_size=1, features=features),
        features=features,
        ensemble_size=1,
    )


# TODO: this should probably go elsewhere
def _rmsd(coords_a: torch.Tensor, coords_b: torch.Tensor) -> torch.Tensor:
    """Compute RMSD between two coordinate tensors.

    Parameters
    ----------
    coords_a
        Coordinates with shape ``(..., atoms, 3)``.
    coords_b
        Coordinates with shape ``(..., atoms, 3)``.

    Returns
    -------
    torch.Tensor
        Scalar RMSD.
    """
    return torch.sqrt(torch.mean((coords_a - coords_b) ** 2))


def _model_reference_from_case(case: MismatchCase, reconciler: AtomReconciler) -> torch.Tensor:
    """Project structure coordinates into model space for a case.

    Parameters
    ----------
    case
        Mismatch case.
    reconciler
        Reconciler built from ``case.predicted_atom_array`` and ``case.input_atom_array``.

    Returns
    -------
    torch.Tensor
        Model-space reference coordinates with shape ``(1, n_model, 3)``.
    """
    struct_coords = torch.as_tensor(case.input_atom_array.coord, dtype=torch.float32).unsqueeze(0)
    model_template = torch.as_tensor(
        case.predicted_atom_array.coord, dtype=torch.float32
    ).unsqueeze(0)
    return reconciler.input_to_predicted(struct_coords, model_template)


@pytest.fixture(scope="session")
def mismatch_case_catalog(
    structure_2yl0: dict,
    structure_2yl0_density: dict,
    structure_5sop: dict,
    structure_5sop_density: dict,
    structure_6ni6: dict,
    structure_6ni6_density: dict,
    structure_9bn8: dict,
    structure_9bn8_density: dict,
) -> dict[str, MismatchCase]:
    """Build full mismatch case catalog.

    Returns
    -------
    dict[str, MismatchCase]
        Mapping from case ID to case definition.
    """
    catalog: dict[str, MismatchCase] = {}

    no_mismatch_atom_array = build_test_atom_array(
        chain_ids=["A"] * 5,
        res_ids=[1, 2, 3, 4, 5],
        atom_names=["N", "CA", "C", "O", "CB"],
        coords=np.column_stack(
            [
                np.arange(5, dtype=np.float32),
                0.25 * np.arange(5, dtype=np.float32) ** 2 + 0.5,
                np.sin(np.arange(5, dtype=np.float32)),
            ]
        ),
    )
    catalog["identity_no_mismatch"] = MismatchCase(
        id="identity_no_mismatch",
        description="Model and structure are already identical.",
        predicted_atom_array=no_mismatch_atom_array.copy(),
        input_atom_array=no_mismatch_atom_array.copy(),
        expected_n_common=5,
        expected_has_mismatch=False,
    )

    catalog["from_2yl0"] = _build_real_case(
        id="from_2yl0",
        description="Real pair from 2YL0 density-input CIF versus full PDB.",
        model_structure=structure_2yl0_density,
        struct_structure=structure_2yl0,
        expected_n_common=947,
    )
    catalog["from_5sop"] = _build_real_case(
        id="from_5sop",
        description="Real pair from 5SOP refinement.",
        model_structure=structure_5sop_density,
        struct_structure=structure_5sop,
        expected_n_common=1264,
    )
    catalog["from_6ni6"] = _build_real_case(
        id="from_6ni6",
        description="Real pair from 6NI6 where we take chain A + drop ligand.",
        model_structure=structure_6ni6_density,
        struct_structure=structure_6ni6,
        expected_n_common=1678,
    )
    catalog["from_9bn8"] = _build_real_case(
        id="from_9bn8",
        description="Real pair from 9BN8 where model atoms are fully covered.",
        model_structure=structure_9bn8_density,
        struct_structure=structure_9bn8,
        expected_n_common=3260,
    )

    missing = set(ALL_MISMATCH_CASE_IDS) - set(catalog)
    if missing:
        raise RuntimeError(f"Missing mismatch catalog entries: {sorted(missing)}")

    return catalog


@pytest.fixture(params=ALL_MISMATCH_CASE_IDS, ids=lambda case_id: case_id)
def mismatch_case(
    request: pytest.FixtureRequest,
    mismatch_case_catalog: dict[str, MismatchCase],
) -> MismatchCase:
    """Parametrized mismatch case fixture covering all case tiers.

    Parameters
    ----------
    request
        Pytest request object.
    mismatch_case_catalog
        Full mismatch case catalog.

    Returns
    -------
    MismatchCase
        Copy of selected case.
    """
    case_id = request.param
    return mismatch_case_catalog[case_id].clone()


@pytest.fixture(params=STRUCTURE_PREPROCESS_EXPECTATIONS, ids=lambda exp: exp.id)
def structure_preprocess_case(request: pytest.FixtureRequest) -> StructurePreprocessExpectation:
    """Parametrized preprocessing expectation fixture."""
    return request.param


class TestRealStructurePreprocessing:
    """Real-data preprocessing and reconciliation tests."""

    def test_preprocessing_filters_nan_and_zero_occ(
        self,
        request: pytest.FixtureRequest,
        structure_preprocess_case: StructurePreprocessExpectation,
    ):
        """Occupied atoms with non-finite coordinates and finite atoms with zero occupancy
        are both dropped, and nothing else is."""
        structure = _copy_structure_dict(
            request.getfixturevalue(structure_preprocess_case.fixture_name)
        )
        atom_array = cast(AtomArray, ensure_atom_array_stack(structure["asym_unit"])[0]).copy()

        # In the deposited files every NaN-coordinate atom also has zero occupancy, so
        # each criterion is exercised independently on atoms that were valid before.
        occupied = np.flatnonzero(atom_array.occupancy > 0)
        nan_coord, inf_coord, zero_occupancy = occupied[[0, len(occupied) // 2, -1]]
        atom_array.coord[nan_coord] = np.nan
        atom_array.coord[inf_coord, 1] = np.inf
        atom_array.occupancy[zero_occupancy] = 0.0
        injected_marker = 999.0
        atom_array.b_factor[[nan_coord, inf_coord, zero_occupancy]] = injected_marker
        structure["asym_unit"] = atom_array

        processed = _preprocess_without_model_template(structure)
        filtered = processed.atom_array
        input_coords = processed.input_coords  # (1, n_filtered, 3)

        expected_atoms = (
            structure_preprocess_case.expected_filtered_atoms
            - structure_preprocess_case.expected_hydrogen_atoms
            - 3
        )
        assert len(filtered) == expected_atoms
        assert not np.any(cast(np.ndarray, filtered.b_factor) == injected_marker)
        assert np.isfinite(cast(np.ndarray, filtered.coord)).all()
        assert np.all(cast(np.ndarray, filtered.occupancy) > 0)
        assert input_coords.shape == (1, expected_atoms, 3)
        assert torch.isfinite(input_coords).all()

    def test_preprocessing_preserves_valid_atoms(
        self,
        request: pytest.FixtureRequest,
        structure_preprocess_case: StructurePreprocessExpectation,
    ):
        """Preprocessing keeps exactly the known number of valid deposited atoms, and the
        reference coordinates are theirs."""
        structure = request.getfixturevalue(structure_preprocess_case.fixture_name)

        processed = _preprocess_without_model_template(structure)

        expected = structure_preprocess_case.expected_filtered_atoms
        expected -= structure_preprocess_case.expected_hydrogen_atoms

        assert len(processed.atom_array) == expected
        torch.testing.assert_close(
            processed.input_coords[0],
            torch.as_tensor(cast(np.ndarray, processed.atom_array.coord)),
        )


class TestReconcilerConstruction:
    """Coordinate identity invariants for reconciler construction."""

    def test_common_count_matches_expected(self, mismatch_case: MismatchCase):
        """Common atom count matches the case ground truth."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )
        assert reconciler.n_common == mismatch_case.expected_n_common

    def test_mismatch_flag_correct(self, mismatch_case: MismatchCase):
        """Mismatch flag matches case expectation."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )
        assert reconciler.has_mismatch == mismatch_case.expected_has_mismatch

    def test_indices_within_bounds(self, mismatch_case: MismatchCase):
        """Model and structure index arrays stay inside valid bounds."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )

        assert torch.all(reconciler.predicted_indices >= 0)
        assert torch.all(reconciler.predicted_indices < reconciler.n_predicted)
        assert torch.all(reconciler.input_indices >= 0)
        assert torch.all(reconciler.input_indices < reconciler.n_input)

    def test_common_atoms_have_matching_identity(self, mismatch_case: MismatchCase):
        """Every reconciled common pair joins the same atom of the same residue type."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )

        def identities(atoms: AtomArray, indices: torch.Tensor) -> list[tuple[str, str]]:
            # MSE pairs with MET (SE with SD), as in the reconciler.
            res_names = np.where(atoms.res_name == "MSE", "MET", atoms.res_name)
            atom_names = np.where(atoms.atom_name == "SE", "SD", atoms.atom_name)
            idx = indices.detach().cpu().numpy()
            return list(zip(res_names[idx], atom_names[idx], strict=True))

        assert identities(
            mismatch_case.predicted_atom_array, reconciler.predicted_indices
        ) == identities(mismatch_case.input_atom_array, reconciler.input_indices)


class TestCoordinateProjection:
    """Coordinate projection invariants for input_to_predicted mapping."""

    def test_common_atoms_roundtrip(self, mismatch_case: MismatchCase):
        """Common structure coordinates copy exactly into model indices."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )

        struct_coords = torch.arange(
            mismatch_case.n_struct * 3,
            dtype=torch.float32,
        ).reshape(1, mismatch_case.n_struct, 3)
        template = torch.full((1, mismatch_case.n_model, 3), -7.0)

        projected = reconciler.input_to_predicted(struct_coords, template)

        torch.testing.assert_close(
            projected[0, reconciler.predicted_indices],
            struct_coords[0, reconciler.input_indices],
        )

    def test_non_common_atoms_retain_template(self, mismatch_case: MismatchCase):
        """Model only atoms preserve template coordinates after projection."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )

        struct_coords = torch.randn(1, mismatch_case.n_struct, 3)
        template = torch.full((1, mismatch_case.n_model, 3), 13.5)
        projected = reconciler.input_to_predicted(struct_coords, template)

        common_mask = torch.zeros(mismatch_case.n_model, dtype=torch.bool)
        common_mask[reconciler.predicted_indices] = True

        if torch.any(~common_mask):
            torch.testing.assert_close(
                projected[0, ~common_mask],
                template[0, ~common_mask],
            )

    def test_projection_is_differentiable(self, mismatch_case: MismatchCase):
        """Projection keeps a valid autograd path from outputs to struct coordinates."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )

        struct_coords = torch.randn(2, mismatch_case.n_struct, 3, requires_grad=True)
        template = torch.randn(2, mismatch_case.n_model, 3)
        projected = reconciler.input_to_predicted(struct_coords, template)

        grad = torch.autograd.grad(projected.sum(), struct_coords)[0]
        assert grad is not None
        assert torch.isfinite(grad).all()

    def test_batch_dims_propagate(self, mismatch_case: MismatchCase):
        """Projection supports arbitrary leading batch dimensions."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )

        struct_coords = torch.randn(3, 2, mismatch_case.n_struct, 3)
        template = torch.zeros(3, 2, mismatch_case.n_model, 3)
        projected = reconciler.input_to_predicted(struct_coords, template)

        assert projected.shape == (3, 2, mismatch_case.n_model, 3)


class TestAlignment:
    """Alignment behavior across the mismatch case catalog."""

    def test_known_rotation_recovery(self, mismatch_case: MismatchCase):
        """Known rigid transforms are recovered with near zero RMSD on common atoms."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )
        reference = _model_reference_from_case(mismatch_case, reconciler)

        theta = np.deg2rad(35.0)
        rotation = torch.tensor(
            [
                [np.cos(theta), -np.sin(theta), 0.0],
                [np.sin(theta), np.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=reference.dtype,
        )
        translation = torch.tensor([4.0, -2.0, 3.5], dtype=reference.dtype)

        transformed = reference @ rotation.T + translation
        aligned, _ = reconciler.align(transformed, reference)

        common = reconciler.predicted_indices
        rmsd = _rmsd(aligned[..., common, :], reference[..., common, :])
        assert rmsd.item() < 1e-4

    def test_non_common_atoms_transform_rigidly(self, mismatch_case: MismatchCase):
        """Returned alignment matches applying the recovered rigid transform to all atoms."""
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )
        reference = _model_reference_from_case(mismatch_case, reconciler)

        theta = np.deg2rad(20.0)
        rotation = torch.tensor(
            [
                [np.cos(theta), 0.0, np.sin(theta)],
                [0.0, 1.0, 0.0],
                [-np.sin(theta), 0.0, np.cos(theta)],
            ],
            dtype=reference.dtype,
        )
        translation = torch.tensor([1.5, -0.75, 2.0], dtype=reference.dtype)

        transformed = reference @ rotation.T + translation
        aligned, transform = reconciler.align(transformed, reference)

        expected = apply_forward_transform(transformed, transform, rotation_only=False)
        torch.testing.assert_close(aligned, torch.as_tensor(expected), atol=1e-6, rtol=1e-6)


class TestPreprocessingPipeline:
    """Pipeline level mismatch tests using :class:`MismatchCaseWrapper`."""

    def test_output_coords_model_space(self, mismatch_case: MismatchCase):
        """Processed input coordinates always use model atom count."""
        wrapper = MismatchCaseWrapper(mismatch_case)
        structure = {
            "asym_unit": mismatch_case.input_atom_array.copy(),
            "metadata": {"id": mismatch_case.id},
        }
        processed, _ = _preprocess(wrapper, structure)

        assert processed.input_coords.shape[-2] == mismatch_case.n_model

    def test_common_atom_coords_match_struct(self, mismatch_case: MismatchCase):
        """Common model slots hold structure coordinates after preprocessing."""
        wrapper = MismatchCaseWrapper(mismatch_case)
        structure = {
            "asym_unit": mismatch_case.input_atom_array.copy(),
            "metadata": {"id": mismatch_case.id},
        }
        processed, _ = _preprocess(wrapper, structure)
        reconciler = processed.reconciler

        atom_coords = cast(np.ndarray, processed.atom_array.coord)
        torch.testing.assert_close(
            processed.input_coords[0, reconciler.predicted_indices],
            torch.as_tensor(
                atom_coords[reconciler.input_indices.detach().cpu().numpy()],
                dtype=processed.input_coords.dtype,
            ),
        )

    def test_loss_inputs_atom_count(self, mismatch_case: MismatchCase):
        """Loss input tensors all have model atom count."""
        wrapper = MismatchCaseWrapper(mismatch_case)
        structure = {
            "asym_unit": mismatch_case.input_atom_array.copy(),
            "metadata": {"id": mismatch_case.id},
        }
        processed, _ = _preprocess(wrapper, structure)
        loss_inputs = processed.to_loss_inputs(device="cpu")

        n_model = mismatch_case.n_model
        assert loss_inputs.elements.shape[-1] == n_model
        assert loss_inputs.b_factors.shape[-1] == n_model
        assert loss_inputs.occupancies.shape[-1] == n_model
        assert loss_inputs.input_coords.shape[-2] == n_model

    def test_b_factor_override(self, mismatch_case: MismatchCase):
        """Structure B-factors override model template values on common atoms."""
        input_atom_array = mismatch_case.input_atom_array.copy()
        struct_b_factors = np.linspace(5.0, 35.0, mismatch_case.n_struct, dtype=np.float32)
        input_atom_array.set_annotation("b_factor", struct_b_factors)

        case_with_updated_struct = MismatchCase(
            id=mismatch_case.id,
            description=mismatch_case.description,
            predicted_atom_array=mismatch_case.predicted_atom_array.copy(),
            input_atom_array=input_atom_array,
            expected_n_common=mismatch_case.expected_n_common,
            expected_has_mismatch=mismatch_case.expected_has_mismatch,
        )
        wrapper = MismatchCaseWrapper(case_with_updated_struct)
        structure = {
            "asym_unit": input_atom_array.copy(),
            "metadata": {"id": mismatch_case.id},
        }

        processed, _ = _preprocess(wrapper, structure)
        loss_inputs = processed.to_loss_inputs(device="cpu")
        reconciler = processed.reconciler

        expected_common_b_factors = torch.as_tensor(
            struct_b_factors[reconciler.input_indices.detach().cpu().numpy()],
            dtype=loss_inputs.b_factors.dtype,
        )
        torch.testing.assert_close(
            loss_inputs.b_factors[0, reconciler.predicted_indices],
            expected_common_b_factors,
        )

    def test_to_atom_array_has_model_topology_and_reconciled_values(
        self, mismatch_case: MismatchCase
    ):
        """The array a loss's ``prepare()`` rebuilds combines both sides of the mismatch.

        Topology comes from the model atom array, coordinates and B-factors from the loss
        inputs (the structure's values on common atoms, see ``test_b_factor_override``), and
        occupancy from neither. The model atom array itself is read, never written.
        """
        input_atom_array = mismatch_case.input_atom_array.copy()
        input_atom_array.set_annotation(
            "b_factor", np.linspace(5.0, 35.0, mismatch_case.n_struct, dtype=np.float32)
        )
        case = MismatchCase(
            id=mismatch_case.id,
            description=mismatch_case.description,
            predicted_atom_array=mismatch_case.predicted_atom_array.copy(),
            input_atom_array=input_atom_array,
            expected_n_common=mismatch_case.expected_n_common,
            expected_has_mismatch=mismatch_case.expected_has_mismatch,
        )
        structure = {"asym_unit": input_atom_array.copy(), "metadata": {"id": case.id}}

        processed, _ = _preprocess(MismatchCaseWrapper(case), structure)
        loss_inputs = processed.to_loss_inputs(device="cpu")
        assert loss_inputs.atom_array is processed.loss_atom_array
        template_b_factors = processed.loss_atom_array.b_factor.copy()
        template_coords = processed.loss_atom_array.coord.copy()
        assert not np.allclose(template_b_factors, loss_inputs.b_factors[0].numpy()), (
            "setup failed to make the template and the loss inputs disagree"
        )

        prepared = loss_inputs.to_atom_array()

        assert prepared.array_length() == mismatch_case.n_model
        for category in ["atom_name", "res_id", "chain_id", "element"]:
            np.testing.assert_array_equal(
                prepared.get_annotation(category),
                mismatch_case.predicted_atom_array.get_annotation(category),
                err_msg=f"annotation {category!r} should come from the model atom array",
            )
        np.testing.assert_allclose(prepared.coord, loss_inputs.input_coords[0].numpy())
        np.testing.assert_allclose(prepared.b_factor, loss_inputs.b_factors[0].numpy())
        np.testing.assert_allclose(prepared.occupancy, np.ones(mismatch_case.n_model))
        # The model atom array is left as it was: nothing is written back into it.
        np.testing.assert_array_equal(processed.loss_atom_array.b_factor, template_b_factors)
        np.testing.assert_array_equal(processed.loss_atom_array.coord, template_coords)


class TestSamplerStep:
    """EDM sampler mismatch behavior with coordinate level checks."""

    @pytest.fixture
    def sampler(self) -> AF3EDMSampler:
        """Sampler configured for deterministic mismatch tests."""
        config = EDMSamplerConfig(
            augmentation=False,
            align_to_input=True,
            alignment_reverse_diffusion=False,
            device="cpu",
        )
        return AF3EDMSampler(config)

    def _context_with_reference(
        self,
        reconciler: AtomReconciler,
        reference: torch.Tensor,
        *,
        loss_function=None,
        loss_inputs: LossInputs | None = None,
        t: float = 1.0,
        step_index: int = 0,
    ) -> StepParams:
        """Build deterministic step context with optional loss payload."""
        context = StepParams(
            step_index=step_index,
            total_steps=5,
            t=torch.tensor([t]),
            dt=torch.tensor([-0.1]),
            noise_scale=torch.tensor([0.0]),
        ).with_reconciler(reconciler, reference)

        if loss_function is not None and loss_inputs is not None:
            context = context.with_loss(loss_function, loss_inputs)
        return context

    def test_output_preserves_model_space(
        self,
        mismatch_case: MismatchCase,
        sampler: AF3EDMSampler,
    ):
        """Sampler outputs keep model space shape for mismatch and identity cases."""
        wrapper = MismatchCaseWrapper(mismatch_case)
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )
        reference = _model_reference_from_case(mismatch_case, reconciler)

        features = wrapper.featurize({"asym_unit": mismatch_case.input_atom_array.copy()})
        state = torch.randn(2, mismatch_case.n_model, 3)
        context = self._context_with_reference(reconciler, reference)

        output = sampler.step(state, wrapper, context, features=features)
        assert output.state.shape == state.shape

    def test_alignment_reduces_rmsd(self, mismatch_case: MismatchCase, sampler: AF3EDMSampler):
        """Alignment lowers RMSD on common atoms versus an unaligned sampler run."""
        wrapper = MismatchCaseWrapper(mismatch_case)
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )
        reference = _model_reference_from_case(mismatch_case, reconciler)

        features = wrapper.featurize({"asym_unit": mismatch_case.input_atom_array.copy()})
        state = torch.randn(1, mismatch_case.n_model, 3)
        context = self._context_with_reference(reconciler, reference)

        config_no_align = EDMSamplerConfig(
            augmentation=False,
            align_to_input=False,
            alignment_reverse_diffusion=False,
            device="cpu",
        )
        sampler_no_align = AF3EDMSampler(config_no_align)

        torch.manual_seed(42)
        output_aligned = sampler.step(state.clone(), wrapper, context, features=features)

        torch.manual_seed(42)
        output_unaligned = sampler_no_align.step(state.clone(), wrapper, context, features=features)

        assert output_aligned.denoised is not None
        assert output_unaligned.denoised is not None

        common = reconciler.predicted_indices
        rmsd_aligned = _rmsd(output_aligned.denoised[..., common, :], reference[..., common, :])
        rmsd_unaligned = _rmsd(output_unaligned.denoised[..., common, :], reference[..., common, :])

        assert rmsd_aligned.item() < rmsd_unaligned.item()

    @pytest.mark.parametrize(
        "loss_schedule", [None, WeightSchedule(0.2, 1.0)], ids=["unscheduled", "scheduled"]
    )
    def test_dps_guidance_steps_down_the_loss_gradient(
        self,
        mismatch_case: MismatchCase,
        sampler: AF3EDMSampler,
        mock_gradient_loss,
        loss_schedule: WeightSchedule | None,
    ):
        r"""A guided step shifts the state down the loss gradient by the DPS step size.

        With ``noise_scale=0`` and no augmentation, both runs share :math:`\hat{x}_0`.
        Their Euler updates differ only by
        :math:`s\,dt\,k\,\mathrm{clip}(w\,t\,g, \lVert\delta\rVert)`.
        For ``MockGradientLossFunction``, :math:`L(x)=\tfrac12\lVert x\rVert^2`, so
        :math:`g=\nabla L(\hat{x}_0)=\hat{x}_0`. Choosing :math:`t\ne1` exposes the
        :math:`t` factor, and a step past the first gives a nonzero ramp :math:`k`.
        A scheduled loss scales :math:`w\,g` by its fraction :math:`f` at progress
        :math:`i / N`, inside the clip.
        """
        wrapper = MismatchCaseWrapper(mismatch_case)
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )
        reference = _model_reference_from_case(mismatch_case, reconciler)

        features = wrapper.featurize({"asym_unit": mismatch_case.input_atom_array.copy()})
        state = torch.randn(1, mismatch_case.n_model, 3)
        loss_inputs = _model_space_loss_inputs(mismatch_case.n_model)
        t = 2.0
        step_index = 4
        progress = trajectory_progress(step_index, 5)
        loss_function = mock_gradient_loss
        fraction = 1.0
        if loss_schedule is not None:
            scheduled = CompositeLoss([mock_gradient_loss], [1.0], [loss_schedule])
            loss_function = loss_at_progress(scheduled, progress)
            fraction = loss_schedule.fraction(progress)
        context = self._context_with_reference(
            reconciler,
            reference,
            loss_function=loss_function,
            loss_inputs=loss_inputs,
            t=t,
            step_index=step_index,
        )
        step_size = 0.1

        baseline = sampler.step(state.clone(), wrapper, context, features=features)
        guided = sampler.step(
            state.clone(),
            wrapper,
            context,
            scaler=DataSpaceDPSScaler(step_size=step_size),
            features=features,
        )

        assert baseline.denoised is not None
        assert guided.denoised is not None
        torch.testing.assert_close(guided.denoised, baseline.denoised)

        # (1, n_model, 3), aligned to the reference frame
        x_hat_0 = baseline.denoised
        loss_gradient = x_hat_0
        torch.testing.assert_close(
            torch.as_tensor(guided.loss), fraction * mock_gradient_loss(coordinates=x_hat_0)
        )

        # (1, n_model, 3); the unguided update is x + s * dt * delta with delta = (x - x_hat_0) / t,
        # so baseline.state - x_hat_0 = (t + s * dt) * delta
        step_scale = sampler.config.step_scale
        dt = float(torch.as_tensor(context.dt))
        diffusion_delta = (baseline.state - x_hat_0) / (t + step_scale * dt)

        shift = guided.state - baseline.state
        cosine = torch.nn.functional.cosine_similarity(
            shift.flatten(), loss_gradient.flatten(), dim=0
        )
        assert cosine.item() < -0.999, (
            f"guidance must move the state against the loss gradient, got cosine {cosine:.4f}"
        )

        total_steps = cast(int, context.total_steps)
        ramp = math.cos(0.5 * math.pi * (total_steps - step_index) / total_steps) ** 2
        likelihood_term = fraction * step_size * t * loss_gradient
        cap = min(
            1.0, (torch.linalg.norm(diffusion_delta) / torch.linalg.norm(likelihood_term)).item()
        )
        expected_shift = step_scale * dt * ramp * cap * likelihood_term
        torch.testing.assert_close(shift, expected_shift, rtol=1e-4, atol=1e-6)

    def test_denoised_is_model_space(self, mismatch_case: MismatchCase, sampler: AF3EDMSampler):
        """Denoised output tensor stays in model atom space."""
        wrapper = MismatchCaseWrapper(mismatch_case)
        reconciler = AtomReconciler.from_arrays(
            mismatch_case.predicted_atom_array,
            mismatch_case.input_atom_array,
        )
        reference = _model_reference_from_case(mismatch_case, reconciler)

        features = wrapper.featurize({"asym_unit": mismatch_case.input_atom_array.copy()})
        state = torch.randn(1, mismatch_case.n_model, 3)
        context = self._context_with_reference(reconciler, reference)

        output = sampler.step(state, wrapper, context, features=features)

        assert output.denoised is not None
        assert output.denoised.shape == (1, mismatch_case.n_model, 3)


class TestTrajectoryScalers:
    """End-to-end trajectory scalers across mismatch case catalog."""

    def _run_scaler(
        self,
        case: MismatchCase,
        scaler_type: str,
        loss_function,
        device: str = "cpu",
    ) -> Any:
        """Execute a trajectory scaler run for one case and return GuidanceOutput."""
        wrapper = MismatchCaseWrapper(case, device=torch.device(device))
        structure = {
            "asym_unit": case.input_atom_array.copy(),
            "metadata": {"id": case.id},
        }
        config = EDMSamplerConfig(augmentation=False, align_to_input=True, device=device)
        sampler = AF3EDMSampler(config)
        step_scaler = DataSpaceDPSScaler(step_size=0.01)

        if scaler_type == "pure_guidance":
            return PureGuidance(ensemble_size=1, num_steps=2, guidance_t_start=0.0).sample(
                structure=structure,
                model=wrapper,
                sampler=sampler,
                step_scaler=step_scaler,
                loss_function=loss_function,
            )

        if scaler_type == "fk_steering":
            return FKSteering(
                ensemble_size=1,
                num_steps=2,
                resampling_interval=1,
                fk_lambda=1.0,
                guidance_t_start=0.0,
            ).sample(
                structure=structure,
                model=wrapper,
                sampler=sampler,
                step_scaler=step_scaler,
                loss_function=loss_function,
                num_particles=2,
            )

        raise ValueError(f"Unknown scaler_type: {scaler_type}")

    @pytest.mark.parametrize("scaler_type", ["pure_guidance", "fk_steering"])
    def test_output_model_space(
        self,
        mismatch_case: MismatchCase,
        scaler_type: str,
        mock_gradient_loss,
    ):
        """Final states from trajectory scalers stay in model atom space."""
        result = self._run_scaler(mismatch_case, scaler_type, mock_gradient_loss)
        assert result.final_state.shape[-2] == mismatch_case.n_model

    @pytest.mark.parametrize("scaler_type", ["pure_guidance", "fk_steering"])
    def test_reconciliation_metadata(
        self,
        mismatch_case: MismatchCase,
        scaler_type: str,
        mock_gradient_loss,
    ):
        """Metadata carries the canonical reconciliation inputs only for mismatches."""
        result = self._run_scaler(mismatch_case, scaler_type, mock_gradient_loss)
        metadata = result.metadata or {}

        if mismatch_case.expected_has_mismatch:
            predicted_atom_array = metadata.get("model_atom_array")
            input_atom_array = metadata.get("struct_atom_array")
            reconciler = metadata.get("reconciler")
            assert predicted_atom_array is not None
            assert input_atom_array is not None
            assert isinstance(reconciler, AtomReconciler)
            assert len(predicted_atom_array) == reconciler.n_predicted
            assert len(input_atom_array) == reconciler.n_input
            assert reconciler.predicted_indices.device.type == "cpu"
            assert reconciler.input_indices.device.type == "cpu"
        else:
            assert metadata.get("model_atom_array") is None
            assert metadata.get("struct_atom_array") is None
            assert metadata.get("reconciler") is None

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("scaler_type", ["pure_guidance", "fk_steering"])
    def test_reconciliation_metadata_remains_on_cpu_during_cuda_sampling(
        self,
        mismatch_case_catalog: dict[str, MismatchCase],
        scaler_type: str,
        mock_gradient_loss,
    ):
        """Metadata retains the canonical CPU reconciler during CUDA sampling."""
        case = mismatch_case_catalog["from_2yl0"]

        result = self._run_scaler(case, scaler_type, mock_gradient_loss, device="cuda")

        metadata = result.metadata or {}
        reconciler = metadata.get("reconciler")
        assert isinstance(reconciler, AtomReconciler)
        assert result.final_state.device.type == "cuda"
        assert reconciler.predicted_indices.device.type == "cpu"
        assert reconciler.input_indices.device.type == "cpu"

    @pytest.mark.parametrize("scaler_type", ["pure_guidance", "fk_steering"])
    def test_trajectory_shapes_consistent(
        self,
        mismatch_case: MismatchCase,
        scaler_type: str,
        mock_gradient_loss,
    ):
        """All trajectory tensors preserve the model atom dimension."""
        result = self._run_scaler(mismatch_case, scaler_type, mock_gradient_loss)
        assert result.trajectory is not None

        for step_tensor in result.trajectory:
            assert step_tensor.shape[-2] == mismatch_case.n_model

    def test_fk_trajectory_4d(self, mismatch_case: MismatchCase, mock_gradient_loss):
        """FK steering trajectories remain 4D (particles, ensemble, atoms, xyz)."""
        result = self._run_scaler(mismatch_case, "fk_steering", mock_gradient_loss)
        assert result.trajectory is not None

        for step_tensor in result.trajectory:
            assert step_tensor.ndim == 4


# ---------------------------------------------------------------------------
# Shape guard and save behavior
# ---------------------------------------------------------------------------


class TestShapeGuard:
    """Step scalers reject mismatched state/loss_inputs shapes."""

    def test_data_space_dps_rejects_wrong_atom_count(
        self,
        mock_trajectory_context,
        mock_gradient_loss,
    ):
        """DataSpaceDPS raises when state and loss atom counts differ."""
        n_state, n_loss = 8, 5
        context = mock_trajectory_context.with_loss(
            mock_gradient_loss,
            _model_space_loss_inputs(n_loss),
        )
        with pytest.raises(ValueError, match="State atom count.*!=.*loss_inputs atom count"):
            DataSpaceDPSScaler(step_size=0.1).scale(
                torch.randn(1, n_state, 3, requires_grad=True),
                context,
            )

    def test_noise_space_dps_rejects_wrong_atom_count(
        self,
        mock_trajectory_context,
        mock_gradient_loss,
    ):
        """NoiseSpaceDPS raises when state and loss atom counts differ."""
        n_state, n_loss = 8, 5
        x_t = torch.randn(1, n_state, 3, requires_grad=True)
        context = mock_trajectory_context.with_loss(
            mock_gradient_loss,
            _model_space_loss_inputs(n_loss),
        ).with_metadata({"x_t": x_t})

        with pytest.raises(ValueError, match="State atom count.*!=.*loss_inputs atom count"):
            NoiseSpaceDPSScaler(step_size=0.1).scale(torch.randn(1, n_state, 3), context)


class TestSave:
    """save_everything works with model space atom templates."""

    def test_save_with_model_template(self, tmp_path: Path):
        """Saved output (refined.cif) reflects the model output's atom layout, not the input CIF's,
        when the two differ. Additionally, losses should be recorded correctly in these cases."""
        n_model = 8
        predicted_atom_array = build_test_atom_array(n_atoms=n_model, with_occupancy=False)
        final_state = torch.randn(1, n_model, 3, generator=torch.Generator().manual_seed(0))

        args = GuidanceConfig(
            protein="1l63",
            structure=Path("dummy"),
            density=Path("dummy"),
            model_name="boltz2",
            guidance_type="pure_guidance",
            log_path="dummy",
            output_dir=str(tmp_path),
        )

        save_everything(
            args,
            losses=[0.5, 0.3],
            template_atom_array=predicted_atom_array,
            traj_denoised=[],
            traj_next_step=[],
            final_state=final_state,
            deposit=None,
        )

        saved = ensure_atom_array_stack(load_any(tmp_path / "refined.cif"))
        assert saved.shape == (1, n_model)
        np.testing.assert_allclose(saved.coord, final_state.numpy(), atol=1e-3)
        assert (tmp_path / "losses.txt").read_text() == "step,loss\n0,0.5\n1,0.3\n"
