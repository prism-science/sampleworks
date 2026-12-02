"""Standard ESMFold2 conditioning supports native denoising."""

import copy
import random
from typing import Any

import pytest


pytest.importorskip("esm.models.esmfold2.model", reason="ESMFold2 not installed")

import numpy as np
import torch
from esm.models.esmc.config import EsmcConfig
from esm.models.esmfold2.config import EsmFold2Config
from esm.models.esmfold2.model import EsmFold2Model
from esm.models.esmfold2.processor import _seed_context
from sampleworks.models.esmfold2.structure_processing import (
    ESMFold2InputBuilderBlockLogs,
    structure_to_esmfold2_input,
)
from sampleworks.models.esmfold2.wrapper import ESMFold2Wrapper
from sampleworks.utils.atom_reconciler import AtomReconciler


# Loads the various structure dictionary fixtures into the namespace.
pytest_plugins = ["tests.models.esmfold2.structure_fixtures"]


@pytest.fixture(scope="module")
def esmfold2_cpu_wrapper() -> ESMFold2Wrapper:
    """A small ESMFold2 model with seeded, random weights on CPU.

    The model has 29 million parameters (116MB of weights).
    """
    esmc_config = EsmcConfig(hidden_size=64, num_attention_heads=4, num_hidden_layers=2)
    config = EsmFold2Config(
        esmc_config=esmc_config,
        lm_d_model=esmc_config.hidden_size,
        lm_num_layers=esmc_config.num_hidden_layers,
        lm_mask_pct=0.1,
        folding_trunk_num_hidden_layers=1,
        parcae_num_coda_layers=1,
        lm_encoder={"num_hidden_layers": 1},
        atom_encoder={"num_hidden_layers": 1},
        structure_head={
            "diffusion_module": {"token_num_blocks": 1, "atom_encoder": {"num_hidden_layers": 1}}
        },
        confidence_head={"num_hidden_layers": 1},
        num_diffusion_samples=1,
    )

    # Restore the caller's random states after initializing both model components.
    with _seed_context(0):
        model = EsmFold2Model(config).eval().requires_grad_(False)

    return ESMFold2Wrapper(model)


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_featurize_rejects_invalid_seed_without_changing_random_states(
    esmfold2_cpu_wrapper: ESMFold2Wrapper, short_structure: dict[str, Any], seed: int
):
    """An out-of-range seed raises without changing Python, NumPy, or PyTorch randomness."""
    # Keep the test isolated even if the invalid call changes a random state.
    with _seed_context(123):
        python_state = random.getstate()
        numpy_state = np.random.get_state(legacy=False)
        torch_state = torch.random.get_rng_state().clone()

        with pytest.raises(ValueError):
            esmfold2_cpu_wrapper.featurize(short_structure, seed=seed)

        assert random.getstate() == python_state
        np.testing.assert_equal(np.random.get_state(legacy=False), numpy_state)
        assert torch.equal(torch.random.get_rng_state(), torch_state)


def test_featurize_matches_native_conditioning(
    esmfold2_cpu_wrapper: ESMFold2Wrapper, short_structure: dict[str, Any]
):
    """Featurization preserves atom identities and masks padding correctly.

    Pooled pair embeddings agree with native ESMFold2 inference.
    """
    # Prepare conditioning, saving the input and random state for comparison.
    original = copy.deepcopy(short_structure)
    rng_state = torch.random.get_rng_state().clone()
    conditioning = esmfold2_cpu_wrapper.featurize(
        short_structure,
        seed=0,
        num_loops=1,
    ).conditioning

    # Featurization leaves the caller's random state and experimental structure intact.
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert conditioning is not None
    assert short_structure["asym_unit"] == original["asym_unit"]
    assert short_structure["chain_info"] == original["chain_info"]
    assert conditioning.true_atom_array == original["asym_unit"]

    # Ensure atom count excludes ESMFold2's padding.
    assert conditioning.num_atoms == len(conditioning.model_atom_array)
    assert conditioning.num_atoms == conditioning.features["atom_attention_mask"].sum().item()
    assert conditioning.z_trunk.shape[:3] == (1, 18, 18)  # (batch, residue i, residue j, ...)
    assert conditioning.s_inputs.shape[:2] == (1, 18)  # (batch, residue i, ...)

    # Conditioning should contain no NaNs or infinities and start with gradients
    # disabled. Autograd may still need to save these tensors to calculate coordinate
    # gradients, and tensors with requires_grad=False allow this, but inference mode
    # tensors do not.
    for tensor in (
        conditioning.z_trunk,
        conditioning.s_inputs,
        conditioning.relative_position_encoding,
    ):
        assert torch.isfinite(tensor).all()
        assert not tensor.requires_grad
        assert not tensor.is_inference()

    # Every experimental atom must have a matching model atom, even if model order differs.
    reconciler = AtomReconciler.from_arrays(
        conditioning.model_atom_array, conditioning.true_atom_array
    )
    assert reconciler.n_common == len(conditioning.true_atom_array)
    np.testing.assert_array_equal(
        conditioning.model_atom_array.atom_name[reconciler.predicted_indices.numpy()],
        conditioning.true_atom_array.atom_name[reconciler.input_indices.numpy()],
    )

    # Run native ESMFold2 independently with the same input, seed, and trunk loop
    # setting. We expect the same trunk output. We use one diffusion step to keep the
    # comparison cheap.
    builder = ESMFold2InputBuilderBlockLogs()

    features, _ = builder.prepare_input(structure_to_esmfold2_input(short_structure), seed=0)

    # Encoding must preserve native atom IDs while leaving padded rows entirely zero.
    atom_mask = features["atom_attention_mask"].bool()
    assert atom_mask.any() and (~atom_mask).any(), "Exercise both real atoms and padding"
    torch.testing.assert_close(
        conditioning.features["atom_attention_mask"], features["atom_attention_mask"]
    )
    for name in ("ref_element", "ref_atom_name_chars"):
        encoded = conditioning.features[name]
        assert encoded.is_floating_point()
        assert encoded.shape[:-1] == features[name].shape
        assert torch.all((encoded == 0) | (encoded == 1))
        assert torch.all(encoded[atom_mask].sum(dim=-1) == 1)
        torch.testing.assert_close(encoded[atom_mask].argmax(dim=-1), features[name][atom_mask])
        assert torch.count_nonzero(encoded[~atom_mask]) == 0

    # Real atoms still refer to the same tokens; padded atoms use the zero placeholder.
    torch.testing.assert_close(
        conditioning.features["atom_to_token"][atom_mask], features["atom_to_token"][atom_mask]
    )
    assert torch.count_nonzero(conditioning.features["atom_to_token"][~atom_mask]) == 0

    with _seed_context(0):
        native = esmfold2_cpu_wrapper.model(
            **features,
            num_loops=1,
            num_sampling_steps=1,
            include_embeddings=True,
        )

    # Native inference exposes pair embeddings averaged over the first residue axis.
    # Apply that same average to our cached embeddings and check numerical agreement.
    torch.testing.assert_close(
        conditioning.z_trunk.mean(dim=1),
        native["output_embedding_pair_pooled"],
        rtol=0,
        atol=0,
    )


def test_featurize_calls_are_independent(
    esmfold2_cpu_wrapper: ESMFold2Wrapper,
    short_structure: dict[str, Any],
    other_short_structure: dict[str, Any],
):
    """Different inputs get their own conditioning without changing earlier results."""
    first = esmfold2_cpu_wrapper.featurize(short_structure, seed=7, num_loops=1).conditioning
    assert first is not None
    saved = copy.deepcopy(first)

    second = esmfold2_cpu_wrapper.featurize(
        other_short_structure, seed=29, num_loops=1
    ).conditioning
    assert second is not None

    # B has 10 residues rather than 18.
    assert second.z_trunk.shape[:3] == (1, 10, 10)
    assert second.s_inputs.shape[:2] == (1, 10)
    assert second.features["token_attention_mask"].sum().item() == 10
    assert second.num_atoms != first.num_atoms
    assert second.true_atom_array == other_short_structure["asym_unit"]

    # Processing B must leave all of A's conditioning unchanged.
    assert first.num_atoms == saved.num_atoms
    assert first.model_atom_array == saved.model_atom_array
    assert first.true_atom_array == saved.true_atom_array
    torch.testing.assert_close(first.s_inputs, saved.s_inputs, rtol=0, atol=0)
    torch.testing.assert_close(first.z_trunk, saved.z_trunk, rtol=0, atol=0)
    torch.testing.assert_close(
        first.relative_position_encoding, saved.relative_position_encoding, rtol=0, atol=0
    )
    for name in saved.features:
        torch.testing.assert_close(first.features[name], saved.features[name], rtol=0, atol=0)


def test_featurize_is_reproducible_with_fixed_seed(
    esmfold2_cpu_wrapper: ESMFold2Wrapper, short_structure: dict[str, Any]
):
    """The same input and seed reproduce conditioning regardless of surrounding random state."""
    first = esmfold2_cpu_wrapper.featurize(short_structure, seed=7, num_loops=1).conditioning
    assert first is not None
    saved = copy.deepcopy(first)

    # Repeat A with its original seed but a different surrounding PyTorch random state.
    # Restore that surrounding state afterward so this test cannot affect other tests.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1234)
        repeated = esmfold2_cpu_wrapper.featurize(short_structure, seed=7, num_loops=1).conditioning
    assert repeated is not None

    # Compare against a saved copy so shared mutable state cannot make this pass accidentally.
    assert repeated.num_atoms == saved.num_atoms
    assert repeated.model_atom_array == saved.model_atom_array
    assert repeated.true_atom_array == saved.true_atom_array
    torch.testing.assert_close(repeated.s_inputs, saved.s_inputs, rtol=0, atol=0)
    torch.testing.assert_close(repeated.z_trunk, saved.z_trunk, rtol=0, atol=0)
    torch.testing.assert_close(
        repeated.relative_position_encoding, saved.relative_position_encoding, rtol=0, atol=0
    )
    assert repeated.features.keys() == saved.features.keys()
    for name in saved.features:
        torch.testing.assert_close(repeated.features[name], saved.features[name], rtol=0, atol=0)
