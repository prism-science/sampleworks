"""Model atoms with no input counterpart keep the wrapper's default B-factor, with a warning.

Structure predictors build residues the deposited model leaves unmodeled. Reconciliation
copies the input's B-factors onto every matched model atom; the rest keep the placeholder
the model wrapper assigned, and the user must be told so.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray
from loguru import logger
from sampleworks.models.protocol import GenerativeModelInput
from sampleworks.utils.atom_reconciler import AtomReconciler
from sampleworks.utils.structure_utils import SampleworksProcessedStructure


WRAPPER_DEFAULT_B_FACTOR = 20.0
INPUT_B_FACTOR = 35.0
# Non-repetitive, so the input aligns to the prediction in exactly one way.
SEQUENCE = ("MET", "ALA", "SER", "LYS", "TRP")


def _ca_chain(n_residues: int, b_factor: float) -> AtomArray:
    array = AtomArray(n_residues)
    array.coord = np.arange(n_residues * 3, dtype=np.float32).reshape(n_residues, 3)
    array.chain_id = np.full(n_residues, "A")
    array.res_id = np.arange(1, n_residues + 1)
    array.res_name = np.array(SEQUENCE[:n_residues])
    array.atom_name = np.full(n_residues, "CA")
    array.element = np.full(n_residues, "C")
    array.set_annotation("b_factor", np.full(n_residues, b_factor, dtype=np.float32))
    array.set_annotation("occupancy", np.ones(n_residues, dtype=np.float32))
    return array


def _processed(input_array: AtomArray, model_array: AtomArray) -> SampleworksProcessedStructure:
    return SampleworksProcessedStructure(
        structure={"asym_unit": input_array},
        model_input=GenerativeModelInput(conditioning=None),
        input_coords=torch.from_numpy(model_array.coord).unsqueeze(0),
        atom_array=input_array,
        ensemble_size=1,
        reconciler=AtomReconciler.from_arrays(model_array, input_array),
        model_atom_array=model_array,
    )


@pytest.fixture
def warnings() -> Iterator[list[str]]:
    """Collect the messages loguru emits at WARNING or above."""
    messages: list[str] = []
    handler_id = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(handler_id)


def test_unmodeled_residues_keep_default_b_factor_and_warn(warnings):
    """Residues 4 and 5 are predicted but absent from the input."""
    input_array = _ca_chain(3, INPUT_B_FACTOR)
    model_array = _ca_chain(5, WRAPPER_DEFAULT_B_FACTOR)

    loss_inputs = _processed(input_array, model_array).to_loss_inputs()

    # (ensemble_size, n_model_atoms) == (1, 5)
    expected = torch.tensor([[INPUT_B_FACTOR] * 3 + [WRAPPER_DEFAULT_B_FACTOR] * 2])
    assert torch.equal(loss_inputs.b_factors, expected)
    assert len(warnings) == 1
    assert "2 model atoms in 2 residues" in warnings[0]
    assert "default B-factor (20)" in warnings[0]
    assert "A:4, A:5" in warnings[0]


def test_fully_matched_model_does_not_warn(warnings):
    """Every model atom takes the input's B-factor, so nothing is imputed."""
    input_array = _ca_chain(4, INPUT_B_FACTOR)
    model_array = _ca_chain(4, WRAPPER_DEFAULT_B_FACTOR)

    loss_inputs = _processed(input_array, model_array).to_loss_inputs()

    assert torch.all(loss_inputs.b_factors == INPUT_B_FACTOR)
    assert warnings == []
