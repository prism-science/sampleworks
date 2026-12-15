"""Independent copies and chain selections of shared structure fixtures."""

import copy
from typing import Any

import pytest
from biotite.structure import get_residue_starts


@pytest.fixture(scope="function")
def fresh_structure_6b8x(structure_6b8x: dict[str, Any]) -> dict[str, Any]:
    """Copy shared 6B8X data so tests can modify it independently."""
    return copy.deepcopy(structure_6b8x)


@pytest.fixture(scope="function")
def fresh_structure_5sop(structure_5sop: dict[str, Any]) -> dict[str, Any]:
    """Copy shared 5SOP data, containing protein chains A and B and RYI ligand chain C."""
    return copy.deepcopy(structure_5sop)


@pytest.fixture(scope="session")
def ligand_chain_5sop(structure_5sop: dict[str, Any]) -> dict[str, Any]:
    """Restrict the shared 5SOP asymmetric unit and chain metadata to RYI ligand chain C."""
    atoms = structure_5sop["asym_unit"]
    return {
        "asym_unit": atoms[:, atoms.chain_id == "C"],
        "chain_info": {"C": structure_5sop["chain_info"]["C"]},
        "assemblies": structure_5sop["assemblies"],
        "metadata": structure_5sop["metadata"],
        "extra_info": structure_5sop["extra_info"],
        "ligand_info": structure_5sop["ligand_info"],
    }


@pytest.fixture(scope="function")
def protein_chain_1vme(structure_1vme: dict[str, Any]) -> dict[str, Any]:
    """Copy shared 1VME data and select chain A, which contains seven MSE residues."""
    structure = copy.deepcopy(structure_1vme)
    atoms = structure["asym_unit"]
    structure["asym_unit"] = atoms[:, atoms.chain_id == "A"]
    structure["chain_info"] = {"A": structure["chain_info"]["A"]}
    return structure


@pytest.fixture(scope="module")
def shared_short_structure(structure_6b8x: dict[str, Any]) -> dict[str, Any]:
    """Keep the first 18 residues of 6B8X and its sequence for read-only use."""
    structure = copy.deepcopy(structure_6b8x)
    atoms = structure["asym_unit"][0]
    stop = get_residue_starts(atoms, add_exclusive_stop=True)[18]
    structure["asym_unit"] = atoms[:stop]
    info = structure["chain_info"]["A"]
    info["processed_entity_canonical_sequence"] = info["processed_entity_canonical_sequence"][:18]
    return structure


@pytest.fixture(scope="function")
def short_structure(shared_short_structure: dict[str, Any]) -> dict[str, Any]:
    """Give each featurization test an independent copy of the short structure."""
    return copy.deepcopy(shared_short_structure)


@pytest.fixture(scope="function")
def other_short_structure(short_structure: dict[str, Any]) -> dict[str, Any]:
    """Copy the last ten residues of short_structure into an independent input."""
    structure = copy.deepcopy(short_structure)
    atoms = structure["asym_unit"]
    start = get_residue_starts(atoms)[-10]
    structure["asym_unit"] = atoms[start:]
    info = structure["chain_info"]["A"]
    info["processed_entity_canonical_sequence"] = info["processed_entity_canonical_sequence"][-10:]
    return structure
