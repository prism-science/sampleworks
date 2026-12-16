"""
Shared fixtures for `tests/eval/`
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from sampleworks.eval.occupancy_utils import occupancy_to_str
from sampleworks.utils.trial_tables import add_trial


_RESOURCES = Path(__file__).resolve().parents[1] / "resources" / "1vme"
_REAL_CIF = _RESOURCES / "1VME_single_001_density_input.cif"
_MAP_RESOLUTION = 2.0

# Occupancy pairs of altlocs A and B. Each pair gives one group of trials that is scored
# against its own reference: a structure and a density map with those occupancies.
_GROUP_OCCUPANCIES: tuple[tuple[float, float], ...] = (
    (0.5, 0.5),
    (0.25, 0.75),
)

DEFAULT_SELECTIONS: tuple[str, ...] = (
    "chain A and resi 326-339",
    "chain A and resi 326-332",
)


def _link(src: Path, dst: Path) -> None:
    """Symlink ``src`` to ``dst``, creating parent dirs and replacing any
    existing link. Uses a symlink so the CCP4 is not duplicated per
    trial."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def _populate(
    root: Path,
    group_occupancies: Sequence[tuple[float, float]],
    trials_per_group: int,
    selections: Sequence[str],
    base_map: Path,
) -> argparse.Namespace:
    assert _REAL_CIF.exists(), _REAL_CIF
    assert len(group_occupancies) >= 1
    assert trials_per_group >= 1
    assert len(selections) >= 1

    group_strs = [occupancy_to_str(A=a, B=b) for a, b in group_occupancies]

    inputs = root / "inputs"
    configs_csv = inputs / "protein_configs.csv"
    configs_csv.parent.mkdir(parents=True, exist_ok=True)
    configs_csv.write_text(f"protein,selection\n1vme,{';'.join(selections)}\n")

    # add_trial writes results.json and references.csv, as a grid search worker does.
    results_root = root / "grid_search_results"
    results_path = results_root / "results.json"
    for (occupancy_a, occupancy_b), s in zip(group_occupancies, group_strs):
        _link(base_map, inputs / f"{s}.ccp4")
        _link(_REAL_CIF, inputs / f"{s}.cif")
        for i in range(trials_per_group):
            trial_dir = results_root / f"1vme_{s}" / "BOLTZ_2_bench" / "fk_steering"
            trial_dir = trial_dir / f"ens2_gw{1.0 + i}"
            _link(_REAL_CIF, trial_dir / "refined.cif")
            refined_cif = {"path": "refined.cif", "md5": f"cif-{s}-{i}", "ensemble_members": [1]}
            metadata = {
                "trial_id": f"trial-{s}-{i}",
                "protein": "1vme",
                "protein_name": f"1vme_{s}",
                "altloc_occupancies": {"A": occupancy_a, "B": occupancy_b},
                "model_name": "boltz2",
                "guidance_type": "fk_steering",
                "ensemble_size": 2,
                "guidance_weight": 1.0 + i,
                "num_gd_steps": 1,
                "status": "success",
                "output_dir": str(trial_dir),
                "structure": str(inputs / f"{s}.cif"),
                "density": str(inputs / f"{s}.ccp4"),
                "resolution": _MAP_RESOLUTION,
                "inputs": [{"role": "density", "path": str(inputs / f"{s}.ccp4"), "md5": "map"}],
                "outputs": [refined_cif],
            }
            (trial_dir / "job_metadata.json").write_text(json.dumps(metadata))
            add_trial(results_path, trial_dir)

    # The arguments of the script. ``selections`` and ``grid_search_results_path`` are only
    # read by the tests.
    return argparse.Namespace(
        results_json=[str(results_path)],
        output_dir=root / "analysis",
        references_csv=None,
        protein_configs_csv=configs_csv,
        n_jobs=1,  # keep joblib in-process so test monkeypatches reach the work
        selected_residues_only=False,  # matches the --selected-residues-only store_true default
        strict=True,
        bond_tolerance=0.1,  # matches the --bond-tolerance default
        selections=tuple(selections),
        grid_search_results_path=results_root,
    )


@pytest.fixture(scope="session")
def synthetic_base_map(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Generate a small synthetic CCP4 map from the reference CIF, once per session
    """
    import numpy as np
    import torch
    from atomworks.io.parser import parse
    from sampleworks.core.forward_models.xray.real_space_density_deps.qfit.unitcell import UnitCell
    from sampleworks.core.forward_models.xray.real_space_density_deps.qfit.volume import (
        GridParameters,
        Resolution,
        XMap,
    )
    from sampleworks.utils.atom_array_utils import remove_atoms_with_any_nan_coords
    from sampleworks.utils.density_utils import compute_density_from_atomarray
    from sampleworks.utils.structure_utils import get_asym_unit_from_structure

    atom_array = remove_atoms_with_any_nan_coords(
        get_asym_unit_from_structure(parse(_REAL_CIF, ccd_mirror_path=None))
    )
    coords = np.asarray(atom_array.coord)  # AtomArray (n_atoms, 3) or stack (n_models, n_atoms, 3)
    if coords.ndim == 3:
        coords = coords.reshape(-1, 3)
    coords = coords[np.isfinite(coords).all(axis=1)]  # (x, y, z) per atom
    voxel = _MAP_RESOLUTION / 4.0
    grid_shape = np.ceil((coords.max(axis=0) + 5.0) / voxel).astype(int)  # (nx, ny, nz)
    abc = grid_shape * voxel
    xmap = XMap(
        np.zeros(grid_shape[::-1], dtype=np.float32),  # (nz, ny, nx) array ordering
        grid_parameters=GridParameters(voxelspacing=voxel),
        unit_cell=UnitCell(
            a=float(abc[0]),
            b=float(abc[1]),
            c=float(abc[2]),
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            space_group="P1",
        ),
        resolution=Resolution(high=_MAP_RESOLUTION, low=1000.0),
    )
    density, _ = compute_density_from_atomarray(
        atom_array,
        xmap=xmap,
        em_mode=False,
        device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
    )
    xmap.array = density.cpu().numpy()
    out_path = tmp_path_factory.mktemp("rscc_synthetic_map") / "base.ccp4"
    xmap.tofile(str(out_path))
    return out_path


@pytest.fixture
def rscc_fixture_factory(
    tmp_path: Path,
    synthetic_base_map: Path,
) -> Callable[..., argparse.Namespace]:
    """Return a factory that builds an RSCC fixture under ``tmp_path``.

    Parameters:

    - ``n_groups`` (default 2): number of occupancy groups to create, taken from
      :data:`_GROUP_OCCUPANCIES`.
    - ``group_occupancies`` (default ``None``): explicit ``(occ_A, occ_B)`` pairs, one
      group each; overrides ``n_groups``.
    - ``trials_per_group`` (default 2): trials per group.
    - ``selections`` (default :data:`DEFAULT_SELECTIONS`): selection strings.

    Returns the ``argparse.Namespace`` the script's ``main`` consumes, with a
    ``selections`` attribute attached for assertions.
    """

    def _factory(
        *,
        n_groups: int = 2,
        group_occupancies: Sequence[tuple[float, float]] | None = None,
        trials_per_group: int = 2,
        selections: Sequence[str] = DEFAULT_SELECTIONS,
    ) -> argparse.Namespace:
        if group_occupancies is None:
            assert 1 <= n_groups <= len(_GROUP_OCCUPANCIES)
            group_occupancies = _GROUP_OCCUPANCIES[:n_groups]
        return _populate(
            tmp_path, group_occupancies, trials_per_group, selections, synthetic_base_map
        )

    return _factory
