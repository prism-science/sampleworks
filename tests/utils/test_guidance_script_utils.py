"""Tests for guidance_script_utils saving helpers."""

import dataclasses
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import sampleworks.utils.guidance_script_utils as guidance_script_utils
import torch
from atomworks.io.transforms.atom_array import ensure_atom_array_stack
from atomworks.io.utils.io_utils import load_any
from biotite.database import RequestError
from biotite.structure import AtomArrayStack
from biotite.structure.io.pdbx import set_structure
from biotite.structure.io.pdbx.cif import CIFFile
from sampleworks.core.scalers.step_scalers import (
    DataSpaceDPSScaler,
    NoiseSpaceDPSScaler,
    NoScalingScaler,
)
from sampleworks.utils.guidance_constants import GuidanceType
from sampleworks.utils.guidance_script_arguments import GuidanceConfig, JobResult
from sampleworks.utils.guidance_script_utils import (
    _build_step_scaler,
    _three_state_resolver,
    get_job_result,
    get_model_and_device,
    load_guidance_structure,
    save_everything,
    saving_template,
)
from sampleworks.utils.tracking import file_md5, source_md5, write_job_metadata

from tests.utils.atom_array_builders import build_test_atom_array


@pytest.mark.parametrize(
    "override, is_boltz, expected",
    [
        (None, True, True),  # Boltz default: enabled
        (None, False, False),  # other models default: disabled
        (True, False, True),  # explicit opt-in on a non-Boltz model
        (True, True, True),  # explicit on, agrees with Boltz default
        (False, True, False),  # explicit opt-out overrides the Boltz default
        (False, False, False),  # explicit off, agrees with non-Boltz default
    ],
)
def test_resolve_alignment_reverse_diffusion(override, is_boltz, expected):
    """The override wins when set, None means is_boltz default."""
    assert _three_state_resolver(override, is_boltz) is expected


def test_get_model_and_device_forwards_preloaded_model_to_rf3(monkeypatch):
    """RF3 construction receives the pre-loaded model supplied by callers."""
    preloaded_model = object()

    class StubRF3Wrapper:
        """Capture RF3 constructor arguments without loading model dependencies."""

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(guidance_script_utils, "RF3Wrapper", StubRF3Wrapper)
    monkeypatch.setattr(
        guidance_script_utils,
        "validate_model_checkpoint",
        lambda model_type, checkpoint: checkpoint,
    )
    monkeypatch.setattr(guidance_script_utils, "MSAManager", lambda: object())

    device, wrapper = get_model_and_device(
        "cpu",
        "rf3.ckpt",
        "rf3",
        model=preloaded_model,
    )

    assert device == torch.device("cpu")
    assert wrapper.kwargs["model"] is preloaded_model


def test_save_everything_uses_model_atom_array_for_mismatch(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    """Save refined output on the model template when atom counts differ between model and input
    structure, and warn when the reference CIF fails to load.

    Round-trips ``refined.cif``: every ensemble member must come back on the
    5-atom model template (not the 3-atom input structure) carrying exactly the
    coordinates of its slice of ``final_state``.
    """
    model_atom_array = build_test_atom_array(n_atoms=5, with_occupancy=False)

    # (ensemble=2, atoms=5, 3)
    final_state = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3)

    args = GuidanceConfig(
        # Not a deposited structure id, so the reference load fails without touching RCSB.
        protein="example_run",
        structure=Path("dummy"),
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path="dummy",
        output_dir=str(tmp_path),
    )

    save_everything(
        args,
        losses=[],
        template_atom_array=model_atom_array,
        traj_denoised=[],
        traj_next_step=[],
        final_state=final_state,
        deposit=guidance_script_utils._load_deposit(args.protein),
    )

    saved = ensure_atom_array_stack(load_any(tmp_path / "refined.cif"))
    assert saved.stack_depth() == 2
    np.testing.assert_array_equal(saved.atom_name, model_atom_array.atom_name)
    np.testing.assert_allclose(saved.coord, final_state.numpy(), atol=1e-3)
    assert "without polymer entity categories" in caplog.text


def test_load_deposit_returns_none_for_non_deposited_name(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    """A name that is not an RCSB id loads nothing, warns, and never touches the cache."""
    monkeypatch.setattr(guidance_script_utils, "_RCSB_CACHE", tmp_path / "rcsb-cache")

    assert guidance_script_utils._load_deposit("example_run") is None
    assert "without polymer entity categories" in caplog.text
    assert not (tmp_path / "rcsb-cache").exists()


def test_load_deposit_reads_a_local_file_without_fetching(
    tmp_path: Path, resources_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A named deposit is read for any protein name, and RCSB is not consulted."""

    def fetch_reference(pdb_id: str, *, format: str, target_path: str) -> str:
        """Fail the test if RCSB is asked for the entry."""
        raise AssertionError(f"fetched {pdb_id}")

    monkeypatch.setattr(guidance_script_utils, "fetch", fetch_reference)
    monkeypatch.setattr(guidance_script_utils, "_RCSB_CACHE", tmp_path / "rcsb-cache")

    deposit = guidance_script_utils._load_deposit(
        "example_run", resources_dir / "1vme" / "1vme_rcsb.cif"
    )

    assert deposit is not None
    assert {position.asym_id for position in deposit.scheme} == {"A", "B"}
    assert not (tmp_path / "rcsb-cache").exists()


def test_load_deposit_raises_for_a_local_file_it_cannot_use(resources_dir: Path):
    """A named file that lacks the deposit categories, such as a density input, fails."""
    density_input = resources_dir / "1vme" / "1VME_single_001_density_input.cif"

    with pytest.raises(ValueError, match="lacks required categories"):
        guidance_script_utils._load_deposit("1vme", density_input)


def test_run_guidance_rejects_an_unusable_deposit_before_loading_anything_else(
    tmp_path: Path, resources_dir: Path
):
    """An unusable ``--deposit-cif`` fails before the structure is read."""
    args = GuidanceConfig(
        protein="1vme",
        structure=tmp_path / "missing.cif",
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path="dummy",
        output_dir=str(tmp_path),
        deposit_cif=resources_dir / "1vme" / "1VME_single_001_density_input.cif",
    )

    with pytest.raises(ValueError, match="lacks required categories"):
        guidance_script_utils._run_guidance(args, model_wrapper=None, device=None)


def _unreachable_rcsb(path: Path) -> None:
    """Fail as a fetch from an unreachable RCSB does."""
    raise RequestError("RCSB is down")


def _error_page(path: Path) -> None:
    """Write an HTML error page where the deposited CIF should be."""
    path.write_text("<html>Not Found</html>")


@pytest.mark.parametrize(
    ("download", "reason"),
    [(_unreachable_rcsb, "RCSB is down"), (_error_page, "There are no blocks in the file")],
    ids=["fetch-fails", "corrupt-download"],
)
def test_load_deposit_returns_none_when_the_deposit_cannot_be_loaded(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    download,
    reason,
):
    """A failed fetch or an unreadable download warns and loads nothing."""

    def fetch_reference(pdb_id: str, *, format: str, target_path: str) -> str:
        """Fail or write ``download``'s file, as a faulty RCSB fetch would."""
        path = Path(target_path) / f"{pdb_id}.{format}"
        download(path)
        return str(path)

    monkeypatch.setattr(guidance_script_utils, "fetch", fetch_reference)
    monkeypatch.setattr(guidance_script_utils, "_RCSB_CACHE", tmp_path / "rcsb-cache")

    assert guidance_script_utils._load_deposit("1vme_0.5occA") is None
    assert reason in caplog.text


def test_load_deposit_raises_unexpected_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An error that is not a fetch or read failure is a bug, so it is not swallowed."""

    def fetch_reference(pdb_id: str, *, format: str, target_path: str) -> str:
        """Fail the way a programming error would."""
        raise TypeError("unexpected")

    monkeypatch.setattr(guidance_script_utils, "fetch", fetch_reference)
    monkeypatch.setattr(guidance_script_utils, "_RCSB_CACHE", tmp_path / "rcsb-cache")

    with pytest.raises(TypeError, match="unexpected"):
        guidance_script_utils._load_deposit("1vme_0.5occA")


def test_load_deposit_caches_atomically(
    tmp_path: Path, resources_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Populate the shared cache in one move and reuse it without fetching again."""
    cache_dir = tmp_path / "rcsb-cache"
    fetch_calls = []

    def fetch_reference(pdb_id: str, *, format: str, target_path: str) -> str:
        """Write one offline reference into the download directory, as RCSB fetch does.

        Parameters
        ----------
        pdb_id : str
            Deposited structure ID.
        format : str
            Requested structure format.
        target_path : str
            Download directory.

        Returns
        -------
        str
            Path of the written deposited CIF.
        """
        fetch_calls.append(Path(target_path))
        downloaded = Path(target_path) / f"{pdb_id}.{format}"
        downloaded.write_bytes((resources_dir / "1vme" / "1vme_rcsb.cif").read_bytes())
        return str(downloaded)

    monkeypatch.setattr(guidance_script_utils, "fetch", fetch_reference)
    monkeypatch.setattr(guidance_script_utils, "_RCSB_CACHE", cache_dir)

    first = guidance_script_utils._load_deposit("1vme_0.5occA")
    second = guidance_script_utils._load_deposit("1VME_1.0occB")

    assert first is not None and second is not None
    assert len(fetch_calls) == 1
    # The download never lands in the shared cache directory itself, so a concurrent
    # reader cannot observe a partially written entry.
    assert fetch_calls[0].parent == cache_dir
    assert fetch_calls[0] != cache_dir
    assert [path.name for path in cache_dir.iterdir()] == ["1vme.cif"]
    assert "entity_poly_seq" in first.block
    assert "entity_poly_seq" in second.block


def test_save_everything_writes_validated_metadata_to_all_cifs(
    tmp_path: Path,
    resources_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Fetch once and write unique IDs and carried entities to every output CIF."""
    # A grid-search input keeps the deposit's author numbering, which the carry looks up.
    structure_path = resources_dir / "1vme" / "1VME_single_001_density_input.cif"
    atom_array = load_any(
        structure_path,
        altloc="first",
        extra_fields=["occupancy", "b_factor", "atom_id"],
    )
    if isinstance(atom_array, AtomArrayStack):
        atom_array = atom_array[0]
    coords = torch.from_numpy(np.stack([atom_array.coord, atom_array.coord])).float()
    fetch_calls = []

    def fetch_reference(pdb_id: str, *, format: str, target_path: str) -> str:
        """Write one offline reference into the download directory, as RCSB fetch does.

        Parameters
        ----------
        pdb_id : str
            Deposited structure ID.
        format : str
            Requested structure format.
        target_path : str
            Download directory.

        Returns
        -------
        str
            Path of the written deposited CIF.
        """
        fetch_calls.append((pdb_id, format, target_path))
        downloaded = Path(target_path) / f"{pdb_id}.{format}"
        downloaded.write_bytes((resources_dir / "1vme" / "1vme_rcsb.cif").read_bytes())
        return str(downloaded)

    monkeypatch.setattr(guidance_script_utils, "fetch", fetch_reference)
    monkeypatch.setattr(guidance_script_utils, "_RCSB_CACHE", tmp_path / "rcsb-cache")
    args = GuidanceConfig(
        protein="1vme_0.5occA_0.5occB",
        structure=structure_path,
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path="dummy",
        output_dir=str(tmp_path),
    )

    deposit = guidance_script_utils._load_deposit(args.protein)
    save_everything(
        args,
        losses=[],
        template_atom_array=saving_template({"asym_unit": atom_array}, {}, deposit),
        traj_denoised=[coords],
        traj_next_step=[coords],
        final_state=coords,
        deposit=deposit,
    )

    assert len(fetch_calls) == 1
    assert fetch_calls[0][0] == "1vme"
    output_paths = [
        tmp_path / "refined.cif",
        tmp_path / "trajectory" / "denoised" / "trajectory_0.cif",
        tmp_path / "trajectory" / "next_step" / "trajectory_0.cif",
    ]
    for output_path in output_paths:
        block = CIFFile.read(str(output_path)).block
        atom_site = block["atom_site"]
        atom_ids = atom_site["id"].as_array(int)
        assert np.array_equal(atom_ids, np.arange(1, len(atom_ids) + 1))
        assert set(atom_site["pdbx_PDB_model_num"].as_array(str)) == {"1", "2"}
        assert {
            "entity",
            "entity_poly",
            "entity_poly_seq",
            "struct_asym",
            "pdbx_poly_seq_scheme",
        } <= block.keys()


def test_load_guidance_structure_keeps_original_structure_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The input structure file must survive when altloc resolution leaves it unchanged.

    ``resolve_mixed_hetatm_atom_altlocs`` returns a ``Path`` even when it makes no
    copy, so the original path may compare unequal to the returned one (``Path(x)
    != str(x)``). The unlink branch must compare by string value, otherwise the
    caller's real input file is deleted.
    """
    structure_file = tmp_path / "input.cif"
    structure_file.write_text("dummy structure")

    # Altloc resolution makes no copy: it returns the same path (as a Path object).
    monkeypatch.setattr(
        "sampleworks.utils.guidance_script_utils.resolve_mixed_hetatm_atom_altlocs",
        lambda path: Path(path),
    )
    monkeypatch.setattr(
        "sampleworks.utils.guidance_script_utils.parse_structure",
        lambda *args, **kwargs: {
            "asym_unit": build_test_atom_array(n_atoms=3, with_occupancy=True)
        },
    )

    # Pass the path as a string to exercise the str-vs-Path comparison.
    structure = load_guidance_structure(str(structure_file))

    assert structure_file.exists(), "original structure file must not be deleted"
    assert "asym_unit" in structure


def test_load_guidance_structure_removes_temporary_file_after_parse_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A temporary altloc-fixed CIF must be removed when parsing raises."""
    temporary_file = tmp_path / "fixed.cif"
    temporary_file.touch()

    def fail_parse(*args, **kwargs):
        raise ValueError("invalid structure")

    monkeypatch.setattr(
        "sampleworks.utils.guidance_script_utils.resolve_mixed_hetatm_atom_altlocs",
        lambda path: temporary_file,
    )
    monkeypatch.setattr("sampleworks.utils.guidance_script_utils.parse_structure", fail_parse)

    with pytest.raises(ValueError, match="invalid structure"):
        load_guidance_structure(tmp_path / "input.cif")

    assert not temporary_file.exists()


def test_load_guidance_structure_ignores_temporary_file_cleanup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A failed temporary-file unlink must not turn a parsed structure into an error."""
    temporary_file = tmp_path / "fixed.cif"
    temporary_file.touch()
    unlink_attempts = []

    def fail_unlink(path, *args, **kwargs):
        unlink_attempts.append(path)
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(
        "sampleworks.utils.guidance_script_utils.resolve_mixed_hetatm_atom_altlocs",
        lambda path: temporary_file,
    )
    monkeypatch.setattr(
        "sampleworks.utils.guidance_script_utils.parse_structure",
        lambda *args, **kwargs: {
            "asym_unit": build_test_atom_array(n_atoms=3, with_occupancy=True)
        },
    )
    monkeypatch.setattr(Path, "unlink", fail_unlink)

    structure = load_guidance_structure(tmp_path / "input.cif")

    assert len(structure["asym_unit"]) == 3
    assert unlink_attempts == [temporary_file]


def test_write_job_metadata_with_job_result_appends_timing_and_status(
    tmp_path: Path, guidance_job_result: JobResult
):
    """JobResult fields (timing, status, exit_code) must be merged into job_metadata.json."""
    args = GuidanceConfig(
        protein="1l63",
        structure=Path("dummy"),
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path="dummy",
        output_dir=str(tmp_path),
    )

    write_job_metadata(tmp_path, args, guidance_job_result)

    metadata = json.loads((tmp_path / "job_metadata.json").read_text())
    # GuidanceConfig keys are preserved
    assert metadata["protein"] == "1l63"
    assert metadata["guidance_type"] == "pure_guidance"
    assert metadata["model_name"] == "boltz2"
    assert "model" not in metadata
    # JobResult-only keys are appended
    assert metadata["started_at"] == "2026-05-05T10:00:00"
    assert metadata["finished_at"] == "2026-05-05T10:00:12.340000"
    assert metadata["runtime_seconds"] == 12.34
    assert metadata["status"] == "success"
    assert metadata["exit_code"] == 0


def test_write_job_metadata_creates_missing_output_dir(
    tmp_path: Path, guidance_job_result: JobResult
):
    """Helper should create the output directory if it doesn't exist (failure-path safety)."""
    nested = tmp_path / "does" / "not" / "exist"
    args = GuidanceConfig(
        protein="1l63",
        structure=Path("dummy"),
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path="dummy",
        output_dir=str(nested),
    )

    write_job_metadata(nested, args, guidance_job_result)

    assert (nested / "job_metadata.json").exists()


@pytest.mark.parametrize("protein_name", ["lysozyme", "1l63_1.0occA"])
def test_write_job_metadata_records_altloc_occupancies_from_the_input(
    tmp_path: Path, guidance_job_result: JobResult, protein_name: str
):
    """Recorded occupancies are the input's, whatever the protein name says."""
    args = GuidanceConfig(
        protein=protein_name,
        structure=Path("dummy"),
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path="dummy",
        output_dir=str(tmp_path),
        altloc_occupancies={"A": 0.25, "B": 0.75},
    )

    write_job_metadata(tmp_path, args, guidance_job_result)

    metadata = json.loads((tmp_path / "job_metadata.json").read_text())
    assert metadata["altloc_occupancies"] == {"A": 0.25, "B": 0.75}


def test_write_job_metadata_does_not_read_occupancies_from_the_protein_name(
    tmp_path: Path, guidance_job_result: JobResult
):
    """A protein name with occupancy tokens and no occupancy input records none."""
    args = GuidanceConfig(
        protein="1l63_0.25occA_0.75occB",
        structure=Path("dummy"),
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path="dummy",
        output_dir=str(tmp_path),
    )

    write_job_metadata(tmp_path, args, guidance_job_result)

    metadata = json.loads((tmp_path / "job_metadata.json").read_text())
    assert metadata["altloc_occupancies"] is None


@pytest.mark.parametrize(
    ("protein_name", "expected_protein"),
    [
        ("3T94_1.0occA", "3T94"),
        ("pdb_00001l63_0.25occA_0.75occB", "pdb_00001l63"),
        ("lysozyme_1.0occA", "lysozyme_1.0occA"),
    ],
)
def test_write_job_metadata_records_rcsb_id_as_protein(
    tmp_path: Path,
    guidance_job_result: JobResult,
    protein_name: str,
    expected_protein: str,
):
    """``protein`` holds the RCSB id and ``protein_name`` the full grid-search name."""
    args = GuidanceConfig(
        protein=protein_name,
        structure=Path("dummy"),
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path="dummy",
        output_dir=str(tmp_path),
    )
    # get_job_result copies the full name into JobResult, whose fields are merged last.
    guidance_job_result.protein = protein_name

    write_job_metadata(tmp_path, args, guidance_job_result)

    metadata = json.loads((tmp_path / "job_metadata.json").read_text())
    assert metadata["protein"] == expected_protein
    assert metadata["protein_name"] == protein_name


def test_write_job_metadata_remaps_job_result_paths_to_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """JobResult's output_dir/log_path must be host-remapped, not left as container paths.

    Without this, the JobResult merge would overwrite the GuidanceConfig host paths with
    container paths, regressing job_metadata.json reproducibility outside the container.
    """
    host_results_dir = str(tmp_path)
    monkeypatch.setenv("SAMPLEWORKS_HOST_RESULTS_DIR", host_results_dir)

    container_output = "/data/results/run42"
    container_log = "/data/results/run42/run.log"
    expected_output = f"{host_results_dir}/run42"
    expected_log = f"{host_results_dir}/run42/run.log"

    args = GuidanceConfig(
        protein="1l63",
        structure=Path("dummy"),
        density=Path("dummy"),
        model_name="boltz2",
        guidance_type="pure_guidance",
        log_path=container_log,
        output_dir=container_output,
    )
    job_result = JobResult(
        protein="1l63",
        model_name="boltz2",
        method=None,
        ensemble_size=8,
        status="success",
        exit_code=0,
        runtime_seconds=12.34,
        started_at="2026-05-05T10:00:00",
        finished_at="2026-05-05T10:00:12.340000",
        log_path=container_log,
        output_dir=container_output,
    )

    write_job_metadata(tmp_path, args, job_result)

    metadata = json.loads((tmp_path / "job_metadata.json").read_text())
    assert metadata["output_dir"] == expected_output
    assert metadata["log_path"] == expected_log


def _guidance_config(model_name: str, guidance_type: str) -> GuidanceConfig:
    """Return a configuration with the specified values for ``model_name`` and ``guidance_type``.

    Parameters
    ----------
    model_name : str
        The name of a structure predictor to use with guidance.
    guidance_type : str
        The name of the guidance type being configured.

    Returns
    -------
    GuidanceConfig
        The configuration.
    """
    config = GuidanceConfig(
        protein="1l63",
        structure=Path("dummy"),
        density=Path("dummy"),
        model_name=model_name,
        guidance_type=guidance_type,
        log_path="dummy",
    )
    # Set by from_cli() and grid search, not by the constructor.
    config.ensemble_size = 4
    return config


def _job_result_for(args: GuidanceConfig) -> JobResult:
    """Return the result record of a successful 12.3456-second run configured by ``args``.

    The run starts at 2026-05-05 10:00:00 and exits with code 0.

    Parameters
    ----------
    args : GuidanceConfig
        Configuration of the run.

    Returns
    -------
    JobResult
        The run's result record.
    """
    started_at = datetime(2026, 5, 5, 10, 0, 0)
    finished_at = started_at + timedelta(seconds=12, microseconds=345_600)
    return get_job_result(args, torch.device("cpu"), started_at, finished_at, 0, "success")


def test_get_job_result_records_the_run_and_the_method_of_a_boltz2_run():
    """A Boltz2 run records its timing, outcome, paths and sampling method."""
    args = _guidance_config("boltz2", "fk_steering")
    args.method = "MD"

    result = _job_result_for(args)

    assert result.protein == "1l63"
    assert result.model_name == "boltz2"
    assert result.ensemble_size == 4
    assert result.method == "MD"
    assert result.status == "success"
    assert result.exit_code == 0
    # Runtime is rounded to hundredths of a second.
    assert result.runtime_seconds == 12.35
    assert result.started_at == "2026-05-05T10:00:00"
    assert result.finished_at == "2026-05-05T10:00:12.345600"
    assert result.log_path == "dummy"
    assert result.output_dir == "output"


def test_get_job_result_records_altloc_occupancies():
    """The result record, which results.json stores, carries the run's input occupancies."""
    args = _guidance_config("protenix", "pure_guidance")
    args.altloc_occupancies = {"A": 0.4, "B": 0.6}

    result = _job_result_for(args)

    assert result.altloc_occupancies == {"A": 0.4, "B": 0.6}


def test_get_job_result_marks_settings_the_run_does_not_have():
    """A run with no Boltz2 method or log path records defaults for them.

    The method is None, and the log is ``run.log`` in the output directory.
    """
    args = _guidance_config("protenix", "pure_guidance")
    # The --log-path CLI default: no log path given.
    args.log_path = ""
    args.output_dir = "runs/1l63"

    result = _job_result_for(args)

    assert result.method is None
    assert result.log_path == str(Path("runs/1l63") / "run.log")


def test_get_job_result_raises_for_a_missing_argument():
    """If the run does not have a required argument, it should raise rather than use defaults."""
    args = _guidance_config("boltz2", "pure_guidance")
    delattr(args, "method")

    with pytest.raises(AttributeError, match="method"):
        _job_result_for(args)


@pytest.mark.parametrize(
    ("step_scaler_type", "expected_type"),
    [("dataspace", DataSpaceDPSScaler), ("noisespace", NoiseSpaceDPSScaler)],
)
def test_build_step_scaler_takes_pure_guidance_weight_and_type(
    step_scaler_type: str, expected_type: type[DataSpaceDPSScaler | NoiseSpaceDPSScaler]
):
    """Pure guidance steers with the scaler and step size its own flags name."""
    args = _guidance_config("boltz2", "pure_guidance")
    args.guidance_weight = 0.25
    args.step_scaler_type = step_scaler_type
    args.gradient_normalization = True

    scaler = _build_step_scaler(args)

    assert isinstance(scaler, expected_type)
    assert scaler.step_size == 0.25
    assert scaler.gradient_normalization is True


def test_build_step_scaler_none_type_applies_no_guidance():
    """``--step-scaler-type none`` gives pure guidance a scaler that applies none."""
    args = _guidance_config("boltz2", "pure_guidance")
    args.step_scaler_type = "none"

    assert type(_build_step_scaler(args)) is NoScalingScaler


def test_build_step_scaler_rejects_an_unknown_step_scaler_type():
    """An unrecognized ``step_scaler_type`` is an error, not a silent fallback."""
    args = _guidance_config("boltz2", "pure_guidance")
    args.step_scaler_type = "realspace"

    with pytest.raises(ValueError, match="Invalid step_scaler_type"):
        _build_step_scaler(args)


def test_build_step_scaler_steers_fk_steering_in_noise_space_by_its_guidance_weight():
    """FK steering uses the noise-space scaler with ``--guidance-weight`` as its step size."""
    args = _guidance_config("boltz2", "fk_steering")
    args.guidance_weight = 0.05

    scaler = _build_step_scaler(args)

    assert type(scaler) is NoiseSpaceDPSScaler
    assert scaler.step_size == 0.05


def test_build_step_scaler_gives_latent_optimization_no_guidance():
    """Latent optimization ignores the step scaler, so it gets one that applies no guidance."""
    args = _guidance_config("protenix", "latent_opt")

    assert type(_build_step_scaler(args)) is NoScalingScaler


@pytest.mark.parametrize(
    ("guidance_type", "attribute"),
    [
        (GuidanceType.PURE_GUIDANCE, "guidance_weight"),
        (GuidanceType.PURE_GUIDANCE, "step_scaler_type"),
        (GuidanceType.FK_STEERING, "guidance_weight"),
    ],
)
def test_build_step_scaler_raises_for_a_missing_argument(
    guidance_type: GuidanceType, attribute: str
):
    """A step-size argument the guidance type should carry but does not raises."""
    args = _guidance_config("boltz2", guidance_type)
    delattr(args, attribute)

    with pytest.raises(AttributeError, match=attribute):
        _build_step_scaler(args)


def _trial_config(folder: Path, resources_dir: Path, **settings) -> GuidanceConfig:
    """Build a pure-guidance trial whose structure and map are files in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    structure = folder / "input.cif"
    structure.write_bytes(
        (resources_dir / "1vme" / "1VME_single_001_density_input.cif").read_bytes()
    )
    density = folder / "map.ccp4"
    density.write_bytes(b"a density map")
    return GuidanceConfig(
        **{
            "protein": "1vme",
            "structure": structure,
            "density": density,
            "model_name": "boltz2",
            "guidance_type": "pure_guidance",
            "log_path": str(folder / "run.log"),
            "output_dir": str(folder / "trial"),
            "resolution": 1.8,
            "seed": 17,
            **settings,
        }
    )


def _written_metadata(args: GuidanceConfig, job_result: JobResult, **kwargs) -> dict:
    """Write ``job_metadata.json`` for a trial and read it back."""
    write_job_metadata(args.output_dir, args, job_result, **kwargs)
    return json.loads((Path(args.output_dir) / "job_metadata.json").read_text())


def test_write_job_metadata_records_seed_code_and_input_files_by_md5(
    tmp_path: Path, resources_dir: Path, guidance_job_result: JobResult
):
    """A trial records its seed, the code that ran it and each input file with its MD5."""
    args = _trial_config(tmp_path, resources_dir)

    metadata = _written_metadata(args, guidance_job_result)

    assert metadata["seed"] == 17
    assert metadata["source_md5"] == source_md5()
    assert {"sampleworks_version", "sampleworks_commit", "pixi_lock_md5"} <= set(metadata)
    assert metadata["inputs"] == [
        {
            "role": "structure",
            "path": str(args.structure),
            "md5": file_md5(args.structure),
        },
        {"role": "density", "path": str(args.density), "md5": file_md5(Path(str(args.density)))},
    ]
    assert len(metadata["trial_id"]) == 32


def test_trial_id_follows_what_the_trial_is_and_not_where_it_ran(
    tmp_path: Path, resources_dir: Path, guidance_job_result: JobResult
):
    """A copied trial keeps its ID; another seed or another input file gives a new one."""
    trial_id = _written_metadata(_trial_config(tmp_path / "a", resources_dir), guidance_job_result)[
        "trial_id"
    ]

    moved = _trial_config(tmp_path / "b", resources_dir, device="cuda:1")
    assert _written_metadata(moved, guidance_job_result)["trial_id"] == trial_id

    reseeded = _trial_config(tmp_path / "c", resources_dir, seed=18)
    assert _written_metadata(reseeded, guidance_job_result)["trial_id"] != trial_id

    other_map = _trial_config(tmp_path / "d", resources_dir)
    Path(str(other_map.density)).write_bytes(b"another density map")
    assert _written_metadata(other_map, guidance_job_result)["trial_id"] != trial_id


def test_write_job_metadata_records_the_msa_files_the_trial_used(
    tmp_path: Path, resources_dir: Path, guidance_job_result: JobResult
):
    """A folder that the MSA manager served is recorded by its files, each with an MD5."""
    msa_folder = tmp_path / "msa_cache" / "0"
    msa_folder.mkdir(parents=True)
    for name in ("pairing.a3m", "non_pairing.a3m"):
        (msa_folder / name).write_text(f">query {name}\nMKV\n")
    args = _trial_config(tmp_path, resources_dir)

    metadata = _written_metadata(args, guidance_job_result, served_msa_paths=[msa_folder])

    msa_inputs = [entry for entry in metadata["inputs"] if entry["role"] == "msa"]
    assert [Path(entry["path"]).name for entry in msa_inputs] == ["non_pairing.a3m", "pairing.a3m"]
    assert all(entry["md5"] == file_md5(entry["path"]) for entry in msa_inputs)


def test_write_job_metadata_records_the_refined_cif_of_a_successful_trial_only(
    tmp_path: Path, resources_dir: Path, guidance_job_result: JobResult
):
    """A successful trial lists refined.cif with its ensemble members; a failed trial lists none."""
    args = _trial_config(tmp_path, resources_dir)
    ensemble = AtomArrayStack(2, 3)
    for name, values in build_test_atom_array(n_atoms=3)._annot.items():
        ensemble.set_annotation(name, values)
    refined_cif = Path(args.output_dir) / "refined.cif"
    refined_cif.parent.mkdir(parents=True)
    cif_file = CIFFile()
    set_structure(cif_file, ensemble)
    cif_file.write(refined_cif)

    metadata = _written_metadata(args, guidance_job_result)
    assert metadata["outputs"] == [
        {"path": "refined.cif", "md5": file_md5(refined_cif), "ensemble_members": [1, 2]}
    ]

    failed = dataclasses.replace(guidance_job_result, status="failed", exit_code=1)
    assert _written_metadata(args, failed)["outputs"] == []


def test_run_guidance_picks_and_records_a_seed_when_none_is_given(
    tmp_path: Path, resources_dir: Path
):
    """A trial without a seed records the one it picked, and a given seed is kept."""
    unseeded = _trial_config(tmp_path / "a", resources_dir, seed=None)
    unseeded.structure = tmp_path / "missing.cif"  # the trial fails before it needs a model
    unseeded.ensemble_size = 2  # ty:ignore[unresolved-attribute]
    guidance_script_utils.run_guidance(unseeded, model_wrapper=None, device=torch.device("cpu"))
    metadata = json.loads((Path(unseeded.output_dir) / "job_metadata.json").read_text())
    assert metadata["status"] == "failed"
    assert isinstance(metadata["seed"], int)

    seeded = _trial_config(tmp_path / "b", resources_dir)
    seeded.structure = tmp_path / "missing.cif"
    seeded.ensemble_size = 2  # ty:ignore[unresolved-attribute]
    guidance_script_utils.run_guidance(seeded, model_wrapper=None, device=torch.device("cpu"))
    metadata = json.loads((Path(seeded.output_dir) / "job_metadata.json").read_text())
    assert metadata["seed"] == 17


def test_trial_id_follows_the_config_beside_a_bioemu2_checkpoint(
    tmp_path: Path, resources_dir: Path, guidance_job_result: JobResult
):
    """BioEmu2 reads config.yaml beside its checkpoint, so a changed config is another trial."""
    checkpoint = tmp_path / "bioemu2" / "checkpoint.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"weights")
    config = checkpoint.with_name("config.yaml")
    config.write_text("sigma_max: 80\n")
    args = _trial_config(tmp_path, resources_dir, model_name="bioemu2")
    args.model_checkpoint = str(checkpoint)  # ty:ignore[unresolved-attribute]

    metadata = _written_metadata(args, guidance_job_result)
    assert metadata["checkpoint_md5"] == file_md5(checkpoint)
    assert {"role": "model_config", "path": str(config), "md5": file_md5(config)} in metadata[
        "inputs"
    ]

    config.write_text("sigma_max: 160\n")
    assert _written_metadata(args, guidance_job_result)["trial_id"] != metadata["trial_id"]
