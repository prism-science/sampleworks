"""Hashes that record which files and which code a trial or an analysis job used.

A file is recorded by the MD5 of its bytes, so replacing a file gives a new ID but moving a
file doesn't. The code is recorded by the sampleworks version, an MD5 over the source files
that run a trial, and the MD5 of ``pixi.lock``.

``write_job_metadata`` writes these into the ``job_metadata.json`` of a trial, with its
``trial_id``.
"""

import functools
import hashlib
import json
import subprocess
from collections.abc import Sequence
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

from biotite.structure.io.pdbx import CIFFile

import sampleworks
from sampleworks.core.losses.config import LOSS_OPTIONS_KEY
from sampleworks.core.losses.options import path_option_names
from sampleworks.core.losses.registry import get_loss_spec
from sampleworks.eval.occupancy_utils import rcsb_id_from_protein_name
from sampleworks.utils.guidance_script_arguments import (
    _CHECKPOINT_SIDECARS,
    _remap_container_path,
    GuidanceConfig,
    JobResult,
)


# Files and folders under the repository root that may change between trials and affect the
# results.
TRIAL_SOURCE_PATHS = (
    "src",
    "run_grid_search.py",
    "scripts/run_guidance_pipeline.py",
    "pyproject.toml",
)
# Keys of job_metadata.json that hold the path of a file. The file is recorded by its MD5
# under ``inputs`` or ``checkpoint_md5``, and its path is not part of the trial's settings.
TRIAL_FILE_PATH_KEYS = frozenset(
    {
        "structure",
        "density",
        "deposit_cif",
        "msa_path",
        "model_checkpoint",
        "protpardelle_config_path",
    }
)


def hash_id(*described: object) -> str:
    """Return a row ID: the MD5 of the JSON text of the things that the row describes."""
    return hashlib.md5(json.dumps(described, sort_keys=True).encode()).hexdigest()


@functools.cache
def _md5_of_unchanged_file(path: Path, size: int, modified_ns: int) -> str:
    """Hash a file; the size and modification time trigger a rehash."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def file_md5(path: Path | str) -> str:
    """Return the MD5 of a file's bytes, which is the file's ``file_id`` in an export.

    A checkpoint or a reference map is large and is used by many trials, so each file is
    read once per process unless it changes on disk.

    Parameters
    ----------
    path
        File to hash.

    Returns
    -------
    str
        Hexadecimal MD5 digest.
    """
    path = Path(path)
    status = path.stat()
    return _md5_of_unchanged_file(path, status.st_size, status.st_mtime_ns)


def _repository_root() -> Path | None:
    """Return the sampleworks source tree, or ``None`` when sampleworks is run outside the root."""
    root = Path(sampleworks.__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").is_file() else None


@functools.cache
def source_md5() -> str:
    """Return one MD5 over the source files that run a trial.

    The files are ``TRIAL_SOURCE_PATHS`` under the repository root, each hashed with its
    path. The commit cannot stand in for this: our pods run a synced working tree with no
    ``.git`` folder, which can hold uncommitted edits.

    Returns
    -------
    str
        Hexadecimal MD5 digest, or an empty string when sampleworks is run outside the root.
    """
    root = _repository_root()
    if root is None:
        return ""
    files = [
        file
        for path in TRIAL_SOURCE_PATHS
        for file in ([root / path] if (root / path).is_file() else (root / path).rglob("*"))
        if file.is_file() and "__pycache__" not in file.parts
    ]
    return hash_id([[file.relative_to(root).as_posix(), file_md5(file)] for file in sorted(files)])


@functools.cache
def code_record() -> dict[str, str]:
    """Describe the code that is running, for a trial's ``job_metadata.json``.

    Returns
    -------
    dict[str, str]
        ``sampleworks_version``, ``sampleworks_commit``, ``source_md5`` and
        ``pixi_lock_md5``. The commit is empty when there is no ``.git`` folder, and the
        hashes are empty when sampleworks is run outside the root.
    """
    root = _repository_root()
    commit = ""
    if root is not None and (root / ".git").exists():
        git = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
        )
        commit = git.stdout.strip() if git.returncode == 0 else ""
    has_lock = root is not None and (root / "pixi.lock").is_file()
    return {
        "sampleworks_version": package_version("sampleworks"),
        "sampleworks_commit": commit,
        "source_md5": source_md5(),
        "pixi_lock_md5": file_md5(root / "pixi.lock") if root and has_lock else "",
    }


# Keys of job_metadata.json that are left out of trial_id: where and when the trial ran, how
# it went, and the commit, which pods cannot read. A trial copied to another folder keeps its ID.
_KEYS_NOT_IN_TRIAL_ID = frozenset(
    {
        "output_dir",
        "log_path",
        "device",
        "started_at",
        "finished_at",
        "runtime_seconds",
        "status",
        "exit_code",
        "sampleworks_commit",
        "outputs",
    }
)


def _md5_if_exists(path: Path | str | None) -> str | None:
    """Return the MD5 of a file, or ``None`` when the path is unset or is not a file."""
    return file_md5(path) if path and Path(path).is_file() else None


def _msa_files_used(args: GuidanceConfig, served_msa_paths: Sequence[Path]) -> list[Path]:
    """List the multiple sequence alignment (MSA) files that a trial used.

    Parameters
    ----------
    args
        Configuration of the trial. Its ``msa_path`` is a file, a JSON file that maps each
        chain to a file, or that mapping itself.
    served_msa_paths
        Files and folders that the MSA manager fetched or read from its cache for the
        trial. They are used when no ``msa_path`` was given.

    Returns
    -------
    list[Path]
        Every MSA file, sorted. A folder, as Protenix uses per chain, is listed by its files.
    """
    given = getattr(args, "msa_path", None)
    if isinstance(given, (str, Path)) and Path(given).suffix == ".json" and Path(given).exists():
        given = json.loads(Path(given).read_text())
    if isinstance(given, dict):
        paths = [Path(path) for path in given.values()]
    else:
        paths = [Path(given)] if given else list(served_msa_paths)
    files = {
        file
        for path in paths
        for file in (path.iterdir() if path.is_dir() else [path])
        if file.is_file()
    }
    return sorted(files)


def _model_config_files(args: GuidanceConfig) -> list[Path]:
    """List the configuration files that a trial's model reads besides its checkpoint.

    Parameters
    ----------
    args
        Configuration of the trial.

    Returns
    -------
    list[Path]
        The file at ``protpardelle_config_path``, and each file that the model's
        checkpoint needs beside it, such as BioEmu2's ``config.yaml``.
    """
    files = []
    protpardelle_config_path = getattr(args, "protpardelle_config_path", None)
    if protpardelle_config_path:
        files.append(Path(protpardelle_config_path))
    checkpoint = getattr(args, "model_checkpoint", None)
    if checkpoint:
        sidecars = _CHECKPOINT_SIDECARS.get(str(args.model_name), ())
        files += [Path(checkpoint).with_name(name) for name in sidecars]
    return files


def _trial_inputs(args: GuidanceConfig, msa_files: Sequence[Path]) -> list[dict[str, Any]]:
    """Describe the input files of a trial for ``job_metadata.json``.

    Parameters
    ----------
    args
        Configuration of the trial.
    msa_files
        MSA files that the trial used.

    Returns
    -------
    list[dict[str, Any]]
        One entry per file with its ``role``, its ``path`` on the host and its ``md5``,
        which is ``None`` for a file that does not exist. The role is ``structure``,
        ``density``, ``msa``, ``model_config`` or ``deposit``. A trial guided by more than
        one experimental data file has the name of each file's loss as the role in place
        of ``density``.
    """
    loss_config = args.resolved_loss_config()
    loss_mapping = loss_config.to_mapping()
    data_files = [
        (entry.loss.value, str(options[name]))
        for entry in loss_config.entries
        for options in [loss_mapping[entry.loss.value].get(LOSS_OPTIONS_KEY) or {}]
        for name in path_option_names(get_loss_spec(entry.loss).options_cls)
        if options.get(name) is not None
    ]
    files = [("structure", str(args.structure))]
    files += [("density" if len(data_files) == 1 else loss, path) for loss, path in data_files]
    files += [("msa", str(path)) for path in msa_files]
    files += [("model_config", str(path)) for path in _model_config_files(args)]
    if args.deposit_cif is not None:
        files.append(("deposit", str(args.deposit_cif)))
    return [
        {"role": role, "path": _remap_container_path(path), "md5": _md5_if_exists(path)}
        for role, path in files
    ]


def _trial_outputs(output_dir: Path) -> list[dict[str, Any]]:
    """Describe the refined CIF of a trial for ``job_metadata.json``.

    Parameters
    ----------
    output_dir
        Output folder of the trial.

    Returns
    -------
    list[dict[str, Any]]
        One entry for ``refined.cif`` with its ``path`` relative to the output folder, its
        ``md5`` and ``ensemble_members``, the model numbers of the ensemble members in
        the file. Empty when the trial wrote no refined CIF.
    """
    refined_cif = output_dir / "refined.cif"
    if not refined_cif.is_file():
        return []
    model_numbers = CIFFile.read(refined_cif).block["atom_site"]["pdbx_PDB_model_num"]
    ensemble_members = sorted(set(model_numbers.as_array(int).tolist()))
    return [
        {
            "path": refined_cif.name,
            "md5": file_md5(refined_cif),
            "ensemble_members": ensemble_members,
        }
    ]


def _trial_id(metadata: dict[str, Any], args: GuidanceConfig) -> str:
    """Hash what a trial is: its settings, its seed, its input files and the code that ran it.

    Parameters
    ----------
    metadata
        Contents of the trial's ``job_metadata.json``.
    args
        Configuration of the trial.

    Returns
    -------
    str
        The trial's ID. Files count by their MD5 and not by their path, and the keys in
        ``_KEYS_NOT_IN_TRIAL_ID`` are left out.
    """
    described = {
        key: value
        for key, value in metadata.items()
        if key not in _KEYS_NOT_IN_TRIAL_ID | TRIAL_FILE_PATH_KEYS
    }
    described["inputs"] = sorted(
        [entry["role"], entry["md5"] or ""] for entry in metadata["inputs"]
    )
    described["loss_config"] = args.resolved_loss_config().remapped_paths(
        lambda path: _md5_if_exists(path) or ""
    )
    return hash_id(described)


def write_job_metadata(
    output_dir: str | Path,
    args: GuidanceConfig,
    job_result: JobResult,
    served_msa_paths: Sequence[Path] = (),
) -> None:
    """Write ``job_metadata.json`` merging GuidanceConfig and JobResult fields.

    The file also records the code that ran the trial (``sampleworks_version``,
    ``sampleworks_commit``, ``source_md5``, ``pixi_lock_md5``), the trial's input files
    with their MD5s (``inputs``), ``checkpoint_md5``, the refined CIF of a successful
    trial (``outputs``) and ``trial_id``.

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
    served_msa_paths : Sequence[Path]
        MSA files and folders that the MSA manager fetched or read from its cache for
        the trial.

    Notes
    -----
    ``args.protein`` is the grid-search protein name, which may carry occupancy tokens
    (``3T94_1.0occA``). ``protein`` records the RCSB id parsed from it, so evaluation can match
    protein configurations keyed by id, and ``protein_name`` keeps the full name. Names that
    are not an RCSB id plus occupancy tokens are recorded unchanged in both keys.

    ``altloc_occupancies`` is recorded from ``args.altloc_occupancies``, as a JSON object or
    ``null`` when not given, and never parsed from the protein name.
    """
    metadata = args.as_dict()
    metadata.update(job_result.as_dict())
    # as_dict() writes the occupancies as a string for the CIF.
    # Evaluation reads them as a JSON object.
    metadata["altloc_occupancies"] = args.altloc_occupancies
    protein_name = str(args.protein)
    metadata["protein"] = rcsb_id_from_protein_name(protein_name) or protein_name
    metadata["protein_name"] = protein_name
    output_dir = Path(output_dir)
    metadata.update(code_record())
    metadata["inputs"] = _trial_inputs(args, _msa_files_used(args, served_msa_paths))
    metadata["checkpoint_md5"] = _md5_if_exists(getattr(args, "model_checkpoint", None))
    metadata["outputs"] = _trial_outputs(output_dir) if job_result.status == "success" else []
    metadata["trial_id"] = _trial_id(metadata, args)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "job_metadata.json", "w") as fp:
        json.dump(metadata, fp)
