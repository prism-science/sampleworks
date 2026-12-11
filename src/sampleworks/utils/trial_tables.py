"""Build the trial tables of a grid search for storage in ``results.json``.

``results.json`` is in the grid search's output folder. It holds the options
of the grid search under ``config``, a ``summary``, and four tables that the evaluation
jobs read: ``trials`` (one entry per ``job_metadata.json``), ``trial_inputs``,
``trial_outputs`` and ``files``. Each worker adds a trial when the trial finishes, so a
grid search that stops partway still has a ``results.json`` for the trials that ran.
"""

import fcntl
import json
import os
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

from sampleworks.utils.tracking import hash_id, TRIAL_FILE_PATH_KEYS


# Keys of job_metadata.json that are not a column of ``trials``. The files go to
# ``trial_inputs``, ``trial_outputs`` and ``files``, and the generation occupancies of a
# synthetic map belong to the reference, not to the trial.
_KEYS_NOT_IN_TRIALS = TRIAL_FILE_PATH_KEYS | {
    "inputs",
    "outputs",
    "checkpoint_md5",
    "altloc_occupancies",
}


def _trial_row(metadata: Mapping[str, Any], trial_folder: str) -> dict[str, Any]:
    """Turn one ``job_metadata.json`` into a row of ``trials``.

    ``trial_rows`` uses this for the ``trials`` table and builds the other three tables
    from the file lists of the same ``job_metadata.json``.

    Parameters
    ----------
    metadata
        ``job_metadata.json`` contents for this trial.
    trial_folder
        Output folder of the trial, relative to ``results.json``.

    Returns
    -------
    dict[str, Any]
        The settings and the outcome of the trial, where:

        - we do not write out keys with missing values
        - ``loss_config`` is a nested object
        - ``checkpoint_file_id`` is the MD5 of the checkpoint
        - ``output_dir`` and ``log_path`` are relative to ``results.json`` (when ``log_path``
          is written in ``output_dir``)
    """
    trial = {
        key: value
        for key, value in metadata.items()
        if key not in _KEYS_NOT_IN_TRIALS and value is not None
    }
    if isinstance(trial.get("loss_config"), str):
        trial["loss_config"] = json.loads(trial["loss_config"])
    if metadata.get("checkpoint_md5"):
        trial["checkpoint_file_id"] = metadata["checkpoint_md5"]
    recorded_output_dir = PurePosixPath(metadata["output_dir"])
    for key in ("output_dir", "log_path"):
        path = PurePosixPath(trial.get(key, ""))
        if path.is_relative_to(recorded_output_dir):
            trial[key] = (trial_folder / path.relative_to(recorded_output_dir)).as_posix()
    return trial


def trial_rows(metadata: Mapping[str, Any], trial_folder: str) -> dict[str, list[dict[str, Any]]]:
    """Create trial table rows from a ``job_metadata.json``.

    One trial adds rows to four tables. ``_trial_row`` builds its row of ``trials``, and
    this function adds the rows that list its files.

    Parameters
    ----------
    metadata
        ``job_metadata.json`` contents for this trial.
    trial_folder
        Output folder of the trial, relative to ``results.json``.

    Returns
    -------
    dict[str, list[dict[str, Any]]]
        Rows of ``trials``, ``trial_inputs``, ``trial_outputs`` and ``files``. Files
        that don't exist (no MD5) are not added. The path of an output file is relative to
        ``results.json``, and the path of an input file or a checkpoint is the path that it
        was read from.
    """
    trial_id = metadata["trial_id"]
    inputs = [entry for entry in metadata.get("inputs", ()) if entry["md5"]]
    outputs = metadata.get("outputs", ())
    files = {}
    if metadata.get("checkpoint_md5"):
        files[metadata["checkpoint_md5"]] = metadata["model_checkpoint"]
    files |= {entry["md5"]: entry["path"] for entry in inputs}
    files |= {entry["md5"]: f"{trial_folder}/{entry['path']}" for entry in outputs}
    return {
        "trials": [_trial_row(metadata, trial_folder)],
        "trial_inputs": [
            {"trial_id": trial_id, "file_id": entry["md5"], "role": entry["role"]}
            for entry in inputs
        ],
        "trial_outputs": [
            {
                "output_id": hash_id(trial_id, entry["path"]),
                "trial_id": trial_id,
                "ensemble_members": entry["ensemble_members"],
                "file_id": entry["md5"],
            }
            for entry in outputs
        ],
        "files": [{"file_id": file_id, "path": path} for file_id, path in files.items()],
    }


def _summary(trials: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count the trials of a grid search, and how many succeeded and failed."""
    statuses = [trial.get("status") for trial in trials]
    return {
        "total": len(statuses),
        "successful": statuses.count("success"),
        "failed": statuses.count("failed"),
    }


def _replace_trial(results: dict[str, Any], new_rows: Mapping[str, list[dict[str, Any]]]) -> None:
    """Put the rows of one trial into the tables of ``results.json``.

    The rows replace those of an earlier trial with the same ``trial_id`` or the same
    output folder. A folder holds one trial, and a trial that is run again without a seed
    gets a new ``trial_id``, so the folder is what marks it as a rerun.

    Parameters
    ----------
    results
        Contents of ``results.json``. Side effect: its tables and ``summary`` are updated.
    new_rows
        Rows of the trial, from ``trial_rows``.
    """
    (trial,) = new_rows["trials"]
    replaced_trial_ids = {trial["trial_id"]} | {
        earlier["trial_id"]
        for earlier in results.get("trials", [])
        if earlier.get("output_dir") == trial["output_dir"]
    }
    for table in ("trials", "trial_inputs", "trial_outputs"):
        kept = [row for row in results.get(table, []) if row["trial_id"] not in replaced_trial_ids]
        results[table] = kept + new_rows[table]
    files = {row["file_id"]: row for row in [*results.get("files", []), *new_rows["files"]]}
    results["files"] = list(files.values())
    results["summary"] = results.get("summary", {}) | _summary(results["trials"])


@contextmanager
def _locked_results(results_path: Path) -> Generator[dict[str, Any]]:
    """Read ``results.json`` under a lock, and replace the file when the block ends.

    Several workers, and several grid searches pointed at one folder, update the same file.
    The lock makes each update see the others, and the file is replaced in one step so that
    a reader never finds it half written.

    Parameters
    ----------
    results_path
        The ``results.json`` file. It does not have to exist.

    Yields
    ------
    dict[str, Any]
        Contents of the file, or an empty dictionary. Changes made to it are written back.
    """
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path.with_name(results_path.name + ".lock"), "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)  # released when the lock file is closed
        results = json.loads(results_path.read_text()) if results_path.exists() else {}
        yield results
        temporary_path = results_path.with_name(results_path.name + ".tmp")
        temporary_path.write_text(json.dumps(results, indent=2))
        os.replace(temporary_path, results_path)


def add_trial(results_path: Path, trial_dir: Path) -> None:
    """Add a finished trial to ``results.json``, in place of an earlier run of the trial.

    Parameters
    ----------
    results_path
        The ``results.json`` file of the grid search. It is created if it does not exist.
    trial_dir
        Output folder of the trial, which holds its ``job_metadata.json``.
    """
    metadata = json.loads((trial_dir / "job_metadata.json").read_text())
    trial_folder = Path(os.path.relpath(trial_dir, results_path.parent)).as_posix()
    new_rows = trial_rows(metadata, trial_folder)
    with _locked_results(results_path) as results:
        _replace_trial(results, new_rows)


def write_config(results_path: Path, config: Mapping[str, Any]) -> None:
    """Record the options of a grid search in ``results.json``, keeping its trials.

    Parameters
    ----------
    results_path
        The ``results.json`` file of the grid search. It is created if it does not exist.
    config
        Options that the grid search was run with.
    """
    with _locked_results(results_path) as results:
        results["config"] = dict(config)


def write_total_runtime(results_path: Path, total_runtime_seconds: float) -> None:
    """Record how long the latest ``run_grid_search`` call took in ``results.json``.

    Parameters
    ----------
    results_path
        The ``results.json`` file of the grid search.
    total_runtime_seconds
        Wall-clock time of the call, in seconds.
    """
    with _locked_results(results_path) as results:
        summary = results.setdefault("summary", {})
        summary["total_runtime_seconds"] = round(total_runtime_seconds, 2)
