import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import joblib
from loguru import logger
from sampleworks.eval.eval_dataclasses import Trial
from sampleworks.eval.export_utils import MetricStatus, MetricTable, write_export
from sampleworks.eval.grid_search_eval_utils import (
    load_trial_tables,
    parse_eval_args,
    results_json_paths,
    setup_evaluation_parameters,
)


# TODO make more general: https://github.com/prism-science/sampleworks/issues/93
def main(args: argparse.Namespace) -> None:
    """
    Run tortoize on the refined CIF of every trial and write the z-scores as an export.

    Parameters
    ----------
     args : argparse.Namespace
         Parsed CLI arguments from sampleworks.eval.grid_search_eval_utils.parse_eval_args().
    """

    # check that tortoize is installed and available, bail early if not.
    try:
        subprocess.call("tortoize", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        raise RuntimeError("tortoize is not available, make sure you have installed it.") from None
    # The dropped variable is a list of ProteinConfigs, not used yet in this script
    all_trials, _ = setup_evaluation_parameters(args)

    # Now loop over trials with joblib and get back the rows of each trial
    tortoize_results = joblib.Parallel(n_jobs=args.n_jobs)(
        joblib.delayed(get_stats_for_single_trial)(trial) for trial in all_trials
    )

    residue_table = MetricTable(
        name="tortoize_residues",
        version=1,
        ids=("output_id", "ensemble_member", "asymID", "compID", "seqID"),
        values={
            "strandID": "string",
            "insCode": "string",
            "ss_type": "string",
            "ramachandran_z_score": "float64",
            "torsion_z_score": "float64",
        },
        rows=[row for residue_rows, _ in tortoize_results for row in residue_rows],
    )
    protein_table = MetricTable(
        name="tortoize_protein_stats",
        version=1,
        ids=("output_id", "ensemble_member"),
        values={
            "ramachandran_z_score": "float64",
            "ramachandran_jackknife_sd": "float64",
            "torsion_z_score": "float64",
            "torsion_jackknife_sd": "float64",
        },
        rows=[row for _, protein_rows in tortoize_results for row in protein_rows],
    )
    write_export(
        args.output_dir,
        load_trial_tables(results_json_paths(args)),
        job="tortoize",
        version=1,
        settings={},
        metrics=[residue_table, protein_table],
        strict=args.strict,
    )


def z_score_row(ids: dict[str, Any], values: dict[str, Any], scored: str) -> dict[str, Any]:
    """
    Build the row of one residue or one ensemble member from the values tortoize reported.

    Parameters
    ----------
    ids : dict[str, Any]
        The ID columns of the row.
    values : dict[str, Any]
        The value columns of the row. A value that tortoize did not report is None.
    scored : str
        What the row is about, "residue" or "ensemble member", for the reason of the row.

    Returns
    -------
    dict[str, Any]
        A ``success`` row if tortoize reported the Ramachandran or the torsion z-score, and
        an ``undefined`` row if it reported neither.
    """
    if values["ramachandran_z_score"] is None and values["torsion_z_score"] is None:
        reason = f"tortoize reported no z-score for this {scored}"
        return ids | {"status": MetricStatus.UNDEFINED, "reason": reason}
    return ids | {"status": MetricStatus.SUCCESS} | values


def flatten_residues(model_data: dict[str, Any], ids: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Flattens the tortoize JSON of one model into one row per residue.
    See test/1cbs.json for an example of the tortoize output JSON

    Parameters
    ----------
    model_data : dict[str, Any]
        The entry of one model in the JSON output from the tortoize command.
    ids : dict[str, Any]
        The ``output_id`` and ``ensemble_member`` of the rows.

    Returns
    -------
    list[dict[str, Any]]
        One row per residue, with the residue as tortoize reports it (``asymID``, ``compID``,
        ``seqID``), its author chain and insertion code (``strandID``, ``insCode``), its
        secondary structure (``ss_type``), ``ramachandran_z_score`` and ``torsion_z_score``.
    """
    rows = []
    for residue in model_data.get("residues", []):
        residue_ids = ids | {
            column: residue.get(column) for column in ("asymID", "compID", "seqID")
        }
        ramachandran = residue.get("ramachandran", {})
        torsion = residue.get("torsion", {})
        values = {
            "strandID": residue.get("pdb", {}).get("strandID"),
            "insCode": residue.get("pdb", {}).get("insCode"),
            "ss_type": ramachandran.get("ss-type") or torsion.get("ss-type"),
            "ramachandran_z_score": ramachandran.get("z-score"),
            "torsion_z_score": torsion.get("z-score"),
        }
        rows.append(z_score_row(residue_ids, values, "residue"))
    return rows


def get_protein_level_z_scores(model_data: dict[str, Any], ids: dict[str, Any]) -> dict[str, Any]:
    """
    Extracts protein-level z-scores for torsion and Ramachandran angles from the tortoize
    JSON of one model.
    See test/1cbs.json for an example of the tortoize output JSON

    Parameters
    ----------
    model_data : dict[str, Any]
        The entry of one model in the JSON output from the tortoize command.
    ids : dict[str, Any]
        The ``output_id`` and ``ensemble_member`` of the row.

    Returns
    -------
    dict[str, Any]
        Row with ramachandran_z_score, torsion_z_score, ramachandran_jackknife_sd and
        torsion_jackknife_sd.
    """
    values = {
        "ramachandran_z_score": model_data.get("ramachandran-z"),
        "ramachandran_jackknife_sd": model_data.get("ramachandran-jackknife-sd"),
        "torsion_z_score": model_data.get("torsion-z"),
        "torsion_jackknife_sd": model_data.get("torsion-jackknife-sd"),
    }
    return z_score_row(ids, values, "ensemble member")


def run_tortoize(path: Path) -> dict[str, Any]:
    """
    Run tortoize on a single CIF file.

    Parameters
    ----------
    path : Path
        Path to a CIF file to process.

    Returns
    -------
    dict[str, Any]
        The tortoize JSON of each model in the file, by model number.

    Raises
    ------
    subprocess.CalledProcessError, json.JSONDecodeError, OSError
        If tortoize fails or its output cannot be read.
    """
    output = subprocess.check_output(["tortoize", str(path)], stderr=subprocess.PIPE)
    return json.loads(output).get("model", {})


def get_stats_for_single_trial(trial: Trial) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Run tortoize on the refined CIF of one trial and extract residue/protein-level stats.

    Parameters
    ----------
    trial : Trial
        The trial to process.

    Returns
    -------
    tuple[list[dict[str, Any]], list[dict[str, Any]]]
        (residue_rows, protein_rows). An ensemble member that tortoize gave no result for
        has one ``error`` row in each, and its residue row names no residue.
    """
    logger.info(f"Processing {trial.refined_cif_path}")
    failure = None
    models = {}
    try:
        models = run_tortoize(trial.refined_cif_path)
    except (subprocess.CalledProcessError, json.JSONDecodeError, OSError) as e:
        logger.error(f"Failed to process {trial.refined_cif_path}: {e}")
        # tortoize explains a failure on stderr
        stderr = e.stderr.decode().strip() if isinstance(e, subprocess.CalledProcessError) else ""
        failure = stderr or str(e)

    residue_rows, protein_rows = [], []
    for ensemble_member in trial.ensemble_members:
        ids = {"output_id": trial.output_id, "ensemble_member": ensemble_member}
        # tortoize names a model by its number in the CIF file
        model_data = models.get(str(ensemble_member))
        if model_data is None:
            reason = failure or "tortoize reported no result for this ensemble member"
            error_row = ids | {"status": MetricStatus.ERROR, "reason": reason}
            residue_rows.append(error_row)
            protein_rows.append(error_row)
            continue
        residue_rows += flatten_residues(model_data, ids)
        protein_rows.append(get_protein_level_z_scores(model_data, ids))
    return residue_rows, protein_rows


if __name__ == "__main__":
    argparse_description = "Run tortoize on the refined CIF of each trial in --results-json."
    eval_args = parse_eval_args(description=argparse_description)
    main(eval_args)
