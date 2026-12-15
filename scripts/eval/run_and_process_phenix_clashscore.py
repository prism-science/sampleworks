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
    Run phenix.clashscore on the refined CIF of every trial and write the clashscores as
    an export.

    Parameters
    ----------
     args : argparse.Namespace
         Parsed CLI arguments from sampleworks.eval.grid_search_eval_utils.parse_eval_args().
    """
    # check that phenix is installed and available, bail early if not.
    try:
        subprocess.call("phenix.clashscore", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        raise RuntimeError(
            "phenix.clashscore is not available, make sure phenix is installed "
            " and that you have activated it, e.g. `source phenix-dir/phenix_env.sh`"
        )
    # The dropped variable is a list of ProteinConfigs, not used yet in this script
    all_trials, _ = setup_evaluation_parameters(args)

    # Now loop over trials with joblib and get back the rows of each trial
    clashscore_rows = joblib.Parallel(n_jobs=args.n_jobs)(
        joblib.delayed(process_one_trial)(trial) for trial in all_trials
    )
    clashscore_table = MetricTable(
        name="clashscore",
        version=1,
        ids=("output_id", "ensemble_member"),
        values={"clashscore": "float64", "num_clashes": "int64"},
        rows=[row for trial_rows in clashscore_rows for row in trial_rows],
    )
    write_export(
        args.output_dir,
        load_trial_tables(results_json_paths(args)),
        job="phenix_clashscore",
        version=1,
        settings={},
        metrics=[clashscore_table],
        strict=args.strict,
    )


def process_one_trial(trial: Trial) -> list[dict[str, Any]]:
    """
    Run phenix.clashscore on the refined CIF of one trial.

    Parameters
    ----------
    trial : Trial
        The trial to process.

    Returns
    -------
    list[dict[str, Any]]
        One ``clashscore`` row per ensemble member. Every row is an ``error`` row if
        phenix.clashscore fails or its output cannot be read.
    """
    try:
        summary_results = run_clashscore(trial.refined_cif_path)
        return summary_rows(summary_results, trial.output_id, trial.ensemble_members)
    except (RuntimeError, OSError, ValueError) as e:
        logger.error(f"Failed to process {trial.refined_cif_path}: {e}")
        return [
            {
                "output_id": trial.output_id,
                "ensemble_member": ensemble_member,
                "status": MetricStatus.ERROR,
                "reason": str(e),
            }
            for ensemble_member in trial.ensemble_members
        ]


def run_clashscore(refined_cif_path: Path) -> dict[str, dict[str, Any]]:
    """
    Run phenix.clashscore on a single CIF file.

    Side effects: writes ``nonan.cif``, ``clashscore.json`` and ``clashscore.log`` next to
    the CIF file.

    Parameters
    ----------
    refined_cif_path : Path
        Path to a CIF file to process.

    Returns
    -------
    dict[str, dict[str, Any]]
        The "summary_results" of the JSON output, the results of each model by model ID.

    Raises
    ------
    RuntimeError
        If grep or phenix.clashscore fails.
    """
    # make sure there are no nan lines in the CIF file; this is an extra
    # precaution, even though our CIF writers should now avoid writing nans
    file_with_no_nans = refined_cif_path.parent / "nonan.cif"
    json_output = refined_cif_path.parent / "clashscore.json"
    logfile = refined_cif_path.parent / "clashscore.log"
    logger.info(f"Removing nans from {refined_cif_path}")

    with file_with_no_nans.open("w") as fn:
        grep_cmd = ["grep", "-viP", r"\bnan\b", str(refined_cif_path)]
        retcode = subprocess.call(grep_cmd, stdout=fn)
    if retcode != 0:
        raise RuntimeError(f"grep failed with code {retcode}, the command was {' '.join(grep_cmd)}")

    # phenix needs to be installed and on path for this to work. Also, sh won't work with
    # phenix.clashscore because of that pesky period in the name.
    with logfile.open("w") as fn:
        # phenix.clashscore generates a JSON file with both per-model scores,
        # as well as per-model lists of clashes.
        retcode = subprocess.call(
            ["phenix.clashscore", str(file_with_no_nans), "--json-filename", str(json_output)],
            stderr=fn,
        )
    if retcode != 0:
        # phenix explains a failure on stderr
        reason = logfile.read_text().strip() or f"phenix.clashscore failed with code {retcode}"
        raise RuntimeError(reason)
    # For now, we're only collecting model-level summary statistics, but
    # there are lists of specific clashes in each model too.
    return json.loads(json_output.read_text()).get("summary_results", {})


def summary_rows(
    summary_results: dict[str, dict[str, Any]], output_id: str, ensemble_members: tuple[int, ...]
) -> list[dict[str, Any]]:
    """
    Flattens the "summary_results" of the phenix.clashscore JSON into one row per
    ensemble member.

    Parameters
    ----------
    summary_results : dict[str, dict[str, Any]]
        The results of each model by model ID.
    output_id : str
        ID of the refined CIF in the ``trial_outputs`` table.
    ensemble_members : tuple[int, ...]
        Model numbers of the ensemble members in the refined CIF.

    Returns
    -------
    list[dict[str, Any]]
        One ``clashscore`` row per ensemble member.

    Raises
    ------
    ValueError
        If a model ID is not a model number.
    """
    if len(summary_results) == 1 and len(ensemble_members) == 1:
        # phenix gives a file with a single model an empty model id (reasonable)
        results_by_member = dict(zip(ensemble_members, summary_results.values(), strict=True))
    else:
        if not all(model_id.strip().isdigit() for model_id in summary_results):
            raise ValueError(
                f"phenix.clashscore reported the model IDs {list(summary_results)}, which are "
                "not model numbers"
            )
        results_by_member = {int(model_id): r for model_id, r in summary_results.items()}

    rows = []
    for ensemble_member in ensemble_members:
        row: dict[str, Any] = {"output_id": output_id, "ensemble_member": ensemble_member}
        results = results_by_member.get(ensemble_member)
        if results is None:
            reason = "phenix.clashscore reported no result for this ensemble member"
            row |= {"status": MetricStatus.ERROR, "reason": reason}
        elif results.get("clashscore") is None:
            reason = "phenix.clashscore reported no clashscore for this ensemble member"
            row |= {"status": MetricStatus.UNDEFINED, "reason": reason}
        else:
            row |= {
                "status": MetricStatus.SUCCESS,
                "clashscore": results["clashscore"],
                "num_clashes": results.get("num_clashes"),
            }
        rows.append(row)
    return rows


if __name__ == "__main__":
    argparse_description = "Run phenix.clashscore on the refined CIF of each trial in "
    argparse_description += "--results-json."
    eval_args = parse_eval_args(description=argparse_description)
    main(eval_args)
