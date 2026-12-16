import argparse
import pickle
from pathlib import Path

from sampleworks.utils.guidance_script_utils import run_guidance_job_queue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--job-queue-path",
        type=str,
        required=True,
        help="Path to the job queue pickle file, which should contain a list of "
        "GuidanceConfig objects to run",
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=None,
        help=(
            "results.json output from the grid search. "
            "Each trial/run is added to it when it finishes"
        ),
    )
    args = parser.parse_args()
    results = run_guidance_job_queue(args.job_queue_path, args.results_path)
    with open(args.job_queue_path.replace(".pkl", ".results.pkl"), "wb") as f:
        pickle.dump(results, f)
