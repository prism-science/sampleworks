---
name: add-a-metric
description: Add an evaluation metric to sampleworks under the evaluation data contract. Use when writing a new eval script, adding a metric table to an existing script, or changing the IDs or value columns of a metric table.
---

# Add an evaluation metric

A metric is added in one *sampleworks* PR. The PR changes the contract document, the script,
the presets and the conformance test. Read `scripts/eval/DATA_CONTRACT.md` before you start.
The steps below use its terms (export, trial, refined CIF, ensemble member, selection,
reference, evaluation).

Follow the five steps in order.

## 1. Ask what one row of the metric is

Ask the user, and do not guess:

- **Which IDs identify a row.** The existing IDs are `output_id`, `selection_id`, `altloc_id`,
  `reference_id` and `evaluation_id`. `write_export` adds `evaluation_id`, so the script
  never sets it.
- **What a row is measured on.** A row is about a refined CIF, about one ensemble member, or
  about something inside an ensemble member (a residue, an atom). A row about one ensemble
  member has `ensemble_member` next to `output_id`.
- **What the value columns are.** For each one: its name, its type (`string`, `int64`,
  `float64`, `bool`, JSON list or JSON dictionary) and its unit.
- **When a measurement has no value.** Decide which cases are `error` (the script raised an
  error), `undefined` (the metric doesn't exist for this input) and `skipped` (a required
  input was missing).
- **What the script needs to run.** A script that needs an outside executable, as tortoize
  and phenix.clashscore do, goes into a different preset (step 4).

Naming: keep the name the eval code already uses. Choose a new name only where *sampleworks*
has two names for one thing, one name for two things, or no name at all.

Find the row of Table 1 in `DATA_CONTRACT.md` that matches. If one matches, the metric
follows the same pattern as the tables in that row, and their scripts are the examples to
copy.

## 2. Check that the existing IDs and plain columns identify a row

Most metrics need no new ID. Their primary key can be built from the IDs that exist plus
plain columns in the metric's own table:

- A residue or atom inside an ensemble member is plain columns, as in `tortoize_residues`
  and the outlier tables.
- An ensemble member is `ensemble_member` next to `output_id`.
- A metric that compares two outputs (guided against unguided, say) has two `output_id`
  columns.
- A new kind of reference (an NMR ensemble, an MD trajectory) is a new row in `references`.
- A value per diffusion step is a `step` column.
- A new trial setting is a new `trials` column.

A new ID is needed only when all three of these are true:

1. One row is about a kind of thing that no shared table describes. It is not a trial, a
   trial's output, a selection, an altloc, a reference, an evaluation or a file.
2. That thing has properties of its own, which would otherwise repeat on every metric row.
3. More than one metric table will point to it.

**If the metric needs a new ID, stop.** Do not invent an ID or a shared table. Tell the user
which of the three conditions the metric meets, and point them to
[when a metric needs a new ID](https://rfcs.sampleworks.dev/rfc/0001#when-a-metric-needs-a-new-id).
A new ID means a new shared table, a higher contract version, a change to `write_export`,
and the team's agreement before the PR merges.

## 3. Add the table to the contract document and write the script

### The contract document

Add the table to `scripts/eval/DATA_CONTRACT.md` in three places:

1. **Table 1**: add the table name to the row with its IDs, or add a row.
2. **What each job writes**: one row with the table, the job and the value columns. Give
   the unit of each value.
3. **Column types**: one row per column, in the order `evaluation_id`, the IDs, `status`,
   `reason`, the value columns. The conformance test compares the written columns to these
   rows.

Then add a section for the script to `scripts/eval/EVALUATION.md`, in the style of the
other sections there.

### The script

The script goes in `scripts/eval/`. It returns one row for every measurement it was asked
for, including the ones that fail, and hands the rows to `write_export`. Reuse the helpers
that the other scripts use before you write a new one.

This skeleton writes one row per ensemble member:

```python
import argparse
from typing import Any

import joblib
from sampleworks.eval.eval_dataclasses import Trial
from sampleworks.eval.export_utils import MetricStatus, MetricTable, write_export
from sampleworks.eval.grid_search_eval_utils import (
    load_trial_tables,
    parse_eval_args,
    results_json_paths,
    setup_evaluation_parameters,
)


def process_one_trial(trial: Trial) -> list[dict[str, Any]]:
    """Measure <metric> on the refined CIF of one trial.

    Parameters
    ----------
    trial : Trial
        The trial to process.

    Returns
    -------
    list[dict[str, Any]]
        One ``<table>`` row per ensemble member.
    """
    rows = []
    for ensemble_member in trial.ensemble_members:
        row: dict[str, Any] = {"output_id": trial.output_id, "ensemble_member": ensemble_member}
        try:
            value = ...  # measure the ensemble member in trial.refined_cif_path
        except (OSError, ValueError) as e:
            rows.append({**row, "status": MetricStatus.ERROR, "reason": str(e)})
            continue
        if value is None:
            reason = "<why the metric doesn't exist for this ensemble member>"
            rows.append({**row, "status": MetricStatus.UNDEFINED, "reason": reason})
        else:
            rows.append({**row, "status": MetricStatus.SUCCESS, "<value>": value})
    return rows


def main(args: argparse.Namespace) -> None:
    """Measure <metric> on the refined CIF of every trial and write the rows as an export.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments from ``parse_eval_args``.
    """
    all_trials, _ = setup_evaluation_parameters(args)
    rows_of_each_trial = joblib.Parallel(n_jobs=args.n_jobs)(
        joblib.delayed(process_one_trial)(trial) for trial in all_trials
    )
    write_export(
        args.output_dir,
        load_trial_tables(results_json_paths(args)),
        job="<job>",
        version=1,
        settings={},
        metrics=[
            MetricTable(
                name="<table>",
                version=1,
                ids=("output_id", "ensemble_member"),
                values={"<value>": "float64"},
                rows=[row for rows in rows_of_each_trial for row in rows],
            )
        ],
        strict=args.strict,
    )


if __name__ == "__main__":
    main(parse_eval_args("Measure <metric> on the refined CIF of each trial in --results-json."))
```

Rules that the skeleton follows:

- A row that isn't `success` has a `reason` and no values.
- An ID can be empty only in a row that isn't `success`, when the thing it points to doesn't
  exist.
- Catch the errors that the measurement can raise, and no others. A bug should stop the
  job.
- `settings` holds every option that changes the values, such as a tolerance. Add the
  option to `parse_eval_args`.
- `version` is the version of the script. Raise it when the script computes its values
  differently.

A metric scored against a reference starts from the loaders in
`src/sampleworks/eval/loaders.py`. `load_evaluation_trials` finds the reference and the
selections of each trial, and `load_evaluation_selections` loads the reference conformers of
each selection. Both return the measurements they could not set up, and the script writes
one `skipped` row for each. Pass the `selections` and `references` they return to
`write_export`. `scripts/eval/rmsd_evaluation_script.py` is the shortest example.

## 4. Add the job to the presets

Add a `[[jobs]]` entry to the right preset in `analyses/`:

- `analyze_grid_search.toml` if the job runs in the analysis environment alone.
- `external_tools.toml` if it needs an outside executable.

```toml
[[jobs]]
name = "<job>"
env = "analysis"
gpus = "none"
script = "scripts/eval/<script>.py"
output_subdir = "analysis/<job>"
```

`all.toml` repeats the job entries of those two presets instead of referring to them, so
add the same entry there as well. `name` is the `job` passed to `write_export`.

## 5. Add the metric to the conformance test

`tests/eval/test_export_conformance.py` runs each eval script on a small fixture in strict
mode and checks the tables it writes against the documented columns.

1. Add the script and its metric tables to `PORTED_SCRIPTS`.
2. If the job uses no reference, add the script to `SCRIPTS_WITHOUT_REFERENCES`.
3. The test runs every script on the `rscc_fixture_factory` fixture. Extend the test only if
   the script needs an input that the fixture doesn't have.

Then add user-story tests for the script in `tests/eval/`: run `main` on the fixture, read
the export back with `read_table` from `tests/eval/export_reading.py`, and check the values
and at least one row that isn't `success`. Use no mocks.

Check that the export can be read back:

```bash
pixi run -e analysis-dev pytest tests/eval/test_export_conformance.py tests/eval/test_<script>.py
pixi run -e boltz-dev prek run -a
```
