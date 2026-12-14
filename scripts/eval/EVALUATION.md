# Evaluation of SampleWorks Grid Search Results

An export is the folder one `run_analysis` job writes: `manifest.json` and one table file per
observational unit. The contract for exports is in [DATA_CONTRACT.md](DATA_CONTRACT.md).

# External software requirements
## tortoize
SampleWorks relies on tortoize to compute backbone and sidechain dihedral angle outliers.
`tortoize` is free software from https://github.com/PDB-REDO/tortoize, and it ships in the `analysis`
and `analysis-dev` pixi environments via bioconda, so `pixi run -e analysis` (and the `external_tools`
preset, which runs its jobs in `analysis`) already has it on `PATH`. No manual install is needed.

If you invoke the script from some other environment, install tortoize yourself and make sure it is
on `PATH`: scripts/eval/run_and_process_tortoize.py checks for the `tortoize` executable before
running and raises an error if it is not available.

## phenix
Information about the phenix package can be found at https://phenix-online.org/. Phenix requires a
license which is free to academic users. Others may have to pay a fee. Sampleworks makes use of the
phenix.clashscore command and `run_and_process_phenix_clashscore.py` will check for it before
running, raising an error if it is not available.

# Running the evaluations
## Preparing the output CIF files
Older versions of Sampleworks required running `scripts/patch_output_cif_files.py` on the output
CIF files before evaluation. This is no longer needed. `refined.cif` is now written with the
residue numbering and metadata of the original PDB entry.

## Which trials are evaluated
The evaluation scripts read the results of a `sampleworks` run via `results.json` (see
[GRID_SEARCH.md](../../GRID_SEARCH.md)). They score the recorded `refined.cif` from `results.json` from each trial. Failed trials and trials not in the provided `results.json` are not scored.

## What each trial is scored against
The grid search writes `references.csv` next to `results.json`. It has one row per protein name,
with these columns:
- `protein_name`, the name of the protein provided to the grid search, e.g. `1VME_0.5occA_0.5occB`.
- `protein`, generally the RCSB id.
- `structure`, the reference structure used for comparisons/alignments in each script.
- `experiment_files`, the experimental data files (e.g. a density map or an MTZ file), as a JSON
  list of paths, e.g. `["/data/1vme.ccp4", "/data/1vme.mtz"]`. This is a JSON list even for one file. RSCC
  uses the first density map in the list.
- `resolution`, map resolution in Å.
- `altloc_occupancies`, the occupancies used to generate a synthetic map, as JSON. The grid search
  takes these from the trial's `altloc_occupancies` input (see below).

By default, each row is filled with the structure and the experimental data used to guide the
protein, so you can run the evaluation scripts straight away. To score against a different
structure or different data, copy `references.csv` to a new file, edit the copy, and pass it to the
evaluation scripts with `--references-csv`.

A row is added when the first trial for a given `protein_name` finishes, and is not changed afterwards. If a
later trial with the same `protein_name` is run with different files (e.g. a rerun into the same
output directory with another map), the row is kept and a warning is logged. To evaluate such
trials against their own files, use a new output directory or pass an edited copy.

A reference structure takes one of two forms:
- **Single model with altlocs** (e.g. most structures deposited in the current PDB).
- **Multi-model ensemble** (e.g. from the synthetic_sampleworks preprocessing pipeline), one conformer
  per model, labelled `model_<i>`. All models share one `altloc_id` annotation (enforced by
  `AtomArrayStack`), used as a flag rather than an identifier: blank on the anchor atoms every conformer
  shares, non-blank (e.g. `X`) elsewhere. Only blank vs. non-blank matters. Anchor atoms' coordinates
  may differ slightly (e.g. after per-conformer relaxation) across models.

  How the evaluation scripts use this altloc annotation in multi-model reference structure:
  - LDDT scores each reference conformer (anchors plus the selection) by interatomic distances, so no
    superposition is needed.
  - RMSD superimposes on all common atoms of that conformer, then reports RMSD over the selection.
  - RSCC aligns to the first model, matching the single-model case where only the first altloc is kept.
  - `find_altloc_selections.py` takes contiguous runs of non-blank altloc residues as the altloc spans.
  - `classify_altloc_regions.py` and `find_max_rmsd_subsegment.py` compare every pair of models and
    report pairs as `model_i-model_j` instead of pairs of altloc IDs like `A-B`.

See `build_reference_frames` in `sampleworks/eval/grid_search_eval_utils.py` for more details.

## Running the scripts
Selection strings in the protein configuration CSV are in author numbering, the `auth_asym_id` and
`auth_seq_id` columns. The RSCC, lDDT and RMSD scripts read those columns from both the reference
structure and `refined.cif` and use them for selections and atom pairing, so the two files must
carry the same author numbering; their `label_` columns may differ. An `auth_seq_id` that is not
an integer is an error. A PDB reference has only the author numbering and is read as it is. The
altloc scripts (`find_altloc_selections`, `classify_altloc_regions`, `find_max_rmsd_subsegment`)
and the synthetic data generators read the same columns, so a selection string means the same
residues wherever it is generated or applied.

The evaluation scripts have a common interface defined by the method
`sampleworks.eval.grid_search_eval_utils.parse_eval_args`. The general form of these commands is:

The preferred ACTL entrypoint is `run_analysis`, which reads TOML presets from `analyses/` and uses
the same backend runner as `run_experiments`:

```shell
export GRID_SEARCH_RESULTS_DIR=/home/ubuntu/grid_search_results
export GRID_SEARCH_INPUTS_DIR=/home/ubuntu/grid_search_inputs
export PROTEIN_CONFIGS_CSV=/home/ubuntu/protein_analysis_config.csv

run_analysis --list
run_analysis analyze_grid_search --jobs rscc,lddt,bond_geometry
run_analysis altloc_find
run_analysis altloc_classify
```

The presets use the `results.json` in `GRID_SEARCH_RESULTS_DIR` and in each of its subdirectories
(`run_experiments` writes one subdirectory per grid search). Each job writes its files to
`<results dir>/analysis/<job>`.

For direct script invocation, you can run the following command, which assumes:
- your sampleworks output is stored in `/home/ubuntu/grid_search_results`, with the `results.json`
  and `references.csv` written by the grid search (see GRID_SEARCH.md),
- the selections to evaluate are in `/home/ubuntu/protein_analysis_config.csv`, see the
  `--protein-configs-csv` argument below.

```shell
pixi run -e analysis python scripts/eval/<script> \
--results-json /home/ubuntu/grid_search_results/results.json \
--output-dir /home/ubuntu/grid_search_results/analysis/<job> \
--protein-configs-csv /home/ubuntu/protein_analysis_config.csv \
--n-jobs 16
```
Run directly, the scripts log only to the terminal (`run_analysis` already saves each job's output
to `<results dir>/<job>_run.log`). To keep a log file, redirect the output. The scripts log to
stderr, so redirect both streams:

```shell
pixi run -e analysis python scripts/eval/<script> ... &> <script>.log            # file only
pixi run -e analysis python scripts/eval/<script> ... 2>&1 | tee <script>.log    # file and terminal
```

The `--results-json` argument takes one `results.json` per grid search. A value can be a glob
pattern, such as `'results/*/results.json'`.

The `--references-csv` argument is for an edited copy of `references.csv`, described above. Without it,
the scripts use the default `references.csv` next to each `results.json`.

Occupancy belongs to the reference, not to the trial. For a synthetic map, the occupancies are the
`altloc_occupancies` cell of the protein's row in `references.csv`. The grid search fills that cell
from the `altloc_occupancies` column of its proteins CSV, or from `--altloc-occupancies` for a single
`sampleworks-guidance` run (see [GRID_SEARCH.md](../../GRID_SEARCH.md)). When the cell is empty, as
it usually is for experimental data, the occupancies are read from the reference structure. The
protein name is never parsed for occupancies.

The `--n-jobs` argument is the number of parallel jobs to run; it is not used by all scripts yet but
speeds some up considerably, especially for the tortoize and clashscore scripts.

The `--strict` argument makes a job fail when its export breaks the contract in
[DATA_CONTRACT.md](DATA_CONTRACT.md). Without it, the job logs a warning but still writes the export.

The `--protein-configs-csv` argument is a CSV file describes what parts of each protein to evaluate.
Examples can be found in `sampleworks/data/`.
The file has the following columns:
- `protein`, the PDB id of the protein to evaluate.
- `selection`, a semicolon separated list of selections, with a (very) limited PyMOL like algebra
or a more complete atomworks-style selection syntax. See examples in the files in
`sampleworks/data/`. Selections are used by the RSCC, LDDT, RMSD, `classify_altloc_regions.py`,
and `find_max_rmsd_subsegment.py` scripts.

## Evaluation scripts you can run.
All evaluation scripts are in the `scripts/eval` directory.

### `run_and_process_tortoize.py`
Uses the PDB-REDO tortoize program to compute backbone and sidechain dihedral angle outliers.
It produces two files in `--output-dir`:
- `tortoize_residues.csv`, detailed information about the each residue's backbone (ramachandran) and
sidechain (\chi_1, \chi_2) angle z-scores. See PDB-REDO tortoize documentation for more details.
- `tortoize_protein_stats.csv` Protein-level aggregations of the tortoize results.

### `run_and_process_phenix_clashscore.py`
Uses the phenix.clashscore program to compute the clashscore of the protein. It produces a single
file in `--output-dir`: `clashscore_metrics.csv`, which contains one row per
_model_ in the CIF file. (If there are 8 models in the CIF file, that CIF file will have 8 rows in
the output file.) For each model, we report the clashscore as defined by the phenix.clashscore
program, and the number of clashes.

### `bond_geometry_eval.py`
This script computes bond-length and bond-angle outliers for every bond and angle in every model in
each CIF file. It produces four files:
- `bond_length_outliers.csv`, one row per outlier bond, with the the CIF file, model number, bond length and the
  RDKit upper and lower bounds for that type of bond.
- `bond_angle_outliers.csv`, one row per outlier angle, with the the CIF file and model number, where an angle outlier is
  defined as having a distance between the two non-central atoms greater than the expected distance
  based on the angle type and the lengths of the two bonds. It also reports the RDKit upper and lower
  _distance_ bounds for that type of angle.
- `bond_length_violation_fractions.csv`, one row per model per CIF file, with the fraction of outlier bonds in that model.
- `bond_angle_violation_fractions.csv`, one row per model per CIF file, with the fraction of outlier angles in that model.

### `rscc_grid_search_script.py`
This script computes the real-space (electron density) correlation coefficient (RSCC) for every
selection defined in the file passed to `--protein-configs-csv`. Model electron density is computed
as an average over the models in the CIF file; target electron density comes from the density map
in the `experiment_files` column of `references.csv`. The code takes values from voxels in the maps
within 2Å of the selected atoms' centers. It automatically aligns the maps to the reference
structure (the `structure` column of `references.csv`).

The output file, `rscc_results.csv`, contains one row per selection per output CIF. The `value`
column of the table below shows an example row.

| column               | description                                                                        | value                                                                                                                   |
|----------------------|------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------|
| protein              | an RCSB id                                                                         | 6dur                                                                                                                    |
| altloc_occupancies  | the reference altloc occupancies of the trial (see above)                          | {'A': 1.0}                                                                                                              |
| model                | the model used for generation                                                      | boltz2                                                                                                                  |
| method               | (Boltz-2 only)                                                                     | MD                                                                                                                      |
| scaler               | the trajectory scaler                                                              | pure_guidance                                                                                                           |
| ensemble_size        | The number of output models in the `refined_cif_path`                              | 8                                                                                                                       |
| guidance_weight      |                                                                                    | 0.1                                                                                                                     |
| gd_steps             | Deprecated.                                                                        | N/A                                                                                                                     |
| trial_dir            | the output directory used in generation                                            | /data/sampleworks-exp/occ_sweep/grid_search_results/6DUR_1.0occA/boltz2_MD/pure_guidance/ens8_gw0.1                     |
| refined_cif_path     | the exact CIF file containing generated models                                     | /data/sampleworks-exp/occ_sweep/grid_search_results/6DUR_1.0occA/boltz2_MD/pure_guidance/ens8_gw0.1/refined.cif         |
| protein_name         | the name of the protein provided to the grid search                               | 6DUR_1.0occA                                                                                                            |
| rscc                 | the real-space electron density for the voxels around selected atoms               | 0.16054469603483204                                                                                                     |
| base_map_path        | The path to the reference/target electron density map used for guidance            | /mnt/diffuse-private/raw/sampleworks/initial_dataset_40_occ_sweeps/processed/6DUR/6DUR_uniform_1.00A.ccp4               |
| error                | Any error, if the calculation cannot be completed                                  |                                                                                                                         |
| selection            | The selection string that was used, described above.                               | chain A and resi 13-46                                                                                                  |


### `lddt_evaluation_script.py`
Similarly to the RSCC script, this script computes the LDDT for every selection defined in the file
passed to `--protein-configs-csv`.

This script produces a single file, `lddt_results.csv`, with each row as described in the table below.

The script attempts to assign selections in each of the models in the CIF file to the altlocs defined
in the input reference structure, using as a
pseudo-distance the LDDT scores computed over the selected atoms in each model.
In the example below, the CIF file is
```shell
/mnt/diffuse-private/raw/sampleworks/initial_dataset_40/grid_search_results/1VME_native_occ/boltz2_MD/pure_guidance/ens8_gw0.1/refined.cif
```
and it has 8 models. The selection is over all atoms that have altlocs in the reference structure (1VME).
This includes a loop movement, and 5/8 models are closer, in this LDDT sense, to altloc A, while 3/8
are closer to altloc B. The script then computes a silhouette score for this assumed clustering,
which is reported as the `avg_silhouette` score. We also report a pseudo-silhouette score, which is
a measure of how well the generated conformers match the reference altlocs. 1.0 is a perfect score,
and 0.0 indicates a poor clustering. In the example provided, the pseudo-silhouette score is 0.0034,
indicating that the generated conformers are not well separated and do not reflect the reference altlocs.

| column                | description                                                                                                       | example value                                                                                                                             |
|-----------------------|-------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------|
| protein               | an RCSB id                                                                                                        | 1vme                                                                                                                                      |
| altloc_occupancies    | the reference altloc occupancies of the trial (see above)                                                         | {'A': 0.5}                                                                                                                                |
| model                 | the model used for structure generation                                                                           | boltz2                                                                                                                                    |
| method                | (Boltz 2 only) the particular Boltz training method                                                               | MD                                                                                                                                        |
| scaler                | the trajectory scaler used                                                                                        | pure_guidance                                                                                                                             |
| ensemble_size         | the number of models in the output cif file                                                                       | 8                                                                                                                                         |
| guidance_weight       |                                                                                                                   | 0.1                                                                                                                                       |
| gd_steps              | Deprecated                                                                                                        |                                                                                                                                           |
| trial_dir             | the directory containing generation results                                                                       | /mnt/diffuse-private/raw/sampleworks/initial_dataset_40/grid_search_results/1VME_native_occ/boltz2_MD/pure_guidance/ens8_gw0.1            |
| refined_cif_path      | the exact CIF file containing generated models                                                                    | /mnt/diffuse-private/raw/sampleworks/initial_dataset_40/grid_search_results/1VME_native_occ/boltz2_MD/pure_guidance/ens8_gw0.1/refined.cif |
| protein_name          | the name of the protein provided to the grid search                                                              | 1VME_native_occ                                                                                                                           |
| error                 | any error, if the calculation cannot be completed                                                                 |                                                                                                                                           |
| selection             | the selection string that was used, described above (full string will be available, shortened here)               | chain_id == 'A' and ((res_id == 1) or ... or (res_id >= 316 and res_id <= 324) or (res_id == 326) or (res_id == 373))                     |
| occupancies           | space-separated list of occupancies of the identified clustered states                                            | [0.625, 0.375]                                                                                                                            |
| avg_silhouette        | the average silhouette score for the clustered conformers/altlocs (see above)                                     | 0.16082633177992867                                                                                                                       |
| avg_silhouette_to_ref | the pseudo-silhouette score of the generated structures to the reference altlocs in the original generation input | 0.003392312238469336                                                                                                                      |

# Reading exports
The contract for exports is in [DATA_CONTRACT.md](DATA_CONTRACT.md). Read every CSV table as text and
convert the value columns afterwards. For example, a function like `read_table` below works for both
kinds of table:

```python
import json
from pathlib import Path

import pandas as pd

JSONL_TABLES = {"trials", "evaluations", "references"}


def read_table(export, table):
    if table in JSONL_TABLES:
        lines = Path(f"{export}/{table}.jsonl").read_text().splitlines()
        return pd.DataFrame([json.loads(line) for line in lines])
    return pd.read_csv(f"{export}/{table}.csv", dtype=str, keep_default_na=False, na_values=[""])


rscc = read_table("gs1/analysis/rscc", "rscc").astype({"rscc": float})
```

A JSON Lines table loads with its dictionaries as Python dicts in their cells. `pd.json_normalize` on
the parsed lines flattens them into columns (`settings.resolution` and so on), and `to_csv` on the
result gives a CSV to open in a spreadsheet.

## Merging exports
Load the exports that you need and merge them with pandas, using `read_table`:

```python
exports = ["gs1/analysis/rscc", "gs2/analysis/rscc"]
rscc = pd.concat(read_table(e, "rscc") for e in exports).astype({"rscc": float})
trial_outputs = pd.concat(read_table(e, "trial_outputs") for e in exports).drop_duplicates()


def merge_jsonl(exports, table):
    lines = {line for e in exports for line in Path(f"{e}/{table}.jsonl").read_text().splitlines()}
    return pd.DataFrame([json.loads(line) for line in sorted(lines)])


trials = merge_jsonl(exports, "trials")
assert trials["trial_id"].is_unique, "the same trial_id has different content in two exports"
wide = rscc.merge(trial_outputs, on="output_id").merge(trials, on="trial_id")
```

Metric rows are appended. The shared tables and `reference_occupancy` have the same rows in every
export, so the repeats are removed: `drop_duplicates` does it for a CSV table, and `merge_jsonl` for a
JSON Lines table. `merge_jsonl` removes repeated lines before parsing them, because pandas can't
compare the dictionaries in their cells. This works because a row is always written with its keys in
sorted order, so the same row is the same line of text in every export.

After merging, each `trial_id` should appear once. If one appears twice, two exports have different
settings for the same trial. The `assert` above stops there so that you can compare the two rows.
You can leave the `assert` out: nothing else checks an export when you load it.

The `path` column of `files` can differ between exports, because it records where each job found the
file. Drop `path` before removing repeats from `files`.

A row with an `ensemble_member` is about that one member, and nothing is summed over a refined CIF
before it reaches you. For example, the mean clashscore per refined CIF, where rows whose status
isn't success have empty values and drop out of the mean:

```python
clashscore = read_table("gs1/analysis/phenix_clashscore", "clashscore").astype(
    {"clashscore": float}
)
per_cif = clashscore.groupby("output_id")["clashscore"].mean()
```
