# *sampleworks* evaluation data contract

Contract version: 1.

This document is the contract from [RFC 0001](https://rfcs.sampleworks.dev/rfc/0001), which has the reasoning behind it, along with [adding a metric](https://rfcs.sampleworks.dev/rfc/0001#adding-a-metric) and [when a metric needs a new ID](https://rfcs.sampleworks.dev/rfc/0001#when-a-metric-needs-a-new-id). To add a metric, follow the steps in `.agents/skills/add-a-metric/SKILL.md`. This contract is how we expect exports to be written and read. Extra columns are allowed, and no code enforces the contract by default. With `--strict`, an analysis job fails when its export breaks the contract.

## The contract

An export is a folder holding `manifest.json` and one table file per observational unit (e.g. one table measuring RSCC, one measuring silhouette, one measuring bond lengths). Each table is a CSV file, except `trials`, `evaluations` and `references`, which are JSON Lines. Tables refer to each other by ID, so a score row stays short, and the model, settings and inputs behind it and any other relevant metrics are one lookup away (see the tables figure).

```mermaid
erDiagram
  rscc }o--|| trial_outputs : "output_id"
  rscc }o--|| evaluations : "evaluation_id"
  rscc }o--|| references : "reference_id"
  rscc }o--|| selections : "selection_id"
  trial_outputs }o--|| trials : "trial_id"
  trial_inputs }o--|| trials : "trial_id"
  trial_outputs }o--|| files : "file_id"
  trial_inputs }o--|| files : "file_id"
  trials }o--|| files : "checkpoint_file_id"
  selections }o--|| files : "file_id"
  references }o--|| files : "structure_file_id, experiment_file_ids"

  rscc {
    id output_id FK "to trial_outputs"
    id evaluation_id FK "to evaluations"
    id reference_id FK "to references"
    id selection_id FK "to selections"
    string status
    string reason
    float rscc "unitless"
  }
  evaluations {
    id evaluation_id PK "row ID"
    string job
    int version
    json settings
  }
  references {
    id reference_id PK "row ID"
    json experiment_file_ids FK "JSON list, to files"
    id structure_file_id FK "to files"
    json settings
  }
  selections {
    id selection_id PK "row ID"
    id file_id FK "to files"
    string selection_text
    string numbering
    json altloc_ids "JSON list"
  }
  trial_outputs {
    id output_id PK "row ID"
    id trial_id FK "to trials"
    json ensemble_members "list of int"
    id file_id FK "to files"
  }
  trials {
    id trial_id PK "row ID, hash of settings, seed and code"
    string protein
    string model_name
    string method
    id checkpoint_file_id FK "to files"
    string guidance_type
    float guidance_weight
    int num_gd_steps
    string loss_type
    int recycling_steps
    int num_diffusion_steps
    int ensemble_size
    datetime started_at
    datetime finished_at
  }
  trial_inputs {
    id trial_id FK "to trials"
    id file_id FK "to files"
    string role "structure, density, msa, model_config or deposit"
  }
  files {
    id file_id PK "row ID"
    string path
  }
```

**Figure 1:** The tables in an export (figure by Claude Opus 5.5). Shown for RSCC. “row ID” marks the table’s primary key, the column whose value identifies each row, and “-\> trials” marks a foreign key: the column holds a `trial_id`, the primary key of the `trials` table. NOTE: this does not show all possible options for the `trials` table, which contains every possible *sampleworks* configuration option.

Every export contains the shared tables connected to each metric table:

- `trials`: one row per trial, which is one `job_metadata.json`. Its columns are the keys of that file under the names they already have (`model_name`, `guidance_type`, `guidance_weight`, `num_gd_steps`, `recycling_steps`, `num_diffusion_steps`, `ensemble_size`, `loss_type`, `status`, `started_at`, `finished_at` and so on), plus `trial_id`, the table’s primary key, made as described in [how `trial_id` is made](https://rfcs.sampleworks.dev/rfc/0001#how-trial-id-is-made). Two trials that share a model name are told apart by the settings that differ: Protenix mini and tiny by their checkpoint, and RF3 with chiral features off by `disable_chiral_features`. Every column is listed in [column types](#column-types). `trials` is written as JSON Lines (`trials.jsonl`), and an unused setting in a trial is left out instead of being an empty column.
- `trial_inputs`: each trial’s input files, with each file’s role. The role is the file’s use in the trial: `structure` (the input structure), `density` (the map or other experimental data that guided the trial), `msa`, `model_config` (a configuration file that the model reads besides its checkpoint, such as the `config.yaml` of BioEmu2 or the Protpardelle configuration) or `deposit` (the deposited mmCIF that supplies the chain, residue and entity ids of the outputs). These are the files listed under `inputs` in `job_metadata.json`. The `msa` row is the MSA actually used by the trial: the file passed in or, when none was given, the one fetched from the MSA server or read from the cache. A trial guided by more than one kind of experimental data has one row for each, with the loss’s name from `loss_config` as the role.
- `trial_outputs`: one row per refined CIF, with the list of its ensemble members’ numbers in `ensemble_members`. A metric measured on one ensemble member (or conformer) points to this row and names the member in its own `ensemble_member` column.
- `references`: the experimental data files (such as a map or structure factors) and the structure that a metric or eval was computed against (e.g. the “ground truth”). Its `settings` are the options used to prepare the reference, such as a map’s resolution. These are recorded separately from the guidance inputs, even when they are the same file, because we may have multiple references (or different references than the input) for a given trial. `references` is JSON Lines, so its `settings` are a nested object. For a synthetic map, the `settings` include the map’s generation occupancies (see occupancies).
- `evaluations`: one row per analysis job configuration: the `job`, its `version` and its `settings`, which are the analysis job’s options (the arguments passed to the script by its preset, such as the occupancies to evaluate or a clustering threshold). Running the same job with the same settings again gives the same row. `evaluations` is JSON Lines, like `references`.
- `selections`: one row per selection of a structure file, with the selection text in the atomworks syntax, whether it uses author or label chain and residue numbering, and the list of its `altloc_ids` (stored as JSON text, see reading the tables). An `altloc_id` is the altloc’s label within that selection (A, B and so on). In a multi-model structure file each model is one conformer, and the labels are `model_0`, `model_1` and so on. The same label in two selections does not mean the two are connected. If the selection does not have altlocs, this will be empty. **We will depend on the eval job implementations to properly handle tricky selections here, such as those that are only partially multiconformer (e.g. only some atoms have altloc ids), though this would still have the altloc ids for the relevant atoms.**
- `files`: every file mentioned in the other tables, with its `path`.

Every column of these tables and of the metric tables is listed in [column types](#column-types).

Each ID is a hash of the information in the row. So two analysis jobs that describe the same exact results produce the same ID, and merging is a union:

- `file_id`: the MD5 of the file’s bytes, so a moved file keeps its ID. `path` records where the writing job found the file.
- `output_id`: the `trial_id` plus the output file’s name, so a refined CIF has one ID however many ensemble members it holds.
- `selection_id`: the structure’s `file_id` plus the selection text.
- `reference_id`: the `file_id`s of its experimental data files and structure plus its `settings`.
- `evaluation_id`: the job name, its version and its `settings`.

`selection_id`, `reference_id` and `evaluation_id` are the MD5 of a JSON list written with `json.dumps(parts, sort_keys=True)`. The lists are `[file_id, selection_text]`, `[sorted experiment_file_ids, structure_file_id, settings]` and `[job, version, settings]`.

Each metric gets its own table with one row per applied measurement. Its primary key is the combination of the IDs in the metric ID table (a composite key), and each of those IDs is a foreign key to the shared table it names. `reason` explains any `status` other than `success`, and the value columns are empty unless the `status` is `success`. In a table with more than one value column, a `success` row can still have one empty value, which means that value alone doesn’t exist for the row. An ID can be empty only when the `status` isn’t `success` and its target doesn’t exist, e.g. a `skipped` row for a protein with no reference structure has no `reference_id`. A failed selection therefore shows up as a row with a reason, instead of a NaN or a missing row. `status` is an enum column with four values:

- `success`: the value columns hold the result.
- `error`: the script raised an error.
- `undefined`: the metric doesn’t exist for this input, such as silhouette with only one occupied cluster.
- `skipped`: a required input was missing, so the script did not attempt the measurement.

**Table 1:** Rows of each metric table, and the IDs that make up its primary key. Every table also carries an `evaluation_id`, except `reference_occupancy`, which is recorded with the reference and not computed.

| One row per | IDs | Tables |
| :- | :- | :- |
| refined CIF and selection | `output_id`, `selection_id`, `reference_id` | `rscc` |
| refined CIF, selection and the altlocs used in calculation | `output_id`, `selection_id`, a list of `altloc_ids`, `reference_id` | `silhouette` |
| refined CIF, selection and altloc | `output_id`, `selection_id`, `altloc_id`, `reference_id` | `predicted_occupancy`, `min_altloc_rmsd` |
| ensemble member | `output_id`, `ensemble_member` | `clashscore`, `bond_length`, `bond_angle`, `tortoize_protein_stats` |
| residue of an ensemble member | `output_id`, `ensemble_member`, plus the residue | `tortoize_residues` |
| outlier in an ensemble member | `output_id`, `ensemble_member`, plus the atoms | `bond_length_outliers`, `bond_angle_outliers` |
| reference, selection and altloc | `reference_id`, `selection_id`, `altloc_id` | `reference_occupancy` |
| selection | `selection_id` | `training_cluster`, `altloc_classification` |

The last two rows above have no trial. `reference_occupancy` describes a reference, and `training_cluster` and `altloc_classification` describe a structure file, reached from their `selection_id` through `selections`.

The residue and outlier tables have many rows per ensemble member, and add columns that identify each row:

- `tortoize_residues`: the residue, as the chain, residue name and residue number reported by tortoize (`asymID`, `compID`, `seqID`). One row holds both of the residue’s z-scores, Ramachandran and torsion. A sort of edge case here: tortoize can report one z-score for a residue and not the other: the row’s `status` is still `success` and the unreported z-score is an empty cell. The `status` is `undefined` only when it reports neither.
- `bond_length_outliers`: the two bonded atoms, each as chain, residue number, residue name and atom name.
- `bond_angle_outliers`: the three atoms of the angle, each named the same way.

The two outlier tables are the only metric tables without `status` and `reason`. An outlier row exists only because the outlier was measured, so it can’t fail. `bond_length` and `bond_angle` record whether the check ran for an ensemble member.

A metric row’s `output_id` always points to a refined CIF. A metric measured on one ensemble member also carries `ensemble_member`, that member’s number in the refined CIF.

### Reading the tables

Most tables are CSV so that anyone can head them or open them in a spreadsheet. `trials`, `evaluations` and `references` are JSON Lines (one JSON object per line, in `trials.jsonl` and so on): `trials` has a column for every *sampleworks* option and most of them are empty in any one row, and `evaluations` and `references` are mostly nested settings, so as CSV they would be blank cells and JSON text. The contract fixes how each kind of value is written and read:

- **In a JSON Lines table, a row is one JSON object**, written with `json.dumps(row, sort_keys=True)`. A dictionary such as `settings` or `loss_config` is a nested object, and a list such as `experiment_file_ids` is a JSON list. An unused setting in a row is left out of the line, not written as `null`. IDs and labels are JSON strings, so they come back as written.

- **In a CSV table, a list or a dictionary is one cell of JSON text**, written with `json.dumps` (sorted keys) and read with `json.loads`. This covers `altloc_ids`, `ensemble_members` and `n_assigned`. A boolean is written the same way, as `true` or `false`. An altloc label is a JSON string inside the list, so a label that is blank, lower-case or looks like a number survives. Nothing is written with Python’s `str()`, which produces `"{'A': 1.0}"` and `"[0.625, 0.375]"`.
- **An empty CSV cell, or a key left out of a JSON line, means missing.** `nan`, `None`, `-1` and error messages never stand in for a missing value. An empty list is `[]`, which is different from an empty cell.
- **IDs and labels in a CSV table are read as strings.** Left to guess, pandas reads the PDB ID `1E10` as a number and a chain or altloc called `NA` as missing. Read every CSV table as text and convert the value columns afterwards. For example, `read_table` in [EVALUATION.md](https://github.com/prism-science/sampleworks/blob/main/scripts/eval/EVALUATION.md#reading-exports) reads both kinds of table.
- **Each column’s type is written down**, in [column types](#column-types) and in the export’s `manifest.json`.

`manifest.json` states the data contract version used to produce the tables, the eval script version, and each metric table’s columns and types. A reader checks the contract version before using an export.

A row of the `rscc` table holds the number, its status, and IDs pointing to rows of the shared tables:

```
output_id       -> trial_outputs   the refined CIF, and through it the trial
evaluation_id   -> evaluations     the rscc job, its version and settings
reference_id    -> references      the maps and structure it was scored against
selection_id    -> selections      chain A and resi 13-46
status          success
reason
rscc            0.16
```

RSCC is computed against each density map of the reference. If the reference has one density map, `rscc` is a number. If it has several, `rscc` is a JSON dictionary with one value per map, and each key is the `file_id` of the map.

The trial’s settings are stored once, in `trials`. A new model, guidance, or sampler setting is one new column there, and no metric table changes. Two metrics computed on the same trial point to the same `trials` row, so they combine by matching on `trial_id`. If a trial has several rows in either table (one per selection in one, one per ensemble member in the other), the join returns every pairing and so has more rows than either table. Two joins bring back the trial’s settings:

```python
rscc.merge(trial_outputs, on="output_id").merge(trials, on="trial_id")
```

The selection and the CIF path each take one more join, to `selections` and to `files`.

## What each job writes

Every metric table has the IDs listed in the metric ID table (a list of `altloc_ids` is a JSON list), then `status` and `reason` (except the two outlier tables), then its value columns:

| Metric table | Written by | Value columns |
| :- | :- | :- |
| `rscc` | `rscc` | `rscc` |
| `silhouette` | `lddt` | `avg_silhouette`, `avg_silhouette_to_ref` |
| `predicted_occupancy` | `lddt` | `predicted_occupancy` |
| `min_altloc_rmsd` | `rmsd` | `min_rmsd` (Å) |
| `clashscore` | `phenix_clashscore` | `clashscore`, `num_clashes` |
| `bond_length`, `bond_angle` | `bond_geometry` | `outlier_fraction` |
| `bond_length_outliers` | `bond_geometry` | the two atoms, `bond_length`, `lower_bound`, `upper_bound` |
| `bond_angle_outliers` | `bond_geometry` | the three atoms, `outer_atom_distance` (the distance between the two outer atoms), `lower_bound`, `upper_bound` |
| `tortoize_residues` | `tortoize` | `strandID` (the author chain), `insCode` (the insertion code), `ss_type` (the secondary structure that tortoize assigns to the residue), `ramachandran_z_score`, `torsion_z_score`. The residue columns `asymID`, `compID` and `seqID` identify the row. They are empty only in the `error` row that an ensemble member gets when tortoize fails on its CIF file. |
| `tortoize_protein_stats` | `tortoize` | `ramachandran_z_score`, `ramachandran_jackknife_sd`, `torsion_z_score`, `torsion_jackknife_sd` |
| `training_cluster` | `count_cluster_within_rmsd.py` | `n_assigned` (a JSON dictionary from `altloc_id` to the number of members assigned to it), `n_cluster_evaluated`, `n_unassigned`, `n_selected_resids_missing_in_reference` |
| `altloc_classification` | `classify_altloc_regions` | `change_class`, `score` (what we use to determine which loop class the segment is in), `pair_scores` (a JSON dictionary mapping a pair of altlocs, such as `A-B`, to its loop score), `n_backbone_altloc_residues` |
| `reference_occupancy` | every job that scores against a reference | `occupancy` |

### Occupancies

Occupancy is a property of the reference. We have no way to read occupancy directly from a map without a modeled structure, and for synthetic data the map is defined by its generation occupancies. The occupancies are rows of the `reference_occupancy` table, one row per reference, selection and `altloc_id`:

- **Synthetic map:** the map’s generation occupancies. They are part of the reference’s `settings`, as `occupancies`, because they define how the map was prepared, and the analysis job copies them into `reference_occupancy`. `generate_synthetic_density.py` applies them in memory and saves the structure only with `--save-structure`, so a reference mmCIF is not a reliable record of them.
- **Experimental data:** the occupancies in the reference structure’s mmCIF. Each altloc’s value is the occupancy that the selected atoms with that altloc label share. If they do not all share one occupancy, the value is a JSON dictionary with one entry per occupancy. Each key is a selection string of every selected residue of the altloc that has that occupancy, such as `{"chain_id == 'A' and ((res_id == 329) or (res_id == 331))": 0.5, "chain_id == 'A' and ((res_id == 330))": 0.6}`. These were refined against the map, and they can differ from the occupancies produced by a trial, which is what we want to evaluate.
- **Multi-model reference structure:** each model gets the occupancy 1 / (number of models), because the generally the individual models don't have weights. Occupancies recorded in the `reference.csv` `settings` are used instead when the keys are the `model_<i>` labels. With any other keys the `reference_occupancy` row is `skipped`, and the recorded occupancies need to be edited.

A metric row reaches the occupancy values through its `reference_id` and `selection_id`.

## Example manifest.json

Every analysis job writes one `manifest.json` into its export folder, next to the table files. This is what the `rscc` job writes into `analysis/rscc/`:

```
gs1/analysis/rscc/            written by the rscc analysis job
  manifest.json               lists the tables below and defines the rscc metric
  rscc.csv                    the metric table
  trials.jsonl                shared tables, rebuilt by every job that scores trials
  trial_inputs.csv
  trial_outputs.csv
  evaluations.jsonl
  references.jsonl            written by every job that uses a reference
  selections.csv              written by every job that uses a selection
  reference_occupancy.csv     written by every job that uses a reference
  files.csv
```

The shared tables repeat in every job’s export folder on purpose. They are small, and it means each export can be loaded alone, jobs can run in any order or at the same time without writing to a common file, and rerunning one job never touches another job’s output. Merging removes the repeats.

The `metrics` entry is each metric’s table definition, so a reader can give the right type to each column of an unfamiliar metric.

```json
{
  "contract_version": 1,
  "written_by": {"job": "rscc", "version": 1, "sampleworks_version": "0.34.2", "source_md5": "9f2c41"},
  "tables": ["rscc", "trials", "trial_inputs", "trial_outputs", "evaluations",
             "references", "selections", "reference_occupancy", "files"],
  "metrics": {
    "rscc": {
      "version": 1,
      "ids": ["evaluation_id", "output_id", "selection_id", "reference_id"],
      "values": {"rscc": "float64 or JSON dictionary"}
    },
    "reference_occupancy": {
      "version": 1,
      "ids": ["reference_id", "selection_id", "altloc_id"],
      "values": {"occupancy": "float64 or JSON dictionary"}
    }
  }
}
```

## Column types

Each column’s type is written down here and in the export’s `manifest.json`. A JSON list or a JSON dictionary is one cell of JSON text in a CSV table and a nested JSON value in a JSON Lines table. `trials` has one column per key of `job_metadata.json`: the rows below are the keys recorded by *sampleworks*, and any other key is a column with the same name.

<details>
<summary>Every table, column by column</summary>

| Table | Column | Type |
| :- | :- | :- |
| `trials` | `trial_id` | string |
| `trials` | `seed` | int64 |
| `trials` | `sampleworks_version` | string |
| `trials` | `source_md5` | string |
| `trials` | `pixi_lock_md5` | string |
| `trials` | `sampleworks_commit` | string |
| `trials` | `protein` | string |
| `trials` | `protein_name` | string |
| `trials` | `model_name` | string |
| `trials` | `method` | string |
| `trials` | `checkpoint_file_id` | string |
| `trials` | `disable_chiral_features` | bool |
| `trials` | `track_chiral_features` | bool |
| `trials` | `guidance_type` | string |
| `trials` | `guidance_weight` | float64 |
| `trials` | `step_scaler_type` | string |
| `trials` | `num_gd_steps` | int64 |
| `trials` | `num_particles` | int64 |
| `trials` | `fk_lambda` | float64 |
| `trials` | `fk_resampling_interval` | int64 |
| `trials` | `which_latent` | string |
| `trials` | `learning_rate` | float64 |
| `trials` | `outer_steps` | int64 |
| `trials` | `anchor_weight` | float64 |
| `trials` | `max_grad_norm` | float64 |
| `trials` | `loss_type` | string |
| `trials` | `loss_config` | JSON dictionary |
| `trials` | `resolution` | float64 |
| `trials` | `loss_order` | int64 |
| `trials` | `em` | bool |
| `trials` | `ensemble_size` | int64 |
| `trials` | `recycling_steps` | int64 |
| `trials` | `num_diffusion_steps` | int64 |
| `trials` | `partial_diffusion_start` | float64 |
| `trials` | `guidance_start` | float64 |
| `trials` | augmentation | bool |
| `trials` | `align_to_input` | bool |
| `trials` | `alignment_reverse_diffusion` | bool |
| `trials` | `gradient_normalization` | bool |
| `trials` | `sequence` | string |
| `trials` | `device` | string |
| `trials` | `status` | string |
| `trials` | `exit_code` | int64 |
| `trials` | `runtime_seconds` | float64 |
| `trials` | `started_at` | datetime |
| `trials` | `finished_at` | datetime |
| `trials` | `log_path` | string |
| `trials` | `output_dir` | string |
| `trial_inputs` | `trial_id` | string |
| `trial_inputs` | `file_id` | string |
| `trial_inputs` | `role` | string |
| `trial_outputs` | `output_id` | string |
| `trial_outputs` | `trial_id` | string |
| `trial_outputs` | `ensemble_members` | JSON list |
| `trial_outputs` | `file_id` | string |
| `references` | `reference_id` | string |
| `references` | `experiment_file_ids` | JSON list |
| `references` | `structure_file_id` | string |
| `references` | `settings` | JSON dictionary |
| `evaluations` | `evaluation_id` | string |
| `evaluations` | `job` | string |
| `evaluations` | `version` | int64 |
| `evaluations` | `settings` | JSON dictionary |
| `selections` | `selection_id` | string |
| `selections` | `file_id` | string |
| `selections` | `selection_text` | string |
| `selections` | `numbering` | string |
| `selections` | `altloc_ids` | JSON list |
| `files` | `file_id` | string |
| `files` | `path` | string |
| `rscc` | `evaluation_id` | string |
| `rscc` | `output_id` | string |
| `rscc` | `selection_id` | string |
| `rscc` | `reference_id` | string |
| `rscc` | `status` | string |
| `rscc` | `reason` | string |
| `rscc` | `rscc` | float64 or JSON dictionary |
| `silhouette` | `evaluation_id` | string |
| `silhouette` | `output_id` | string |
| `silhouette` | `selection_id` | string |
| `silhouette` | `altloc_ids` | JSON list |
| `silhouette` | `reference_id` | string |
| `silhouette` | `status` | string |
| `silhouette` | `reason` | string |
| `silhouette` | `avg_silhouette` | float64 |
| `silhouette` | `avg_silhouette_to_ref` | float64 |
| `predicted_occupancy` | `evaluation_id` | string |
| `predicted_occupancy` | `output_id` | string |
| `predicted_occupancy` | `selection_id` | string |
| `predicted_occupancy` | `altloc_id` | string |
| `predicted_occupancy` | `reference_id` | string |
| `predicted_occupancy` | `status` | string |
| `predicted_occupancy` | `reason` | string |
| `predicted_occupancy` | `predicted_occupancy` | float64 |
| `min_altloc_rmsd` | `evaluation_id` | string |
| `min_altloc_rmsd` | `output_id` | string |
| `min_altloc_rmsd` | `selection_id` | string |
| `min_altloc_rmsd` | `altloc_id` | string |
| `min_altloc_rmsd` | `reference_id` | string |
| `min_altloc_rmsd` | `status` | string |
| `min_altloc_rmsd` | `reason` | string |
| `min_altloc_rmsd` | `min_rmsd` | float64 |
| `clashscore` | `evaluation_id` | string |
| `clashscore` | `output_id` | string |
| `clashscore` | `ensemble_member` | int64 |
| `clashscore` | `status` | string |
| `clashscore` | `reason` | string |
| `clashscore` | `clashscore` | float64 |
| `clashscore` | `num_clashes` | int64 |
| `bond_length` | `evaluation_id` | string |
| `bond_length` | `output_id` | string |
| `bond_length` | `ensemble_member` | int64 |
| `bond_length` | `status` | string |
| `bond_length` | `reason` | string |
| `bond_length` | `outlier_fraction` | float64 |
| `bond_angle` | `evaluation_id` | string |
| `bond_angle` | `output_id` | string |
| `bond_angle` | `ensemble_member` | int64 |
| `bond_angle` | `status` | string |
| `bond_angle` | `reason` | string |
| `bond_angle` | `outlier_fraction` | float64 |
| `bond_length_outliers` | `evaluation_id` | string |
| `bond_length_outliers` | `output_id` | string |
| `bond_length_outliers` | `ensemble_member` | int64 |
| `bond_length_outliers` | `atom1_chain_id` | string |
| `bond_length_outliers` | `atom1_residue_id` | string |
| `bond_length_outliers` | `atom1_residue_name` | string |
| `bond_length_outliers` | `atom1_atom_id` | string |
| `bond_length_outliers` | `atom2_chain_id` | string |
| `bond_length_outliers` | `atom2_residue_id` | string |
| `bond_length_outliers` | `atom2_residue_name` | string |
| `bond_length_outliers` | `atom2_atom_id` | string |
| `bond_length_outliers` | `bond_length` | float64 |
| `bond_length_outliers` | `lower_bound` | float64 |
| `bond_length_outliers` | `upper_bound` | float64 |
| `bond_angle_outliers` | `evaluation_id` | string |
| `bond_angle_outliers` | `output_id` | string |
| `bond_angle_outliers` | `ensemble_member` | int64 |
| `bond_angle_outliers` | `atom1_chain_id` | string |
| `bond_angle_outliers` | `atom1_residue_id` | string |
| `bond_angle_outliers` | `atom1_residue_name` | string |
| `bond_angle_outliers` | `atom1_atom_id` | string |
| `bond_angle_outliers` | `atom2_chain_id` | string |
| `bond_angle_outliers` | `atom2_residue_id` | string |
| `bond_angle_outliers` | `atom2_residue_name` | string |
| `bond_angle_outliers` | `atom2_atom_id` | string |
| `bond_angle_outliers` | `center_atom_chain_id` | string |
| `bond_angle_outliers` | `center_atom_residue_id` | string |
| `bond_angle_outliers` | `center_atom_residue_name` | string |
| `bond_angle_outliers` | `center_atom_atom_id` | string |
| `bond_angle_outliers` | `outer_atom_distance` | float64 |
| `bond_angle_outliers` | `lower_bound` | float64 |
| `bond_angle_outliers` | `upper_bound` | float64 |
| `tortoize_residues` | `evaluation_id` | string |
| `tortoize_residues` | `output_id` | string |
| `tortoize_residues` | `ensemble_member` | int64 |
| `tortoize_residues` | `asymID` | string |
| `tortoize_residues` | `compID` | string |
| `tortoize_residues` | `seqID` | string |
| `tortoize_residues` | `status` | string |
| `tortoize_residues` | `reason` | string |
| `tortoize_residues` | `strandID` | string |
| `tortoize_residues` | `insCode` | string |
| `tortoize_residues` | `ss_type` | string |
| `tortoize_residues` | `ramachandran_z_score` | float64 |
| `tortoize_residues` | `torsion_z_score` | float64 |
| `tortoize_protein_stats` | `evaluation_id` | string |
| `tortoize_protein_stats` | `output_id` | string |
| `tortoize_protein_stats` | `ensemble_member` | int64 |
| `tortoize_protein_stats` | `status` | string |
| `tortoize_protein_stats` | `reason` | string |
| `tortoize_protein_stats` | `ramachandran_z_score` | float64 |
| `tortoize_protein_stats` | `ramachandran_jackknife_sd` | float64 |
| `tortoize_protein_stats` | `torsion_z_score` | float64 |
| `tortoize_protein_stats` | `torsion_jackknife_sd` | float64 |
| `training_cluster` | `evaluation_id` | string |
| `training_cluster` | `selection_id` | string |
| `training_cluster` | `status` | string |
| `training_cluster` | `reason` | string |
| `training_cluster` | `n_assigned` | JSON dictionary |
| `training_cluster` | `n_cluster_evaluated` | int64 |
| `training_cluster` | `n_unassigned` | int64 |
| `training_cluster` | `n_selected_resids_missing_in_reference` | int64 |
| `altloc_classification` | `evaluation_id` | string |
| `altloc_classification` | `selection_id` | string |
| `altloc_classification` | `status` | string |
| `altloc_classification` | `reason` | string |
| `altloc_classification` | `change_class` | string |
| `altloc_classification` | `score` | float64 |
| `altloc_classification` | `pair_scores` | JSON dictionary |
| `altloc_classification` | `n_backbone_altloc_residues` | int64 |
| `reference_occupancy` | `reference_id` | string |
| `reference_occupancy` | `selection_id` | string |
| `reference_occupancy` | `altloc_id` | string |
| `reference_occupancy` | `status` | string |
| `reference_occupancy` | `reason` | string |
| `reference_occupancy` | `occupancy` | float64 or JSON dictionary |

</details>
