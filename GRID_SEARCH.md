# Running the Sampleworks Grid Search

One of the main tasks in the Sampleworks project is to run a hyperparameter search
over parameters like the number of samples in an ensemble and the guidance weight.
This document describes how to run the grid search, how the results are organized,
and how to find and read logs if you need to debug the process.

## Optional: Setting up the docker container

It is often useful to have a docker container with all the dependencies installed.
Our script `run_experiments` for instance uses a docker container to manage all
dependencies. To run that script, you will need to have docker installed. Build
the container with

```shell
docker build --platform linux/amd64 \
  --build-arg CHECKPOINTS_IMAGE=<checkpoint-image-ref> \
  -t diffuseproject/pixi-with-checkpoints:local .
```

which will add an image to your local docker repository called
`diffuseproject/pixi-with-checkpoints:local`. The top of the `Dockerfile` contains
instructions on how to use the container as well. The container entrypoint
(`docker-entrypoint`) is fairly generic and is used to call the `run_grid_search.py`
script described below.

## Running the Grid Search

To run grid search, you can use the `run_grid_search.py` script. It primarily sweeps
supplied values of gradient weights and ensemble sizes. It requires a CSV file with
protein structure columns plus the experimental data for the chosen loss, described below.

```bash
pixi run -e boltz python run_grid_search.py \
    --proteins proteins.csv \
    --models boltz2 \                # options: boltz1, boltz2, protenix, rf3 (make sure env aligns!)
    --methods "X-RAY DIFFRACTION" \  # only useful for Boltz-2, ignored otherwise
    --scalers pure_guidance \        # options: pure_guidance, fk_steering, or both as space-separated list
    --ensemble-sizes "1 4" \
    --gradient-weights "0.1 0.2" \
    --output-dir grid_search_results \
    --gradient-normalization \       # normalize guidance update magnitude to diffusion update magnitude
    --augmentation \                 # apply random rotations and translations at each step (defaults for inference with AF3-like models)
    --align-to-input                 # align to input structure at each step (required for density guidance to work since it is not rotation/translation invariant)
```

**`proteins.csv` format**

Required columns are `name` and `structure`. The optional `sequence` column overrides the protein sequence, for example for cases where the structure is missing full sequence metadata and there are missing termini or gaps. Give either a one-letter
amino-acid string or a path to a single-record FASTA file (relative paths resolve against the CSV's directory). Leave it empty to use the structure's own sequence.

The optional `altloc_occupancies` column gives the occupancy of each altloc (alternate
conformation) in that protein's experimental data, written as `0.25occA_0.75occB`; for a synthetic
map, these are the occupancies it was made with. It is recorded as `altloc_occupancies` in each
run's `job_metadata.json` and in the protein's row of `references.csv`, and evaluation uses it
as the reference occupancy. The protein name is not parsed for occupancies, so `name` can be
anything. Leave the cell empty, or omit the column, to record none. A single
`sampleworks-guidance` run takes the same value as `--altloc-occupancies 0.25occA_0.75occB`.

Every other column is named after a loss option and holds that protein's value for it. Any
option a loss declares can be a column (`--help` with a `--loss-type` lists them); paths resolve
against the CSV's directory, and an empty cell leaves the option unset. The columns each loss
needs:

| Loss                 | Required columns                                                                 |
| -------------------- | -------------------------------------------------------------------------------- |
| `real_space_density` | `density` (`.ccp4`, `.mrc`, `.map`), `resolution`                                |
| `structure_factor`   | `mtzfile` (`resolution` optional: truncates the MTZ)                             |
| `diffuse_bragg`      | `bragg_target` unless `bragg_weight` is 0; `diffuse_target` unless it is 1       |
| `bond_geometry`      | none                                                                             |

```csv
name,structure,density,resolution,sequence,altloc_occupancies
1abc,/data/structures/1abc.cif,/data/maps/1abc.ccp4,2.0,,
2xyz,/data/structures/2xyz.cif,/data/maps/2xyz.mrc,1.8,sequences/2xyz.fasta,
1VME_0.5occA_0.5occB,/data/structures/1vme.cif,/data/maps/1vme_0.5occA_0.5occB.ccp4,1.8,,0.5occA_0.5occB
```

**Choosing the loss.** The grid search takes the same `--loss-type` / `--loss-config`
as `sampleworks-guidance` (see [Losses](README.md#losses)). A column feeds every selected loss
that has an option of that name and is ignored by the others, so one CSV with `density`,
`mtzfile` and `resolution` columns serves density, structure-factor, and combined sweeps. Option
flags on the command line (e.g. `--bulk-solvent combined`) and values in a `--loss-config` file
apply to every protein and win over the CSV. A protein with a missing required option or an
invalid value (e.g. a non-positive `resolution`) fails the grid before any job is queued.

**Key arguments:**

| Argument                    | Description                                                | Default                     |
| --------------------------- | ---------------------------------------------------------- | --------------------------- |
| `--proteins`                | CSV of name/structure(/sequence/deposit_cif/altloc_occupancies) plus loss-option columns | required |
| `--loss-type`             | Loss to guide with; its option flags become available    | `real_space_density`        |
| `--loss-config`           | Loss configuration file, to combine losses              | none                        |
| `--models`                  | Model to run. One of `boltz1`, `boltz2`, `protenix`, `rf3` | required                    |
| `--scalers`                 | Guidance method(s) to sweep                                | `pure_guidance fk_steering` |
| `--ensemble-sizes`          | Space-separated values, e.g. `"1 4"`                       | `"1 2 4 8"`                 |
| `--gradient-weights`        | Space-separated values, e.g. `"0.1 0.2"`                   | `"0.01 0.1 0.2"`            |
| `--methods`                 | Boltz-2 sampling method (required for boltz2)              | `X-RAY DIFFRACTION`         |
| `--max-parallel`            | Parallel workers (default: number of GPUs)                 | `auto`                      |
| `--dry-run`                 | Print jobs without running them                            | off                         |
| `--force-all`               | Re-run including already-successful jobs                   | off                         |
| `--only-failed`             | Re-run only failed jobs                                    | off                         |
| `--only-missing`            | Run only jobs not yet started                              | off                         |
| `--disable-chiral-features` | Zero out RF3 chiral gradient features                      | off                         |
| `--track-chiral-features`   | Track RF3 chiral gradient magnitude                        | off                         |

> **Note**: Jobs are skipped if a `refined.cif` file already exists in the output directory.
> Some flags (e.g., `--use-tweedie`, `--gradient-normalization`) are not reflected in the
> directory structure, so changing them alone won't trigger a re-run. Use `--force-all` to
> re-run all jobs regardless. This is under active development and will likely change soon.

## Location and contents of results

Output layout: `grid_search_results/<protein>/<model>[_<method>]/<scaler>/ens<N>_gw<W>[_<losses>]/`

This layout is subject to change. Directory names are constructed as follows:

| Name      | Description                                                         |
| --------- | ------------------------------------------------------------------- |
| `protein` | a name for the protein, from the proteins.csv file described above. |
| `model`   | the model name, e.g. `boltz2` or `protenix`.                        |
| `method`  | the sampling method, e.g. `X-RAY DIFFRACTION` for Boltz-2.          |
| `scaler`  | the guidance method, e.g. `pure_guidance` or `fk_steering`.         |
| `N`       | the ensemble size.                                                  |
| `W`       | the gradient weight.                                                |
| `losses`  | the losses, joined by `+`; omitted for `real_space_density` alone.  |

The eval scripts read `N`, `W` and the `gd` steps from the directory name and ignore the
`losses` suffix; they take the loss from `loss_type` in `job_metadata.json` (absent in older runs,
which are treated as `real_space_density`).

In that directory, you will find the following files generated by Sampleworks
(in addition to model-specific files, e.g. the Boltz imput YAML file):

- refined.cif: the refined structure's mmCIF _atom_site loop.
- job_metadata.json: the full set of parameters used for this ensemble generation trial

The top of the output directory holds `results.json`, which lists everything the grid search produced. Each trial is added to it when the trial finishes. It holds:

- `config`: the options the grid search was run with.
- `trials`: one entry per trial, which is the trial's `job_metadata.json`.
- `trial_inputs`, `trial_outputs` and `files`: the input files and the refined CIF of each trial, with the path of each file. Paths inside the output directory, such as a refined CIF or a trial's `output_dir`, are relative to `results.json`, so a results directory can be copied elsewhere.
- `summary`: the number of trials, how many succeeded and failed, and how long the latest `run_grid_search` call took.

A trial that is run again in the same directory overwrites the previous one.

The output directory also holds `references.csv`. It lists the structure and the experimental data files used in a given guidance run. The evaluation scripts evaluate the outputs against these files (treating them as the "ground truth") by default. See [scripts/eval/EVALUATION.md](scripts/eval/EVALUATION.md) to evaluate against other data.

`job_metadata.json` also records what is needed to identify and repeat the trial:

- `seed`: the random seed of the trial. Without `--seed`, each trial picks a random seed. Pass a recorded seed with `--seed` to repeat a trial.
- `inputs`: the input files (structure, density, MSA, model configuration and deposited mmCIF), each with its MD5. The MSA is the one the trial used, whether it was passed in, fetched from the MSA server or read from the cache.
- `checkpoint_md5`: the MD5 of the model checkpoint file.
- `outputs`: the refined CIF with its MD5 and the model numbers of its ensemble members.
- `sampleworks_version`, `sampleworks_commit`, `source_md5` and `pixi_lock_md5`: the code that ran the trial. `source_md5` is one MD5 over `src/`, `run_grid_search.py`, `scripts/run_guidance_pipeline.py` and `pyproject.toml`. `sampleworks_commit` is empty when there is no `.git` folder.
- `trial_id`: a hash of the trial's settings, seed, input files and code. It does not depend on where or when the trial ran.

> Note: the `refined.cif` file contains _only_ the `_atom_site` loop. This means
> that it is not strictly a valid CIF file and may not be parseable by other programs.
> In particular, we know that it does not work with PDB-REDO scripts and may not work
> with some phenix scripts and programs. We currently have a script `sampleworks/scripts/patch_input_cif_files.py`
> that reconstructs the necessary information to make the CIF file parseable.
> We are tracking the issue https://github.com/prism-science/sampleworks/issues/68 and hope to fix it more generally soon.

## Finding and reading logs

The script `run_grid_search.py` actually creates and runs several subprocesses.
Its output primarily tells you where to find the rest of the output. The top of
the script output will look like this:

```log
2026-03-10 02:01:24.256 | INFO     | __main__:main:241 - Detected 2 GPUs: ['0', '1']
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:525 - ==================================================
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:526 - Starting grid search
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:527 - Models: boltz2
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:528 - Scalers: pure_guidance
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:529 - Ensemble sizes: 8
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:530 - Gradient weights: 0.1 0.2 0.5
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:531 - GD steps: 20
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:532 - Boltz2 methods: X-RAY DIFFRACTION
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:533 - Output directory: /data/results
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:534 - GPUs: ['0', '1']
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:535 - Dry run: False
2026-03-10 02:01:24.256 | INFO     | __main__:log_args:536 - ==================================================
2026-03-10 02:01:24.259 | INFO     | __main__:generate_and_filter_jobs:543 - Generated 600 total jobs
2026-03-10 02:01:24.259 | INFO     | __main__:generate_and_filter_jobs:545 - Checking job statuses...
2026-03-10 02:01:24.270 | INFO     | __main__:generate_and_filter_jobs:555 - Status: 570 successful, 2 failed, 28 not run
2026-03-10 02:01:24.270 | INFO     | __main__:generate_and_filter_jobs:570 - Running failed and un-run jobs (default): 30 jobs
2026-03-10 02:01:24.270 | INFO     | __main__:run_grid_search:147 - Running 30 jobs with 2 parallel workers
2026-03-10 02:01:24.271 | INFO     | __main__:run_grid_search:160 - Pickling worker job queue to /data/results/wjq_140704512577664.pkl
2026-03-10 02:01:24.271 | INFO     | __main__:run_grid_search:160 - Pickling worker job queue to /data/results/wjq_140704503117952.pkl
2026-03-10 02:01:24.271 | INFO     | __main__:run_grid_search:176 - Cleaning existing output directory: /data/results/5IMV_1.0occB/boltz2_X-RAY_DIFFRACTION/pure_guidance/ens8_gw0.1
2026-03-10 02:01:24.271 | INFO     | __main__:run_grid_search:176 - Cleaning existing output directory: /data/results/5MC8_1.0occB/boltz2_X-RAY_DIFFRACTION/pure_guidance/ens8_gw0.1
2026-03-10 02:01:24.463 | INFO     | __mp_main__:run_guidance_queue_script:226 - Running worker 0: ['pixi', 'run', '-e', 'boltz', 'python', '/app/scripts/run_guidance_pipeline.py', '--job-queue-path', '/data/results/wjq_140704512577664.pkl'] on GPU 0
2026-03-10 02:01:24.463 | INFO     | __mp_main__:run_guidance_queue_script:226 - Running worker 1: ['pixi', 'run', '-e', 'boltz', 'python', '/app/scripts/run_guidance_pipeline.py', '--job-queue-path', '/data/results/wjq_140704503117952.pkl'] on GPU 1
```

This output contains basic output about the conditions it is trying, how many GPUs are available,
how many jobs are being run, and where the output is being written.

> If you are running the script with a docker container,
> the output directory is `/data/results` inside the container.
> You would need to look at your docker command to know where that is (or is not)
> linked to your host machine.

As jobs complete, you will see rows like this:

```log
2026-03-10 02:09:10.038 | INFO     | __main__:run_grid_search:204 - SUCCESS (5IMV_1.0occB, boltz2, X-RAY DIFFRACTION, pure_guidance 15.5s): /data/results/5IMV_1.0occB/boltz2_X-RAY_DIFFRACTION/pure_guidance/ens8_gw0.1/run.log
2026-03-10 02:09:10.038 | INFO     | __main__:run_grid_search:204 - SUCCESS (5MC8_1.0occB, boltz2, X-RAY DIFFRACTION, pure_guidance 23.6s): /data/results/5MC8_1.0occB/boltz2_X-RAY_DIFFRACTION/pure_guidance/ens8_gw0.2/run.log
2026-03-10 02:09:10.038 | INFO     | __main__:run_grid_search:204 - SUCCESS (5MHX_1.0occB, boltz2, X-RAY DIFFRACTION, pure_guidance 37.2s): /data/results/5MHX_1.0occB/boltz2_X-RAY_DIFFRACTION/pure_guidance/ens8_gw0.5/run.log
```

which indicate where the log for a specific trial is located. Some debugging information
can be found in those `run.log` files.
However, if there is a serious failure you may not get that far, in which case you will need to look
at the "worker job queue" logs. To find these, find the lines that say "Job failed with exception" in
the output of `run_grid_search.py`, like this one:

```log
2026-03-10 02:03:32.641 | ERROR    | __main__:run_grid_search:216 - Job failed with exception: [Errno 2] No such file or directory: '/data/results/wjq_140011687126848.results.pkl'
```

The `wjq_140011687126848.results.pkl` file is the "worker job queue" results file.
There is a corresponding `wjq_140011687126848.pkl` which contains a `TrialList`
object that specifies the `Trials` that were attempted by a subprocess. The corresponding log file
in this example is `wjq_140011687126848.log`. This file will contain the traceback
of the exception that caused the "worker job queue" to fail. Looking through this file, you can
see what trial is actually being run by looking for lines like this one:

```log
2026-03-10 02:03:23.664 | INFO     | sampleworks.utils.guidance_script_utils:run_guidance_job_queue:589 - Running job 1/15: GuidanceConfig(protein='5I
MV_1.0occB', structure='/data/inputs/processed/5IMV/5IMV_single_001_density_input.cif', density='/data/inputs/occ_sweeps/1.0occB/density_maps/5IMV_1.0
occB_1.00A.ccp4', model_name='boltz2', guidance_type='pure_guidance', log_path='/data/results/5IMV_1.0occB/boltz2_X-RAY_DIFFRACTION/pure_guidance/ens8_gw0.
1/run.log', output_dir='/data/results/5IMV_1.0occB/boltz2_X-RAY_DIFFRACTION/pure_guidance/ens8_gw0.1', partial_diffusion_start=0.6, loss_order=2, resol
ution=1.0, device='cuda:0', gradient_normalization=True, em=False, guidance_start=0.0, augmentation=True, align_to_input=True)
```

which also gives you a path to the `run.log` file for that job. If that job fails, there will be
information both in `run.log` in the trial output directory, as well as below in the worker job
queue log.

If you encounter errors, please share the corresponding worker job queue log `wjq_*.log`
and `run.log` with us, as well as the CIF and map files that were used.
