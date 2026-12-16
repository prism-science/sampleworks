# Sampleworks

> [!WARNING]
> This repository is under active development. Please always use the latest version. If you encounter any problems, please [create an issue on GitHub](https://github.com/prism-science/sampleworks/issues) and include: the PDB ID, the CIF file you used, your density map(s), and log information.

> [!NOTE]
> We would welcome contributions from the community. We are most interested in:
>
> - new ModelWrappers for additional structure prediction models (especially smaller models which may be more steerable)
> - fast, differentiable modules to allow guidance from other experimental data modalities besides X-ray electron density.

**Sampleworks** is a Python framework for integrating generative biomolecular structure models with experimental data. Read our [blog post](https://prismscience.org/research/sampleworks-new-capabilities-for-structure-predictors) or [initial paper](https://thestacks.org/publications/sampleworks-release) for an introduction.

## Why sampleworks?

Biomolecular structure prediction and design models are currently trained on single state structures and fail to accurately predict the ensemble of conformations each macromolecule occupies. But there is still hope! Current models show promise in capturing the underlying distribution of realistic macromolecular structures. We want to utilize the prior represented in these models and experimental observations to improve the sampling of the underlying ensemble present in the experiment and use this information to both understand biomolecular function and improve ensemble prediction.

Currently, each structure prediction model has a different implementation, requiring bespoke boilerplate code to plug each model into experimental guidance. Our goal is to resolve this and expand the experimental methods we can provide guidance with. This will open new opportunities for model evaluation directly against experimental data, and help unlock new sources of data for training the next generation of biomolecular structure predictors.

## Citation

If you use **sampleworks**, please cite:

Chrispens, K., Collins, M., Mai, D., Wankowicz, S. A., Fraser, J. S., & van den Bedem, H. (2026). sampleworks: A Modular Platform for Experimentally Guided Biomolecular Ensemble Generation. https://doi.org/10.82153/jkxj-tw08

## Installation

**Requirements**: Linux x86-64, CUDA 12, Python ≥ 3.11, < 3.14

> **Note**: macOS (arm64) is supported for local development. The environments that pull CUDA builds are `linux-64` only; `pixi install -a` installs the rest, which is enough to develop and test most of the codebase.

### 1. Install Pixi

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

### 2. Clone and install

```bash
git clone git@github.com:prism-science/sampleworks.git
cd sampleworks
```

Sampleworks is split across several Pixi environments: one per generative model, plus environments for analysis and development. For a complete list, run `pixi workspace environment list`. To install all that are compatible with your machine, run:

```bash
pixi install -a
```

Alternatively, install only what you need:

```bash
pixi install -e boltz         # Boltz-1 / Boltz-2
pixi install -e protenix      # Protenix
pixi install -e rf3           # RosettaFold3
pixi install -e protpardelle  # Protpardelle
pixi install -e bioemu2       # BioEmu2
```

### 3. Download model checkpoints

**Boltz-1 and Boltz-2** (stored in `~/.boltz/`):

```bash
pixi run -e boltz python -c "
from boltz.main import download_boltz1, download_boltz2
import pathlib
cache = pathlib.Path('~/.boltz/').expanduser()
download_boltz1(cache)
download_boltz2(cache)
"
```

**Protenix**: checkpoint is downloaded automatically on first use.

**RosettaFold3** (RF3): see the [RC-Foundry repository](https://github.com/RosettaCommons/foundry) for instructions. Default path: `~/.foundry/checkpoints/rf3_foundry_01_24_latest.ckpt`

**Protpardelle**: the checkpoint is not auto-resolved, so pass `--model-checkpoint` explicitly. The model config YAML defaults to the bundled `cc89_epoch415.yaml`; override it with `--protpardelle-config-path`. If the wrapper fails to import, set `PROTPARDELLE_MODEL_PARAMS` to the model-params directory.

**BioEmu2**: download the `bioemu2-preview` checkpoint (2 GB) and its `config.yaml` from
[Hugging Face](https://huggingface.co/microsoft/bioemu2), then pass the `checkpoint.ckpt` path
with `--model-checkpoint` or `BIOEMU2_CHECKPOINT`. `config.yaml` must sit in the same directory.

```bash
pixi run -e bioemu2 hf download microsoft/bioemu2 \
    --include "checkpoints/bioemu2-preview/*" --local-dir ~/.bioemu2
export BIOEMU2_CHECKPOINT=~/.bioemu2/checkpoints/bioemu2-preview/checkpoint.ckpt
```

The released checkpoint needs a CUDA GPU (it uses cuEquivariance kernels). BioEmu2 is
released for research use; see its [model card](https://github.com/microsoft/bioemu2/blob/main/MODEL_CARD.md).

## Quick Start

Run Boltz-2 pure guidance on the included 1VME example:

```bash
pixi run -e boltz sampleworks-guidance \
    --model boltz2 \
    --guidance-type pure_guidance \
    --protein 1VME \
    --model-checkpoint ~/.boltz/boltz2_conf.ckpt \
    --structure tests/resources/1vme/1vme_final_carved_edited_0.5occA_0.5occB.cif \
    --density tests/resources/1vme/1vme_final_carved_edited_0.5occA_0.5occB_1.80A.ccp4 \
    --resolution 1.8 \
    --output-dir output/boltz2_pure_guidance \
    --guidance-start 0.65 \
    --ensemble-size 4 \
    --gradient-normalization \
    --augmentation \
    --align-to-input
```

Output files appear in `output/boltz2_pure_guidance/`: `refined.cif` (final ensemble), `losses.txt`, `trajectory/`, `run.log`.

#### Residue numbering in output files

Structure predictors may renumber residues or add residues that are not modeled in the input. To address the potential numbering/identifier mismatches that this might cause, *sampleworks* writes CIF outputs using matched chain, residue, and entity ids from the input. A saved residue should have the same author and label ids as the input CIF, and it also has the `entity`, `entity_poly`, `entity_poly_seq`, `struct_asym`, `pdbx_poly_seq_scheme` and `pdbx_nonpoly_scheme` rows for all the molecules in the written file.

The ids are read from the PDB entry of the input structure:

- By default, *sampleworks* downloads the entry named by `--protein` from RCSB and caches it in `~/.sampleworks/rcsb`. `--protein` is a PDB id, and it may be followed by occupancy tokens (e.g. `1VME_0.5occA_0.5occB`).
- To use a local mmCIF instead, pass `--deposit-cif <file>`. This is useful if the structure is not in the PDB or the machine has no network access. The file must have the `entity`, `entity_poly`, `entity_poly_seq`, `struct_asym` and `pdbx_poly_seq_scheme` categories. If the file cannot be used, the run stops before sampling starts.
- If the ids cannot be matched, the run still saves its coordinates. This happens if `--protein` is not a PDB id, the entry cannot be downloaded, or the structure does not fit the entry. The outputs then keep the model's own numbering, and a warning is written to `run.log`.

### CLI reference

`sampleworks-guidance` is the unified command-line interface for running guidance on a single structure.

**Required arguments:**

| Argument          | Description                                                               |
| ----------------- | ------------------------------------------------------------------------- |
| `--model`         | `boltz1`, `boltz2`, `protenix`, `rf3`, `protpardelle`, or `bioemu2`       |
| `--guidance-type` | `pure_guidance`, `fk_steering`, or `latent_opt`                           |
| `--protein`       | Protein identifier (should match naming used in grid search / evaluation) |
| `--structure`     | Path to input structure file (CIF)                                        |
| `--density`       | Path to density map (CCP4/MRC/MAP) — required by the default loss         |
| `--resolution`    | Map resolution in Angstroms — required by the default loss                |

**Optional arguments:**

| Argument        | Description                                                                                                  |
| --------------- | ------------------------------------------------------------------------------------------------------------ |
| `--deposit-cif` | mmCIF to read chain, residue and entity ids from. Defaults to the RCSB entry of `--protein`.                    |

Model-specific arguments (e.g. `--method` for boltz2, `--msa-path` for rf3, `--bioemu2-mode` for bioemu2) and guidance-type-specific arguments (e.g. `--num-particles` for fk_steering) are included automatically. Run `sampleworks-guidance --model <model> --guidance-type <type> --help` to see all available options.

#### Selecting a model

The `--model` flag chooses which generative model guides the run. The value also decides
which Pixi environment you must run in, since each model's dependencies are isolated. Pass
the name exactly as shown below:

| `--model`      | Model          | Pixi environment | Checkpoint                                                                   |
| -------------- | -------------- | ---------------- | --------------------------------------------------------------------------- |
| `boltz1`       | Boltz-1        | `boltz`          | `~/.boltz/boltz1_conf.ckpt`                                                  |
| `boltz2`       | Boltz-2        | `boltz`          | `~/.boltz/boltz2_conf.ckpt`                                                  |
| `protenix`     | Protenix       | `protenix`       | auto-downloaded on first use                                                |
| `rf3`          | RosettaFold3   | `rf3`            | `~/.foundry/checkpoints/rf3_foundry_01_24_latest.ckpt`                       |
| `protpardelle` | Protpardelle   | `protpardelle`   | pass `--model-checkpoint` explicitly (not auto-resolved)                     |
| `bioemu2`      | BioEmu2        | `bioemu2`        | pass `--model-checkpoint` or set `BIOEMU2_CHECKPOINT` (see above)            |

Run with `pixi run -e <environment>`, matching the environment column to your chosen model. For
example, to guide with Protenix instead of Boltz-2, swap both the environment and the model name:

```bash
pixi run -e protenix sampleworks-guidance \
    --model protenix \
    --guidance-type pure_guidance \
    --protein 1VME \
    --structure tests/resources/1vme/1vme_final_carved_edited_0.5occA_0.5occB.cif \
    --density tests/resources/1vme/1vme_final_carved_edited_0.5occA_0.5occB_1.80A.ccp4 \
    --resolution 1.8 \
    --output-dir output/protenix_pure_guidance \
    --guidance-start 0.65 \
    --ensemble-size 4 \
    --gradient-normalization \
    --augmentation \
    --align-to-input
```

`boltz1` and `boltz2` share the `boltz` environment, so switching between them only changes
`--model` (and their checkpoint). Not every model supports every `--guidance-type`; latent
optimization (`latent_opt`), for instance, is available for `protenix`, `rf3`, and `boltz1`.

MSAs fetched from the MSA server are cached in `~/.sampleworks/msa`; set `MSA_CACHE_DIR` to cache them elsewhere. BioEmu2 fetches through its own client and cache instead (`BIOEMU2_MSA_CACHE`; see [docs/BIOEMU2_INTEGRATION.md](docs/BIOEMU2_INTEGRATION.md)).

### Latent optimization (IT-opt)

`--guidance-type latent_opt` optimizes the model's cached post-trunk latents — the single
representation `s` and the pair representation `z` — against the loss, rather than nudging
coordinates. No model weights are trained. Available for `protenix`, `rf3` and `boltz1`.

```bash
pixi run -e protenix sampleworks-guidance \
    --model protenix \
    --guidance-type latent_opt \
    --protein 1VME \
    --structure 1vme.cif \
    --density 1vme_1.80A.ccp4 \
    --resolution 1.8 \
    --ensemble-size 4 \
    --which-latent pair \
    --outer-steps 2
```

| Argument               | Description                                               | Default |
| ---------------------- | --------------------------------------------------------- | ------- |
| `--which-latent`       | Which latent to optimize: `single`, `pair`, or `both`     | `pair`  |
| `--learning-rate`      | Adam learning rate                                        | `0.05`  |
| `--outer-steps`        | Optimization rounds, fresh prior noise each               | `2`     |
| `--anchor-weight`      | Penalty on drift from the trunk baseline; `0` disables it | `0.0`   |
| `--max-grad-norm`      | Per-latent gradient clip                                  | `1.0`   |

See [docs/IT_OPT_DESIGN.md](docs/IT_OPT_DESIGN.md) for the algorithm and the per-model gradient
readiness table, and [docs/IT_OPT_TESTING.md](docs/IT_OPT_TESTING.md) for how to run and debug it.

### Losses

`--loss-type` chooses what the run is guided by, and each loss brings its own options:

| Loss                           | Guided by                                                              | Its options                                                                                    |
| ------------------------------ | ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `real_space_density` (default) | Fit to a density map                                                   | `--density`, `--resolution`, `--loss-order`, `--em`, `--scattering-table`, `--allow-torch-fallback` |
| `structure_factor`             | Fit to structure-factor amplitudes from an MTZ                         | `--mtzfile`, `--expcolumns`, `--resolution`, `--bulk-solvent`, `--scattering-factor-mode`, ... |
| `diffuse_bragg`                | Fit to Bragg amplitudes and anisotropic diffuse intensities (lunus.sf) | `--bragg-target`, `--diffuse-target`, `--bragg-weight`, `--resolution`, ...                    |
| `bond_geometry`                | Bond-length and steric-clash penalty; combine with a data loss         | `--bond-tolerance`, `--clash-padding`, `--bond-power`                                          |
| `ccd_bounds`                   | Distances outside CCD (RDKit) bounds; combine with a data loss         | `--bond-buffer`, `--angle-buffer`, `--clash-buffer`                                            |
| `molprobity`                   | Soft MolProbity score; combine with a data loss                        | `--outlier-softness`, `--skip-polar-pairs`, `--clash-chunk-size`                               |

```bash
sampleworks-guidance --model boltz2 --guidance-type pure_guidance \
    --protein 1VME --structure 1vme.cif \
    --loss-type structure_factor --mtzfile 1vme.mtz --bulk-solvent combined \
    --gradient-normalization
```

To combine losses, or to keep loss settings in version control, describe them in a file
(YAML, JSON, or TOML) and pass `--loss-config losses.yaml`:

```yaml
real_space_density:
  weight: 0.4
  loss_options:
    density: 1vme.ccp4
    resolution: 1.8
structure_factor:
  weight: 0.6
  loss_options:
    mtzfile: 1vme.mtz
    bulk_solvent: combined
```

Weights default to `1/N` when omitted, so combining losses leaves the meaning of the
guidance step size intact.

`bond_geometry` scores no experimental data, so it is meant as a second term that keeps guidance
from stretching bonds or packing atoms into clashes to improve the data fit. Its penalty is a sum
over every bond and atom pair, so it usually needs a much smaller weight than the data loss. The
weight below was tuned for `latent_opt`, where it is the smallest that brought mean clash back to
the unguided baseline without losing the density gain (`1e-3` reaches median clash 0 but reduces
altloc diversity). Treat it as a starting point for `pure_guidance` and `fk_steering`, where it
has not been tuned:

```yaml
real_space_density:
  weight: 1.0
  loss_options:
    density: 1vme.ccp4
    resolution: 1.8
bond_geometry:
  weight: 5.0e-5
```

A `weight_schedule` phases a loss in over the guided steps: its weight is off before `start`,
rises linearly to full at `end`, and stays full after (fractions of the guided steps, 0 at the
first and 1 at the last; `start == end` switches it on in one step). Adding this to the
`bond_geometry` entry above turns it on for the last 40% of guided steps only:

```yaml
  weight_schedule:
    start: 0.6
    end: 1.0
```

`ccd_bounds` and `molprobity` are the two structure-quality terms of DEER-guided Boltz-2
(Kao, Meiler & Mchaourab, bioRxiv 2026.10.29.762916), and like `bond_geometry` they score no
data. `ccd_bounds` is a linear flat-bottom penalty on every intra-residue distance (bonds, 1-3
pairs, and a floor on other pairs) and the peptide junction, outside RDKit's bounds for the CCD
component widened by the buffers. `molprobity` keeps the form and weights of the MolProbity score
with soft heavy-atom versions of its clashscore, rotamer outliers, and Ramachandran outliers; it
has no bond-length or angle term, so pair it with `ccd_bounds` or `bond_geometry` when bonds can
stretch. With `real_space_density` at weight 1.0 in noise-space `pure_guidance`, `ccd_bounds` at
`8e-3` (default buffers) or `3e-3` (buffers `0.05`) and `molprobity` at `0.1` give coordinate
gradients about the size of `bond_geometry` at `1e-2`:

```yaml
real_space_density:
  weight: 1.0
  loss_options:
    density: 1vme.ccp4
    resolution: 1.8
ccd_bounds:
  weight: 3.0e-3
  loss_options:
    bond_buffer: 0.05
    angle_buffer: 0.05
```

## Grid Search

`run_grid_search.py` sweeps a model across scalers, ensemble sizes, and gradient weights:

```bash
pixi run -e boltz python run_grid_search.py \
    --proteins proteins.csv \
    --models boltz2 \                # options: boltz1, boltz2, protenix, rf3, protpardelle (make sure env aligns!)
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
amino-acid string or a path to a FASTA file (relative paths resolve against the CSV's directory). For a structure with several protein chains, give one sequence per chain in the structure's chain order, either as `SEQ:SEQ` or as one FASTA record per chain; ligands keep their definitions from the structure. Leave it empty to use the structure's own sequence.

The optional `deposit_cif` column is the path to an mmCIF for that protein, as with `--deposit-cif`. Relative paths are resolved against the CSV's directory. If it is empty, the RCSB entry named by `name` is used.

The optional `altloc_occupancies` column gives the occupancy of each altloc (alternate
conformation) in that protein's experimental data, written as `0.25occA_0.75occB`; for a synthetic
map, these are the occupancies it was made with. It is recorded as `altloc_occupancies` in each
run's `job_metadata.json` and in `results.json`, and evaluation uses it as the reference
occupancy. The protein name is not parsed for occupancies, so `name` can be anything. Leave the
cell empty, or omit the column, to record none. A single `sampleworks-guidance` run takes the same
value as `--altloc-occupancies 0.25occA_0.75occB`.

Every other column is named after a loss option and holds that protein's value for it. The
default `real_space_density` loss needs `density` (`.ccp4`, `.mrc`, `.map`) and `resolution`:

```csv
name,structure,density,resolution,sequence
1abc,/data/structures/1abc.cif,/data/maps/1abc.ccp4,2.0,
2xyz,/data/structures/2xyz.cif,/data/maps/2xyz.mrc,1.8,sequences/2xyz.fasta
```

**Choosing the loss.** The grid search takes the same `--loss-type` / `--loss-config`
as `sampleworks-guidance` (see [Losses](#losses)). With
`--loss-type structure_factor` the CSV needs an `mtzfile` column; with `diffuse_bragg`,
`bragg_target` and/or `diffuse_target`. A column feeds every selected loss that has an option of
that name and is ignored by the others, so one CSV with `density`, `mtzfile` and `resolution`
columns serves density, structure-factor, and combined sweeps. Option flags on the command line
(e.g. `--bulk-solvent combined`) and values in a `--loss-config` file apply to every protein and
win over the CSV. A protein missing a required option fails the grid before any job is queued.

**Key arguments:**

| Argument             | Description                                                | Default                     |
| -------------------- | ---------------------------------------------------------- | --------------------------- |
| `--proteins`         | CSV of name/structure(/sequence) plus loss-option columns | required                    |
| `--loss-type`      | Loss to guide with; its option flags become available    | `real_space_density`        |
| `--loss-config`    | Loss configuration file, to combine losses              | none                        |
| `--models`           | Model to run. One of `boltz1`, `boltz2`, `protenix`, `rf3`, `protpardelle` | required    |
| `--scalers`          | Guidance method(s) to sweep                                | `pure_guidance fk_steering` |
| `--ensemble-sizes`   | Space-separated values, e.g. `"1 4"`                       | `"1 2 4 8"`                 |
| `--gradient-weights` | Space-separated values, e.g. `"0.1 0.2"`                   | `"0.01 0.1 0.2"`            |
| `--methods`          | Boltz-2 sampling method (required for boltz2)              | `X-RAY DIFFRACTION`         |
| `--max-parallel`     | Parallel workers (default: number of GPUs)                 | `auto`                      |
| `--dry-run`          | Print jobs without running them                            | off                         |
| `--force-all`        | Re-run including already-successful jobs                   | off                         |
| `--only-failed`      | Re-run only failed jobs                                    | off                         |
| `--only-missing`     | Run only jobs not yet started                              | off                         |

Output layout: `grid_search_results/<protein>/<model>[_<method>]/<scaler>/ens<N>_gw<W>[_<losses>]/`

> **Note**: Jobs are skipped if a `refined.cif` file already exists in the output directory. Some flags (e.g., `--use-tweedie`, `--gradient-normalization`) are not reflected in the directory structure, so changing them alone won't trigger a re-run. Use `--force-all` to re-run all jobs regardless. This is under active development and will likely change soon.

Evaluation and metrics scripts can be run through `run_analysis`; see the ACTL
section below and `scripts/eval/EVALUATION.md`.

## Running preset experiments on ACTL (`run_experiments`)

This section is Astera-specific: it assumes access to ACTL, the internal Harbor
image registry, and the `diffuse-shared` PVC. External users can run the same
TOML presets with `sampleworks-runs` or `python -m sampleworks.runs.cli` after
setting equivalent local paths for `DATA_DIR`, `PROTEINS_CSV`, `RESULTS_DIR`,
`MSA_CACHE_DIR`, and model checkpoints.

Start an 8-GPU ACTL machine named `sampleworks` with the private Astera
`sampleworks` image alias and the shared data volume mounted:

```bash
actl pod up sampleworks --profile 8x --image sampleworks --storage shared --pvc-size 200Gi --yes
```

Keep that terminal open; it maintains sync and SSH. From another terminal:

```bash
actl pod status sampleworks
# copy the `ssh:` line, then run it, for example:
ssh workspace.actl-ws-<user>-sampleworks.devspace
cd /home/dev/workspace
```

The main command is `run_experiments`. It reads TOML presets and launches the
right `run_grid_search.py` jobs, pixi environments, GPU assignments, logs,
results directory, and MSA cache.

```bash
export DATA_DIR=/mnt/diffuse-shared/raw/sampleworks/initial_dataset_40_occ_sweeps
export PROTEINS_CSV="$DATA_DIR/proteins.csv"
export SAMPLEWORKS_ACTL_RUN_NAME="$(hostname -s)"

run_experiments --list        # show available presets (does not require DATA_DIR)
run_experiments --show rf3    # inspect what will run
run_experiments --dry-run rf3 # print commands without running
run_experiments rf3           # run the standalone RF3 preset
run_experiments boltz         # run Boltz2 X-ray + Boltz2 MD
run_experiments boltz1        # run standalone Boltz1
run_experiments protenix      # run the standalone Protenix preset
run_experiments full_8gpu     # run the full 8-GPU comparison preset
```

The default `full_8gpu` preset runs Boltz2 XRD, Boltz2 MD, RF3, and Protenix in
parallel. Run a subset with:

```bash
run_experiments full_8gpu --jobs rf3,protenix
```

Standalone presets are available for each model/model family: `boltz`,
`boltz1`, `boltz2`, `boltz2_xrd`, `boltz2_md`, `rf3`, and `protenix`.
Additional comparison presets include `protenix_dual`, `rf3_protenix`, and RF3
variants. Single-job presets default to `gpu_count = 8`, so on an 8-GPU pod
they use the whole machine.

Presets live in `experiments/*.toml` in your local checkout and on the pod at
`/home/dev/workspace/experiments/*.toml`. To modify an experiment, edit or copy
a preset locally, let ACTL sync it, then run it by name or path:

```bash
cp experiments/rf3_partial.toml experiments/my_rf3.toml
# edit experiments/my_rf3.toml locally
run_experiments --preset my_rf3
```

For one-off changes, use `--set` instead of editing TOML:

```bash
run_experiments rf3 --set jobs.rf3.gpu_count=4
run_experiments rf3 --set jobs.rf3.args.gradient-weights="0.0 0.01 0.02"
```

Presets usually declare `gpu_count = N`, not fixed GPU IDs. The runner assigns
visible GPUs automatically in job order, so the same preset works on different
pod sizes and fails fast if the pod has fewer visible GPUs than requested. Use
explicit `gpus = "0,1"` only when you need to pin a job to specific devices; the
runner validates those IDs before launching jobs.

Set `DATA_DIR` and `PROTEINS_CSV` explicitly for each run so they are captured in
the shell history and launch logs. Checkpoints default to
`/mnt/diffuse-shared/raw/checkpoints` when those files exist, results go to
`/mnt/diffuse-shared/results/sampleworks/<pod>/<target>/`, and MSA caches go to
`/mnt/diffuse-shared/cache/sampleworks/msa`. Override with `RESULTS_DIR`,
`MSA_CACHE_DIR`, or model-specific checkpoint variables before running.

The ACTL image contains baked pixi environments under `/app/.pixi`. If your
synced branch changes `pyproject.toml` or `pixi.lock`, `run_experiments` stops
with a clear error instead of mutating the baked environment. For dependency
debugging only, opt into an on-pod pixi update with
`RUNTIME_PIXI=1 run_experiments ...`; reproducible scientist runs should use a
rebuilt image instead (a new `sampleworks` pin in the actl catalog).

## Running preset analyses on ACTL (`run_analysis`)

`run_analysis` uses the same TOML runner as `run_experiments`, but loads presets
from `analyses/*.toml` and runs the scripts under `scripts/eval/`.
The `analyze_grid_search`, `all`, and `external_tools` presets first run a sequential
`patch_outputs` pre-job, which creates `refined-patched.cif` files from each
`refined.cif` before the evaluation jobs start.

```bash
export GRID_SEARCH_RESULTS_DIR=/mnt/diffuse-shared/results/sampleworks/<pod>/full_8gpu
export GRID_SEARCH_INPUTS_DIR=/mnt/diffuse-shared/raw/sampleworks/initial_dataset_40_occ_sweeps
export PROTEIN_CONFIGS_CSV="$GRID_SEARCH_INPUTS_DIR/protein_analysis_config.csv"

run_analysis --list
run_analysis --dry-run analyze_grid_search --jobs rscc
run_analysis analyze_grid_search --jobs rscc,lddt
run_analysis altloc_find
run_analysis altloc_classify
run_analysis all  # includes tortoize and phenix.clashscore jobs
```

Use `--set` for one-off changes, for example
`run_analysis analyze_grid_search --jobs rscc --set jobs.rscc.gpus=0`. If your
input layout differs from the default
`processed/{pdb_id}/{pdb_id}_single_001_density_input.cif`, override the patch
pre-job with `--set defaults.PATCH_INPUT_PDB_PATTERN='{pdb_id}/{pdb_id}_original.cif'`.
When patched CIFs already exist, add `--skip-pre-jobs` to rerun analyses without
repeating the patching step.
The `altloc_find` and `altloc_classify` presets are independent of grid-search
outputs; override `ALTLOC_ANALYSIS_DIR` and `ALTLOC_INPUTS_DIR` when their input
or output roots differ from the defaults.

## Docker

Sampleworks now has a two-layer image split:

1. `Dockerfile` builds the regular public `pixi-with-checkpoints` image.
2. `Dockerfile.astera` builds the private Astera overlay with EXT, Dynamic PDB
   CLI, and small workspace conveniences, using the public
   `pixi-with-checkpoints` image as its base.

Image names:

| Purpose                    | Image (Harbor `diffuse` project)                                                   |
| -------------------------- | ---------------------------------------------------------------------------------- |
| Model checkpoints          | `diffuse/sampleworks-checkpoints`, built by `checkpoints.yml`                      |
| Sampleworks runtime        | `diffuse/pixi-with-checkpoints-public`                                             |
| Astera/ACTL runtime        | `sampleworks` alias; run `actl pod images` for the resolved, digest-pinned ref     |

Tags in the `diffuse` project are immutable, so CI publishes no moving tags:
both runtime images get `sha-<short-sha>` on `main` and the semver tags on a
release, and the checkpoints image gets a tag unique to its run.

The Astera image is always built from the exact public `sha-<short-sha>` image
produced earlier in the same workflow run, then adds EXT, Dynamic PDB CLI, and
small workspace tools on top.

CI configuration variables:

| Variable                         | Purpose                                                                                                                                  |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `SAMPLEWORKS_CHECKPOINTS_IMAGE`  | **Required.** Digest-pinned Harbor path of the checkpoints image, without the registry host, as printed in the `checkpoints.yml` summary |
| `SAMPLEWORKS_CUDA_BASE_IMAGE`    | Optional digest-pinned CUDA base override                                                                                                |

The checkpoints image is rebuilt from upstream sources: `docker/checkpoint-image/manifest.tsv`
lists every file's URL and sha256, and the build fails on any mismatch.

One CI secret, `ASTERA_REGISTRY`, holds the internal registry host. It is a
secret rather than a variable because this repo is public, which makes its
Actions logs public, and only secrets are masked there. Log masking is
substring-based, so keeping the secret to the bare host masks it inside every
longer image ref while leaving paths and digests readable when a build fails.
The CI jobs fail fast when it is unset.

Build the public image locally:

```bash
docker build --platform linux/amd64 \
  --build-arg CHECKPOINTS_IMAGE=<checkpoint-image-ref> \
  -t pixi-with-checkpoints:local \
  .
```

Build the Astera overlay locally after a public image is available. Set
`ASTERA_REGISTRY` to the internal registry host (same value as the CI
repository secret):

```bash
docker build --platform linux/amd64 \
  -f Dockerfile.astera \
  --build-arg PIXI_WITH_CHECKPOINTS_IMAGE=pixi-with-checkpoints:local \
  -t "${ASTERA_REGISTRY}/diffuse/pixi-with-checkpoints:local" \
  .
```

For local public builds, pass `CHECKPOINTS_IMAGE` as a digest-pinned checkpoints
image ref, or build one first with
`docker build --platform linux/amd64 -t sampleworks-checkpoints:local docker/checkpoint-image`.
In CI, both runtime builds pull from and push to Harbor over Astera's tailnet.

## Development

For lightweight source-checkout development, use [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group dev
uv run sampleworks-guidance --help
uv run pytest tests -m 'not slow and not gpu'
```

Additional uv dependency groups are available for development and analysis:

```bash
uv sync --group dev
uv sync --group analysis
uv sync --group test
```

The existing GPU model environments are split by model, e.g. `boltz-dev`,
`protenix-dev`, `rf3-dev`, `bioemu2-dev`. To install dev dependencies and run tests there:

```bash
pixi install -e [model]-dev    # add pytest, ruff, ty
pixi run -e [model]-dev all-tests  # run tests
pixi run test-all            # run all tests across all environments
```

**Prek hooks** (various formatting, ruff + ty type checking):

```bash
pixi run -e [model]-dev prek install
pixi run -e [model]-dev prek install --hook-type commit-msg
pixi run -e [model]-dev prek run --all-files
```

See [`tests/README.md`](tests/README.md) for full testing instructions.

## macOS (experimental)

On macOS, use uv for source-checkout development and avoid Linux/CUDA-only model
extras unless you know they are supported on your machine:

```bash
brew install uv
uv sync --group dev
uv run pytest tests -m 'not slow and not gpu'
```

`protenix` currently requires `triton`/NVIDIA GPU support and is not expected to
work on macOS. Some RF3/Boltz workflows may also require Linux/CUDA packages.

## Commit Messages

This project uses [Conventional Commits](https://www.conventionalcommits.org/) to automate versioning and changelog generation. Format:

```
<type>(<scope>): <summary>
```

Common types: `feat`, `fix`, `docs`, `refactor`, `chore`, `test`, `perf`. A commitizen pre-commit hook validates messages at commit time. See [AGENTS.md](AGENTS.md#release-process) for full details.
