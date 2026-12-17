#!/usr/bin/env bash
# 5SOP guided by two-state distance restraints alone, r6 against per-member reduction.
#
# Two BioEmu2 arms on the GPUs the restraint-only 6DUR runs are not using:
#   GPU 2  r6    restraints reduced across the ensemble; a split ensemble scores best
#   GPU 3  mean  restraints reduced per member; a single-state ensemble scores best
#
# Everything else is held equal, so a difference between the arms is the reduction and
# nothing else. No density term in either.
set -uo pipefail

WORKSPACE=/home/dev/workspace
# GUIDANCE_START=1.0 gates guidance off entirely (int(1.0 * 200) is past the last step),
# which is how the unguided control is run: everything else identical, no restraint applied.
RUN_TAG=${RUN_TAG:-5SOP_runs}
RESULTS_ROOT=/mnt/diffuse-shared/marcus/itopt_potts_2026-12/two_state_controls/${RUN_TAG}
LOG_DIR="${RESULTS_ROOT}/logs"
PROTEINS="${RESULTS_ROOT}/proteins_5SOP.csv"

GUIDANCE_START=${GUIDANCE_START:-0.6}
OUTER_STEPS=20
ENSEMBLE_SIZE=8
NUM_DIFFUSION_STEPS=200
LEARNING_RATE=0.05
PIXI_ENV=bioemu2
PREFIX="/app/.pixi/envs/${PIXI_ENV}"

SYNTH=/mnt/diffuse-shared/synthetic_initial_40/pdbfixer_11022026

mkdir -p "${LOG_DIR}"
cat > "${PROTEINS}" <<CSV
name,structure,density,resolution,bragg_target
5SOP_0.5occA_0.5occB,${SYNTH}/guidance_input_structures/5SOP_altlocA_occ1_b20.cif,${SYNTH}/synthetic_data/5SOP/5SOP_merged_AB_b20_1.00A_lunus_fprotein_fullrefl.ccp4,1.0,${SYNTH}/synthetic_data/5SOP/5SOP_merged_AB_b20_1.00A_lunus_fprotein.mtz
CSV

cd "${WORKSPACE}" || exit 1

launch_arm() {
    local gpu=$1 loss_name=$2
    local tag="bioemu2__${loss_name}__gs${GUIDANCE_START}"
    local out_dir="${RESULTS_ROOT}/${loss_name}"
    mkdir -p "${out_dir}"

    echo "[$(date -Is)] start ${tag} on GPU ${gpu} -> ${out_dir}" | tee -a "${LOG_DIR}/${tag}.log"

    CUDA_VISIBLE_DEVICES="${gpu}" \
    PATH="${PREFIX}/bin:${PATH}" \
    PYTHONPATH="${WORKSPACE}/src" \
    TORCH_EXTENSIONS_DIR="/scratch/torchext/${PIXI_ENV}" \
        "${PREFIX}/bin/python" run_grid_search.py \
            --proteins "${PROTEINS}" \
            --model bioemu2 \
            --model-checkpoint /checkpoints/bioemu2-preview/checkpoint.ckpt \
            --scalers latent_opt \
            --which-latent both \
            --learning-rate "${LEARNING_RATE}" \
            --outer-steps "${OUTER_STEPS}" \
            --ensemble-sizes "${ENSEMBLE_SIZE}" \
            --gradient-weights "0.0" \
            --num-diffusion-steps "${NUM_DIFFUSION_STEPS}" \
            --guidance-start "${GUIDANCE_START}" \
            --loss-config "experiments/losses/${loss_name}.yaml" \
            --output-dir "${out_dir}" \
            --max-parallel 1 \
            --jobs-per-gpu 1 \
            --align-to-input \
            --augmentation \
            --only-missing \
        >> "${LOG_DIR}/${tag}.log" 2>&1

    echo "[$(date -Is)] finished ${tag} exit $?" | tee -a "${LOG_DIR}/${tag}.log"
}

ARMS=("${@:-ensemble_contacts_r6 ensemble_contacts_mean}")
gpu=2
for arm in ${ARMS[@]}; do
    launch_arm "${gpu}" "${arm}" &
    gpu=$((gpu + 1))
done
wait
echo "[$(date -Is)] both 5SOP ensemble-contacts arms done"
