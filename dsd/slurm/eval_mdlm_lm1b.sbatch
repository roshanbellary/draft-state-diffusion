#!/bin/bash
# Evaluate an upstream-layout MDLM LM1B checkpoint with the same sample
# metrics as eval_draft_lm1b.sbatch (see scripts/eval_mdlm_lm1b.py).
#
# Submit from dsd/:
#   sbatch slurm/eval_mdlm_lm1b.sbatch
# Reads WEIGHTS (a DiT-small safetensors state dict), writes results/lm1b/mdlm.json.
#SBATCH --job-name=eval-mdlm-lm1b
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f slurm/eval_mdlm_lm1b.sbatch ]] || { echo "submit from dsd/" >&2; exit 2; }
PYTHON="${PYTHON:-../text8/.venv/bin/python}"
WEIGHTS="${WEIGHTS:-checkpoints/mdlm_lm1b_emoe_baseline/model.safetensors}"
SOURCE="${SOURCE:-hf:ArsenyIvanov/mdlm-lm1b@b6ffec52c23c345150abe891380701350e7dd5c8 model.safetensors (third-party MDLM, LM1B wrapped, 1M steps, EMA)}"
OUT="${OUT:-results/lm1b/mdlm.json}"
NFE="${NFE:-16 32 64 128 256}"
NUM_SAMPLES="${NUM_SAMPLES:-1024}"
[[ -f "${WEIGHTS}" ]] || { echo "ERROR: ${WEIGHTS} not found" >&2; exit 2; }
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  weights=${WEIGHTS}"
nvidia-smi || true
GEN=()
[[ "${GEN_PPL:-1}" == "1" ]] && GEN=(--gen-ppl)
# shellcheck disable=SC2086
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # gpt2-large 404s on the Xet backend here
"${PYTHON}" -u scripts/eval_mdlm_lm1b.py --weights "${WEIGHTS}" --source "${SOURCE}" --out "${OUT}" \
    --nfe ${NFE} --num-samples "${NUM_SAMPLES}" --bound-mc "${BOUND_MC:-1}" ${GEN[@]+"${GEN[@]}"}
