#!/bin/bash
# Evaluate one finished arm: full-test bound / PPL, then samples at each NFE.
#
# Submit from dsd/:
#   sbatch --export=ALL,ARM=uniform    slurm/eval_draft_lm1b.sbatch
#   sbatch --export=ALL,ARM=spike_half slurm/eval_draft_lm1b.sbatch
# Reads checkpoints/draft_lm1b_${ARM}/final.pt (written when the run reaches
# max_steps), writes results/lm1b/${ARM}.json.
# GEN_PPL=1 (default) scores samples with GPT-2 Large; if compute nodes are
# offline, pre-download it on a login node:
#   ../text8/.venv/bin/python -c "import transformers as t; t.AutoModelForCausalLM.from_pretrained('gpt2-large'); t.AutoTokenizer.from_pretrained('gpt2-large')"
#SBATCH --job-name=eval-draft-lm1b
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f slurm/eval_draft_lm1b.sbatch ]] || { echo "submit from dsd/" >&2; exit 2; }
PYTHON="${PYTHON:-../text8/.venv/bin/python}"
ARM="${ARM:?set ARM=uniform or ARM=spike_half}"
CKPT="${CKPT:-checkpoints/draft_lm1b_${ARM}/final.pt}"
OUT="${OUT:-results/lm1b/${ARM}.json}"
NFE="${NFE:-16 32 64 128 256}"
NUM_SAMPLES="${NUM_SAMPLES:-1024}"
[[ -f "${CKPT}" ]] || { echo "ERROR: ${CKPT} not found (has training reached max_steps?)" >&2; exit 2; }
# Weights & Biases: on once this user has logged in (see dsd/tracking.py); WANDB_MODE=disabled turns it off
if [[ -z "${WANDB_PROJECT:-}" && "${WANDB_MODE:-}" != disabled ]] \
    && WANDB_SILENT=true "${PYTHON}" -m dsd.tracking > /dev/null 2>&1; then
    export WANDB_PROJECT="draft-state-diffusion"
    # the team that owns the project; override WANDB_ENTITY to log elsewhere
    export WANDB_ENTITY="${WANDB_ENTITY:-pedbb-university-of-pennsylvania}"
fi
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  ckpt=${CKPT}  wandb=${WANDB_PROJECT:-off}"
nvidia-smi || true
GEN=()
[[ "${GEN_PPL:-1}" == "1" ]] && GEN=(--gen-ppl)
# shellcheck disable=SC2086
"${PYTHON}" -u scripts/eval_lm1b.py --ckpt "${CKPT}" --out "${OUT}" --nfe ${NFE} \
    --num-samples "${NUM_SAMPLES}" --bound-mc "${BOUND_MC:-1}" ${GEN[@]+"${GEN[@]}"}
