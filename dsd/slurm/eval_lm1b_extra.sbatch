#!/bin/bash
# Extra sample-quality metrics for a trained arm (see scripts/eval_lm1b_extra.py):
# seeded gen-PPL / entropy at full and sentence length, before/after review,
# draft ablations, one-step infilling, MAUVE.
#
# Submit from dsd/:
#   sbatch --export=ALL,ARM=uniform    slurm/eval_lm1b_extra.sbatch
#   sbatch --export=ALL,ARM=spike_half slurm/eval_lm1b_extra.sbatch
#   sbatch --export=ALL,ARM=mdlm       slurm/eval_lm1b_extra.sbatch   # third-party MDLM, confounded reference
# Writes results/lm1b/extra_${ARM}.json. EXTRA="--stages seeds --seeds 0" etc. passes options through.
#SBATCH --job-name=eval-lm1b-extra
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f slurm/eval_lm1b_extra.sbatch ]] || { echo "submit from dsd/" >&2; exit 2; }
PYTHON="${PYTHON:-../text8/.venv/bin/python}"
ARM="${ARM:?set ARM=uniform, spike_half or mdlm}"
OUT="${OUT:-results/lm1b/extra_${ARM}.json}"
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  arm=${ARM}  out=${OUT}"
nvidia-smi || true
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # gpt2-large 404s on the Xet backend here
export DISABLE_TQDM=1
# shellcheck disable=SC2086
"${PYTHON}" -u scripts/eval_lm1b_extra.py --arm "${ARM}" --out "${OUT}" ${EXTRA:-}
