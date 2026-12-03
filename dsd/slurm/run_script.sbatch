#!/bin/bash
# Run one script from dsd/scripts on a GPU slice (short diagnostics).
#   sbatch --export=ALL,SCRIPT=scripts/diag_bf16_nucleus.py,ARGS="--ckpt checkpoints/mdlm_owt_official" slurm/run_script.sbatch
#SBATCH --job-name=dsd-script
#SBATCH --partition=b200-mig90
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f slurm/run_script.sbatch ]] || { echo "submit from dsd/" >&2; exit 2; }
PYTHON="${PYTHON:-../text8/.venv/bin/python}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" DISABLE_TQDM=1 TQDM_DISABLE=1 TOKENIZERS_PARALLELISM=false
# shellcheck disable=SC2086
"${PYTHON}" -u "${SCRIPT:?set SCRIPT=scripts/<name>.py}" ${ARGS:-}
