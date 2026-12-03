#!/bin/bash
# Download and tokenize LM1B once into dsd/data/lm1b (MDLM data=lm1b recipe).
#
# Submit from dsd/:   sbatch slurm/prepare_lm1b.sbatch
# Needs internet on the node (statmt.org tarball, ~1.8 GB, sha256-checked, and the
# bert-base-uncased tokenizer from the HF Hub). If compute nodes are offline, run
# the same command on a login/transfer node instead:
#   ../text8/.venv/bin/python -m dsd.lm1b_data --out-dir data/lm1b --workers 8
# Alternative source (HF parquet mirror dvruette/lm1b, same sentence counts):
#   sbatch --export=ALL,SOURCE=parquet slurm/prepare_lm1b.sbatch
# Output: train.npy (30,301,028 x 128 uint16, ~7.8 GB), test.npy, manifest.json.
#
# CPU work only. The site attaches 14 CPUs to a GPU slice, so the smallest
# slice is used; switch to a CPU partition if your cluster has one.
#SBATCH --job-name=prep-lm1b
#SBATCH --partition=b200-mig45
#SBATCH --qos=mig
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f slurm/prepare_lm1b.sbatch ]] || { echo "submit from dsd/" >&2; exit 2; }
PYTHON="${PYTHON:-../text8/.venv/bin/python}"
SOURCE="${SOURCE:-tarball}"
OUT="${OUT:-data/lm1b}"
WORKERS="${WORKERS:-$(( ${SLURM_CPUS_ON_NODE:-8} > 2 ? ${SLURM_CPUS_ON_NODE:-8} - 1 : 1 ))}"
if [[ -f "${OUT}/manifest.json" && -f "${OUT}/train.npy" && -f "${OUT}/test.npy" ]]; then
    echo "${OUT} already prepared:"; cat "${OUT}/manifest.json"; exit 0
fi
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  source=${SOURCE} workers=${WORKERS}"
"${PYTHON}" -u -m dsd.lm1b_data --out-dir "${OUT}" --source "${SOURCE}" --workers "${WORKERS}" ${TARBALL:+--tarball "${TARBALL}"}
