#!/bin/bash
# Download and tokenize OpenWebText once into dsd/data/owt (MDLM data=openwebtext-split,
# length-1024 blocks; see dsd/owt_data.py).
#
# Submit from dsd/:   sbatch slurm/prepare_owt.sbatch
#   validation only (minutes):  sbatch --export=ALL,SPLITS=valid slurm/prepare_owt.sbatch
# Needs internet on the node (Hugging Face: 80 parquet files, about 24 GB, and the gpt2 tokenizer).
# Output: train.npy (about 8.8M x 1024 uint16, 18 GB), valid.npy, manifest.json.
# data/owt/raw (24 GB) and data/owt/work (18 GB) can be deleted afterwards.
# CPU only.
#SBATCH --job-name=prep-owt
#SBATCH --partition=genoa-std-mem
#SBATCH --qos=genoa-std
#SBATCH --gres=none
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f slurm/prepare_owt.sbatch ]] || { echo "submit from dsd/" >&2; exit 2; }
PYTHON="${PYTHON:-../text8/.venv/bin/python}"
OUT="${OUT:-data/owt}"
SPLITS="${SPLITS:-train valid}"
WORKERS="${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-8} > 2 ? ${SLURM_CPUS_PER_TASK:-8} - 1 : 1 ))}"
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)  splits=${SPLITS} workers=${WORKERS}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
# shellcheck disable=SC2086
"${PYTHON}" -u -m dsd.owt_data --out-dir "${OUT}" --workers "${WORKERS}" --splits ${SPLITS}
