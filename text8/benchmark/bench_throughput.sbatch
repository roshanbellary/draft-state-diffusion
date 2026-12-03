#!/bin/bash
# One short throughput benchmark on a single full B200.
# Submit from text8/:   sbatch [--account=<your-account>] benchmark/bench_throughput.sbatch
# CPUs and memory are left at the partition defaults per GPU (28 CPUs, 224 GB);
# asking for more raises the charge.
#SBATCH --job-name=t8-bench
#SBATCH --partition=dgx-b200
#SBATCH --qos=dgx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=results/benchmark/slurm-%j.out
#SBATCH --error=results/benchmark/slurm-%j.out

set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
echo "job ${SLURM_JOB_ID} on $(hostname) at $(date -Is)"
echo "cpus=${SLURM_CPUS_ON_NODE:-?} mem_per_node=${SLURM_MEM_PER_NODE:-?} gpus=${SLURM_JOB_GPUS:-?}"

export PYTHONUNBUFFERED=1
# benchmark stops starting new settings after 13 min; the job limit is 20 min
.venv/bin/python benchmark/bench_throughput.py --config configs/evaluator.yaml \
    --time-budget-sec 780
rc=$?
echo "benchmark exit code ${rc} at $(date -Is)"
exit ${rc}
