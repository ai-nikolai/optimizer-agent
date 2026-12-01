#!/usr/bin/env bash
#SBATCH --job-name=optagent_algotune_baseline
#SBATCH --output=logs/optagent_algotune_baseline_%j.out
#SBATCH --error=logs/optagent_algotune_baseline_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G

# CPU-only reference/baseline evaluation for AlgoTune.
# Runs each task's unoptimized baseline.py through the real evaluator.
# No vLLM and no GPU are used.
#
# Override the partition with `sbatch --partition=...` if your cluster has a
# dedicated CPU queue. See benchmarking/AMD.md for the ROCm setup.

set -uo pipefail

REPO="$(cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}" && pwd)"
while [ ! -d "${REPO}/benchmarking" ] && [ "${REPO}" != "/" ]; do
    REPO="$(dirname "${REPO}")"
done
RESULTS_ROOT="${RESULTS_ROOT:-$(dirname "${REPO}")/optimizer-agent-results}"
if [ ! -d "${REPO}/benchmarking" ]; then
    echo "FATAL: cannot locate the repository root; submit from it or set REPO" >&2
    exit 1
fi
ALGOTUNE_ROOT="${ALGOTUNE_ROOT:-$HOME/AlgoTune}"
JOB_ID="${SLURM_JOB_ID:-local_$(date +%s)}"
SCRATCH="${TMPDIR:-/tmp}/optagent_algotune_baseline_${JOB_ID}"
mkdir -p "${SCRATCH}/tmp" "${SCRATCH}/hf_home" "${SCRATCH}/hf_datasets" \
    "${SCRATCH}/numba" "${SCRATCH}/mpl"
export TMPDIR="${SCRATCH}/tmp"
export HF_HOME="${SCRATCH}/hf_home"
export HF_DATASETS_CACHE="${SCRATCH}/hf_datasets"
export NUMBA_CACHE_DIR="${SCRATCH}/numba"
export MPLCONFIGDIR="${SCRATCH}/mpl"

cd "${REPO}"
mkdir -p logs experiments

source "${REPO}/benchmarking/scripts/slurm_env.sh"
oa_activate_agent_env || exit 1
oa_hide_gpus
export PYTHONPATH="${REPO}:${ALGOTUNE_ROOT}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

MANIFEST="${MANIFEST:-${REPO}/benchmarking/tasks/algotune/dataset_full/manifest.json}"
DATASET_ROOT="${DATASET_ROOT:-${REPO}/benchmarking/tasks/algotune/dataset_full}"
OUTPUT="${OUTPUT:-${RESULTS_ROOT}/algotune_baseline_${JOB_ID}/baseline_results.csv}"

echo "=== AlgoTune baseline ${JOB_ID} at $(date +%T)"
echo "=== manifest=${MANIFEST}"
echo "=== output=${OUTPUT}"

python benchmarking/tasks/algotune/run_baseline.py \
    --manifest "${MANIFEST}" \
    --dataset-root "${DATASET_ROOT}" \
    --algotune-root "${ALGOTUNE_ROOT}" \
    --timing-runs "${ALGOTUNE_TIMING_RUNS:-3}" \
    --warmups "${ALGOTUNE_WARMUPS:-1}" \
    --solve-timeout "${ALGOTUNE_SOLVE_TIMEOUT:-120}" \
    --output "${OUTPUT}"
RC=$?
echo "=== AlgoTune baseline rc=${RC} at $(date +%T)"
exit "${RC}"
