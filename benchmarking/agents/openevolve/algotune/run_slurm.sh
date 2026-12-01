#!/usr/bin/env bash
#SBATCH --job-name=openevolve_algotune
#SBATCH --output=logs/openevolve_algotune_%j.out
#SBATCH --error=logs/openevolve_algotune_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1,scratch:100g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G

# OpenEvolve-only AlgoTune baseline.
#   GPU 0: vLLM server
#   CPU  : OpenEvolve + AlgoTune evaluator
#
# Uses OpenEvolve's native task files/configs (100 iterations, population 1000,
# 4 islands, 5 correctness trials) from benchmarking/agents/openevolve/algotune/tasks.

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
OPENEVOLVE_ROOT="$HOME/openevolve"
ALGOTUNE_ROOT="${ALGOTUNE_ROOT:-$HOME/AlgoTune}"
JOB_ID="${SLURM_JOB_ID:-local_$(date +%s)}"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    JOB_ID="${JOB_ID}_a${SLURM_ARRAY_TASK_ID}"
fi
SCRATCH="${TMPDIR:-/tmp}/openevolve_algotune_${JOB_ID}"
mkdir -p "${SCRATCH}/tmp" "${SCRATCH}/hf_home" "${SCRATCH}/hf_datasets" \
    "${SCRATCH}/numba" "${SCRATCH}/mpl" "${SCRATCH}/torch_extensions" \
    "${SCRATCH}/triton" "${SCRATCH}/torchinductor"
export TMPDIR="${SCRATCH}/tmp"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_DATASETS_CACHE="${SCRATCH}/hf_datasets"
export NUMBA_CACHE_DIR="${SCRATCH}/numba"
export MPLCONFIGDIR="${SCRATCH}/mpl"
export TORCH_EXTENSIONS_DIR="${SCRATCH}/torch_extensions"
export TRITON_CACHE_DIR="${SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${SCRATCH}/torchinductor"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
PORT="${PORT:-30000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
ITERATIONS="${ITERATIONS:-100}"
TASKS="${TASKS:-}"
PREPARE="${PREPARE:-1}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-${RESULTS_ROOT}/openevolve_algotune_${JOB_ID}}"

cd "${REPO}"
mkdir -p logs experiments

source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate env_vllm30

export CUDA_VISIBLE_DEVICES=0
export PATH="/usr/local/cuda/bin:${PATH}"
export CUDA_HOME="/usr/local/cuda"
export PYTHONUNBUFFERED=1

echo "=== starting vLLM (OpenEvolve AlgoTune) ${JOB_ID} at $(date +%T)"
setsid python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_NAME}" \
    --served-model-name "${MODEL_NAME}" \
    --tensor-parallel-size 1 \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --dtype bfloat16 \
    --enforce-eager > "logs/vllm_openevolve_algotune_${JOB_ID}.log" 2>&1 &
SERVER_PID=$!

cleanup() {
    echo "=== stopping vLLM (pgid ${SERVER_PID}) at $(date +%T)"
    kill -- "-${SERVER_PID}" 2>/dev/null || kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "=== waiting for vLLM at $(date +%T)"
for _ in $(seq 1 1800); do
    if curl -s -f --max-time 5 --connect-timeout 2 "http://localhost:${PORT}/health" > /dev/null 2>&1 \
       || curl -s -f --max-time 5 --connect-timeout 2 "http://localhost:${PORT}/v1/models" > /dev/null 2>&1; then
        echo "=== vLLM ready at $(date +%T)"
        break
    fi
    kill -0 "${SERVER_PID}" 2>/dev/null || {
        echo "FATAL: vLLM died during startup" >&2
        tail -40 "logs/vllm_openevolve_algotune_${JOB_ID}.log" >&2
        exit 1
    }
    sleep 2
done

if ! curl -s -f --max-time 5 --connect-timeout 2 "http://localhost:${PORT}/v1/models" > /dev/null 2>&1; then
    echo "FATAL: vLLM did not become ready" >&2
    exit 1
fi

conda deactivate
conda activate env_kb2
export CUDA_VISIBLE_DEVICES=""
export PATH="/usr/local/cuda/bin:${PATH}"
export CUDA_HOME="/usr/local/cuda"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export ALGOTUNE_PATH="${ALGOTUNE_ROOT}"
export ALGOTUNE_ROOT="${ALGOTUNE_ROOT}"
export ALGOTUNE_ROBUST="${ALGOTUNE_ROBUST:-1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export PYTHONPATH="${REPO}:${OPENEVOLVE_ROOT}:${ALGOTUNE_ROOT}:${PYTHONPATH:-}"

EXTRA=()
if [ -n "${TASKS}" ]; then EXTRA+=(--tasks "${TASKS}"); fi
if [ -n "${START:-}" ]; then EXTRA+=(--start "${START}"); fi
if [ -n "${LIMIT:-}" ]; then EXTRA+=(--limit "${LIMIT}"); fi
if [ -n "${SKIP_COMPLETED:-}" ]; then EXTRA+=(--skip-completed "${SKIP_COMPLETED}"); fi
if [ -n "${TIMEOUT_PER_TASK:-}" ]; then EXTRA+=(--timeout-per-task "${TIMEOUT_PER_TASK}"); fi

if [ "${PREPARE}" = "1" ]; then
    echo "=== preparing OpenEvolve AlgoTune tasks at $(date +%T)"
    PREP_ARGS=(--clean --output "${TASKS_DIR}" --checkpoint-interval "${CHECKPOINT_INTERVAL}" --model-url "http://localhost:${PORT}/v1" --model-name "${MODEL_NAME}" --max-tokens "${MAX_TOKENS}")
    if [ -n "${TASKS}" ]; then PREP_ARGS+=(--tasks "${TASKS}"); fi
    python benchmarking/agents/openevolve/algotune/prepare_tasks.py "${PREP_ARGS[@]}"
fi

echo "=== OpenEvolve AlgoTune: iterations=${ITERATIONS} at $(date +%T)"
python benchmarking/agents/openevolve/algotune/run_tasks.py \
    --tasks-dir "${TASKS_DIR}" \
    --iterations "${ITERATIONS}" \
    --openevolve-root "${OPENEVOLVE_ROOT}" \
    --algotune-root "${ALGOTUNE_ROOT}" \
    --output "${EXPERIMENT_DIR}/results.csv" \
    "${EXTRA[@]+"${EXTRA[@]}"}"
RC=$?
echo "=== OpenEvolve AlgoTune rc=${RC} at $(date +%T)"

exit "${RC}"
