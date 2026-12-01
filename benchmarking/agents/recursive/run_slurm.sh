#!/usr/bin/env bash
#SBATCH --job-name=optagent_akd
#SBATCH --output=logs/optagent_akd_%j.out
#SBATCH --error=logs/optagent_akd_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2,scratch:200g
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G

# Recursive (repair-chain) baseline: optimizer-agent with bestN_last over the
# 100-problem KernelBench set. This reproduces the policy of the historical
# kernel_eng2 "recursive" runs; no external checkout is needed.
#
#   GPU 0: vLLM (TP=1)
#   GPU 1: optimizer-agent + CUDA evaluator (one task at a time)
#
# The default evaluator is the shared hardened one
# (benchmarking/tasks/kernelbench/evaluate.py -> robust_kernelbench).
# For historical reproduction only, pass
#   EVALUATE=benchmarking/tasks/kernelbench/evaluate_legacy.py
#
# Examples:
#   # robust replication (bestN_last)
#   sbatch benchmarking/agents/recursive/run_slurm.sh
#
#   # new settings (map_elites/dynamic/3 + strategy)
#   SELECTION=map_elites MAP_ELITES_METHOD=dynamic NUM_MAP_ELITES=3 USE_STRATEGY=1 \
#     sbatch benchmarking/agents/recursive/run_slurm.sh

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
JOB_ID="${SLURM_JOB_ID:-local_$(date +%s)}"
SCRATCH="${TMPDIR:-/tmp}/optagent_akd_${JOB_ID}"
mkdir -p "${SCRATCH}/tmp" "${SCRATCH}/torch_extensions" "${SCRATCH}/triton" \
    "${SCRATCH}/torchinductor" "${SCRATCH}/xdg" "${SCRATCH}/hf_datasets" \
    "${SCRATCH}/kernel_builds"
export TMPDIR="${SCRATCH}/tmp"
export TORCH_EXTENSIONS_DIR="${SCRATCH}/torch_extensions"
export TRITON_CACHE_DIR="${SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${SCRATCH}/torchinductor"
export XDG_CACHE_HOME="${SCRATCH}/xdg"
export HF_DATASETS_CACHE="${SCRATCH}/hf_datasets"
export KB_BUILD_ROOT="${SCRATCH}/kernel_builds"
export KERNEL_BUILD_ROOT="${SCRATCH}/kernel_builds"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
PORT="${PORT:-30000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOKENS="${MAX_TOKENS:-8192}"

VERSION="${VERSION:-v5_0}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-experiment_${VERSION}_akd_replay_optagent}"
PROBLEM_START="${PROBLEM_START:-1}"
PROBLEM_END="${PROBLEM_END:-100}"
ROUNDS="${ROUNDS:-5}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
MAX_CANDIDATES="${MAX_CANDIDATES:-20}"
SELECTION="${SELECTION:-bestN_last}"
MAP_ELITES_METHOD="${MAP_ELITES_METHOD:-cluster}"
NUM_MAP_ELITES="${NUM_MAP_ELITES:-1}"
USE_STRATEGY="${USE_STRATEGY:-0}"
USE_DEBUG="${USE_DEBUG:-1}"
DEBUG_ITERATIONS="${DEBUG_ITERATIONS:-1}"
FEEDBACK_STRATEGY="${FEEDBACK_STRATEGY:-rules_llm}"
FEEDBACK_PROFILE="${FEEDBACK_PROFILE:-kernel}"
DIFF_BASED="${DIFF_BASED:-0}"
DIFF_MODE="${DIFF_MODE:-unified-diff}"
RESUME="${RESUME:-1}"
OVERWRITE="${OVERWRITE:-0}"
EVAL_TIMEOUT="${EVAL_TIMEOUT:-1800}"

DATASET_DIR="${DATASET_DIR:-${REPO}/benchmarking/tasks/kernelbench/dataset}"
PROMPT_CONFIG="${PROMPT_CONFIG:-${REPO}/benchmarking/agents/prompts/kernelbench.json}"
FEEDBACK_CONFIG="${FEEDBACK_CONFIG:-${REPO}/benchmarking/agents/feedback_config.json}"
EVALUATE="${EVALUATE:-${REPO}/benchmarking/tasks/kernelbench/evaluate.py}"  # robust; legacy: tasks/kernelbench/evaluate_legacy.py
EXPERIMENT_DIR="${EXPERIMENT_DIR:-${RESULTS_ROOT}/${RUN_PREFIX:-}${EXPERIMENT_NAME}}"

cd "${REPO}"
mkdir -p logs experiments "${EXPERIMENT_DIR}"

source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate env_vllm30

export CUDA_VISIBLE_DEVICES=0
export PATH="/usr/local/cuda/bin:${PATH}"
export CUDA_HOME="/usr/local/cuda"
export PYTHONUNBUFFERED=1

echo "=== starting vLLM job ${JOB_ID} at $(date +%T)"
setsid python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_NAME}" \
    --served-model-name "${MODEL_NAME}" \
    --tensor-parallel-size 1 \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --dtype bfloat16 \
    --enforce-eager > "logs/vllm_optagent_akd_${JOB_ID}.log" 2>&1 &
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
        tail -40 "logs/vllm_optagent_akd_${JOB_ID}.log" >&2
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
ROBUST_KB="${ROBUST_KB:-$HOME/robust_kernelbench}"
export ROBUST_KERNELBENCH_ROOT="${ROBUST_KB}"
export PYTHONPATH="${REPO}:${ROBUST_KB}:${PYTHONPATH:-}"
if [ -d "${ROBUST_KB}/.git" ]; then
    echo "=== robust_kernelbench $(git -C "${ROBUST_KB}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi
export CUDA_VISIBLE_DEVICES=1
export PATH="/usr/local/cuda/bin:${PATH}"
export CUDA_HOME="/usr/local/cuda"
export MAX_JOBS="${MAX_JOBS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

EXTRA=()
if [ "${RESUME}" != "1" ]; then EXTRA+=(--no-resume); fi
if [ "${OVERWRITE}" = "1" ]; then EXTRA+=(--overwrite); fi
if [ "${USE_STRATEGY}" = "1" ]; then EXTRA+=(--use-strategy); fi
if [ "${USE_DEBUG}" = "1" ]; then EXTRA+=(--use-debug --num-debug-iterations "${DEBUG_ITERATIONS}"); fi
if [ "${DIFF_BASED}" = "1" ]; then EXTRA+=(--diff-based --diff-mode "${DIFF_MODE}"); fi

echo "=== AKD replay: ${EXPERIMENT_NAME} problems ${PROBLEM_START}..${PROBLEM_END} at $(date +%T)"
python benchmarking/agents/optimizer-agent/kernelbench/run_level.py \
    --dataset-dir "${DATASET_DIR}" \
    --problem-start "${PROBLEM_START}" \
    --problem-end "${PROBLEM_END}" \
    --rounds "${ROUNDS}" \
    --num-samples "${NUM_SAMPLES}" \
    --max-candidates "${MAX_CANDIDATES}" \
    --predecessor-selection-method "${SELECTION}" \
    --map-elites-method "${MAP_ELITES_METHOD}" \
    --num-map-elites "${NUM_MAP_ELITES}" \
    --feedback-strategy "${FEEDBACK_STRATEGY}" \
    --feedback-profile "${FEEDBACK_PROFILE}" \
    --eval-timeout "${EVAL_TIMEOUT}" \
    --model-url "http://localhost:${PORT}" \
    --model-name "${MODEL_NAME}" \
    --model-params "{\"temperature\": 0.2, \"max_tokens\": ${MAX_TOKENS}}" \
    --prompt-config "${PROMPT_CONFIG}" \
    --feedback-config "${FEEDBACK_CONFIG}" \
    --evaluate "${EVALUATE}" \
    --experiments-dir "${EXPERIMENT_DIR}" \
    "${EXTRA[@]+"${EXTRA[@]}"}"
RC=$?
echo "=== AKD replay rc=${RC} at $(date +%T)"

exit "${RC}"
