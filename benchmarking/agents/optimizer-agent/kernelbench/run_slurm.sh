#!/usr/bin/env bash
#SBATCH --job-name=optagent_kb
#SBATCH --output=logs/optagent_kb_%j.out
#SBATCH --error=logs/optagent_kb_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G

# KernelBench / robust_kernelbench-style job for optimizer-agent.
#   GPU 0: vLLM server
#   GPU 1: run_level.py driver + evaluator subprocess
#
# Defaults to a 5-problem smoke run. Use LIMIT="" for the whole level:
#   LIMIT="" sbatch benchmarking/agents/optimizer-agent/kernelbench/run_slurm.sh
#
# Environment overrides: MODEL_NAME, LEVEL, ROUNDS, LIMIT, SHARD_INDEX,
# NUM_SHARDS, GPU_MEM_UTIL, MAX_MODEL_LEN, MAX_TOKENS, KB_*_TRIALS.
#
# Works on NVIDIA (conda + CUDA) and AMD (venv + ROCm). On a machine without
# vLLM, set EXTERNAL_SERVER=1 and MODEL_URL to use an existing OpenAI-compatible
# endpoint; see benchmarking/AMD.md and benchmarking/scripts/slurm_env.sh.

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
SCRATCH="${TMPDIR:-/tmp}/optagent_kb_${JOB_ID}"
mkdir -p "${SCRATCH}/tmp" "${SCRATCH}/torch_extensions" "${SCRATCH}/triton" "${SCRATCH}/torchinductor" "${SCRATCH}/xdg" "${SCRATCH}/hf_datasets" "${SCRATCH}/kb_builds"
export TMPDIR="${SCRATCH}/tmp"
export TORCH_EXTENSIONS_DIR="${SCRATCH}/torch_extensions"
export TRITON_CACHE_DIR="${SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${SCRATCH}/torchinductor"
export XDG_CACHE_HOME="${SCRATCH}/xdg"
export HF_DATASETS_CACHE="${SCRATCH}/hf_datasets"
export KB_BUILD_ROOT="${SCRATCH}/kb_builds"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
PORT="${PORT:-30000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
LEVEL="${LEVEL:-1}"
ROUNDS="${ROUNDS:-3}"
LIMIT="${LIMIT-5}"
SHARD_INDEX="${SHARD_INDEX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"

NUM_SAMPLES="${NUM_SAMPLES:-1}"
MAX_CANDIDATES="${MAX_CANDIDATES:-20}"
SELECTION="${SELECTION:-}"
MAP_ELITES_METHOD="${MAP_ELITES_METHOD:-}"
NUM_MAP_ELITES="${NUM_MAP_ELITES:-}"
USE_STRATEGY="${USE_STRATEGY:-0}"
USE_DEBUG="${USE_DEBUG:-1}"
DEBUG_ITERATIONS="${DEBUG_ITERATIONS:-1}"
FEEDBACK_STRATEGY="${FEEDBACK_STRATEGY:-rules_llm}"
FEEDBACK_PROFILE="${FEEDBACK_PROFILE:-kernel}"
DIFF_BASED="${DIFF_BASED:-0}"
DIFF_MODE="${DIFF_MODE:-unified-diff}"

DEFAULT_PROMPT_CONFIG="benchmarking/agents/prompts/kernelbench.json"
DEFAULT_FEEDBACK_CONFIG="benchmarking/agents/feedback_config.json"
DEFAULT_EVALUATE="benchmarking/tasks/kernelbench/evaluate.py"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-${RESULTS_ROOT}/opt_agent_kb_level${LEVEL}_${JOB_ID}}"
PROMPT_CONFIG="${PROMPT_CONFIG:-${DEFAULT_PROMPT_CONFIG}}"
FEEDBACK_CONFIG="${FEEDBACK_CONFIG:-${DEFAULT_FEEDBACK_CONFIG}}"
EVALUATE="${EVALUATE:-${DEFAULT_EVALUATE}}"

cd "${REPO}"
mkdir -p logs experiments

source "${REPO}/benchmarking/scripts/slurm_env.sh"
oa_start_model_server "logs/vllm_optagent_kb_${JOB_ID}.log" || exit 1
trap oa_stop_model_server EXIT

oa_activate_agent_env || exit 1
ROBUST_KB="${ROBUST_KB:-${ROBUST_KERNELBENCH_ROOT:-$HOME/robust_kernelbench}}"
export ROBUST_KERNELBENCH_ROOT="${ROBUST_KB}"
export PYTHONPATH="${REPO}:${ROBUST_KB}:${PYTHONPATH:-}"
if [ -d "${ROBUST_KB}/.git" ]; then
    echo "=== robust_kernelbench $(git -C "${ROBUST_KB}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi
oa_export_gpu_env "${AGENT_GPU:-1}"
export MAX_JOBS="${MAX_JOBS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export KB_NUM_CORRECT_TRIALS="${KB_NUM_CORRECT_TRIALS:-5}"
export KB_NUM_PERF_TRIALS="${KB_NUM_PERF_TRIALS:-3}"
export KB_FLUSH_L2="${KB_FLUSH_L2:-1}"

EXTRA=()
if [ -n "${LIMIT}" ]; then
    EXTRA+=(--limit "${LIMIT}")
fi
if [ -n "${SELECTION}" ]; then EXTRA+=(--predecessor-selection-method "${SELECTION}"); fi
if [ -n "${MAP_ELITES_METHOD}" ]; then EXTRA+=(--map-elites-method "${MAP_ELITES_METHOD}"); fi
if [ -n "${NUM_MAP_ELITES}" ]; then EXTRA+=(--num-map-elites "${NUM_MAP_ELITES}"); fi
if [ "${USE_STRATEGY}" = "1" ]; then EXTRA+=(--use-strategy); fi
if [ "${USE_DEBUG}" = "1" ]; then EXTRA+=(--use-debug --num-debug-iterations "${DEBUG_ITERATIONS}"); fi
if [ "${DIFF_BASED}" = "1" ]; then EXTRA+=(--diff-based --diff-mode "${DIFF_MODE}"); fi

echo "=== optimizer-agent KernelBench level ${LEVEL}, rounds ${ROUNDS}, limit '${LIMIT}' at $(date +%T)"
python benchmarking/agents/optimizer-agent/kernelbench/run_level.py \
    --level "${LEVEL}" \
    --rounds "${ROUNDS}" \
    --num-samples "${NUM_SAMPLES}" \
    --max-candidates "${MAX_CANDIDATES}" \
    "${EXTRA[@]+"${EXTRA[@]}"}" \
    --shard-index "${SHARD_INDEX}" \
    --num-shards "${NUM_SHARDS}" \
    --model-url "${MODEL_URL}" \
    --model-name "${MODEL_NAME}" \
    --model-api-key "${MODEL_API_KEY:-<no_key>}" \
    --model-params "{\"temperature\": 0.2, \"max_tokens\": ${MAX_TOKENS}}" \
    --prompt-config "${PROMPT_CONFIG}" \
    --feedback-config "${FEEDBACK_CONFIG}" \
    --feedback-strategy "${FEEDBACK_STRATEGY}" \
    --feedback-profile "${FEEDBACK_PROFILE}" \
    --evaluate "${EVALUATE}" \
    --experiments-dir "${EXPERIMENT_DIR}"
RC=$?
echo "=== optimizer-agent KernelBench rc=${RC} at $(date +%T)"

exit "${RC}"
