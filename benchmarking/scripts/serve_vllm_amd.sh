#!/usr/bin/env bash
#SBATCH --job-name=oa_vllm
#SBATCH --output=logs/oa_vllm_%j.out
#SBATCH --error=logs/oa_vllm_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
# vLLM serving is GPU-bound; 8 CPUs are enough and leave cores for evaluators,
# so multiple server + evaluator + AlgoTune jobs can co-tenate one node.
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00

# Serve a local OpenAI-compatible model from the ROCm vLLM Apptainer image.
# This mirrors robust_kernelbench's AMD serving path (see its AMD_PORT.md).
#
# Submit from the repository root:
#
#   SERVER_IMAGE=/projects/nr1713/rkb/containers/vllm-rocm7.0.0-0.11.1.sif \
#   HF_HOME=/projects/nr1713/rkb/hf \
#   MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
#   sbatch benchmarking/scripts/serve_vllm_amd.sh
#
# Then run experiments against it (from another job):
#
#   EXTERNAL_SERVER=1 MODEL_URL=http://<server-node>:30000 \
#   MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
#   sbatch benchmarking/agents/optimizer-agent/algotune/run_slurm.sh
#
# The server node is printed in the job output. On the same node use
# 127.0.0.1 instead of the hostname.
#
# Overrides:
#   SERVER_IMAGE (required unless vLLM is installed in a venv)
#   MODEL_NAME, PORT (30000), TENSOR_PARALLEL_SIZE (1), SERVER_GPU (0)
#   MAX_MODEL_LEN (32768), GPU_MEM_UTIL (0.90), HF_HOME
#   VLLM_ROCM_USE_AITER (0 on this node; the aiter MoE build is broken)

set -uo pipefail

# Slurm copies the batch script to /var/spool, so BASH_SOURCE is not the
# repository path. Prefer the submit directory, then walk up to the repo root.
REPO="$(cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/../..}" && pwd)"
while [ ! -d "${REPO}/benchmarking" ] && [ "${REPO}" != "/" ]; do
    REPO="$(dirname "${REPO}")"
done
if [ ! -d "${REPO}/benchmarking" ]; then
    echo "FATAL: cannot locate the repository root; submit from it or set REPO" >&2
    exit 1
fi
cd "${REPO}" || exit 1

# shellcheck disable=SC1091
source "${REPO}/benchmarking/scripts/slurm_env.sh"

SERVER_IMAGE="${SERVER_IMAGE:-/projects/nr1713/rkb/containers/vllm-rocm7.0.0-0.11.1.sif}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
PORT="${PORT:-30000}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
SERVER_GPU="${SERVER_GPU:-0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
VLLM_ROCM_USE_AITER="${VLLM_ROCM_USE_AITER:-0}"

if [ -z "${HF_HOME:-}" ] && [ -d "/projects/${USER:-$(id -un)}/rkb/hf/hub" ]; then
    export HF_HOME="/projects/${USER:-$(id -un)}/rkb/hf"
fi

mkdir -p logs
LOG="logs/vllm_server_${SLURM_JOB_ID:-local}.log"

trap oa_stop_model_server EXIT
oa_start_model_server "${LOG}" || exit 1

if [ -z "${SERVER_PID:-}" ]; then
    echo "FATAL: no local server was started" >&2
    exit 1
fi

echo "=== vLLM ready"
echo "MODEL_URL=http://$(hostname -f 2>/dev/null || hostname):${PORT}"
echo "MODEL_NAME=${MODEL_NAME}"
echo "log=${LOG}"

# Keep the allocation alive while the server runs.
while kill -0 "${SERVER_PID}" 2>/dev/null; do
    sleep 60
done
echo "=== vLLM exited"
