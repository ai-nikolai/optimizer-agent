#!/usr/bin/env bash
# Schedule the classical Best-of-N baseline for KernelBench:
#   N independent, context-free direct predictions per problem
#   (no recursion / no map_elites / no strategy / no debug / no feedback).
#
# Implemented with the existing driver as a single iteration from the baseline
# with num_samples=N: iteration 0 builds every candidate from the same fresh
# prompt (task + reference only), so the N samples are independent.
#
# Size: N=100 per problem.  Iteration-0 candidates cost ~2,177 tokens on
# average, so 100 problems x 100 x 2.2k ~= 21.8M tokens -- inside the
# KernelBench token band (recursive no-debug 19.5M, advanced 22.3M,
# OpenEvolve 19.0M).
#
# Self-contained jobs: gres/gpu:2 (own vLLM on GPU0, evaluator on GPU1) with a
# unique PORT per shard, so they do not depend on or collide with the shared
# server and other jobs.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO}" || exit 1

export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
export SERVER_IMAGE="${SERVER_IMAGE:-/projects/nr1713/rkb/containers/vllm-rocm7.0.0-0.11.1.sif}"
export AGENT_VENV="${AGENT_VENV:-/home/nr1713/.venvs/env_kb2}"
export ROBUST_KERNELBENCH_ROOT="${ROBUST_KERNELBENCH_ROOT:-/home/nr1713/robust_kernelbench-v2}"

LOGS="/home/nr1713/logs"
KB_LAUNCH="benchmarking/agents/recursive/run_slurm.sh"
N_SAMPLES="${N_SAMPLES:-100}"

if ! squeue -u "${USER}" -h -o "%T" >/dev/null 2>&1; then
    echo "FATAL: Slurm unreachable" >&2
    exit 1
fi

IDS=()
port=30031
echo "=== KernelBench Best-of-N (N=${N_SAMPLES} per problem, no context)"
for s in 1 26 51 76; do
    end=$((s == 1 ? 25 : s + 24))
    name="kb_full_bestone_s${s}"
    id=$(env -u EXTERNAL_SERVER -u MODEL_URL \
        PORT="${port}" PROBLEM_START="${s}" PROBLEM_END="${end}" \
        ROUNDS=1 NUM_SAMPLES="${N_SAMPLES}" \
        EXPERIMENT_NAME="${name}" EXPERIMENT_DIR="${LOGS}/kb_full/${name}" \
        SELECTION=bestN_last NUM_MAP_ELITES=1 USE_STRATEGY=0 USE_DEBUG=0 \
        FEEDBACK_STRATEGY=none \
        sbatch --parsable --partition=gpu --gres=gpu:2 --cpus-per-task=12 \
        --mem=128G --time=2-00:00:00 -J "kb_bestone_s${s}" "${KB_LAUNCH}") || exit 1
    printf '  kb_bestone_s%s (port %s): %s\n' "${s}" "${port}" "${id}"
    IDS+=("${id}")
    port=$((port + 1))
done

echo "=== submitted ${#IDS[@]} jobs"
printf 'jobids: %s\n' "${IDS[*]}"
