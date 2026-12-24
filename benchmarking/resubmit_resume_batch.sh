#!/usr/bin/env bash
# Resubmit the "resume" batch that was killed by the home-quota exhaustion.
#
# Reproduces the crashed job set (logs of jobs 2069-2094) with right-sized CPU
# requests so the 8-GPU / 128-CPU node packs cleanly:
#   * 1 shared vLLM server           (gpu:1, 8 CPU; port 30010)
#   * KernelBench recursive shards   26/51/76 (rounds 65, bestN_last)
#   * KernelBench advanced  shards   26/51/76 (rounds 33, map_elites x3 + strategy)
#   * AlgoTune recursive shards      0..7      (rounds 23, bestN_last)
#   * AlgoTune advanced  shards      0..7      (rounds 23, map_elites x3 + strategy)
#
# All agent jobs use EXTERNAL_SERVER=1 and point at the single shared server,
# so KernelBench jobs need gres/gpu:1 (evaluator only) and AlgoTune jobs gpu:0.
# NOTE: the server job itself must be submitted WITHOUT EXTERNAL_SERVER set,
# otherwise oa_start_model_server skips starting vLLM and waits forever.
#
# Resume is on by default: completed problems are skipped, in-progress ones
# continue to the target iteration count.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO}" || exit 1

export AGENT_VENV="${AGENT_VENV:-/home/nr1713/.venvs/env_kb2}"
export ROBUST_KERNELBENCH_ROOT="${ROBUST_KERNELBENCH_ROOT:-/home/nr1713/robust_kernelbench-v2}"
export ALGOTUNE_ROOT="${ALGOTUNE_ROOT:-/home/nr1713/AlgoTune}"
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
export SERVER_IMAGE="${SERVER_IMAGE:-/projects/nr1713/rkb/containers/vllm-rocm7.0.0-0.11.1.sif}"
export AGENT_GPU=0

LOGS="/home/nr1713/logs"
MANIFEST="benchmarking/tasks/algotune/dataset_full/manifest.json"
DATASET_ROOT="benchmarking/tasks/algotune/dataset_full"
AT_LAUNCH="benchmarking/agents/optimizer-agent/algotune/run_slurm.sh"
KB_LAUNCH="benchmarking/agents/recursive/run_slurm.sh"
PORT=30010
MODEL_URL="http://127.0.0.1:${PORT}"

if ! squeue -u "${USER}" -h -o "%T" >/dev/null 2>&1; then
    echo "FATAL: Slurm unreachable" >&2
    exit 1
fi

IDS=()
echo "=== model server (port ${PORT})"
id=$(env -u EXTERNAL_SERVER -u MODEL_URL PORT="${PORT}" sbatch --parsable \
    --partition=gpu --time=2-00:00:00 -J "oa_vllm_${PORT}" \
    benchmarking/scripts/serve_vllm_amd.sh) || exit 1
printf '  oa_vllm_%s: %s\n' "${PORT}" "${id}"; IDS+=("${id}")

echo "=== KernelBench (no-debug resume shards)"
for s in 26 51 76; do
    end=$((s + 24))
    name="kb_full_recursive_s${s}"
    id=$(env EXTERNAL_SERVER=1 MODEL_URL="${MODEL_URL}" \
        PROBLEM_START="${s}" PROBLEM_END="${end}" ROUNDS=65 \
        EXPERIMENT_NAME="${name}" EXPERIMENT_DIR="${LOGS}/kb_full/${name}" \
        USE_DEBUG=0 SELECTION=bestN_last FEEDBACK_STRATEGY=rules \
        sbatch --parsable --partition=gpu --gres=gpu:1 --cpus-per-task=12 \
        --mem=128G --time=2-00:00:00 -J "kb_rec_res_${s}" "${KB_LAUNCH}") || exit 1
    printf '  kb_rec_res_%s: %s\n' "${s}" "${id}"; IDS+=("${id}")
done
for s in 26 51 76; do
    end=$((s + 24))
    name="kb_full_advanced_s${s}"
    id=$(env EXTERNAL_SERVER=1 MODEL_URL="${MODEL_URL}" \
        PROBLEM_START="${s}" PROBLEM_END="${end}" ROUNDS=33 \
        EXPERIMENT_NAME="${name}" EXPERIMENT_DIR="${LOGS}/kb_full/${name}" \
        USE_DEBUG=0 SELECTION=map_elites MAP_ELITES_METHOD=dynamic \
        NUM_MAP_ELITES=3 USE_STRATEGY=1 FEEDBACK_STRATEGY=rules \
        sbatch --parsable --partition=gpu --gres=gpu:1 --cpus-per-task=12 \
        --mem=128G --time=2-00:00:00 -J "kb_adv_res_${s}" "${KB_LAUNCH}") || exit 1
    printf '  kb_adv_res_%s: %s\n' "${s}" "${id}"; IDS+=("${id}")
done

echo "=== AlgoTune (no-debug resume shards, rounds 23)"
for i in 0 1 2 3 4 5 6 7; do
    start=$((i * 20))
    name="full_algotune_recursive_1702_shard${i}"
    id=$(env EXTERNAL_SERVER=1 MODEL_URL="${MODEL_URL}" ALGOTUNE_ROBUST=1 \
        MANIFEST="${MANIFEST}" DATASET_ROOT="${DATASET_ROOT}" \
        START="${start}" LIMIT=20 ROUNDS=23 \
        EXPERIMENT_DIR="${LOGS}/at_full/${name}" \
        USE_DEBUG=0 SELECTION=bestN_last NUM_MAP_ELITES=1 \
        sbatch --parsable --partition=gpu --gres=gpu:0 --cpus-per-task=8 \
        --mem=64G --time=2-00:00:00 -J "at_rec_res_${i}" "${AT_LAUNCH}") || exit 1
    printf '  at_rec_res_%s: %s\n' "${i}" "${id}"; IDS+=("${id}")
done
for i in 0 1 2 3 4 5 6 7; do
    start=$((i * 20))
    name="advanced_resume_shard${i}"
    id=$(env EXTERNAL_SERVER=1 MODEL_URL="${MODEL_URL}" ALGOTUNE_ROBUST=1 \
        MANIFEST="${MANIFEST}" DATASET_ROOT="${DATASET_ROOT}" \
        START="${start}" LIMIT=20 ROUNDS=23 \
        EXPERIMENT_DIR="${LOGS}/at_full/${name}" \
        USE_DEBUG=0 SELECTION=map_elites MAP_ELITES_METHOD=dynamic \
        NUM_MAP_ELITES=3 USE_STRATEGY=1 \
        sbatch --parsable --partition=gpu --gres=gpu:0 --cpus-per-task=8 \
        --mem=64G --time=2-00:00:00 -J "at_adv_res_${i}" "${AT_LAUNCH}") || exit 1
    printf '  at_adv_res_%s: %s\n' "${i}" "${id}"; IDS+=("${id}")
done

echo "=== submitted ${#IDS[@]} jobs"
printf 'jobids: %s\n' "${IDS[*]}"
