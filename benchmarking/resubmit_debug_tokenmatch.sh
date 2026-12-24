#!/usr/bin/env bash
# Follow-on resume for the optimizer-agent "+debug" rows so their total token
# spend matches the extended "no-debug" rows (token-matched comparison).
#
# The no-debug rows were resumed to a higher iteration count and spent far more
# tokens; here each +debug family is resumed from its saved state to the
# iteration count that lands its total tokens on the no-debug total:
#
#   family                      cur N -> target N   cur tok -> target tok
#   AlgoTune recursive +debug     5   -> 16          9.38M  -> 30.76M
#   AlgoTune advanced  +debug     4   -> 14          14.49M -> 51.41M
#   KernelBench recursive +debug  5   -> 38          2.57M  -> 19.48M
#   KernelBench advanced  +debug  4   -> 20          4.44M  -> 22.27M
#
# All jobs resume in place (completed problems/tasks are skipped) and use a
# single shared vLLM server on port 30010. The +debug settings match the
# original runs (use_debug=1, num_debug_iterations=1, feedback rules_llm for
# AlgoTune / rules for KernelBench, advanced = map_elites dynamic x3 + strategy).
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

echo "=== KernelBench +debug (recursive target 38, advanced target 20)"
for s in 1 26 51 76; do
    end=$((s == 1 ? 25 : s + 24))
    name="kb_full_recursive_debug_s${s}"
    id=$(env EXTERNAL_SERVER=1 MODEL_URL="${MODEL_URL}" \
        PROBLEM_START="${s}" PROBLEM_END="${end}" ROUNDS=38 \
        EXPERIMENT_NAME="${name}" EXPERIMENT_DIR="${LOGS}/kb_full/${name}" \
        USE_DEBUG=1 DEBUG_ITERATIONS=1 SELECTION=bestN_last \
        NUM_MAP_ELITES=1 USE_STRATEGY=0 FEEDBACK_STRATEGY=rules \
        sbatch --parsable --partition=gpu --gres=gpu:1 --cpus-per-task=12 \
        --mem=128G --time=2-00:00:00 -J "kb_rec_dbg_res_${s}" "${KB_LAUNCH}") || exit 1
    printf '  kb_rec_dbg_res_%s: %s\n' "${s}" "${id}"; IDS+=("${id}")
done
for s in 1 26 51 76; do
    end=$((s == 1 ? 25 : s + 24))
    name="kb_full_advanced_debug_s${s}"
    id=$(env EXTERNAL_SERVER=1 MODEL_URL="${MODEL_URL}" \
        PROBLEM_START="${s}" PROBLEM_END="${end}" ROUNDS=20 \
        EXPERIMENT_NAME="${name}" EXPERIMENT_DIR="${LOGS}/kb_full/${name}" \
        USE_DEBUG=1 DEBUG_ITERATIONS=1 SELECTION=map_elites \
        MAP_ELITES_METHOD=dynamic NUM_MAP_ELITES=3 USE_STRATEGY=1 \
        FEEDBACK_STRATEGY=rules \
        sbatch --parsable --partition=gpu --gres=gpu:1 --cpus-per-task=12 \
        --mem=128G --time=2-00:00:00 -J "kb_adv_dbg_res_${s}" "${KB_LAUNCH}") || exit 1
    printf '  kb_adv_dbg_res_%s: %s\n' "${s}" "${id}"; IDS+=("${id}")
done

echo "=== AlgoTune +debug (recursive target 16, advanced target 14)"
for i in 0 1 2 3 4 5 6 7; do
    start=$((i * 20))
    name="full_algotune_recursive_debug_1822_shard${i}"
    id=$(env EXTERNAL_SERVER=1 MODEL_URL="${MODEL_URL}" ALGOTUNE_ROBUST=1 \
        MANIFEST="${MANIFEST}" DATASET_ROOT="${DATASET_ROOT}" \
        START="${start}" LIMIT=20 ROUNDS=16 \
        EXPERIMENT_DIR="${LOGS}/at_full/${name}" \
        USE_DEBUG=1 DEBUG_ITERATIONS=1 SELECTION=bestN_last NUM_MAP_ELITES=1 \
        sbatch --parsable --partition=gpu --gres=gpu:0 --cpus-per-task=8 \
        --mem=64G --time=2-00:00:00 -J "at_rec_dbg_res_${i}" "${AT_LAUNCH}") || exit 1
    printf '  at_rec_dbg_res_%s: %s\n' "${i}" "${id}"; IDS+=("${id}")
done
for i in 0 1 2 3 4 5 6 7; do
    start=$((i * 20))
    name="full_algotune_advanced_debug_1853_shard${i}"
    id=$(env EXTERNAL_SERVER=1 MODEL_URL="${MODEL_URL}" ALGOTUNE_ROBUST=1 \
        MANIFEST="${MANIFEST}" DATASET_ROOT="${DATASET_ROOT}" \
        START="${start}" LIMIT=20 ROUNDS=14 \
        EXPERIMENT_DIR="${LOGS}/at_full/${name}" \
        USE_DEBUG=1 DEBUG_ITERATIONS=1 SELECTION=map_elites \
        MAP_ELITES_METHOD=dynamic NUM_MAP_ELITES=3 USE_STRATEGY=1 \
        sbatch --parsable --partition=gpu --gres=gpu:0 --cpus-per-task=8 \
        --mem=64G --time=2-00:00:00 -J "at_adv_dbg_res_${i}" "${AT_LAUNCH}") || exit 1
    printf '  at_adv_dbg_res_%s: %s\n' "${i}" "${id}"; IDS+=("${id}")
done

echo "=== submitted ${#IDS[@]} jobs"
printf 'jobids: %s\n' "${IDS[*]}"
