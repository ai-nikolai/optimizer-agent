#!/usr/bin/env bash
# Submit the final five-row benchmark matrix (see benchmarking/HANDOVER.md).
#
#   AlgoTune (154 tasks)     recursive + debug / no debug
#                            advanced  + debug / no debug
#                            OpenEvolve
#   KernelBench (100 tasks)  same five rows
#
# Robust AlgoTune evaluator (5 seeds, isolated timing), shared prompts and
# feedback, 3 h per-task cap, results in $RESULTS_ROOT.
#
# Three rows may already exist from the November batch; they are reused when
# present and submitted here when missing, so this script is self-contained on
# a fresh cluster. Safe to re-run: it only submits what is absent.
#
# Portability:
#   * GPUs are requested without `scratch`; caches go to $TMPDIR.
#   * Set AGENT_VENV=/path/to/venv if `python` is not already the agent env.
#   * Set EXTERNAL_SERVER=1 and MODEL_URL=... to skip vLLM in every job.
#   * On an 8-GPU node the jobs queue in waves; KernelBench needs 2 GPUs per
#     job, AlgoTune arrays need one GPU per shard. See benchmarking/AMD.md.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$(dirname "${REPO}")/optimizer-agent-results}"
TAG="${TAG:-final_}"
PARTITION="${PARTITION:-gpu}"
ACCOUNT="${ACCOUNT:-}"
GRES="${GRES:-}"                 # optional override, e.g. gpu:2 (no scratch on ROCm clusters)
KB_TIME="${KB_TIME:-24:00:00}"
AT_TIME="${AT_TIME:-12:00:00}"
OE_TIME="${OE_TIME:-18:00:00}"
# If the caller activated a venv/conda env, pass it to the jobs so the
# preflight and the job payloads use the same interpreter.
if [ -z "${AGENT_VENV:-}" ] && [ -n "${VIRTUAL_ENV:-}" ]; then
    export AGENT_VENV="${VIRTUAL_ENV}"
fi
if [ -z "${AGENT_CONDA_ENV:-}" ] && [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
    export AGENT_CONDA_ENV="${CONDA_DEFAULT_ENV}"
fi
PYTHON="${PYTHON:-${AGENT_VENV:+${AGENT_VENV}/bin/python}}"
PYTHON="${PYTHON:-python}"
mkdir -p "${RESULTS_ROOT}"

if ! squeue -u "${USER}" -h -o "%T" >/dev/null 2>&1; then
    echo "FATAL: Slurm is not reachable (controller/DNS). Nothing submitted." >&2
    echo "       Re-run this script once 'squeue' works." >&2
    exit 1
fi

cd "${REPO}" || exit 1
source "${REPO}/benchmarking/scripts/slurm_env.sh"

# Preflight: fail before submitting anything if the environment is incomplete.
# Run from the repo root: importing from $HOME shadows the robust_kernelbench
# package with the checkout's top-level directory.
if ! "${PYTHON}" -c "import optimizer_agent" >/dev/null 2>&1; then
    echo "FATAL: optimizer_agent is not importable with ${PYTHON}." >&2
    echo "       Set AGENT_VENV=/path/to/venv or activate the agent env and 'pip install -e .'." >&2
    exit 1
fi
if ! "${PYTHON}" -c "import robust_kernelbench" >/dev/null 2>&1; then
    echo "FATAL: robust_kernelbench is not importable with ${PYTHON}." >&2
    echo "       Clone it, 'pip install -e' it and set ROBUST_KERNELBENCH_ROOT." >&2
    exit 1
fi
if ! "${PYTHON}" -c "from robust_kernelbench.inference_common import load_dataset_for_level" >/dev/null 2>&1; then
    echo "FATAL: robust_kernelbench is too old: inference_common.load_dataset_for_level is missing." >&2
    echo "       Check the checkout out to v2 (50d802c) or newer; see benchmarking/ROBUST_KERNELBENCH_AMD_HANDOFF.md." >&2
    exit 1
fi
if [ ! -d "${ALGOTUNE_ROOT:-$HOME/AlgoTune}" ]; then
    echo "FATAL: AlgoTune checkout not found. Set ALGOTUNE_ROOT (or clone to $HOME/AlgoTune)." >&2
    exit 1
fi
if [ ! -d "${OPENEVOLVE_ROOT:-$HOME/openevolve}" ]; then
    echo "FATAL: OpenEvolve checkout not found. Set OPENEVOLVE_ROOT (or clone to $HOME/openevolve)." >&2
    exit 1
fi
if [ "${EXTERNAL_SERVER:-0}" != "1" ] && [ -z "${MODEL_URL:-}" ]; then
    if ! command -v vllm >/dev/null 2>&1 && ! "${PYTHON}" -c "import vllm" >/dev/null 2>&1; then
        echo "WARN: vLLM is not importable; each job will try to start it and fail." >&2
        echo "      Set EXTERNAL_SERVER=1 MODEL_URL=http://host:port to use a running server." >&2
    fi
fi

# Normalise the external checkouts so the jobs see the same paths used in the
# preflight (launchers default to $HOME/<name>).
export ALGOTUNE_ROOT="${ALGOTUNE_ROOT:-$HOME/AlgoTune}"
export OPENEVOLVE_ROOT="${OPENEVOLVE_ROOT:-$HOME/openevolve}"
export ROBUST_KERNELBENCH_ROOT="${ROBUST_KERNELBENCH_ROOT:-$HOME/robust_kernelbench}"
# The shared venv's editable install may point at an older checkout; make the
# configured root win for the preflight and the OpenEvolve preparation scripts.
export PYTHONPATH="${REPO}:${ROBUST_KERNELBENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

SLURM_OPTS=(--parsable --partition="${PARTITION}")
[ -n "${ACCOUNT}" ] && SLURM_OPTS+=(--account="${ACCOUNT}")
[ -n "${GRES}" ] && SLURM_OPTS+=(--gres="${GRES}")

have_dir() { compgen -G "$1" >/dev/null; }

prepare_openevolve() {
    local oe_root="${OPENEVOLVE_ROOT:-$HOME/openevolve}"
    local model_url
    model_url="$(oa_model_v1_url)"
    local model_name="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
    local max_tokens="${MAX_TOKENS:-8192}"
    if [ ! -d benchmarking/agents/openevolve/algotune/tasks_full ]; then
        echo "=== preparing OpenEvolve AlgoTune tasks (one-off, CPU)"
        "${PYTHON}" benchmarking/agents/openevolve/algotune/prepare_tasks.py \
            --source "${oe_root}/examples/algotune" \
            --manifest benchmarking/tasks/algotune/tasks_full.json \
            --output benchmarking/agents/openevolve/algotune/tasks_full \
            --checkpoint-interval 1 --clean \
            --model-url "${model_url}" --model-name "${model_name}" \
            --max-tokens "${max_tokens}" || exit 1
    fi
    if [ ! -d benchmarking/agents/openevolve/kernelbench/tasks/level_1/pid_1 ]; then
        echo "=== preparing OpenEvolve KernelBench tasks (one-off, CPU)"
        "${PYTHON}" benchmarking/agents/openevolve/kernelbench/prepare_tasks.py \
            --level 1 --limit 100 --clean \
            --model-url "${model_url}" --model-name "${model_name}" \
            --max-tokens "${max_tokens}" || exit 1
    fi
}

submit_kb() {   # name, start, end, extra env...
    local name="$1" start="$2" end="$3"; shift 3
    env RUN_PREFIX="${TAG}" EXPERIMENT_NAME="${name}" \
        PROBLEM_START="${start}" PROBLEM_END="${end}" ROUNDS="${KB_ROUNDS}" "$@" \
        sbatch "${SLURM_OPTS[@]}" --time="${KB_TIME}" \
        benchmarking/agents/recursive/run_slurm.sh
}

submit_at() {   # kind, debug, extra env...
    local kind="$1" debug="$2"; shift 2
    env RUN_PREFIX="${TAG}" EXPERIMENT_KIND="${kind}" NUM_SHARDS=3 \
        ROUNDS="${AT_ROUNDS}" USE_DEBUG="${debug}" ALGOTUNE_ROBUST=1 "$@" \
        sbatch "${SLURM_OPTS[@]}" --array=0-2 --time="${AT_TIME}" \
        benchmarking/agents/optimizer-agent/algotune/run_full_slurm.sh
}

ADV=(SELECTION=map_elites MAP_ELITES_METHOD=dynamic NUM_MAP_ELITES=3 USE_STRATEGY=1)
IDS=()

echo "=== KernelBench"
KB_ROUNDS=5
for dbg in 1 0; do
    label=$([ "$dbg" = 1 ] && echo debug || echo nodebug)
    for part in a b; do
        if [ "$part" = a ]; then start=1; end=50; else start=51; end=100; fi
        ids=$(submit_kb "recursive_${label}_${part}" "$start" "$end" USE_DEBUG="$dbg") || exit 1
        printf '  recursive %-8s %s: %s\n' "$label" "$part" "$ids"; IDS+=("$ids")
    done
done

KB_ROUNDS=4
for dbg in 1 0; do
    label=$([ "$dbg" = 1 ] && echo debug || echo nodebug)
    for part in a b; do
        if [ "$part" = a ]; then start=1; end=50; else start=51; end=100; fi
        ids=$(submit_kb "advanced_${label}_${part}" "$start" "$end" USE_DEBUG="$dbg" "${ADV[@]}") || exit 1
        printf '  advanced  %-8s %s: %s\n' "$label" "$part" "$ids"; IDS+=("$ids")
    done
done

echo "=== AlgoTune"
AT_ROUNDS=5
ids=$(submit_at recursive_debug 1 SELECTION=bestN_last) || exit 1
printf '  recursive debug     : %s\n' "$ids"; IDS+=("$ids")

AT_ROUNDS=4
ids=$(submit_at advanced_debug 1 "${ADV[@]}") || exit 1
printf '  advanced debug      : %s\n' "$ids"; IDS+=("$ids")

# --- reused rows: submit only when absent -------------------------------------
if have_dir "${RESULTS_ROOT}/${TAG}algotune_recursive_nodebug_*" \
   || have_dir "${RESULTS_ROOT}/nodebug_algotune_recursive_1855718_*"; then
    echo "  recursive no debug  : present, skipped"
else
    AT_ROUNDS=5
    ids=$(submit_at recursive_nodebug 0 SELECTION=bestN_last) || exit 1
    printf '  recursive no debug  : %s\n' "$ids"; IDS+=("$ids")
fi

if have_dir "${RESULTS_ROOT}/${TAG}algotune_advanced_nodebug_*"; then
    echo "  advanced no debug   : present, skipped"
elif have_dir "${RESULTS_ROOT}/nodebug_algotune_advanced_1855719_shard2"; then
    echo "  advanced no debug   : complete, skipped"
elif have_dir "${RESULTS_ROOT}/nodebug_algotune_advanced_1855719_*"; then
    ids=$(env RUN_PREFIX=nodebug_ EXPERIMENT_KIND=advanced NUM_SHARDS=3 ROUNDS=4 \
        "${ADV[@]}" USE_DEBUG=0 ALGOTUNE_ROBUST=1 \
        EXPERIMENT_DIR="${RESULTS_ROOT}/nodebug_algotune_advanced_1855719_shard2" \
        sbatch "${SLURM_OPTS[@]}" --array=2 --time="${AT_TIME}" \
        benchmarking/agents/optimizer-agent/algotune/run_full_slurm.sh) || exit 1
    printf '  advanced no debug   : %s (shard 2 only)\n' "$ids"; IDS+=("$ids")
else
    AT_ROUNDS=4
    ids=$(submit_at advanced_nodebug 0 "${ADV[@]}") || exit 1
    printf '  advanced no debug   : %s\n' "$ids"; IDS+=("$ids")
fi

if ! have_dir "${RESULTS_ROOT}/${TAG}openevolve_algotune_*"; then
    prepare_openevolve
fi
if have_dir "${RESULTS_ROOT}/${TAG}openevolve_algotune_*"; then
    echo "  OpenEvolve          : present, skipped"
else
    ids=$(env RUN_PREFIX="${TAG}" NUM_SHARDS=8 TOTAL_TASKS=154 ITERATIONS=20 \
        CHECKPOINT_INTERVAL=1 PREPARE=0 ALGOTUNE_ROBUST=1 \
        sbatch "${SLURM_OPTS[@]}" --array=0-7 --time="${OE_TIME}" \
        benchmarking/agents/openevolve/algotune/run_full_slurm.sh) || exit 1
    printf '  OpenEvolve          : %s\n' "$ids"; IDS+=("$ids")
fi

if ! have_dir "${RESULTS_ROOT}/${TAG}openevolve_kernelbench_*" \
   && ! have_dir "${RESULTS_ROOT}/clean_openevolve_kernelbench_*"; then
    prepare_openevolve
fi
if have_dir "${RESULTS_ROOT}/${TAG}openevolve_kernelbench_*" \
   || have_dir "${RESULTS_ROOT}/clean_openevolve_kernelbench_*"; then
    echo "  OpenEvolve KB       : present, skipped"
else
    ids=$(env RUN_PREFIX="${TAG}" NUM_SHARDS=4 TOTAL_TASKS=100 ITERATIONS=50 \
        PREPARE=0 sbatch "${SLURM_OPTS[@]}" --array=0-3 --time="${KB_TIME}" \
        benchmarking/agents/openevolve/kernelbench/run_full_slurm.sh) || exit 1
    printf '  OpenEvolve KB       : %s\n' "$ids"; IDS+=("$ids")
fi

cat <<EOF

submitted: ${#IDS[@]} job group(s)

when they finish:
  ${PYTHON} benchmarking/aggregate_results.py --tag ${TAG}
EOF
