#!/usr/bin/env bash
# Shared environment helpers for the benchmark Slurm launchers.
#
# The launchers were written for an NVIDIA cluster with conda environments
# (``env_vllm30`` for the OpenAI-compatible model server, ``env_kb2`` for the
# agent and evaluator) and ``CUDA_HOME=/usr/local/cuda``. This file keeps that
# behaviour when those exist, and makes the same launchers work on an AMD ROCm
# cluster:
#
#   * activate a venv (``AGENT_VENV`` / ``SERVER_VENV``) when conda is absent;
#   * on ROCm drop ``CUDA_HOME`` and set ``ROCM_HOME`` + ``PYTORCH_ROCM_ARCH``;
#   * select GPUs with ``HIP_VISIBLE_DEVICES`` (AMD) or ``CUDA_VISIBLE_DEVICES``;
#   * optionally use an external OpenAI-compatible endpoint instead of vLLM.
#
# Source this file from a launcher; it only defines functions. Nothing is
# activated until the launcher calls one of the ``oa_activate_*`` helpers.
#
# Environment variables understood here:
#
#   OA_BACKEND=amd|nvidia     force platform detection
#   AGENT_VENV=/path/venv     agent + evaluator environment (else conda env_kb2)
#   SERVER_VENV=/path/venv    model-server environment (else conda env_vllm30)
#   AGENT_CONDA_ENV=env_kb2   conda fallback for the agent
#   SERVER_CONDA_ENV=env_vllm30
#   AGENT_GPU=1               GPU index for the agent (relative to the allocation)
#   SERVER_GPU=0              GPU index for vLLM
#   EXTERNAL_SERVER=1         do not start vLLM; use MODEL_URL
#   MODEL_URL=http://host:30000  base URL of an already-running server
#   MODEL_API_KEY=...         optional bearer token for the model server
#   PYTORCH_ROCM_ARCH=gfx942  override the ROCm target architecture
#   SERVER_WAIT_SECONDS=1800  how long to wait for the model server

# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------
oa_is_amd() {
    case "${OA_BACKEND:-}" in
        amd) return 0 ;;
        nvidia) return 1 ;;
    esac
    if [ -n "${ROCM_HOME:-}" ] && [ -d "${ROCM_HOME}" ]; then
        return 0
    fi
    if [ -d /opt/rocm ]; then
        return 0
    fi
    if command -v hipcc >/dev/null 2>&1 && ! command -v nvcc >/dev/null 2>&1; then
        return 0
    fi
    return 1
}

oa_rocm_home() {
    if [ -n "${ROCM_HOME:-}" ] && [ -d "${ROCM_HOME}" ]; then
        printf '%s\n' "${ROCM_HOME}"
        return 0
    fi
    local candidate
    for candidate in /opt/rocm /opt/rocm-*; do
        if [ -d "${candidate}" ]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    return 1
}

oa_platform() {
    if oa_is_amd; then
        printf 'amd\n'
    else
        printf 'nvidia\n'
    fi
}

# ---------------------------------------------------------------------------
# Python environment activation
# ---------------------------------------------------------------------------
oa_activate_conda_env() {
    local name="$1"
    if ! command -v conda >/dev/null 2>&1; then
        return 1
    fi
    if ! declare -F conda >/dev/null 2>&1; then
        local base=""
        base="$(conda info --base 2>/dev/null || true)"
        if [ -n "${base}" ] && [ -f "${base}/etc/profile.d/conda.sh" ]; then
            # shellcheck disable=SC1090
            source "${base}/etc/profile.d/conda.sh"
        elif [ -n "${CONDA_SH:-}" ] && [ -f "${CONDA_SH}" ]; then
            # shellcheck disable=SC1090
            source "${CONDA_SH}"
        fi
    fi
    conda activate "${name}" >/dev/null 2>&1
}

oa_activate_agent_env() {
    if [ -n "${AGENT_VENV:-}" ]; then
        if [ ! -f "${AGENT_VENV}/bin/activate" ]; then
            echo "FATAL: AGENT_VENV is not a virtualenv: ${AGENT_VENV}" >&2
            return 1
        fi
        # shellcheck disable=SC1090
        source "${AGENT_VENV}/bin/activate"
        return 0
    fi
    if [ -n "${CONDA_SH:-}" ] || [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ] \
        || command -v conda >/dev/null 2>&1; then
        if oa_activate_conda_env "${AGENT_CONDA_ENV:-env_kb2}"; then
            return 0
        fi
    fi
    echo "FATAL: no agent Python environment found." >&2
    echo "       Set AGENT_VENV=/path/to/venv (with optimizer-agent installed)" >&2
    echo "       or provide conda env '${AGENT_CONDA_ENV:-env_kb2}'." >&2
    return 1
}

oa_activate_server_env() {
    if [ -n "${SERVER_VENV:-}" ]; then
        if [ ! -f "${SERVER_VENV}/bin/activate" ]; then
            echo "FATAL: SERVER_VENV is not a virtualenv: ${SERVER_VENV}" >&2
            return 1
        fi
        # shellcheck disable=SC1090
        source "${SERVER_VENV}/bin/activate"
        return 0
    fi
    if oa_activate_conda_env "${SERVER_CONDA_ENV:-env_vllm30}"; then
        return 0
    fi
    echo "WARN: server env '${SERVER_CONDA_ENV:-env_vllm30}' unavailable;" >&2
    echo "      falling back to the agent environment." >&2
    oa_activate_agent_env
}

# ---------------------------------------------------------------------------
# GPU visibility and compiler environment
# ---------------------------------------------------------------------------
oa_export_gpu_env() {
    local index="${1:-0}"
    if oa_is_amd; then
        local rocm=""
        rocm="$(oa_rocm_home || true)"
        if [ -n "${rocm}" ]; then
            export ROCM_HOME="${rocm}"
            if [ -d "${rocm}/bin" ]; then
                export PATH="${rocm}/bin:${PATH}"
            fi
        fi
        export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx942}"
        export HIP_VISIBLE_DEVICES="${index}"
        export CUDA_VISIBLE_DEVICES="${index}"
        unset CUDA_HOME CUDA_PATH
    else
        export CUDA_VISIBLE_DEVICES="${index}"
        export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
        if [ -d "${CUDA_HOME}/bin" ]; then
            export PATH="${CUDA_HOME}/bin:${PATH}"
        fi
    fi
}

oa_hide_gpus() {
    export CUDA_VISIBLE_DEVICES=""
    export HIP_VISIBLE_DEVICES=""
}

# ---------------------------------------------------------------------------
# OpenAI-compatible model server
# ---------------------------------------------------------------------------
oa_model_url() {
    printf '%s\n' "${MODEL_URL:-http://localhost:${PORT:-30000}}"
}

# Base URL for the OpenAI ``/v1`` API, accepting MODEL_URL with or without the
# trailing ``/v1``.
oa_model_v1_url() {
    local base
    base="$(oa_model_url)"
    base="${base%/}"
    case "${base}" in
        */v1) printf '%s\n' "${base}" ;;
        *) printf '%s/v1\n' "${base}" ;;
    esac
}

oa_server_is_external() {
    [ "${EXTERNAL_SERVER:-0}" = "1" ] || [ -n "${MODEL_URL:-}" ]
}

oa_wait_for_model_server() {
    local url="$1"
    local pid="${2:-}"
    local base="${url%/}"
    local health="${base}/health"
    local models="${base}/v1/models"
    local -a auth=()
    if [ -n "${MODEL_API_KEY:-}" ]; then
        auth=(-H "Authorization: Bearer ${MODEL_API_KEY}")
    fi
    echo "=== waiting for model server at ${base} at $(date +%T)"
    local attempt
    for attempt in $(seq 1 "${SERVER_WAIT_SECONDS:-1800}"); do
        if curl -s -f --max-time 5 --connect-timeout 2 "${auth[@]+"${auth[@]}"}" "${health}" >/dev/null 2>&1 \
            || curl -s -f --max-time 5 --connect-timeout 2 "${auth[@]+"${auth[@]}"}" "${models}" >/dev/null 2>&1; then
            echo "=== model server ready at $(date +%T)"
            return 0
        fi
        if [ -n "${pid}" ] && ! kill -0 "${pid}" 2>/dev/null; then
            echo "FATAL: model server died during startup" >&2
            return 1
        fi
        sleep 2
    done
    echo "FATAL: model server did not become ready after ${SERVER_WAIT_SECONDS:-1800} attempts" >&2
    return 1
}

# Start vLLM unless an external server was requested. On success, SERVER_PID is
# set (empty for an external server) and MODEL_URL points at the endpoint.
oa_start_model_server() {
    local log="${1:-logs/vllm.log}"
    SERVER_PID=""
    if oa_server_is_external; then
        export MODEL_URL="$(oa_model_url)"
        echo "=== using external model server at ${MODEL_URL} (vLLM not started)"
        oa_wait_for_model_server "${MODEL_URL}" || return 1
        return 0
    fi
    oa_export_gpu_env "${SERVER_GPU:-0}"
    export PYTHONUNBUFFERED=1
    local model="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
    local -a launch
    if [ -n "${SERVER_IMAGE:-}" ]; then
        # Run vLLM from a ROCm Apptainer image (no vLLM in the agent venv).
        # This mirrors robust_kernelbench's AMD serving path.
        if ! command -v apptainer >/dev/null 2>&1; then
            echo "FATAL: SERVER_IMAGE is set but apptainer is not available" >&2
            return 1
        fi
        if oa_is_amd && [ -z "${VLLM_ROCM_USE_AITER:-}" ]; then
            # aiter's JIT MoE build fails on this node; force the safe path.
            export VLLM_ROCM_USE_AITER=0
        fi
        if [ -z "${HF_HOME:-}" ] && [ -d "/projects/${USER:-$(id -un)}/rkb/hf/hub" ]; then
            export HF_HOME="/projects/${USER:-$(id -un)}/rkb/hf"
        fi
        local -a binds=(--bind "${HOME}:${HOME}")
        local dir
        for dir in /projects "${TMPDIR:-/tmp}"; do
            if [ -d "${dir}" ]; then
                binds+=(--bind "${dir}:${dir}")
            fi
        done
        local hf_home="${HF_HOME:-$HOME/.cache/huggingface}"
        local -a envs=(
            --env "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES}"
            --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
            --env "HF_HOME=${hf_home}"
            --env "PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-gfx942}"
            --env "TOKENIZERS_PARALLELISM=false"
            --env "HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-0}"
        )
        local var
        for var in VLLM_ROCM_USE_AITER VLLM_USE_AITER VLLM_ROCM_USE_AITER_MOE NCCL_DEBUG; do
            if [ -n "${!var:-}" ]; then
                envs+=(--env "${var}=${!var}")
            fi
        done
        launch=(apptainer exec --rocm "${binds[@]}" "${envs[@]}" "${SERVER_IMAGE}" python)
        echo "=== starting vLLM in ${SERVER_IMAGE} for ${JOB_ID:-job} at $(date +%T)"
    else
        oa_activate_server_env || return 1
        launch=(python)
        echo "=== starting vLLM for ${JOB_ID:-job} at $(date +%T)"
    fi
    setsid "${launch[@]}" -m vllm.entrypoints.openai.api_server \
        --model "${model}" \
        --served-model-name "${model}" \
        --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-1}" \
        --host "${SERVER_HOST:-0.0.0.0}" \
        --port "${PORT:-30000}" \
        --max-model-len "${MAX_MODEL_LEN:-32768}" \
        --gpu-memory-utilization "${GPU_MEM_UTIL:-0.85}" \
        --dtype bfloat16 \
        --enforce-eager > "${log}" 2>&1 &
    SERVER_PID=$!
    export MODEL_URL="http://localhost:${PORT}"
    if ! oa_wait_for_model_server "${MODEL_URL}" "${SERVER_PID}"; then
        tail -40 "${log}" >&2 || true
        return 1
    fi
}

oa_stop_model_server() {
    if [ -n "${SERVER_PID:-}" ]; then
        echo "=== stopping vLLM (pgid ${SERVER_PID}) at $(date +%T)"
        kill -- "-${SERVER_PID}" 2>/dev/null || kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
        SERVER_PID=""
    fi
}
