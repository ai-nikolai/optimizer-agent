#!/usr/bin/env bash
# Run the self-contained generic example.
#
#   bash examples/generic_task/run.sh          # needs an OpenAI-compatible server
#   TEST=1 bash examples/generic_task/run.sh   # offline smoke test, no server
#
# Any OpenAI-compatible server works (vLLM, SGLang, a hosted API) on NVIDIA or
# AMD. The agent itself is CPU-only: it only calls /v1/chat/completions. This
# example imports nothing from benchmarking/.
#
# Overrides:
#   MODEL_URL=http://localhost:30000
#   MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct
#   MODEL_API_KEY=<no_key>
#   NUM_ITERATIONS=3  NUM_SAMPLES=2
#   EXPERIMENTS_DIR=./experiments/generic_task
#   FEEDBACK_CONFIG=./examples/feedback/evaluator_supplied.json
#   PYTHON=python

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"

PYTHON="${PYTHON:-python}"
MODEL_URL="${MODEL_URL:-http://localhost:30000}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
MODEL_API_KEY="${MODEL_API_KEY:-<no_key>}"
NUM_ITERATIONS="${NUM_ITERATIONS:-3}"
NUM_SAMPLES="${NUM_SAMPLES:-2}"
EXPERIMENTS_DIR="${EXPERIMENTS_DIR:-${REPO}/experiments/generic_task}"
FEEDBACK_CONFIG="${FEEDBACK_CONFIG:-${REPO}/examples/feedback/evaluator_supplied.json}"

TEST_ARGS=()
if [ "${TEST:-0}" = "1" ]; then
    TEST_ARGS=(--test)
fi

mkdir -p "${EXPERIMENTS_DIR}"
cd "${REPO}"

echo "=== optimizer-agent generic example"
echo "    model:       ${MODEL_NAME}"
echo "    endpoint:    ${MODEL_URL}"
echo "    iterations:  ${NUM_ITERATIONS} x ${NUM_SAMPLES} samples"
echo "    experiments: ${EXPERIMENTS_DIR}"
if [ "${TEST:-0}" = "1" ]; then
    echo "    mode:        --test (no model server needed)"
fi

"${PYTHON}" -m optimizer_agent.cli \
    --baseline "${HERE}/baseline.txt" \
    --evaluate "${HERE}/evaluate.py" \
    --prompt-config-file "${HERE}/prompt_config.json" \
    --feedback-config-file "${FEEDBACK_CONFIG}" \
    --num-iterations "${NUM_ITERATIONS}" \
    --num-samples "${NUM_SAMPLES}" \
    --model-url "${MODEL_URL}" \
    --model-name "${MODEL_NAME}" \
    --model-api-key "${MODEL_API_KEY}" \
    --experiments-dir "${EXPERIMENTS_DIR}" \
    "${TEST_ARGS[@]+"${TEST_ARGS[@]}"}"
