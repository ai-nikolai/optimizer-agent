#!/usr/bin/env bash
# Offline smoke test of the generic example: no model server required.
#
#   bash test.sh
#
# For the unit/integration tests use:
#   python -m pytest tests -q

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

TEST=1 \
NUM_ITERATIONS="${NUM_ITERATIONS:-2}" \
NUM_SAMPLES="${NUM_SAMPLES:-2}" \
exec bash examples/generic_task/run.sh
