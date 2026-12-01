#!/usr/bin/env bash
# Convenience wrapper for the self-contained generic example.
#
#   bash run.sh          # needs an OpenAI-compatible server (MODEL_URL)
#   TEST=1 bash run.sh   # offline smoke test
#
# See examples/generic_task/README.md for the full guide.

set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/examples/generic_task/run.sh" "$@"
