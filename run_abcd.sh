#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON="$(command -v python || command -v python3)"
fi
exec "$PYTHON" -u run_experiments.py "$@"
