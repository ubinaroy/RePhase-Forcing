#!/usr/bin/env bash
# Thin pass-through wrapper. Activate the RePhase environment first, then
# pass the generation recipe and every machine-dependent path explicitly.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python}" "$SCRIPT_DIR/run_generation.py" "$@"
