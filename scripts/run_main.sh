#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export INTERPOL_ROOT="${PROJECT_ROOT}"
export INTERPOL_MODEL_ROOT="${INTERPOL_MODEL_ROOT:-models}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" -m interpol.pipeline.run_pipeline "$@"
