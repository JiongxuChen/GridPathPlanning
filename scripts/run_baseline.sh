#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/baseline
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" python -u scripts/baseline.py "$@" 2>&1 | tee "logs/baseline/${1:-help}_$(date +%Y%m%d_%H%M%S)_$$.log"
