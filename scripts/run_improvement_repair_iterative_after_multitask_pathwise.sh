#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/repair_iterative
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" python -u scripts/improvement_repair_iterative_after_multitask_pathwise.py "$@" 2>&1 | tee "logs/repair_iterative/${1:-help}_$(date +%Y%m%d_%H%M%S)_$$.log"
