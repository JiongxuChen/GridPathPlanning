#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/verify_pathwise
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" python -u scripts/improvement_verify_multitask_pathwise.py "$@" 2>&1 | tee "logs/verify_pathwise/${1:-help}_$(date +%Y%m%d_%H%M%S)_$$.log"
