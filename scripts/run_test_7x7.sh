#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/test_7x7
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" \
  python -u scripts/test_7x7.py "$@" 2>&1 | tee "logs/test_7x7/${1:-help}_$(date +%Y%m%d_%H%M%S)_$$.log"
