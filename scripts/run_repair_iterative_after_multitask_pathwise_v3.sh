#!/usr/bin/env bash
set -euo pipefail
script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
while [[ ! -f "$script_root/pyproject.toml" ]]; do
  [[ "$script_root" != / ]] || { echo '找不到项目根目录' >&2; exit 2; }
  script_root="$(dirname -- "$script_root")"
done
cd -- "$script_root"
mkdir -p logs/improvement_repair_iterative_after_multitask_pathwise_v3
log="logs/improvement_repair_iterative_after_multitask_pathwise_v3/${1:-help}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "日志：$log"
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" \
  python -u scripts/internal/repair_iterative_after_multitask_pathwise_v3.py "$@" 2>&1 | tee "$log"
