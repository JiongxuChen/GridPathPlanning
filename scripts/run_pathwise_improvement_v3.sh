#!/usr/bin/env bash
set -euo pipefail
script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
while [[ ! -f "$script_root/pyproject.toml" ]]; do
  [[ "$script_root" != / ]] || { echo '找不到项目根目录' >&2; exit 2; }
  script_root="$(dirname -- "$script_root")"
done
cd -- "$script_root"
if [[ $# -eq 0 ]]; then
  echo '用法：prepare|train|source-dev|calibrate|evaluate|test|review|summarize [--models t5_base ...|all] [--variants main no_tracker no_calibration no_tracker_no_calibration] [--split dev|test_id|test_ood] [--device cuda:0] [--min-free-gib 4]'
  exit 2
fi
mkdir -p logs/improvement_verify_multitask_pathwise_v3
log="logs/improvement_verify_multitask_pathwise_v3/${1}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "日志：$log"
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" \
  python -u scripts/internal/pathwise_improvement_v3.py "$@" 2>&1 | tee "$log"
