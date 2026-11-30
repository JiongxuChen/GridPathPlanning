#!/usr/bin/env bash
set -euo pipefail
script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
while [[ ! -f "$script_root/pyproject.toml" ]]; do
  [[ "$script_root" != / ]] || { echo '找不到项目根目录' >&2; exit 2; }
  script_root="$(dirname -- "$script_root")"
done
cd -- "$script_root"
if [[ $# -eq 0 ]]; then
  echo '用法：prepare|pilot|train|evaluate|test|summarize|review|compare [--models t5_base ...|all] [--levels format state relation rule_facts relation_set|all] [--split dev|test_id|test_ood]'
  exit 2
fi
mkdir -p logs/improvement_verify_5level_v3
log="logs/improvement_verify_5level_v3/${1}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "日志：$log"
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" \
  python -u scripts/internal/verify_5level_v3.py "$@" 2>&1 | tee "$log"
