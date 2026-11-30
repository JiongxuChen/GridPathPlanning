#!/usr/bin/env bash
set -euo pipefail
script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
while [[ ! -f "$script_root/pyproject.toml" ]]; do
  [[ "$script_root" != / ]] || { echo '找不到项目根目录' >&2; exit 2; }
  script_root="$(dirname -- "$script_root")"
done
cd -- "$script_root"
mode="${1:-}"
if [[ $# -eq 0 ]]; then
  echo '用法：bash scripts/internal/run_verify_4level.sh prepare|pilot|train|evaluate|test|summarize|review|compare [--levels all|format state relation rule_facts] [--models t5_base ...|all] [--split dev|test_id|test_ood]'
  exit 2
fi
case "$mode" in
  prepare|pilot|train|evaluate|test|summarize|review|compare) ;;
  *) echo "未知模式：$mode"; exit 2 ;;
esac
mkdir -p logs/verify_4level
stamp="$(date +%Y%m%d_%H%M%S)_$$"
log="logs/verify_4level/${mode}_${stamp}.log"
echo "日志：$log"
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" \
  python -u scripts/internal/verify_4level.py "$@" 2>&1 | tee "$log"
