#!/usr/bin/env bash
set -euo pipefail
script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
while [[ ! -f "$script_root/pyproject.toml" ]]; do
  [[ "$script_root" != / ]] || { echo '找不到项目根目录' >&2; exit 2; }
  script_root="$(dirname -- "$script_root")"
done
cd -- "$script_root"
if [[ $# -eq 0 ]]; then
  echo '用法：bash scripts/internal/run_verify_multitask.sh prepare|pilot|train|evaluate|test|summarize|review|compare [--models t5_base ...|all] [--variants multitask no_aux] [--split dev|test_id|test_ood]'
  exit 2
fi
case "$1" in
  prepare|pilot|train|evaluate|test|summarize|review|compare) ;;
  *) echo "未知模式：$1"; exit 2 ;;
esac
mkdir -p logs/improvement_verify_multitask
stamp="$(date +%Y%m%d_%H%M%S)_$$"
log="logs/improvement_verify_multitask/${1}_${stamp}.log"
echo "日志：$log"
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" \
  python -u scripts/internal/verify_multitask.py "$@" 2>&1 | tee "$log"
