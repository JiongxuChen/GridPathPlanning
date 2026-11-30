#!/usr/bin/env bash
set -euo pipefail
script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
while [[ ! -f "$script_root/pyproject.toml" ]]; do
  [[ "$script_root" != / ]] || { echo '找不到项目根目录' >&2; exit 2; }
  script_root="$(dirname -- "$script_root")"
done
cd -- "$script_root"
"${GRIDPATH_CONDA:-conda}" run --no-capture-output --name "${GRIDPATH_ENV:-gridpath}" \
 python -u scripts/baseline_v3.py "$@"
