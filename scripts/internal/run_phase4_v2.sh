#!/usr/bin/env bash
set -euo pipefail
script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
while [[ ! -f "$script_root/pyproject.toml" ]]; do
  [[ "$script_root" != / ]] || { echo '找不到项目根目录' >&2; exit 2; }
  script_root="$(dirname -- "$script_root")"
done
cd -- "$script_root"
exec bash "$(dirname "$0")/run_experiment.sh" v2 "$@"
