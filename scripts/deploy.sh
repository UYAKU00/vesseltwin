#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="/mnt/sda/yuyue/project"

if [[ ! -x "${PROJECT_ROOT}/.conda-env/bin/python" ]]; then
  "${PROJECT_ROOT}/scripts/setup-local.sh"
fi

"${PROJECT_ROOT}/scripts/stop-local.sh" || true
"${PROJECT_ROOT}/scripts/start-local.sh"
