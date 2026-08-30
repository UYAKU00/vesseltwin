#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="/mnt/sda/yuyue/project"
for name in web api; do
  pidfile="${PROJECT_ROOT}/run/${name}.pid"
  if [[ -f "${pidfile}" ]]; then
    pid="$(cat "${pidfile}")"
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" || true
      echo "Stopped ${name}: PID ${pid}"
    fi
    rm -f "${pidfile}"
  fi
done
