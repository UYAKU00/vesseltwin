#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="/mnt/sda/yuyue/project"
for name in api web; do
  pidfile="${PROJECT_ROOT}/run/${name}.pid"
  if [[ -f "${pidfile}" ]] && kill -0 "$(cat "${pidfile}")" 2>/dev/null; then
    echo "${name}: RUNNING (PID $(cat "${pidfile}"))"
  else
    echo "${name}: STOPPED"
    rm -f "${pidfile}"
    logfile="${PROJECT_ROOT}/logs/${name}.log"
    if [[ -f "${logfile}" ]]; then
      echo "  last log: $(tail -n 1 "${logfile}")"
    fi
  fi
done
printf 'api health: '
curl -fsS --max-time 2 http://127.0.0.1:8000/health 2>/dev/null || echo "UNAVAILABLE"
printf '\nweb health: '
if curl -fsS --max-time 2 http://127.0.0.1:3000/ >/dev/null 2>&1; then
  echo "OK"
else
  echo "UNAVAILABLE"
fi
