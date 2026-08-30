#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/sda/yuyue/project"
ENV_ROOT="${PROJECT_ROOT}/.conda-env"
RUN_ROOT="${PROJECT_ROOT}/run"
LOG_ROOT="${PROJECT_ROOT}/logs"

cd "${PROJECT_ROOT}"
[[ -x "${ENV_ROOT}/bin/python" ]] || { echo "Missing ${ENV_ROOT}; run ${PROJECT_ROOT}/scripts/setup-local.sh first." >&2; exit 2; }
[[ -f "${PROJECT_ROOT}/.env" ]] || { echo "Missing ${PROJECT_ROOT}/.env; copy ${PROJECT_ROOT}/.env.example to ${PROJECT_ROOT}/.env first." >&2; exit 2; }

if grep -q 'CHANGE_ME_ADMIN_PASSWORD' "${PROJECT_ROOT}/.env"; then
  echo "Please edit ADMIN_PASSWORD in ${PROJECT_ROOT}/.env before starting." >&2
  exit 2
fi

mkdir -p "${RUN_ROOT}" "${LOG_ROOT}" "${PROJECT_ROOT}/data/storage" "${PROJECT_ROOT}/data/jobs"

start_process() {
  local name="$1"; shift
  local pidfile="${RUN_ROOT}/${name}.pid"
  local logfile="${LOG_ROOT}/${name}.log"
  if [[ -f "${pidfile}" ]] && kill -0 "$(cat "${pidfile}")" 2>/dev/null; then
    echo "${name} already running: PID $(cat "${pidfile}")"
    return
  fi
  rm -f "${pidfile}"
  nohup "$@" >"${logfile}" 2>&1 &
  echo $! >"${pidfile}"
  echo "Started ${name}: PID $! -> ${logfile}"

  # A missing build, an occupied port, or an incompatible Node runtime makes
  # Next/Uvicorn exit immediately. Surface that error here instead of printing
  # a misleading success message and leaving the user to discover it later.
  sleep 1
  if ! kill -0 "$(cat "${pidfile}")" 2>/dev/null; then
    echo "ERROR: ${name} exited during startup. Last log lines:" >&2
    tail -n 60 "${logfile}" >&2 || true
    rm -f "${pidfile}"
    return 1
  fi
}

if [[ ! -x "${ENV_ROOT}/bin/node" ]]; then
  echo "Missing ${ENV_ROOT}/bin/node; run ${PROJECT_ROOT}/scripts/setup-local.sh first." >&2
  exit 2
fi

if [[ ! -f "${PROJECT_ROOT}/node_modules/next/dist/bin/next" ]]; then
  echo "Missing frontend dependencies; run ${PROJECT_ROOT}/scripts/setup-local.sh first." >&2
  exit 2
fi

frontend_build_required=false
if [[ ! -f "${PROJECT_ROOT}/.next/BUILD_ID" ]]; then
  frontend_build_required=true
elif find \
  "${PROJECT_ROOT}/app" \
  "${PROJECT_ROOT}/components" \
  "${PROJECT_ROOT}/lib" \
  "${PROJECT_ROOT}/public" \
  -type f -newer "${PROJECT_ROOT}/.next/BUILD_ID" -print -quit 2>/dev/null | grep -q .; then
  frontend_build_required=true
elif [[ "${PROJECT_ROOT}/package.json" -nt "${PROJECT_ROOT}/.next/BUILD_ID" ]] \
  || [[ "${PROJECT_ROOT}/package-lock.json" -nt "${PROJECT_ROOT}/.next/BUILD_ID" ]] \
  || [[ "${PROJECT_ROOT}/next.config.ts" -nt "${PROJECT_ROOT}/.next/BUILD_ID" ]]; then
  frontend_build_required=true
fi

if [[ "${frontend_build_required}" == "true" ]]; then
  echo "Frontend build is missing or stale; building it now..."
  if ! PATH="${ENV_ROOT}/bin:${PATH}" npm --prefix "${PROJECT_ROOT}" run build >"${LOG_ROOT}/web-build.log" 2>&1; then
    echo "ERROR: frontend build failed. Last log lines:" >&2
    tail -n 80 "${LOG_ROOT}/web-build.log" >&2 || true
    exit 1
  fi
  echo "Frontend build: OK"
fi

start_process api bash -c "cd '${PROJECT_ROOT}/server' && exec '${ENV_ROOT}/bin/python' -m uvicorn medflow.main:app --host 127.0.0.1 --port 8000"
start_process web "${ENV_ROOT}/bin/node" "${PROJECT_ROOT}/node_modules/next/dist/bin/next" start "${PROJECT_ROOT}" -H 0.0.0.0 -p 3000

wait_for_url() {
  local name="$1"
  local url="$2"
  local logfile="$3"
  local pidfile="$4"
  local attempt
  for attempt in {1..30}; do
    if curl -fsS --max-time 2 "${url}" >/dev/null 2>&1; then
      echo "${name} health: OK"
      return 0
    fi
    if [[ ! -f "${pidfile}" ]] || ! kill -0 "$(cat "${pidfile}" 2>/dev/null)" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  echo "ERROR: ${name} health check failed (${url}). Last log lines:" >&2
  tail -n 60 "${logfile}" >&2 || true
  return 1
}

wait_for_url "API" "http://127.0.0.1:8000/health" "${LOG_ROOT}/api.log" "${RUN_ROOT}/api.pid"
wait_for_url "Web" "http://127.0.0.1:3000/" "${LOG_ROOT}/web.log" "${RUN_ROOT}/web.pid"

echo "Open: http://<server-ip>:3000/"
