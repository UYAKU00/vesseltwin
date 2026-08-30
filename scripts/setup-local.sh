#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/sda/yuyue/project"
ENV_ROOT="${PROJECT_ROOT}/.conda-env"
REQ_GPU="${PROJECT_ROOT}/server/requirements-gpu.txt"
ENV_FILE="${PROJECT_ROOT}/.env"
ENV_EXAMPLE="${PROJECT_ROOT}/.env.example"

command -v conda >/dev/null 2>&1 || {
  echo "conda was not found. Activate your existing Miniconda/Anaconda base environment first." >&2
  exit 3
}

[[ -f "${REQ_GPU}" ]] || {
  echo "Missing dependency file: ${REQ_GPU}" >&2
  exit 4
}

export CONDA_PKGS_DIRS="${PROJECT_ROOT}/.conda-pkgs"
mkdir -p \
  "${CONDA_PKGS_DIRS}" \
  "${PROJECT_ROOT}/data/storage" \
  "${PROJECT_ROOT}/data/jobs" \
  "${PROJECT_ROOT}/logs" \
  "${PROJECT_ROOT}/run" \
  "${PROJECT_ROOT}/.npm-cache"

if [[ ! -x "${ENV_ROOT}/bin/python" ]]; then
  conda create -p "${ENV_ROOT}" -y -c conda-forge python=3.11 nodejs=22 pip
fi

"${ENV_ROOT}/bin/python" -m pip install --upgrade pip
"${ENV_ROOT}/bin/python" -m pip install -r "${REQ_GPU}"

PATH="${ENV_ROOT}/bin:${PATH}" npm --prefix "${PROJECT_ROOT}" ci
PATH="${ENV_ROOT}/bin:${PATH}" npm --prefix "${PROJECT_ROOT}" run build

if [[ ! -f "${ENV_FILE}" ]]; then
  cp "${ENV_EXAMPLE}" "${ENV_FILE}"
  secret="$("${ENV_ROOT}/bin/python" - <<'PY'
import secrets
print(secrets.token_hex(32))
PY
)"
  sed -i "s/CHANGE_ME_RANDOM_SECRET/${secret}/" "${ENV_FILE}"
  echo "Created ${ENV_FILE}. Edit ADMIN_PASSWORD before the first public/remote login."
fi

"${ENV_ROOT}/bin/python" - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, str(Path('/mnt/sda/yuyue/project/server')))
from medflow.config import get_settings
settings = get_settings()
settings.ensure_local_directories()
print('Local data directories ready:')
print('  DB:     ', settings.database_url)
print('  Files:  ', settings.object_store_root)
print('  Jobs:   ', settings.job_data_root)
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
fi

"${ENV_ROOT}/bin/python" - <<'PY'
try:
    import cupy as cp
    print('CuPy GPU count:', cp.cuda.runtime.getDeviceCount())
except Exception as exc:
    print('WARNING: CuPy GPU self-check failed:', exc)
    print('The web/API platform can still start, but CTA segmentation will not use the GPU until this is fixed.')
PY

echo "Setup complete. Next: edit ${ENV_FILE}, then run ${PROJECT_ROOT}/scripts/start-local.sh"
