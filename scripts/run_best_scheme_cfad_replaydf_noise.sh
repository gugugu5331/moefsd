#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/root/shared-nvme/.conda/envs/Multi_View/bin/python}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
REPLAYDF_ROOT="${REPLAYDF_ROOT:-/root/shared-nvme/data/ReplayDF}"
REPLAYDF_MAX_WORKERS="${REPLAYDF_MAX_WORKERS:-1}"
USE_REPLAYDF="${USE_REPLAYDF:-1}"
HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-120}"

if [ "$USE_REPLAYDF" = "1" ]; then
  export HF_ENDPOINT
  export HF_HUB_DOWNLOAD_TIMEOUT
  export HF_HUB_ETAG_TIMEOUT
  "$PYTHON_BIN" "$ROOT_DIR/scripts/download_replaydf_mirror.py" \
    --endpoint "$HF_ENDPOINT" \
    --target_root "$REPLAYDF_ROOT" \
    --max_workers "$REPLAYDF_MAX_WORKERS"
fi

bash "$ROOT_DIR/scripts/run_best_scheme_cfad_noise.sh"
