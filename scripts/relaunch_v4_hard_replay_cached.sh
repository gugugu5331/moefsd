#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-/root/shared-nvme/.conda/envs/Multi_View/bin/python}"

CFAD_ROOT="${CFAD_ROOT:-/root/shared-nvme/data/CFAD/FAD}"
CFAD_VARIANT="${CFAD_VARIANT:-noise}"
CFAD_REPLAYDF_ROOT="${CFAD_REPLAYDF_ROOT:-/root/shared-nvme/data/ReplayDF}"
CFAD_RIR_ROOT="${CFAD_RIR_ROOT:-/root/shared-nvme/data/RIRS_NOISES}"
CFAD_NOISE_ROOT="${CFAD_NOISE_ROOT:-/root/shared-nvme/data/MUSAN}"

V4_CACHE_ROOT="${V4_CACHE_ROOT:-$ROOT_DIR/runs_cfad/shared_cache/cfad_noise_replaydf_rirs_musan_hardreplay_fixedlen_v1}"
V4_CACHE_WORKERS="${V4_CACHE_WORKERS:-16}"
V4_CACHE_RIR_PROB="${V4_CACHE_RIR_PROB:-0.60}"
V4_CACHE_NOISE_PROB="${V4_CACHE_NOISE_PROB:-0.55}"
V4_CACHE_REPLAY_PROB="${V4_CACHE_REPLAY_PROB:-0.80}"
V4_CACHE_SNR_MIN_DB="${V4_CACHE_SNR_MIN_DB:-0.0}"
V4_CACHE_SNR_MAX_DB="${V4_CACHE_SNR_MAX_DB:-15.0}"

MANIFEST_PATH="$V4_CACHE_ROOT/manifest.jsonl"

if [ ! -f "$MANIFEST_PATH" ]; then
  mkdir -p "$(dirname "$V4_CACHE_ROOT")"
  echo "Building hard-replay offline cache at $V4_CACHE_ROOT"
  "$PYTHON_BIN" -u "$ROOT_DIR/scripts/build_cfad_offline_cache.py" \
    --cfad_root "$CFAD_ROOT" \
    --variant "$CFAD_VARIANT" \
    --split train \
    --output_root "$V4_CACHE_ROOT" \
    --use_replaydf \
    --replaydf_root "$CFAD_REPLAYDF_ROOT" \
    --rir_root "$CFAD_RIR_ROOT" \
    --noise_root "$CFAD_NOISE_ROOT" \
    --rir_prob "$V4_CACHE_RIR_PROB" \
    --noise_prob "$V4_CACHE_NOISE_PROB" \
    --replay_prob "$V4_CACHE_REPLAY_PROB" \
    --snr_min_db "$V4_CACHE_SNR_MIN_DB" \
    --snr_max_db "$V4_CACHE_SNR_MAX_DB" \
    --num_workers "$V4_CACHE_WORKERS"
fi

TRAIN_MANIFEST="$MANIFEST_PATH" \
AUGMENT_TRAIN=0 \
USE_REPLAYDF=0 \
bash "$ROOT_DIR/scripts/run_best_scheme_cfad_noise.sh"
