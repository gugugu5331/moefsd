#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export RUN_DIR="${RUN_DIR:-$ROOT_DIR/runs_cfad/best_scheme_cfad_noise_precision_incremental_cached_effbs128_e20}"
export SCHEME_NAME="${SCHEME_NAME:-best_scheme_cfad_noise_precision_incremental_cached_effbs128_e20}"

export CFAD_ROOT="${CFAD_ROOT:-/root/shared-nvme/data/CFAD/FAD}"
export CFAD_VARIANT="${CFAD_VARIANT:-noise}"
export FUSION_METHOD="${FUSION_METHOD:-sparse_top2_moe}"

export OFFLINE_CACHE_ROOT="${OFFLINE_CACHE_ROOT:-/root/shared-nvme/data/CFAD_cache/cfad_noise_offline_rir035_noise035_replay000_fixed64600}"
export OFFLINE_CACHE_WORKERS="${OFFLINE_CACHE_WORKERS:-32}"
export OFFLINE_CACHE_OVERWRITE="${OFFLINE_CACHE_OVERWRITE:-0}"

export BATCH_SIZE="${BATCH_SIZE:-16}"
export GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
export NUM_EPOCHS="${NUM_EPOCHS:-20}"
export NUM_WORKERS="${NUM_WORKERS:-8}"
export PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
export PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-1}"
export LOG_INTERVAL="${LOG_INTERVAL:-50}"

export LR="${LR:-3e-4}"
export MIN_LR="${MIN_LR:-1e-6}"
export SCHEDULER="${SCHEDULER:-cosine}"
export WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"

export LOSS_NAME="${LOSS_NAME:-ocsoftmax}"
export FREEZE_XLSR="${FREEZE_XLSR:-1}"
export AMP="${AMP:-1}"

export AUGMENT_TRAIN=0
export USE_REPLAYDF="${USE_REPLAYDF:-0}"
export REPLAY_PROB="${REPLAY_PROB:-0.0}"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-$ROOT_DIR/runs_cfad/best_scheme_cfad_noise_effbs128_e100/checkpoints/best.pt}"

export RIR_ROOT="${RIR_ROOT:-/root/shared-nvme/data/RIRS_NOISES}"
export NOISE_ROOT="${NOISE_ROOT:-/root/shared-nvme/data/MUSAN}"
export RIR_PROB="${RIR_PROB:-0.35}"
export NOISE_PROB="${NOISE_PROB:-0.35}"
export SNR_MIN_DB="${SNR_MIN_DB:-5.0}"
export SNR_MAX_DB="${SNR_MAX_DB:-20.0}"

export SELECTION_MODE="${SELECTION_MODE:-precision_missing_spoof}"
export TARGET_PRECISION="${TARGET_PRECISION:-0.995}"
export TARGET_MISSING_RATE="${TARGET_MISSING_RATE:-0.01}"
export PM_LOSS_WEIGHT="${PM_LOSS_WEIGHT:-0.40}"
export PM_THRESHOLD="${PM_THRESHOLD:-0.0}"
export PM_TEMPERATURE="${PM_TEMPERATURE:-0.35}"
export PM_PRECISION_WEIGHT="${PM_PRECISION_WEIGHT:-1.0}"
export PM_MISSING_WEIGHT="${PM_MISSING_WEIGHT:-2.0}"
export MID_EVAL_INTERVAL="${MID_EVAL_INTERVAL:-500}"
export MID_EVAL_DEV_BATCHES="${MID_EVAL_DEV_BATCHES:-128}"

MANIFEST_PATH="$OFFLINE_CACHE_ROOT/manifest.jsonl"

if [ ! -f "$MANIFEST_PATH" ] || [ "$OFFLINE_CACHE_OVERWRITE" = "1" ]; then
  CACHE_CMD=(
    /root/shared-nvme/.conda/envs/Multi_View/bin/python
    -u
    "$ROOT_DIR/scripts/build_cfad_offline_cache.py"
    --cfad_root "$CFAD_ROOT"
    --variant "$CFAD_VARIANT"
    --split train
    --output_root "$OFFLINE_CACHE_ROOT"
    --rir_root "$RIR_ROOT"
    --noise_root "$NOISE_ROOT"
    --rir_prob "$RIR_PROB"
    --noise_prob "$NOISE_PROB"
    --replay_prob "$REPLAY_PROB"
    --snr_min_db "$SNR_MIN_DB"
    --snr_max_db "$SNR_MAX_DB"
    --max_length "${MAX_LENGTH:-64600}"
    --num_workers "$OFFLINE_CACHE_WORKERS"
  )
  if [ "$USE_REPLAYDF" = "1" ]; then
    CACHE_CMD+=(--use_replaydf --replaydf_root "${REPLAYDF_ROOT:-/root/shared-nvme/data/ReplayDF}")
  fi
  if [ "$OFFLINE_CACHE_OVERWRITE" = "1" ]; then
    CACHE_CMD+=(--overwrite)
  fi
  printf 'Building offline cache at %s with workers=%s\n' "$OFFLINE_CACHE_ROOT" "$OFFLINE_CACHE_WORKERS"
  "${CACHE_CMD[@]}"
fi

export TRAIN_MANIFEST="$MANIFEST_PATH"

bash "$ROOT_DIR/scripts/run_best_scheme_cfad_noise.sh"
