#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_DIR="${RUN_DIR:-/root/shared-nvme/Uncertainty/runs_cfad/best_scheme_cfad_aug_rir_replay_effbs128_e100}"
LOG_DIR="$RUN_DIR/logs"
mkdir -p "$LOG_DIR"

echo "[watcher] waiting for extracted RIRS_NOISES audio files"

while true; do
  count="$(find /root/shared-nvme/data/RIRS_NOISES -type f \( -name '*.wav' -o -name '*.flac' -o -name '*.WAV' -o -name '*.FLAC' \) | wc -l)"
  ts="$(date '+%F %T')"
  echo "[$ts] rirs_audio_count=$count"
  if [ "$count" -gt 0 ]; then
    echo "[$ts] detected extracted RIRS files, launching augmented CFAD training"
    export SCHEME_NAME="${SCHEME_NAME:-best_scheme_cfad_aug_rir_replay_effbs128_e100}"
    export RUN_DIR
    export CFAD_ROOT="${CFAD_ROOT:-/root/shared-nvme/data/CFAD/FAD}"
    export CFAD_VARIANT="${CFAD_VARIANT:-noise}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
    export DEVICE="${DEVICE:-cuda:0}"
    export BATCH_SIZE="${BATCH_SIZE:-16}"
    export GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
    export NUM_EPOCHS="${NUM_EPOCHS:-100}"
    export NUM_WORKERS="${NUM_WORKERS:-8}"
    export LR="${LR:-3e-4}"
    export MIN_LR="${MIN_LR:-1e-6}"
    export SCHEDULER="${SCHEDULER:-cosine}"
    export WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
    export FREEZE_XLSR="${FREEZE_XLSR:-1}"
    export AMP="${AMP:-1}"
    export LOSS_NAME="${LOSS_NAME:-ocsoftmax}"
    export OCSOFTMAX_ALPHA="${OCSOFTMAX_ALPHA:-20.0}"
    export OCSOFTMAX_R_REAL="${OCSOFTMAX_R_REAL:-0.9}"
    export OCSOFTMAX_R_FAKE="${OCSOFTMAX_R_FAKE:-0.2}"
    export AUX_WEIGHT="${AUX_WEIGHT:-0.25}"
    export BALANCE_WEIGHT="${BALANCE_WEIGHT:-0.01}"
    export UNCERTAINTY_WEIGHT="${UNCERTAINTY_WEIGHT:-0.0}"
    export AUGMENT_TRAIN="${AUGMENT_TRAIN:-1}"
    export RIR_ROOT="${RIR_ROOT:-/root/shared-nvme/data/RIRS_NOISES}"
    export NOISE_ROOT="${NOISE_ROOT:-/root/shared-nvme/data/MUSAN}"
    export RIR_PROB="${RIR_PROB:-0.35}"
    export NOISE_PROB="${NOISE_PROB:-0.0}"
    export REPLAY_PROB="${REPLAY_PROB:-0.30}"
    export SNR_MIN_DB="${SNR_MIN_DB:-5.0}"
    export SNR_MAX_DB="${SNR_MAX_DB:-20.0}"

    bash "$ROOT_DIR/scripts/run_best_scheme_cfad_noise.sh" 2>&1 | tee "$LOG_DIR/session.log"
    exit $?
  fi
  sleep 300
done
