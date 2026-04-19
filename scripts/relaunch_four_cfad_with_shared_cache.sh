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
CFAD_RUNS_ROOT="${CFAD_RUNS_ROOT:-$ROOT_DIR/runs_cfad/20260402_cached_retrain}"
CFAD_CACHE_ROOT="${CFAD_CACHE_ROOT:-$ROOT_DIR/runs_cfad/shared_cache/cfad_noise_replaydf_rirs_musan_fixedlen_v1}"
CFAD_CACHE_WORKERS="${CFAD_CACHE_WORKERS:-32}"
CFAD_RIR_PROB="${CFAD_RIR_PROB:-0.35}"
CFAD_NOISE_PROB="${CFAD_NOISE_PROB:-0.35}"
CFAD_REPLAY_PROB="${CFAD_REPLAY_PROB:-0.30}"
CFAD_SNR_MIN_DB="${CFAD_SNR_MIN_DB:-5.0}"
CFAD_SNR_MAX_DB="${CFAD_SNR_MAX_DB:-20.0}"
KILL_EXISTING_TRAINING="${KILL_EXISTING_TRAINING:-1}"

MANIFEST_PATH="$CFAD_CACHE_ROOT/manifest.jsonl"

if [ "$KILL_EXISTING_TRAINING" = "1" ]; then
  for session in \
    tmux_cfad_scheme1_soft_moe_replay \
    tmux_cfad_scheme2_hard_top1_moe_replay \
    tmux_cfad_scheme3_sparse_top2_moe_replay \
    tmux_cfad_scheme4_uncertainty_aware_moe_replay
  do
    if tmux has-session -t "$session" 2>/dev/null; then
      tmux kill-session -t "$session"
    fi
  done
fi

if [ ! -f "$MANIFEST_PATH" ]; then
  mkdir -p "$(dirname "$CFAD_CACHE_ROOT")"
  echo "Building shared offline cache at $CFAD_CACHE_ROOT"
  "$PYTHON_BIN" -u "$ROOT_DIR/scripts/build_cfad_offline_cache.py" \
    --cfad_root "$CFAD_ROOT" \
    --variant "$CFAD_VARIANT" \
    --split train \
    --output_root "$CFAD_CACHE_ROOT" \
    --use_replaydf \
    --replaydf_root "$CFAD_REPLAYDF_ROOT" \
    --rir_root "$CFAD_RIR_ROOT" \
    --noise_root "$CFAD_NOISE_ROOT" \
    --rir_prob "$CFAD_RIR_PROB" \
    --noise_prob "$CFAD_NOISE_PROB" \
    --replay_prob "$CFAD_REPLAY_PROB" \
    --snr_min_db "$CFAD_SNR_MIN_DB" \
    --snr_max_db "$CFAD_SNR_MAX_DB" \
    --num_workers "$CFAD_CACHE_WORKERS"
fi

CFAD_RUNS_ROOT="$CFAD_RUNS_ROOT" \
CFAD_TRAIN_MANIFEST="$MANIFEST_PATH" \
CFAD_AUGMENT_TRAIN=0 \
CFAD_USE_REPLAYDF=0 \
START_IF_EXISTS=1 \
bash "$ROOT_DIR/scripts/launch_four_cfad_replaydf_tmux.sh"

echo "Shared-cache relaunch complete. manifest=$MANIFEST_PATH"
