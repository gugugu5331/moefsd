#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

PIPELINE_SESSION="${PIPELINE_SESSION:-tmux_base_stage1_decision_pipeline}"
START_IF_EXISTS="${START_IF_EXISTS:-1}"

BASE_RUNS_ROOT="${BASE_RUNS_ROOT:-$ROOT_DIR/runs_cfad/20260417_stage1_base_channels_ocsoftmax_eer}"
export BASE_RUNS_ROOT
mkdir -p "$ROOT_DIR/logs/base_channel_decision_module"

START_IF_EXISTS="$START_IF_EXISTS" bash "$ROOT_DIR/scripts/launch_four_base_channels_stage1_tmux.sh"

if tmux has-session -t "$PIPELINE_SESSION" 2>/dev/null; then
  if [ "$START_IF_EXISTS" != "1" ]; then
    echo "Session $PIPELINE_SESSION already exists, skipping watcher."
    exit 0
  fi
  tmux kill-session -t "$PIPELINE_SESSION"
fi

tmux new-session -d -s "$PIPELINE_SESSION" \
  "bash -lc '
    cd \"$ROOT_DIR\"
    export BASE_RUNS_ROOT=\"$BASE_RUNS_ROOT\"
    bash \"$ROOT_DIR/scripts/wait_and_fit_base_channel_decision_module.sh\" 2>&1 | tee \"$ROOT_DIR/logs/base_channel_decision_module/stage1_pipeline_watcher.log\"
    exec bash
  '"

echo \"Started pipeline watcher session=$PIPELINE_SESSION base_runs_root=$BASE_RUNS_ROOT\"
