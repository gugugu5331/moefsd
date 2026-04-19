#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

export BASE_RUNS_ROOT="${BASE_RUNS_ROOT:-$ROOT_DIR/runs_cfad/20260417_stage1_base_channels_ocsoftmax_eer}"
export BASE_LOSS_NAME="${BASE_LOSS_NAME:-ocsoftmax}"
export BASE_AUX_WEIGHT="${BASE_AUX_WEIGHT:-0.0}"
export BASE_BALANCE_WEIGHT="${BASE_BALANCE_WEIGHT:-0.0}"
export BASE_UNCERTAINTY_WEIGHT="${BASE_UNCERTAINTY_WEIGHT:-0.0}"
export BASE_SELECTION_MODE="${BASE_SELECTION_MODE:-eer}"
export BASE_PM_LOSS_WEIGHT="${BASE_PM_LOSS_WEIGHT:-0.0}"
export BASE_PM_THRESHOLD="${BASE_PM_THRESHOLD:-0.0}"
export BASE_PM_TEMPERATURE="${BASE_PM_TEMPERATURE:-0.35}"
export BASE_PM_PRECISION_WEIGHT="${BASE_PM_PRECISION_WEIGHT:-1.0}"
export BASE_PM_MISSING_WEIGHT="${BASE_PM_MISSING_WEIGHT:-1.0}"

printf 'Launching stage1 base experts with loss=%s selection=%s aux=%s balance=%s uncertainty=%s pm=%s run_root=%s\n' \
  "$BASE_LOSS_NAME" "$BASE_SELECTION_MODE" "$BASE_AUX_WEIGHT" "$BASE_BALANCE_WEIGHT" "$BASE_UNCERTAINTY_WEIGHT" "$BASE_PM_LOSS_WEIGHT" "$BASE_RUNS_ROOT"

bash "$ROOT_DIR/scripts/launch_four_base_channels_tmux.sh"
