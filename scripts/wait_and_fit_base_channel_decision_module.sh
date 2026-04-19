#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

BASE_RUNS_ROOT="${BASE_RUNS_ROOT:-$ROOT_DIR/runs_cfad/20260417_stage1_base_channels_ocsoftmax_eer}"
FIT_DETECTORS="${FIT_DETECTORS:-c1,c2,c3,c4}"
FIT_SPLIT="${FIT_SPLIT:-cfad_noise_dev.tsv}"
EVAL_SPLIT="${EVAL_SPLIT:-cfad_noise_test.tsv}"
FUSION_MODEL_OUT="${FUSION_MODEL_OUT:-$ROOT_DIR/logs/base_channel_decision_module/fusion_model_stage1_20260417.json}"
FUSION_OUTPUT_JSON="${FUSION_OUTPUT_JSON:-$ROOT_DIR/logs/base_channel_decision_module/eval_stage1_20260417.json}"
FUSION_OUTPUT_SCORE_FILE="${FUSION_OUTPUT_SCORE_FILE:-$ROOT_DIR/logs/base_channel_decision_module/fused_test_scores_stage1_20260417.tsv}"
THRESHOLD_MODE="${THRESHOLD_MODE:-precision_missing}"
TARGET_PRECISION="${TARGET_PRECISION:-0.995}"
TARGET_MISSING_RATE="${TARGET_MISSING_RATE:-0.01}"
MAX_STEPS="${MAX_STEPS:-400}"
FUSION_LR="${FUSION_LR:-0.05}"
FUSION_L2="${FUSION_L2:-1e-3}"
POLL_SEC="${POLL_SEC:-120}"

REQUIRED_RUNS=(
  "base_c1_xlsr_aasist_gam_hardreplay"
  "base_c2_logspec_resnet18_hardreplay"
  "base_c3_dct_bigru_hardreplay"
  "base_c4_rawnet_sinc_hardreplay"
)

echo "[watcher] waiting for all base-channel stage1 summaries under $BASE_RUNS_ROOT"

while true; do
  ready=1
  ts="$(date '+%F %T')"
  for run_name in "${REQUIRED_RUNS[@]}"; do
    summary_path="$BASE_RUNS_ROOT/$run_name/checkpoints/summary.json"
    if [ ! -f "$summary_path" ]; then
      echo "[$ts] pending $summary_path"
      ready=0
    else
      echo "[$ts] found   $summary_path"
    fi
  done
  if [ "$ready" = "1" ]; then
    echo "[$ts] all summaries ready, fitting decision module"
    "$PYTHON_BIN" "$ROOT_DIR/scripts/fit_base_channel_decision_module.py" \
      --base-runs-root "$BASE_RUNS_ROOT" \
      --detectors "$FIT_DETECTORS" \
      --fit-split "$FIT_SPLIT" \
      --eval-split "$EVAL_SPLIT" \
      --model-out "$FUSION_MODEL_OUT" \
      --output-json "$FUSION_OUTPUT_JSON" \
      --output-score-file "$FUSION_OUTPUT_SCORE_FILE" \
      --threshold-mode "$THRESHOLD_MODE" \
      --target-precision "$TARGET_PRECISION" \
      --target-missing-rate "$TARGET_MISSING_RATE" \
      --max-steps "$MAX_STEPS" \
      --lr "$FUSION_LR" \
      --l2 "$FUSION_L2"
    exit $?
  fi
  sleep "$POLL_SEC"
done
