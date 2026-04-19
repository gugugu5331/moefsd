#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

: "${SCHEME_NAME:?SCHEME_NAME is required}"
: "${SCHEME_CMD:?SCHEME_CMD is required}"
: "${RUN_DIR:?RUN_DIR is required}"

mkdir -p "$RUN_DIR" "$RUN_DIR/scores" "$RUN_DIR/metrics" "$RUN_DIR/logs"

if [ "${AUTO_ACTIVATE_CONDA:-0}" = "1" ] && [ -n "${CONDA_SH:-}" ] && [ -f "${CONDA_SH:-}" ]; then
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
fi

echo "[$SCHEME_NAME] run_dir=$RUN_DIR"
echo "[$SCHEME_NAME] started at $(date -Iseconds)"
echo "[$SCHEME_NAME] command=$SCHEME_CMD"

set +e
bash -lc "$SCHEME_CMD"
run_status=$?
set -e

echo "[$SCHEME_NAME] training/eval command exit=$run_status"

metric_count=0

compute_split() {
  local split="$1"
  local dataset="$2"
  local key_file="$3"
  local phase="$4"
  local score_file="$RUN_DIR/scores/${split}.txt"
  local output_json="$RUN_DIR/metrics/${split}.json"

  if [ ! -f "$score_file" ]; then
    return 0
  fi

  python "$ROOT_DIR/scripts/compute_asvspoof_metrics.py" \
    --score-file "$score_file" \
    --dataset "$dataset" \
    --key-file "$key_file" \
    --phase "$phase" \
    --auto-negate \
    --output-json "$output_json" \
    --summary-file "$SUMMARY_FILE" \
    --scheme "$SCHEME_NAME" \
    --split "$split"

  metric_count=$((metric_count + 1))
}

compute_split "la19_dev" "asv2019_la" "$ASVSPOOF2019_CM_PROTOCOLS/ASVspoof2019.LA.cm.dev.trl.txt" "eval"
compute_split "la19_eval" "asv2019_la" "$ASVSPOOF2019_CM_PROTOCOLS/ASVspoof2019.LA.cm.eval.trl.txt" "eval"
compute_split "la19_eval_full" "asv2019_la" "$ASVSPOOF2019_CM_PROTOCOLS/ASVspoof2019.LA.cm.eval.trl.txt" "eval"
compute_split "la21_eval" "asv2021_la" "$ASVSPOOF_KEYS_ROOT/LA/CM/trial_metadata.txt" "eval"
compute_split "la21_eval_full" "asv2021_la" "$ASVSPOOF_KEYS_ROOT/LA/CM/trial_metadata.txt" "eval"
compute_split "la21_eval_holdout" "asv2021_la" "$ASVSPOOF_KEYS_ROOT/LA/CM/trial_metadata.txt" "eval"
compute_split "df21_eval" "asv2021_df" "$ASVSPOOF_KEYS_ROOT/CM/trial_metadata.txt" "eval"

if [ "$metric_count" -eq 0 ]; then
  echo "[$SCHEME_NAME] no standard score files found under $RUN_DIR/scores"
fi

echo "[$SCHEME_NAME] finished at $(date -Iseconds)"
exit "$run_status"
