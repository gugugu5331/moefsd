#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

: "${RUN_DIR:?RUN_DIR is required}"

PYTHON_BIN="${PYTHON_BIN:-/root/shared-nvme/.conda/envs/Multi_View/bin/python}"
PYTHON_UNBUFFERED="${PYTHON_UNBUFFERED:-1}"
FUSION_METHOD="${FUSION_METHOD:-soft_moe}"
PROTOCOL_NAME="${PROTOCOL_NAME:-hybrid_2019_2021_holdout}"
LOSS_NAME="${LOSS_NAME:-ocsoftmax}"
STAGE_EPOCHS="${STAGE_EPOCHS:-6}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
MAX_LENGTH="${MAX_LENGTH:-64600}"
FREEZE_XLSR="${FREEZE_XLSR:-1}"
RESNET_PRETRAINED="${RESNET_PRETRAINED:-0}"
AMP="${AMP:-1}"
OCSOFTMAX_ALPHA="${OCSOFTMAX_ALPHA:-20.0}"
OCSOFTMAX_R_REAL="${OCSOFTMAX_R_REAL:-0.9}"
OCSOFTMAX_R_FAKE="${OCSOFTMAX_R_FAKE:-0.2}"
AUX_WEIGHT="${AUX_WEIGHT:-0.25}"
BALANCE_WEIGHT="${BALANCE_WEIGHT:-0.01}"
UNCERTAINTY_WEIGHT="${UNCERTAINTY_WEIGHT:-0.0}"
DISTILL_WEIGHT="${DISTILL_WEIGHT:-0.5}"
REPLAY_BUDGET="${REPLAY_BUDGET:-4096}"
FREEZE_EXPERTS_AFTER_STAGE0="${FREEZE_EXPERTS_AFTER_STAGE0:-1}"
TRAIN_RATIO_2021="${TRAIN_RATIO_2021:-0.6}"
DEV_RATIO_2021="${DEV_RATIO_2021:-0.2}"
MAX_STAGE_TRAIN_SAMPLES="${MAX_STAGE_TRAIN_SAMPLES:-0}"
MAX_STAGE_DEV_SAMPLES="${MAX_STAGE_DEV_SAMPLES:-0}"
MAX_STAGE_TEST_SAMPLES="${MAX_STAGE_TEST_SAMPLES:-0}"

mkdir -p "$RUN_DIR/checkpoints" "$RUN_DIR/scores"

CMD=(
  "$PYTHON_BIN"
  -u
  "$ROOT_DIR/scripts/train_incremental_fresh_moe_asv.py"
  --database_path "$ASVSPOOF2019_ROOT"
  --protocols_path "$ASVSPOOF2019_ROOT"
  --asvspoof2021_path "$ASVSPOOF2021_ROOT"
  --keys_path "$ASVSPOOF_KEYS_ROOT"
  --fusion_method "$FUSION_METHOD"
  --protocol_name "$PROTOCOL_NAME"
  --loss_name "$LOSS_NAME"
  --stage_epochs "$STAGE_EPOCHS"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
  --lr "$LR"
  --weight_decay "$WEIGHT_DECAY"
  --max_length "$MAX_LENGTH"
  --ocsoftmax_alpha "$OCSOFTMAX_ALPHA"
  --ocsoftmax_r_real "$OCSOFTMAX_R_REAL"
  --ocsoftmax_r_fake "$OCSOFTMAX_R_FAKE"
  --aux_weight "$AUX_WEIGHT"
  --balance_weight "$BALANCE_WEIGHT"
  --uncertainty_weight "$UNCERTAINTY_WEIGHT"
  --distill_weight "$DISTILL_WEIGHT"
  --replay_budget "$REPLAY_BUDGET"
  --train_ratio_2021 "$TRAIN_RATIO_2021"
  --dev_ratio_2021 "$DEV_RATIO_2021"
  --max_stage_train_samples "$MAX_STAGE_TRAIN_SAMPLES"
  --max_stage_dev_samples "$MAX_STAGE_DEV_SAMPLES"
  --max_stage_test_samples "$MAX_STAGE_TEST_SAMPLES"
  --device "cuda:0"
  --output_dir "$RUN_DIR/checkpoints"
  --score_dir "$RUN_DIR/scores"
  --run_name "${SCHEME_NAME:-${FUSION_METHOD}_${PROTOCOL_NAME}}"
)

if [ "$FREEZE_XLSR" = "1" ]; then
  CMD+=(--freeze_xlsr)
fi

if [ "$RESNET_PRETRAINED" = "1" ]; then
  CMD+=(--resnet_pretrained)
fi

if [ "$AMP" = "1" ]; then
  CMD+=(--amp)
fi

if [ "$FREEZE_EXPERTS_AFTER_STAGE0" = "1" ]; then
  CMD+=(--freeze_experts_after_stage0)
else
  CMD+=(--no_freeze_experts_after_stage0)
fi

printf 'Running incremental scheme with fusion=%s loss=%s protocol=%s aux=%s balance=%s uncertainty=%s distill=%s\n' \
  "$FUSION_METHOD" "$LOSS_NAME" "$PROTOCOL_NAME" "$AUX_WEIGHT" "$BALANCE_WEIGHT" "$UNCERTAINTY_WEIGHT" "$DISTILL_WEIGHT"
PYTHONUNBUFFERED="$PYTHON_UNBUFFERED" "${CMD[@]}"
