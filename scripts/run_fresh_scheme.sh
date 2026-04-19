#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

: "${RUN_DIR:?RUN_DIR is required}"

PYTHON_BIN="${PYTHON_BIN:-/root/shared-nvme/.conda/envs/Multi_View/bin/python}"
PYTHON_UNBUFFERED="${PYTHON_UNBUFFERED:-1}"
FUSION_METHOD="${FUSION_METHOD:-soft_moe}"
MAX_LENGTH="${MAX_LENGTH:-64600}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-20}"
NUM_WORKERS="${NUM_WORKERS:-8}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
FREEZE_XLSR="${FREEZE_XLSR:-1}"
RESNET_PRETRAINED="${RESNET_PRETRAINED:-0}"
AMP="${AMP:-1}"
EVAL_DF_IF_AVAILABLE="${EVAL_DF_IF_AVAILABLE:-0}"
LOSS_NAME="${LOSS_NAME:-ocsoftmax}"
OCSOFTMAX_ALPHA="${OCSOFTMAX_ALPHA:-20.0}"
OCSOFTMAX_R_REAL="${OCSOFTMAX_R_REAL:-0.9}"
OCSOFTMAX_R_FAKE="${OCSOFTMAX_R_FAKE:-0.2}"

mkdir -p "$RUN_DIR/checkpoints" "$RUN_DIR/scores"

CMD=(
  "$PYTHON_BIN"
  -u
  "$ROOT_DIR/scripts/train_fresh_moe_asv.py"
  --database_path "$ASVSPOOF2019_ROOT"
  --protocols_path "$ASVSPOOF2019_ROOT"
  --asvspoof2021_path "$ASVSPOOF2021_ROOT"
  --keys_path "$ASVSPOOF_KEYS_ROOT"
  --fusion_method "$FUSION_METHOD"
  --batch_size "$BATCH_SIZE"
  --num_epochs "$NUM_EPOCHS"
  --num_workers "$NUM_WORKERS"
  --lr "$LR"
  --weight_decay "$WEIGHT_DECAY"
  --max_length "$MAX_LENGTH"
  --device "cuda:0"
  --output_dir "$RUN_DIR/checkpoints"
  --score_dir "$RUN_DIR/scores"
  --run_name "${SCHEME_NAME:-$FUSION_METHOD}"
  --loss_name "$LOSS_NAME"
  --ocsoftmax_alpha "$OCSOFTMAX_ALPHA"
  --ocsoftmax_r_real "$OCSOFTMAX_R_REAL"
  --ocsoftmax_r_fake "$OCSOFTMAX_R_FAKE"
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

if [ "$EVAL_DF_IF_AVAILABLE" = "1" ]; then
  CMD+=(--eval_df_if_available)
fi

printf 'Running fresh scheme with fusion=%s loss=%s\n' "$FUSION_METHOD" "$LOSS_NAME"
PYTHONUNBUFFERED="$PYTHON_UNBUFFERED" "${CMD[@]}"
