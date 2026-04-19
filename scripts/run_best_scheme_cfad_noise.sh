#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

: "${RUN_DIR:?RUN_DIR is required}"

PYTHON_BIN="${PYTHON_BIN:-/root/shared-nvme/.conda/envs/Multi_View/bin/python}"
PYTHON_UNBUFFERED="${PYTHON_UNBUFFERED:-1}"
CFAD_ROOT="${CFAD_ROOT:-/root/shared-nvme/data/CFAD/FAD}"
CFAD_VARIANT="${CFAD_VARIANT:-noise}"
TRAIN_MANIFEST="${TRAIN_MANIFEST:-}"
FUSION_METHOD="${FUSION_METHOD:-sparse_top2_moe}"
MAX_LENGTH="${MAX_LENGTH:-64600}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}"
NUM_EPOCHS="${NUM_EPOCHS:-100}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-0}"
LR="${LR:-3e-4}"
MIN_LR="${MIN_LR:-1e-6}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
SCHEDULER="${SCHEDULER:-cosine}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
FREEZE_XLSR="${FREEZE_XLSR:-1}"
RESNET_PRETRAINED="${RESNET_PRETRAINED:-0}"
EXPERT_DIM="${EXPERT_DIM:-256}"
ROUTER_HIDDEN_DIM="${ROUTER_HIDDEN_DIM:-256}"
ACTIVE_EXPERTS="${ACTIVE_EXPERTS:-1,2,3,4}"
AMP="${AMP:-1}"
LOSS_NAME="${LOSS_NAME:-ocsoftmax}"
OCSOFTMAX_ALPHA="${OCSOFTMAX_ALPHA:-20.0}"
OCSOFTMAX_R_REAL="${OCSOFTMAX_R_REAL:-0.9}"
OCSOFTMAX_R_FAKE="${OCSOFTMAX_R_FAKE:-0.2}"
AUX_WEIGHT="${AUX_WEIGHT:-0.25}"
BALANCE_WEIGHT="${BALANCE_WEIGHT:-0.01}"
UNCERTAINTY_WEIGHT="${UNCERTAINTY_WEIGHT:-0.0}"
AUGMENT_TRAIN="${AUGMENT_TRAIN:-1}"
RIR_ROOT="${RIR_ROOT:-/root/shared-nvme/data/RIRS_NOISES}"
NOISE_ROOT="${NOISE_ROOT:-/root/shared-nvme/data/MUSAN}"
USE_REPLAYDF="${USE_REPLAYDF:-0}"
REPLAYDF_ROOT="${REPLAYDF_ROOT:-/root/shared-nvme/data/ReplayDF}"
RIR_PROB="${RIR_PROB:-0.35}"
NOISE_PROB="${NOISE_PROB:-0.35}"
REPLAY_PROB="${REPLAY_PROB:-0.30}"
SNR_MIN_DB="${SNR_MIN_DB:-5.0}"
SNR_MAX_DB="${SNR_MAX_DB:-20.0}"
SELECTION_MODE="${SELECTION_MODE:-precision_missing_spoof}"
TARGET_PRECISION="${TARGET_PRECISION:-0.995}"
TARGET_MISSING_RATE="${TARGET_MISSING_RATE:-0.01}"
PM_LOSS_WEIGHT="${PM_LOSS_WEIGHT:-0.40}"
PM_THRESHOLD="${PM_THRESHOLD:-0.0}"
PM_TEMPERATURE="${PM_TEMPERATURE:-0.35}"
PM_PRECISION_WEIGHT="${PM_PRECISION_WEIGHT:-1.0}"
PM_MISSING_WEIGHT="${PM_MISSING_WEIGHT:-2.0}"
LOG_INTERVAL="${LOG_INTERVAL:-50}"
MID_EVAL_INTERVAL="${MID_EVAL_INTERVAL:-0}"
MID_EVAL_DEV_BATCHES="${MID_EVAL_DEV_BATCHES:-0}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-}"

mkdir -p "$RUN_DIR/checkpoints" "$RUN_DIR/scores"

CMD=(
  "$PYTHON_BIN"
  -u
  "$ROOT_DIR/scripts/train_best_scheme_cfad.py"
  --cfad_root "$CFAD_ROOT"
  --variant "$CFAD_VARIANT"
  --fusion_method "$FUSION_METHOD"
  --batch_size "$BATCH_SIZE"
  --grad_accum_steps "$GRAD_ACCUM_STEPS"
  --num_epochs "$NUM_EPOCHS"
  --num_workers "$NUM_WORKERS"
  --prefetch_factor "$PREFETCH_FACTOR"
  --lr "$LR"
  --min_lr "$MIN_LR"
  --weight_decay "$WEIGHT_DECAY"
  --scheduler "$SCHEDULER"
  --warmup_epochs "$WARMUP_EPOCHS"
  --max_length "$MAX_LENGTH"
  --device "${DEVICE:-cuda:0}"
  --output_dir "$RUN_DIR/checkpoints"
  --score_dir "$RUN_DIR/scores"
  --run_name "${SCHEME_NAME:-best_scheme_cfad_noise}"
  --expert_dim "$EXPERT_DIM"
  --router_hidden_dim "$ROUTER_HIDDEN_DIM"
  --active_experts "$ACTIVE_EXPERTS"
  --loss_name "$LOSS_NAME"
  --ocsoftmax_alpha "$OCSOFTMAX_ALPHA"
  --ocsoftmax_r_real "$OCSOFTMAX_R_REAL"
  --ocsoftmax_r_fake "$OCSOFTMAX_R_FAKE"
  --aux_weight "$AUX_WEIGHT"
  --balance_weight "$BALANCE_WEIGHT"
  --uncertainty_weight "$UNCERTAINTY_WEIGHT"
  --rir_root "$RIR_ROOT"
  --noise_root "$NOISE_ROOT"
  --rir_prob "$RIR_PROB"
  --noise_prob "$NOISE_PROB"
  --replay_prob "$REPLAY_PROB"
  --snr_min_db "$SNR_MIN_DB"
  --snr_max_db "$SNR_MAX_DB"
  --selection_mode "$SELECTION_MODE"
  --target_precision "$TARGET_PRECISION"
  --target_missing_rate "$TARGET_MISSING_RATE"
  --pm_loss_weight "$PM_LOSS_WEIGHT"
  --pm_threshold "$PM_THRESHOLD"
  --pm_temperature "$PM_TEMPERATURE"
  --pm_precision_weight "$PM_PRECISION_WEIGHT"
  --pm_missing_weight "$PM_MISSING_WEIGHT"
  --log_interval "$LOG_INTERVAL"
  --mid_eval_interval "$MID_EVAL_INTERVAL"
  --mid_eval_dev_batches "$MID_EVAL_DEV_BATCHES"
)

if [ -n "$TRAIN_MANIFEST" ]; then
  CMD+=(--train_manifest "$TRAIN_MANIFEST")
fi

if [ "$FREEZE_XLSR" = "1" ]; then
  CMD+=(--freeze_xlsr)
fi

if [ "$RESNET_PRETRAINED" = "1" ]; then
  CMD+=(--resnet_pretrained)
fi

if [ "$AMP" = "1" ]; then
  CMD+=(--amp)
fi

if [ "$AUGMENT_TRAIN" = "1" ] && [ -z "$TRAIN_MANIFEST" ]; then
  CMD+=(--augment_train)
fi

if [ "$USE_REPLAYDF" = "1" ]; then
  CMD+=(--use_replaydf --replaydf_root "$REPLAYDF_ROOT")
fi

if [ "$PERSISTENT_WORKERS" = "1" ]; then
  CMD+=(--persistent_workers)
fi

if [ -n "$INIT_CHECKPOINT" ]; then
  CMD+=(--init_checkpoint "$INIT_CHECKPOINT")
fi

printf 'Running CFAD noisy scheme with fusion=%s active_experts=%s loss=%s dataset=%s variant=%s train_manifest=%s batch=%s accum=%s effective_batch=%s epochs=%s workers=%s prefetch=%s persistent=%s lr=%s scheduler=%s warmup=%s augment=%s replaydf=%s rir=%s noise=%s replay=%s selection=%s target_precision=%s target_missing=%s pm_weight=%s mid_eval=%s/%s init_ckpt=%s\n' \
  "$FUSION_METHOD" "$ACTIVE_EXPERTS" "$LOSS_NAME" "$CFAD_ROOT" "$CFAD_VARIANT" "${TRAIN_MANIFEST:-none}" "$BATCH_SIZE" "$GRAD_ACCUM_STEPS" "$((BATCH_SIZE * GRAD_ACCUM_STEPS))" "$NUM_EPOCHS" "$NUM_WORKERS" "$PREFETCH_FACTOR" "$PERSISTENT_WORKERS" "$LR" "$SCHEDULER" "$WARMUP_EPOCHS" "$AUGMENT_TRAIN" "$USE_REPLAYDF" "$RIR_PROB" "$NOISE_PROB" "$REPLAY_PROB" "$SELECTION_MODE" "$TARGET_PRECISION" "$TARGET_MISSING_RATE" "$PM_LOSS_WEIGHT" "$MID_EVAL_INTERVAL" "$MID_EVAL_DEV_BATCHES" "${INIT_CHECKPOINT:-none}"
printf 'Model width expert_dim=%s router_hidden_dim=%s resnet_pretrained=%s freeze_xlsr=%s\n' \
  "$EXPERT_DIM" "$ROUTER_HIDDEN_DIM" "$RESNET_PRETRAINED" "$FREEZE_XLSR"
PYTHONUNBUFFERED="$PYTHON_UNBUFFERED" "${CMD[@]}"
