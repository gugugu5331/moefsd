#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

BASE_RUNS_ROOT="${BASE_RUNS_ROOT:-$ROOT_DIR/runs_cfad/20260416_base_channels_hardreplay_cached}"
CFAD_ROOT="${CFAD_ROOT:-/root/shared-nvme/data/CFAD/FAD}"
CFAD_VARIANT="${CFAD_VARIANT:-noise}"
BASE_TRAIN_MANIFEST="${BASE_TRAIN_MANIFEST:-$ROOT_DIR/runs_cfad/shared_cache/cfad_noise_replaydf_rirs_musan_hardreplay_fixedlen_v1/manifest.jsonl}"
BASE_BATCH_SIZE="${BASE_BATCH_SIZE:-32}"
BASE_GRAD_ACCUM_STEPS="${BASE_GRAD_ACCUM_STEPS:-4}"
BASE_NUM_EPOCHS="${BASE_NUM_EPOCHS:-100}"
BASE_NUM_WORKERS="${BASE_NUM_WORKERS:-12}"
BASE_PREFETCH_FACTOR="${BASE_PREFETCH_FACTOR:-6}"
BASE_PERSISTENT_WORKERS="${BASE_PERSISTENT_WORKERS:-1}"
BASE_LR="${BASE_LR:-3e-4}"
BASE_MIN_LR="${BASE_MIN_LR:-1e-6}"
BASE_SCHEDULER="${BASE_SCHEDULER:-cosine}"
BASE_WARMUP_EPOCHS="${BASE_WARMUP_EPOCHS:-5}"
BASE_FREEZE_XLSR="${BASE_FREEZE_XLSR:-1}"
BASE_RESNET_PRETRAINED="${BASE_RESNET_PRETRAINED:-0}"
BASE_AMP="${BASE_AMP:-1}"
BASE_LOSS_NAME="${BASE_LOSS_NAME:-ocsoftmax}"
BASE_OCSOFTMAX_ALPHA="${BASE_OCSOFTMAX_ALPHA:-20.0}"
BASE_OCSOFTMAX_R_REAL="${BASE_OCSOFTMAX_R_REAL:-0.9}"
BASE_OCSOFTMAX_R_FAKE="${BASE_OCSOFTMAX_R_FAKE:-0.2}"
BASE_AUX_WEIGHT="${BASE_AUX_WEIGHT:-0.25}"
BASE_BALANCE_WEIGHT="${BASE_BALANCE_WEIGHT:-0.01}"
BASE_UNCERTAINTY_WEIGHT="${BASE_UNCERTAINTY_WEIGHT:-0.0}"
BASE_AUGMENT_TRAIN="${BASE_AUGMENT_TRAIN:-0}"
BASE_USE_REPLAYDF="${BASE_USE_REPLAYDF:-0}"
BASE_REPLAYDF_ROOT="${BASE_REPLAYDF_ROOT:-/root/shared-nvme/data/ReplayDF}"
BASE_RIR_ROOT="${BASE_RIR_ROOT:-/root/shared-nvme/data/RIRS_NOISES}"
BASE_NOISE_ROOT="${BASE_NOISE_ROOT:-/root/shared-nvme/data/MUSAN}"
BASE_RIR_PROB="${BASE_RIR_PROB:-0.35}"
BASE_NOISE_PROB="${BASE_NOISE_PROB:-0.35}"
BASE_REPLAY_PROB="${BASE_REPLAY_PROB:-0.30}"
BASE_SNR_MIN_DB="${BASE_SNR_MIN_DB:-5.0}"
BASE_SNR_MAX_DB="${BASE_SNR_MAX_DB:-20.0}"
BASE_SELECTION_MODE="${BASE_SELECTION_MODE:-precision_missing_spoof}"
BASE_TARGET_PRECISION="${BASE_TARGET_PRECISION:-0.995}"
BASE_TARGET_MISSING_RATE="${BASE_TARGET_MISSING_RATE:-0.01}"
BASE_PM_LOSS_WEIGHT="${BASE_PM_LOSS_WEIGHT:-0.40}"
BASE_PM_THRESHOLD="${BASE_PM_THRESHOLD:-0.0}"
BASE_PM_TEMPERATURE="${BASE_PM_TEMPERATURE:-0.35}"
BASE_PM_PRECISION_WEIGHT="${BASE_PM_PRECISION_WEIGHT:-1.0}"
BASE_PM_MISSING_WEIGHT="${BASE_PM_MISSING_WEIGHT:-2.0}"
BASE_OMP_NUM_THREADS="${BASE_OMP_NUM_THREADS:-1}"
START_IF_EXISTS="${START_IF_EXISTS:-0}"

mkdir -p "$BASE_RUNS_ROOT"

IFS=',' read -r -a GPU_ARR <<< "${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a CPU_ARR <<< "${CPU_RANGES:-0-15,16-31,32-47,48-63}"

if [ "${#GPU_ARR[@]}" -lt 4 ] || [ "${#CPU_ARR[@]}" -lt 4 ]; then
  echo "Need 4 GPU ids and 4 CPU ranges."
  exit 1
fi

NAMES=(
  "base_c1_xlsr_aasist_gam_hardreplay"
  "base_c2_logspec_resnet18_hardreplay"
  "base_c3_dct_bigru_hardreplay"
  "base_c4_rawnet_sinc_hardreplay"
)

SESSIONS=(
  "tmux_base_c1_xlsr_aasist_gam"
  "tmux_base_c2_logspec_resnet18"
  "tmux_base_c3_dct_bigru"
  "tmux_base_c4_rawnet_sinc"
)

ACTIVE_EXPERT_LIST=(
  "1"
  "2"
  "3"
  "4"
)

DESCRIPTIONS=(
  "C1 XLS-R phonetic channel with GAM"
  "C2 log-spectrogram ResNet18 channel"
  "C3 DCT + BiGRU time-frequency channel"
  "C4 raw waveform Sinc channel"
)

launch_one() {
  local idx="$1"
  local gpu="${GPU_ARR[$idx]}"
  local cpu="${CPU_ARR[$idx]}"
  local name="${NAMES[$idx]}"
  local session="${SESSIONS[$idx]}"
  local active_experts="${ACTIVE_EXPERT_LIST[$idx]}"
  local desc="${DESCRIPTIONS[$idx]}"
  local run_dir="$BASE_RUNS_ROOT/$name"

  mkdir -p "$run_dir/checkpoints" "$run_dir/scores" "$run_dir/logs"

  if tmux has-session -t "$session" 2>/dev/null; then
    if [ "$START_IF_EXISTS" != "1" ]; then
      echo "Session $session already exists, skipping."
      return 0
    fi
    tmux kill-session -t "$session"
  fi

  tmux new-session -d -s "$session" \
    "bash -lc '
      cd \"$ROOT_DIR\"
      export SCHEME_NAME=\"$name\"
      export RUN_DIR=\"$run_dir\"
      export CFAD_ROOT=\"$CFAD_ROOT\"
      export CFAD_VARIANT=\"$CFAD_VARIANT\"
      export TRAIN_MANIFEST=\"$BASE_TRAIN_MANIFEST\"
      export ACTIVE_EXPERTS=\"$active_experts\"
      export FUSION_METHOD=\"soft_moe\"
      export CUDA_VISIBLE_DEVICES=\"$gpu\"
      export DEVICE=\"cuda:0\"
      export BATCH_SIZE=\"$BASE_BATCH_SIZE\"
      export GRAD_ACCUM_STEPS=\"$BASE_GRAD_ACCUM_STEPS\"
      export NUM_EPOCHS=\"$BASE_NUM_EPOCHS\"
      export NUM_WORKERS=\"$BASE_NUM_WORKERS\"
      export PREFETCH_FACTOR=\"$BASE_PREFETCH_FACTOR\"
      export PERSISTENT_WORKERS=\"$BASE_PERSISTENT_WORKERS\"
      export LR=\"$BASE_LR\"
      export MIN_LR=\"$BASE_MIN_LR\"
      export SCHEDULER=\"$BASE_SCHEDULER\"
      export WARMUP_EPOCHS=\"$BASE_WARMUP_EPOCHS\"
      export FREEZE_XLSR=\"$BASE_FREEZE_XLSR\"
      export RESNET_PRETRAINED=\"$BASE_RESNET_PRETRAINED\"
      export AMP=\"$BASE_AMP\"
      export LOSS_NAME=\"$BASE_LOSS_NAME\"
      export OCSOFTMAX_ALPHA=\"$BASE_OCSOFTMAX_ALPHA\"
      export OCSOFTMAX_R_REAL=\"$BASE_OCSOFTMAX_R_REAL\"
      export OCSOFTMAX_R_FAKE=\"$BASE_OCSOFTMAX_R_FAKE\"
      export AUX_WEIGHT=\"$BASE_AUX_WEIGHT\"
      export BALANCE_WEIGHT=\"$BASE_BALANCE_WEIGHT\"
      export UNCERTAINTY_WEIGHT=\"$BASE_UNCERTAINTY_WEIGHT\"
      export AUGMENT_TRAIN=\"$BASE_AUGMENT_TRAIN\"
      export USE_REPLAYDF=\"$BASE_USE_REPLAYDF\"
      export REPLAYDF_ROOT=\"$BASE_REPLAYDF_ROOT\"
      export RIR_ROOT=\"$BASE_RIR_ROOT\"
      export NOISE_ROOT=\"$BASE_NOISE_ROOT\"
      export RIR_PROB=\"$BASE_RIR_PROB\"
      export NOISE_PROB=\"$BASE_NOISE_PROB\"
      export REPLAY_PROB=\"$BASE_REPLAY_PROB\"
      export SNR_MIN_DB=\"$BASE_SNR_MIN_DB\"
      export SNR_MAX_DB=\"$BASE_SNR_MAX_DB\"
      export SELECTION_MODE=\"$BASE_SELECTION_MODE\"
      export TARGET_PRECISION=\"$BASE_TARGET_PRECISION\"
      export TARGET_MISSING_RATE=\"$BASE_TARGET_MISSING_RATE\"
      export PM_LOSS_WEIGHT=\"$BASE_PM_LOSS_WEIGHT\"
      export PM_THRESHOLD=\"$BASE_PM_THRESHOLD\"
      export PM_TEMPERATURE=\"$BASE_PM_TEMPERATURE\"
      export PM_PRECISION_WEIGHT=\"$BASE_PM_PRECISION_WEIGHT\"
      export PM_MISSING_WEIGHT=\"$BASE_PM_MISSING_WEIGHT\"
      export OMP_NUM_THREADS=\"$BASE_OMP_NUM_THREADS\"
      export MKL_NUM_THREADS=\"$BASE_OMP_NUM_THREADS\"
      export OPENBLAS_NUM_THREADS=\"$BASE_OMP_NUM_THREADS\"
      echo \"[$name] desc=$desc gpu=$gpu cpu=$cpu active_experts=$active_experts run_dir=$run_dir\"
      taskset -c \"$cpu\" bash \"$ROOT_DIR/scripts/run_best_scheme_cfad_noise.sh\" 2>&1 | tee -a \"$run_dir/logs/session.log\"
      exec bash
    '"

  echo "Started session=$session gpu=$gpu cpu=$cpu active_experts=$active_experts run_dir=$run_dir"
  echo "  desc=$desc"
}

for i in 0 1 2 3; do
  launch_one "$i"
done

echo "Base-channel four-session training launched."
echo "Inspect with: tmux ls"
echo "Attach with:  tmux attach -t <session>"
