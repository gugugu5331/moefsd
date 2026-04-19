#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

CFAD_RUNS_ROOT="${CFAD_RUNS_ROOT:-$ROOT_DIR/runs_cfad}"
CFAD_ROOT="${CFAD_ROOT:-/root/shared-nvme/data/CFAD/FAD}"
CFAD_VARIANT="${CFAD_VARIANT:-noise}"
CFAD_TRAIN_MANIFEST="${CFAD_TRAIN_MANIFEST:-}"
CFAD_LOSS_NAME="${CFAD_LOSS_NAME:-ocsoftmax}"
CFAD_BATCH_SIZE="${CFAD_BATCH_SIZE:-32}"
CFAD_GRAD_ACCUM_STEPS="${CFAD_GRAD_ACCUM_STEPS:-4}"
CFAD_NUM_EPOCHS="${CFAD_NUM_EPOCHS:-100}"
CFAD_NUM_WORKERS="${CFAD_NUM_WORKERS:-12}"
CFAD_PREFETCH_FACTOR="${CFAD_PREFETCH_FACTOR:-6}"
CFAD_PERSISTENT_WORKERS="${CFAD_PERSISTENT_WORKERS:-1}"
CFAD_LR="${CFAD_LR:-3e-4}"
CFAD_MIN_LR="${CFAD_MIN_LR:-1e-6}"
CFAD_SCHEDULER="${CFAD_SCHEDULER:-cosine}"
CFAD_WARMUP_EPOCHS="${CFAD_WARMUP_EPOCHS:-5}"
CFAD_FREEZE_XLSR="${CFAD_FREEZE_XLSR:-1}"
CFAD_AMP="${CFAD_AMP:-1}"
CFAD_OCSOFTMAX_ALPHA="${CFAD_OCSOFTMAX_ALPHA:-20.0}"
CFAD_OCSOFTMAX_R_REAL="${CFAD_OCSOFTMAX_R_REAL:-0.9}"
CFAD_OCSOFTMAX_R_FAKE="${CFAD_OCSOFTMAX_R_FAKE:-0.2}"
CFAD_AUX_WEIGHT="${CFAD_AUX_WEIGHT:-0.25}"
CFAD_BALANCE_WEIGHT="${CFAD_BALANCE_WEIGHT:-0.01}"
CFAD_UNCERTAINTY_WEIGHT="${CFAD_UNCERTAINTY_WEIGHT:-0.0}"
CFAD_AUGMENT_TRAIN="${CFAD_AUGMENT_TRAIN:-1}"
CFAD_USE_REPLAYDF="${CFAD_USE_REPLAYDF:-1}"
CFAD_REPLAYDF_ROOT="${CFAD_REPLAYDF_ROOT:-/root/shared-nvme/data/ReplayDF}"
CFAD_RIR_ROOT="${CFAD_RIR_ROOT:-/root/shared-nvme/data/RIRS_NOISES}"
CFAD_NOISE_ROOT="${CFAD_NOISE_ROOT:-/root/shared-nvme/data/MUSAN}"
CFAD_RIR_PROB="${CFAD_RIR_PROB:-0.35}"
CFAD_NOISE_PROB="${CFAD_NOISE_PROB:-0.35}"
CFAD_REPLAY_PROB="${CFAD_REPLAY_PROB:-0.30}"
CFAD_SNR_MIN_DB="${CFAD_SNR_MIN_DB:-5.0}"
CFAD_SNR_MAX_DB="${CFAD_SNR_MAX_DB:-20.0}"
CFAD_OMP_NUM_THREADS="${CFAD_OMP_NUM_THREADS:-1}"
START_IF_EXISTS="${START_IF_EXISTS:-0}"

mkdir -p "$CFAD_RUNS_ROOT"

IFS=',' read -r -a GPU_ARR <<< "${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a CPU_ARR <<< "${CPU_RANGES:-0-15,16-31,32-47,48-63}"

if [ "${#GPU_ARR[@]}" -lt 4 ] || [ "${#CPU_ARR[@]}" -lt 4 ]; then
  echo "Need 4 GPU ids and 4 CPU ranges."
  exit 1
fi

NAMES=(
  "cfad_scheme1_soft_moe_replaydf_rirs_musan_effbs128_e100"
  "cfad_scheme2_hard_top1_moe_replaydf_rirs_musan_effbs128_e100"
  "cfad_scheme3_sparse_top2_moe_replaydf_rirs_musan_effbs128_e100"
  "cfad_scheme4_uncertainty_aware_moe_replaydf_rirs_musan_effbs128_e100"
)

SESSIONS=(
  "tmux_cfad_scheme1_soft_moe_replay"
  "tmux_cfad_scheme2_hard_top1_moe_replay"
  "tmux_cfad_scheme3_sparse_top2_moe_replay"
  "tmux_cfad_scheme4_uncertainty_aware_moe_replay"
)

FUSIONS=(
  "soft_moe"
  "hard_top1_moe"
  "sparse_top2_moe"
  "uncertainty_aware_moe"
)

launch_one() {
  local idx="$1"
  local gpu="${GPU_ARR[$idx]}"
  local cpu="${CPU_ARR[$idx]}"
  local name="${NAMES[$idx]}"
  local session="${SESSIONS[$idx]}"
  local fusion="${FUSIONS[$idx]}"
  local run_dir="$CFAD_RUNS_ROOT/$name"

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
      export FUSION_METHOD=\"$fusion\"
      export CUDA_VISIBLE_DEVICES=\"$gpu\"
      export DEVICE=\"cuda:0\"
      export BATCH_SIZE=\"$CFAD_BATCH_SIZE\"
      export GRAD_ACCUM_STEPS=\"$CFAD_GRAD_ACCUM_STEPS\"
      export NUM_EPOCHS=\"$CFAD_NUM_EPOCHS\"
      export NUM_WORKERS=\"$CFAD_NUM_WORKERS\"
      export PREFETCH_FACTOR=\"$CFAD_PREFETCH_FACTOR\"
      export PERSISTENT_WORKERS=\"$CFAD_PERSISTENT_WORKERS\"
      export LR=\"$CFAD_LR\"
      export MIN_LR=\"$CFAD_MIN_LR\"
      export SCHEDULER=\"$CFAD_SCHEDULER\"
      export WARMUP_EPOCHS=\"$CFAD_WARMUP_EPOCHS\"
      export FREEZE_XLSR=\"$CFAD_FREEZE_XLSR\"
      export AMP=\"$CFAD_AMP\"
      export LOSS_NAME=\"$CFAD_LOSS_NAME\"
      export OCSOFTMAX_ALPHA=\"$CFAD_OCSOFTMAX_ALPHA\"
      export OCSOFTMAX_R_REAL=\"$CFAD_OCSOFTMAX_R_REAL\"
      export OCSOFTMAX_R_FAKE=\"$CFAD_OCSOFTMAX_R_FAKE\"
      export AUX_WEIGHT=\"$CFAD_AUX_WEIGHT\"
      export BALANCE_WEIGHT=\"$CFAD_BALANCE_WEIGHT\"
      export UNCERTAINTY_WEIGHT=\"$CFAD_UNCERTAINTY_WEIGHT\"
      export AUGMENT_TRAIN=\"$CFAD_AUGMENT_TRAIN\"
      export USE_REPLAYDF=\"$CFAD_USE_REPLAYDF\"
      export REPLAYDF_ROOT=\"$CFAD_REPLAYDF_ROOT\"
      export RIR_ROOT=\"$CFAD_RIR_ROOT\"
      export NOISE_ROOT=\"$CFAD_NOISE_ROOT\"
      export RIR_PROB=\"$CFAD_RIR_PROB\"
      export NOISE_PROB=\"$CFAD_NOISE_PROB\"
      export REPLAY_PROB=\"$CFAD_REPLAY_PROB\"
      export SNR_MIN_DB=\"$CFAD_SNR_MIN_DB\"
      export SNR_MAX_DB=\"$CFAD_SNR_MAX_DB\"
      export TRAIN_MANIFEST=\"$CFAD_TRAIN_MANIFEST\"
      export OMP_NUM_THREADS=\"$CFAD_OMP_NUM_THREADS\"
      export MKL_NUM_THREADS=\"$CFAD_OMP_NUM_THREADS\"
      export OPENBLAS_NUM_THREADS=\"$CFAD_OMP_NUM_THREADS\"
      taskset -c \"$cpu\" bash \"$ROOT_DIR/scripts/run_best_scheme_cfad_noise.sh\" 2>&1 | tee -a \"$run_dir/logs/session.log\"
      exec bash
    '"

  echo "Started session=$session fusion=$fusion gpu=$gpu cpu=$cpu run_dir=$run_dir"
}

for i in 0 1 2 3; do
  launch_one "$i"
done

echo "CFAD replay-focused four-scheme tmux sessions launched."
echo "Inspect with: tmux ls"
echo "Attach with:  tmux attach -t <session>"
