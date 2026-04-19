#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

REPLAY_IMPROVE_RUNS_ROOT="${REPLAY_IMPROVE_RUNS_ROOT:-$ROOT_DIR/runs_cfad_replay_improved/20260408_uncertainty_replay_variants}"
REPLAY_IMPROVE_BASE_MANIFEST="${REPLAY_IMPROVE_BASE_MANIFEST:-$ROOT_DIR/runs_cfad/shared_cache/cfad_noise_replaydf_rirs_musan_fixedlen_v1/manifest.jsonl}"
REPLAY_IMPROVE_BASE_CKPT="${REPLAY_IMPROVE_BASE_CKPT:-$ROOT_DIR/runs_cfad/20260402_cached_retrain/cfad_scheme4_uncertainty_aware_moe_replaydf_rirs_musan_effbs128_e100/checkpoints/best.pt}"
START_IF_EXISTS="${START_IF_EXISTS:-0}"

IFS=',' read -r -a GPU_ARR <<< "${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a CPU_ARR <<< "${CPU_RANGES:-0-15,16-31,32-47,48-63}"

if [ "${#GPU_ARR[@]}" -lt 4 ] || [ "${#CPU_ARR[@]}" -lt 4 ]; then
  echo "Need 4 GPU ids and 4 CPU ranges."
  exit 1
fi

mkdir -p "$REPLAY_IMPROVE_RUNS_ROOT"

launch_one() {
  local idx="$1"
  local gpu="${GPU_ARR[$idx]}"
  local cpu="${CPU_ARR[$idx]}"
  local name=""
  local session=""
  local desc=""

  local batch_size="32"
  local grad_accum_steps="4"
  local num_epochs="100"
  local num_workers="12"
  local prefetch_factor="6"
  local persistent_workers="1"
  local lr="3e-4"
  local min_lr="1e-6"
  local warmup_epochs="5"
  local expert_dim="256"
  local router_hidden_dim="256"
  local resnet_pretrained="0"
  local freeze_xlsr="1"
  local loss_name="ocsoftmax"
  local ocsoftmax_alpha="20.0"
  local ocsoftmax_r_real="0.9"
  local ocsoftmax_r_fake="0.2"
  local aux_weight="0.25"
  local balance_weight="0.01"
  local uncertainty_weight="0.0"
  local selection_mode="precision_missing_spoof"
  local target_precision="0.995"
  local target_missing_rate="0.01"
  local pm_loss_weight="0.40"
  local pm_temperature="0.35"
  local pm_precision_weight="1.0"
  local pm_missing_weight="2.0"
  local train_manifest="$REPLAY_IMPROVE_BASE_MANIFEST"
  local augment_train="0"
  local use_replaydf="0"
  local rir_prob="0.35"
  local noise_prob="0.35"
  local replay_prob="0.30"
  local snr_min_db="5.0"
  local snr_max_db="20.0"
  local init_checkpoint=""

  case "$idx" in
    0)
      name="replay_fix_v1_cached_data_uamoe"
      session="tmux_replay_fix_v1_cached_data"
      desc="cached ReplayDF+RIRS+MUSAN replay-oriented data"
      ;;
    1)
      name="replay_fix_v2_wider_expert_uamoe"
      session="tmux_replay_fix_v2_wider_expert"
      desc="wider experts and wider router with pretrained ResNet branch"
      expert_dim="320"
      router_hidden_dim="384"
      resnet_pretrained="1"
      batch_size="24"
      grad_accum_steps="4"
      lr="2.5e-4"
      ;;
    2)
      name="replay_fix_v3_loss_tuned_uamoe"
      session="tmux_replay_fix_v3_loss_tuned"
      desc="precision-missing focused loss tuning"
      target_precision="0.997"
      target_missing_rate="0.008"
      pm_loss_weight="1.00"
      pm_temperature="0.25"
      pm_precision_weight="1.0"
      pm_missing_weight="3.0"
      balance_weight="0.02"
      uncertainty_weight="0.02"
      ocsoftmax_alpha="24.0"
      ;;
    3)
      name="replay_fix_v4_hard_replay_ft_uamoe"
      session="tmux_replay_fix_v4_hard_replay_ft"
      desc="hard replay fine-tuning from best uncertainty-aware checkpoint"
      train_manifest=""
      augment_train="1"
      use_replaydf="1"
      rir_prob="0.60"
      noise_prob="0.55"
      replay_prob="0.80"
      snr_min_db="0.0"
      snr_max_db="15.0"
      lr="1e-4"
      min_lr="5e-7"
      warmup_epochs="2"
      num_epochs="60"
      target_precision="0.997"
      target_missing_rate="0.008"
      pm_loss_weight="0.80"
      pm_temperature="0.25"
      pm_precision_weight="1.0"
      pm_missing_weight="3.0"
      uncertainty_weight="0.02"
      if [ -f "$REPLAY_IMPROVE_BASE_CKPT" ]; then
        init_checkpoint="$REPLAY_IMPROVE_BASE_CKPT"
      fi
      ;;
    *)
      echo "Unsupported variant index: $idx"
      return 1
      ;;
  esac

  if [ -n "$train_manifest" ] && [ ! -f "$train_manifest" ]; then
    train_manifest=""
    augment_train="1"
    use_replaydf="1"
  fi

  local run_dir="$REPLAY_IMPROVE_RUNS_ROOT/$name"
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
      export CUDA_VISIBLE_DEVICES=\"$gpu\"
      export DEVICE=\"cuda:0\"
      export OMP_NUM_THREADS=\"1\"
      export MKL_NUM_THREADS=\"1\"
      export OPENBLAS_NUM_THREADS=\"1\"
      export FUSION_METHOD=\"uncertainty_aware_moe\"
      export CFAD_ROOT=\"${CFAD_ROOT:-/root/shared-nvme/data/CFAD/FAD}\"
      export CFAD_VARIANT=\"${CFAD_VARIANT:-noise}\"
      export TRAIN_MANIFEST=\"$train_manifest\"
      export AUGMENT_TRAIN=\"$augment_train\"
      export USE_REPLAYDF=\"$use_replaydf\"
      export REPLAYDF_ROOT=\"${CFAD_REPLAYDF_ROOT:-/root/shared-nvme/data/ReplayDF}\"
      export RIR_ROOT=\"${CFAD_RIR_ROOT:-/root/shared-nvme/data/RIRS_NOISES}\"
      export NOISE_ROOT=\"${CFAD_NOISE_ROOT:-/root/shared-nvme/data/MUSAN}\"
      export RIR_PROB=\"$rir_prob\"
      export NOISE_PROB=\"$noise_prob\"
      export REPLAY_PROB=\"$replay_prob\"
      export SNR_MIN_DB=\"$snr_min_db\"
      export SNR_MAX_DB=\"$snr_max_db\"
      export BATCH_SIZE=\"$batch_size\"
      export GRAD_ACCUM_STEPS=\"$grad_accum_steps\"
      export NUM_EPOCHS=\"$num_epochs\"
      export NUM_WORKERS=\"$num_workers\"
      export PREFETCH_FACTOR=\"$prefetch_factor\"
      export PERSISTENT_WORKERS=\"$persistent_workers\"
      export LR=\"$lr\"
      export MIN_LR=\"$min_lr\"
      export SCHEDULER=\"cosine\"
      export WARMUP_EPOCHS=\"$warmup_epochs\"
      export FREEZE_XLSR=\"$freeze_xlsr\"
      export RESNET_PRETRAINED=\"$resnet_pretrained\"
      export EXPERT_DIM=\"$expert_dim\"
      export ROUTER_HIDDEN_DIM=\"$router_hidden_dim\"
      export AMP=\"1\"
      export LOSS_NAME=\"$loss_name\"
      export OCSOFTMAX_ALPHA=\"$ocsoftmax_alpha\"
      export OCSOFTMAX_R_REAL=\"$ocsoftmax_r_real\"
      export OCSOFTMAX_R_FAKE=\"$ocsoftmax_r_fake\"
      export AUX_WEIGHT=\"$aux_weight\"
      export BALANCE_WEIGHT=\"$balance_weight\"
      export UNCERTAINTY_WEIGHT=\"$uncertainty_weight\"
      export SELECTION_MODE=\"$selection_mode\"
      export TARGET_PRECISION=\"$target_precision\"
      export TARGET_MISSING_RATE=\"$target_missing_rate\"
      export PM_LOSS_WEIGHT=\"$pm_loss_weight\"
      export PM_TEMPERATURE=\"$pm_temperature\"
      export PM_PRECISION_WEIGHT=\"$pm_precision_weight\"
      export PM_MISSING_WEIGHT=\"$pm_missing_weight\"
      export INIT_CHECKPOINT=\"$init_checkpoint\"
      echo \"[$name] desc=$desc gpu=$gpu cpu=$cpu run_dir=$run_dir\"
      taskset -c \"$cpu\" bash \"$ROOT_DIR/scripts/run_best_scheme_cfad_noise.sh\" 2>&1 | tee -a \"$run_dir/logs/session.log\"
      exec bash
    '"

  echo "Started session=$session gpu=$gpu cpu=$cpu run_dir=$run_dir"
  echo "  desc=$desc"
}

for i in 0 1 2 3; do
  launch_one "$i"
done

echo "Replay-focused four-variant uncertainty-aware training launched."
echo "Inspect with: tmux ls"
echo "Attach with:  tmux attach -t <session>"
