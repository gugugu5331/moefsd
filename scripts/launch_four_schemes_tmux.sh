#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

mkdir -p "$RUNS_ROOT" "$(dirname "$SUMMARY_FILE")"

IFS=',' read -r -a GPU_ARR <<< "$GPU_IDS"
IFS=',' read -r -a CPU_ARR <<< "$CPU_RANGES"

if [ "${#GPU_ARR[@]}" -lt 4 ] || [ "${#CPU_ARR[@]}" -lt 4 ]; then
  echo "Need 4 GPU ids and 4 CPU ranges."
  exit 1
fi

NAMES=("$SCHEME1_NAME" "$SCHEME2_NAME" "$SCHEME3_NAME" "$SCHEME4_NAME")
SESSIONS=("$SCHEME1_SESSION" "$SCHEME2_SESSION" "$SCHEME3_SESSION" "$SCHEME4_SESSION")
WORKDIRS=("$SCHEME1_WORKDIR" "$SCHEME2_WORKDIR" "$SCHEME3_WORKDIR" "$SCHEME4_WORKDIR")
CMDS=("$SCHEME1_CMD" "$SCHEME2_CMD" "$SCHEME3_CMD" "$SCHEME4_CMD")

START_IF_EXISTS="${START_IF_EXISTS:-0}"

write_env_file() {
  local env_file="$1"
  local name="$2"
  local workdir="$3"
  local cmd="$4"
  local gpu="$5"
  local cpu="$6"
  local run_dir="$7"

  mkdir -p "$(dirname "$env_file")"
  : > "$env_file"
  {
    printf 'export ROOT_DIR=%q\n' "$ROOT_DIR"
    printf 'export SCHEME_NAME=%q\n' "$name"
    printf 'export SCHEME_WORKDIR=%q\n' "$workdir"
    printf 'export SCHEME_CMD=%q\n' "cd \"$workdir\" && $cmd"
    printf 'export RUN_DIR=%q\n' "$run_dir"
    printf 'export SUMMARY_FILE=%q\n' "$SUMMARY_FILE"
    printf 'export CUDA_VISIBLE_DEVICES=%q\n' "$gpu"
    printf 'export CPU_BIND=%q\n' "$cpu"
  } >> "$env_file"
}

launch_one() {
  local idx="$1"
  local name="${NAMES[$idx]}"
  local session="${SESSIONS[$idx]}"
  local workdir="${WORKDIRS[$idx]}"
  local cmd="${CMDS[$idx]}"
  local gpu="${GPU_ARR[$idx]}"
  local cpu="${CPU_ARR[$idx]}"
  local run_dir="$RUNS_ROOT/$name"
  local env_file="$run_dir/session.env"

  mkdir -p "$run_dir/logs"
  write_env_file "$env_file" "$name" "$workdir" "$cmd" "$gpu" "$cpu" "$run_dir"

  if tmux has-session -t "$session" 2>/dev/null; then
    if [ "$START_IF_EXISTS" != "1" ]; then
      echo "Session $session already exists, skipping."
      return 0
    fi
    tmux kill-session -t "$session"
  fi

  tmux new-session -d -s "$session" \
    "bash -lc 'source \"$env_file\"; taskset -c \"$cpu\" bash \"$ROOT_DIR/scripts/tmux_scheme_worker.sh\" 2>&1 | tee -a \"$run_dir/logs/session.log\"; exec bash'"

  echo "Started session=$session scheme=$name gpu=$gpu cpu=$cpu run_dir=$run_dir"
}

for i in 0 1 2 3; do
  launch_one "$i"
done

echo "tmux sessions launched."
echo "Inspect with: tmux ls"
echo "Attach with:  tmux attach -t <session>"
echo "Metrics file: $SUMMARY_FILE"
