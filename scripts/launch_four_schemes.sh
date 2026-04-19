#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

DRY_RUN="${DRY_RUN:-1}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
mkdir -p "$LOG_DIR"

IFS=',' read -r -a GPU_ARR <<< "$GPU_IDS"
IFS=',' read -r -a CPU_ARR <<< "$CPU_RANGES"

if [ "${#GPU_ARR[@]}" -lt 4 ] || [ "${#CPU_ARR[@]}" -lt 4 ]; then
  echo "Need 4 GPU ids and 4 CPU ranges."
  exit 1
fi

NAMES=(
  "$SCHEME1_NAME"
  "$SCHEME2_NAME"
  "$SCHEME3_NAME"
  "$SCHEME4_NAME"
)

CMDS=(
  "$SCHEME1_CMD"
  "$SCHEME2_CMD"
  "$SCHEME3_CMD"
  "$SCHEME4_CMD"
)

launch_one() {
  local idx="$1"
  local name="${NAMES[$idx]}"
  local gpu="${GPU_ARR[$idx]}"
  local cpu="${CPU_ARR[$idx]}"
  local log_file="$LOG_DIR/${name}.log"
  local cmd="${CMDS[$idx]}"

  echo "[$name] GPU=$gpu CPU=$cpu"
  echo "[$name] CMD=$cmd"

  if [ "$DRY_RUN" = "1" ]; then
    echo "[$name] dry-run only"
    return 0
  fi

  taskset -c "$cpu" env CUDA_VISIBLE_DEVICES="$gpu" bash -lc "$cmd" \
    >"$log_file" 2>&1 &
}

for i in 0 1 2 3; do
  launch_one "$i"
done

if [ "$DRY_RUN" = "1" ]; then
  echo "Dry run completed."
  exit 0
fi

wait
echo "All four scheme jobs finished."
