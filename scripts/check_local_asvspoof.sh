#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/local_asvspoof_env.sh"

check_dir() {
  local path="$1"
  local label="$2"
  if [ -d "$path" ]; then
    printf '[OK]   %s: %s\n' "$label" "$path"
  else
    printf '[MISS] %s: %s\n' "$label" "$path"
  fi
}

check_file() {
  local path="$1"
  local label="$2"
  if [ -f "$path" ]; then
    printf '[OK]   %s: %s\n' "$label" "$path"
  else
    printf '[MISS] %s: %s\n' "$label" "$path"
  fi
}

echo 'Dataset paths'
check_dir "$ASVSPOOF2019_TRAIN" 'ASVspoof2019 train'
check_dir "$ASVSPOOF2019_DEV" 'ASVspoof2019 dev'
check_dir "$ASVSPOOF2019_EVAL" 'ASVspoof2019 eval'
check_dir "$ASVSPOOF2019_CM_PROTOCOLS" 'ASVspoof2019 protocols'
check_dir "$ASVSPOOF2021_LA_EVAL" 'ASVspoof2021 LA eval'
check_dir "$ASVSPOOF2021_DF_EVAL" 'ASVspoof2021 DF eval'
check_dir "$ASVSPOOF_KEYS_ROOT" 'ASVspoof keys root'

echo
echo 'Codebase paths'
check_dir "$SLSFOR_ROOT" 'SLSforASVspoof-2021-DF root'
check_dir "$SLS_WITH_EVIDENCE_ROOT" 'SLS_with_evidence root'

echo
echo 'DF archive parts'
check_file "$ASVSPOOF2021_DF_ARCHIVES_DIR/ASVspoof2021_DF_eval_part00.tar.gz" 'DF part00'
check_file "$ASVSPOOF2021_DF_ARCHIVES_DIR/ASVspoof2021_DF_eval_part01.tar.gz" 'DF part01'
check_file "$ASVSPOOF2021_DF_ARCHIVES_DIR/ASVspoof2021_DF_eval_part02.tar.gz" 'DF part02'
check_file "$ASVSPOOF2021_DF_ARCHIVES_DIR/ASVspoof2021_DF_eval_part03.tar.gz" 'DF part03'

echo
echo 'Hardware snapshot'
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "GPU_IDS=$GPU_IDS"
echo "CPU_RANGES=$CPU_RANGES"
