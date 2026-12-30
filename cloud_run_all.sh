#!/usr/bin/env bash
set -euo pipefail

AUTO_STOP=0
TARGET_TOKENS="${TARGET_TOKENS:-500000000}"

for arg in "$@"; do
  case "$arg" in
    --auto-stop)
      AUTO_STOP=1
      ;;
    *)
      echo "[ERROR] Unknown argument: $arg"
      echo "Usage: bash cloud_run_all.sh [--auto-stop]"
      exit 1
      ;;
  esac
done

LOG_FILE="cloud_training.log"
touch "$LOG_FILE"

{
  echo "============================================================"
  echo "ReasonLM 125M Cloud Training Run"
  echo "Start (UTC)   : $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  echo "TARGET_TOKENS : $TARGET_TOKENS"
  echo "AUTO_STOP     : $AUTO_STOP"
  echo "============================================================"

  echo "[SETUP] Checking/installing Python dependencies..."
  python3 -c "import torch, numpy, pyarrow, huggingface_hub" 2>/dev/null || \
    python3 -m pip install --no-cache-dir -r requirements_cloud.txt

  echo "[GPU] Checking nvidia-smi..."
  nvidia-smi || true

  echo "[STAGE 0] Running 08_cloud_data_prep.py..."
  python3 -u 08_cloud_data_prep.py --out-dir data/cloud_125m --target-tokens "$TARGET_TOKENS"

  echo "[STAGE 1] Running 05_pretrain_125m.py --profile cloud_125m --compile..."
  python3 -u 05_pretrain_125m.py --profile cloud_125m --compile

  echo "[STAGE 2] Running 06_sft_think.py --profile cloud_125m..."
  python3 -u 06_sft_think.py --profile cloud_125m

  echo "[STAGE 3] Running 07_grpo_rl.py --profile cloud_125m..."
  python3 -u 07_grpo_rl.py --profile cloud_125m

  echo "[PACK] Creating reasonlm_125m_artifacts.tar.gz..."
  ARTIFACT_ITEMS=()
  for item in \
    "checkpoints/cloud_125m" \
    "checkpoints/sft_cloud_125m" \
    "checkpoints/grpo_cloud_125m" \
    "data/cloud_125m/cloud_tokenizer.json" \
    "data/cloud_125m/cloud_sft_tokenizer.json" \
    "CLOUD_TRAINING_RESULTS.md" \
    "$LOG_FILE"; do
    if [ -e "$item" ]; then
      ARTIFACT_ITEMS+=("$item")
    fi
  done
  tar -czf reasonlm_125m_artifacts.tar.gz "${ARTIFACT_ITEMS[@]}"
  ls -lh reasonlm_125m_artifacts.tar.gz

  echo "============================================================"
  echo "ReasonLM 125M Cloud Training COMPLETE"
  echo "End (UTC) : $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  echo "============================================================"
} 2>&1 | tee -a "$LOG_FILE"

if [ "$AUTO_STOP" -eq 1 ]; then
  echo "[AUTO-STOP] Shutting down GPU instance to prevent idle billing..."
  if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null 2>&1; then
    runpodctl stop pod "$RUNPOD_POD_ID"
  elif command -v sudo >/dev/null 2>&1; then
    sudo shutdown -h +1
  else
    echo "[WARN] Neither runpodctl nor sudo shutdown found; stop pod manually."
  fi
fi
