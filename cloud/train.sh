#!/usr/bin/env bash
# Train Ume v1 on a Linux GPU box.
#
#   bash cloud/train.sh [config] [max_minutes] [shards] [init]
#
# Examples
#   bash cloud/train.sh configs/ume-0.5b.yaml 400 41 random
#   bash cloud/train.sh configs/ume-135m.yaml 120 2 hf:HuggingFaceTB/SmolLM2-135M
set -euo pipefail

CONFIG="${1:-configs/ume-42m.yaml}"
MAX_MINUTES="${2:-300}"
SHARDS="${3:-6}"
INIT="${4:-random}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export PYTHONUNBUFFERED=1

if [ ! -f artifacts/data/manifest.json ]; then
  bash cloud/prepare_data.sh "$SHARDS"
fi

PRECISION="${UME_PRECISION:-fp32}"
EXTRA=()
if [ "$PRECISION" = "bf16" ]; then
  EXTRA+=(--precision bf16)
fi
if [ "${UME_GRAD_CHECKPOINTING:-0}" = "1" ]; then
  EXTRA+=(--gradient-checkpointing)
fi
if [ -n "${UME_TOKENIZER:-}" ]; then
  EXTRA+=(--tokenizer "$UME_TOKENIZER")
fi

# Multi GPU: launch with torchrun to use every visible device.
LAUNCH=(python -m ume)
if [ "${UME_NPROC:-1}" != "1" ]; then
  LAUNCH=(torchrun --nproc_per_node="$UME_NPROC" -m ume)
fi

echo "[cloud] training ${CONFIG} for up to ${MAX_MINUTES} minutes (init=${INIT})"
"${LAUNCH[@]}" train \
  --config "$CONFIG" \
  --init "$INIT" \
  --max-minutes "$MAX_MINUTES" \
  --run-name "${UME_RUN_NAME:-cloud}" \
  "${EXTRA[@]}"

echo "[cloud] checkpoint in artifacts/checkpoints/${UME_RUN_NAME:-cloud}/latest"
