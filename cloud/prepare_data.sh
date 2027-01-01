#!/usr/bin/env bash
# Download English Wikipedia and pack it into token shards on a Linux host.
#
#   bash cloud/prepare_data.sh [shards]
#
# The shards land in artifacts/data and are reused by every later run.
set -euo pipefail

SHARDS="${1:-6}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"

echo "[cloud] downloading ${SHARDS} English Wikipedia parquet shard(s)"
python -m ume data download --shards "$SHARDS"

echo "[cloud] cleaning, tokenising and packing"
python -m ume data prepare --shards "$SHARDS"

echo "[cloud] corpus ready in artifacts/data"
