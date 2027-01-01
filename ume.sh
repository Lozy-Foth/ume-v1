#!/usr/bin/env bash
# Ume v1 launcher for POSIX shells
set -euo pipefail
UME_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$UME_ROOT"
exec python -m ume "$@"
