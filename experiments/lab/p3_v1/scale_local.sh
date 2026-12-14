#!/usr/bin/env bash
# Run in the existing local sglang-dev WSL distribution.
set -eo pipefail
cd "$(dirname "$0")/.."
source /root/.cargo/env
export PATH="/root/sglang-venv/bin:$PATH"
export RUNTIME=/var/tmp/agentic-unified-capacity-84209ca
export MODEL=/mnt/e/tmp/agentic-kv-p3b-hf/qwen15b
export STORAGE=/mnt/e/tmp/agentic-kv-unified-storage
export PYTHONPATH="$PWD:$RUNTIME/python:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python PYTHONDONTWRITEBYTECODE=1
if (( $(ulimit -Sn) < 8192 )); then ulimit -Sn 8192; fi
mkdir -p unified/runs/v1-scale
python -B -u -m p3_v1.scale "$@" 2>&1 | tee -a unified/runs/v1-scale/launch.log
