#!/bin/bash
# Serve an exported Inkling-2-Small EXL3 TP3 core with NVIDIA Hyperflare.
# usage: FLARE=/path/to/flare ./hyperflare_serve.sh
# env:   PACKAGE=inkling2-small-exl3   exported core name or path
#        GPUS=0,1,2
#        PORT=8300
#        HOST=0.0.0.0
#        PREFIX_CACHE=12G
#        MEMORY_LIMIT=-2G              reserve 2 GiB VRAM per GPU for the OS (empty to use full VRAM)
#        SERVED_MODEL=Inkling-2-Small
set -euo pipefail
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH

FLARE=${FLARE:-flare}
PACKAGE=${PACKAGE:-inkling2-small-exl3}
GPUS=${GPUS:-0,1,2}
PORT=${PORT:-8300}
HOST=${HOST:-0.0.0.0}
SERVED_MODEL=${SERVED_MODEL:-Inkling-2-Small}
PREFIX_CACHE=${PREFIX_CACHE:-12G}
MEMORY_LIMIT=${MEMORY_LIMIT:--2G}

EXTRA=()
[ -n "$MEMORY_LIMIT" ] && EXTRA+=(--memory-limit "$MEMORY_LIMIT")

exec "$FLARE" run "$PACKAGE" \
  --gpus "$GPUS" --port "$PORT" --host "$HOST" \
  --served-model-name "$SERVED_MODEL" \
  --prefix-cache-memory "$PREFIX_CACHE" \
  "${EXTRA[@]}" "$@"
