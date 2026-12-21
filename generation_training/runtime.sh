#!/usr/bin/env bash
# Source from the project root. Export the Python installation once per image.
set -eu
export PYTHONHOME="${PST_RUNTIME:-$PWD/ckpt/gpt_check/runtime}"
if [[ ! -x "$PYTHONHOME/bin/python" ]]; then
    mkdir -p "$(dirname "$PYTHONHOME")"
    container=$(docker create pst:4k-gpu)
    docker cp "$container:/usr/local" "$PYTHONHOME"
    docker rm "$container" >/dev/null
fi
export PATH="$PYTHONHOME/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$PYTHONHOME/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
