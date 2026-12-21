#!/usr/bin/env bash
# Single-node VE job. Run from the repository root on shared storage.
set -euo pipefail
source generation_training/runtime.sh
export JAX_PLATFORMS=cuda,cpu
python -c 'import jax; print(jax.devices()); assert jax.local_device_count("gpu") >= 2'
exec python -u -m generation_training.train "$@"
