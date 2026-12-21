#!/usr/bin/env bash
# Build with docker build -t pst:4k-gpu build-source/gpu
set -euo pipefail
libs=${NVIDIA_LIB_DIR:-/usr/lib/x86_64-linux-gnu}
args=(--gpus all --mount "type=bind,src=$(realpath "${CUDA_HOME:-/usr/local/cuda}"),dst=/usr/local/cuda,readonly")
for lib in "$libs"/libcudnn*.so.9 "$libs"/libnccl.so.2; do
    args+=(--mount "type=bind,src=$(realpath "$lib"),dst=/opt/nvidia/${lib##*/},readonly")
done
id=$(docker create "${args[@]}" pst:4k-gpu "$@")
trap 'docker rm "$id" >/dev/null' EXIT
docker start "$id" >/dev/null
status=$(docker wait "$id")
docker logs "$id"
exit "$status"
