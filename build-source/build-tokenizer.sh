#!/bin/bash
# Build the CPU tokenizer image from the repository root.
set -euo pipefail
cd "$(dirname "$0")/.."
base=https://huggingface.co/InstaDeepAI/protein-structure-tokenizer/resolve/e603141410dc1b0368bd15be02f7964a837fb8b2/4k_df_1
mkdir -p ckpt/4k_df_1
for name in params.npz state_variables.npy; do
    target=ckpt/4k_df_1/$name
    if [[ ! -f $target ]]; then
        curl --fail --location --retry 3 "$base/$name" -o "$target.part"
        mv "$target.part" "$target"
    fi
done
tar --exclude=__pycache__ -cf - build-source/requirements.txt build-source/tokenizer.Dockerfile \
    structure_tokenizer scripts config casp14_pdbs ckpt/4k_df_1/{params.npz,state_variables.npy} | \
    docker build -t pst:4k-cpu -f build-source/tokenizer.Dockerfile "$@" -
docker run --rm --network none pst:4k-cpu
