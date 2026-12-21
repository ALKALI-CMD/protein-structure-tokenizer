# Train PST GPT on 4K DF1 tokens

Use the project root as the working directory. The tokenizer is frozen. GPT starts
from random weights using the released 20-layer 4K DF1 configuration and the
LayerNorm and sequential residual blocks used in `scripts/gpt_generation.py`.

[Appendix A.4.1](https://arxiv.org/pdf/2405.15840) specifies 514 slots per chain,
128 chains per batch, 10% embedding, attention and residual dropout, and AdamW
with betas (0.95, 0.9) and weight decay 0.1. We warm up linearly from zero to
5e-5 over 1,000 updates and assume a constant rate afterward. Choose the total
number of updates explicitly. The objective predicts the next code or EOS.
The loss denominator counts all non-PAD targets across devices and microbatches.

## Environment and data

Use the existing `pst:4k-gpu` Docker image on a compatible Linux host with CUDA 12,
cuDNN 9 and NCCL. The runtime helper exports Python into project storage for VE.
Use a fresh shell or a subshell to isolate the environment changes.

```bash
source generation_training/runtime.sh
cp -L /usr/lib/x86_64-linux-gnu/libcudnn*.so.9 /usr/lib/x86_64-linux-gnu/libnccl.so.2 "$PYTHONHOME/lib/"
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 python -m unittest discover -s generation_training
data=ckpt/gpt_check/pdb
python -m generation_training.prepare /data/pdb.jsonl /data/grouped_split/mmseqs30_cluster.tsv "$data"
python -m generation_training.encode "$data"
```

Each JSON line contains seq, ordered chain_length and coords arrays for N, CA, C
and O. Supply chains.fasta with tr_ identifiers beside the cluster TSV. Only
chains with 50–512 usable residues enter the cache. We remove clusters with an
exact 30-residue CASP14 match, shuffle clusters with seed 42, and split 90/2/8%.
The backbone-only graph uses the four available atoms for neighbor selection.
This local split has 54,144,737 training codes across 249,892 chains. The paper
reports 70M codes. The exact original split is unavailable here.

## Single host

```bash
python -u -m generation_training.train "$data/train_codes.npy" ckpt/gpt_4k_df_1 \
  --valid "$data/val_codes.npy" --steps 100 --batch 128 --micro 4 --interval 50
```

Alternatively pass folders of unpadded *_tokens.npy files from scripts.tokenize_pdb.
A global batch must divide evenly across local GPUs and microbatches. Batches
sample chains uniformly, with replacement for datasets smaller than a batch.
Resume a trusted state.pkl with --resume, the same inputs and device count, and
a larger total --steps. Final params.joblib is a plain pickle readable by
joblib.load for generation. Use a separate output directory for each run.

## VE

Use the host Python and configured ve CLI. Select a previous CUDA 12 job with
the intended queue and shared filesystem. Only the queue, project, image,
framework and Vepfs mounts are reused. The runner requests one two-GPU worker.
The default limit is 3,600 seconds. The log is next to the output directory.

```bash
python -m generation_training.submit "$REFERENCE_JOB_ID"
python -m generation_training.submit "$REFERENCE_JOB_ID" --submit
```

The first command validates the request. The second starts a 100-update check.
Use --resume --steps N --seconds S to continue after a completed check.
