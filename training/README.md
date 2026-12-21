# Training the 4K DF1 tokenizer

Run commands from the repository root. Keep the virtual environment, cached
data, checkpoints, logs and scratch scripts inside the ignored
`training/local/` directory. Leave the parent workspace untouched. Use
Python 3.11. The pinned JAX plugin
expects CUDA 12, cuDNN 9 and NCCL on the library path. Set
`OPENBLAS_NUM_THREADS=1` and put the TMscore executable on PATH for CASP14.

```bash
python3.11 -m venv training/local/pst-env
source training/local/pst-env/bin/activate
python -m pip install -r training/requirements.txt
export JAX_COMPILATION_CACHE_DIR="$PWD/training/local/pst-run/compile-cache"
python -m training.prepare /data/pdb.jsonl /data/grouped_split/mmseqs30_cluster.tsv training/local/pst-run/data
python -m training.train training/local/pst-run/data training/local/pst-run/main --micro 4
# Resume only from a trusted local checkpoint
python -m training.train training/local/pst-run/data training/local/pst-run/main --micro 4 --resume
```

Each JSON line supplies seq, chain_length (ordered chain sizes) and coords
(N, CA, C, O arrays). Supply chains.fasta beside the MMseqs2 TSV, with
tr_ identifiers matching the TSV members. Sequence lookup accommodates
zero-length chains. The split excludes clusters with exact 30-residue matches
to the bundled CASP14 targets. This filter cannot exclude all homologs.
Keep each cache in a separate directory and do not regenerate it during training.

Use one host. The default global batch of 1024 is divided among all visible
GPUs, with gradient accumulation. Set CUDA_VISIBLE_DEVICES before launch to
restrict devices. Each step draws clusters uniformly, then one chain uniformly
per draw. Crops, sampling and model keys derive from the seed and update
number. One epoch counts as the number of eligible training chains sampled
with replacement.

## Choices for the missing training recipe

* Use the released eight structure iterations. Initialize randomly without
  reading inference weights. Scale the initial down_proj matrix by sqrt(128)
  to compensate for the unit-length inputs and fan-in variance scaling.
* Neighbors use the centroid of the four available backbone atoms. Relative
  offsets use CA. Compute hk.Linear in BF16 with FP32 output. Keep geometry
  and gradient accumulation in FP32.
* Average clamped CA FAPE on the seven intermediate iterations and final
  backbone FAPE (N, CA, C, O points in residue backbone frames) with equal
  weights. Clamp and normalize at 10 angstroms.
* AdamW uses betas 0.9 and 0.95, weight decay 0.1 and a linear warmup from
  1e-6 to 1e-3 over 1000 updates, then a constant rate.

Each update logs batch loss, final FAPE, gradient norm, number of occupied
codes, token entropy in bits and elapsed seconds. Early checkpoints at
updates 1 and 10 supplement latest.pkl every 100 updates. Training restores
the first checkpoint immediately. At every 1000 updates it also archives
a checkpoint and evaluates a fixed validation subset. Every 5000 updates
it outputs aligned CA structures and scores for the 31 CASP14 targets.
The CASP14 metrics use common residue order, Kabsch RMSD and optional TMscore.

To check early training, append stdout and stderr to `training/local/pst-run/train.log` and run
`python -m training.progress training/local/pst-run/train.log --steps 200 --timeout 21600`.
This reports the first and last 20-update loss averages, gradient norm peak,
code usage, restore status and median time per update excluding compilation.
It does not interrupt the training process.
