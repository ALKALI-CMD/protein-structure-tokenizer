"""Train the released PST 4K DF1 decoder on scripts.tokenize_pdb output."""

import argparse
from functools import partial
from pathlib import Path
import pickle
import time

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

from scripts.lm.gpt_model import GptConfig, build_gpt_fn

CONFIG = Path(__file__).resolve().parents[1] / "config/lm/model/gpt_4k_df_1.yaml"
MODEL = yaml.safe_load(CONFIG.read_text())["gpt_model"]
PAD = MODEL["pad_token_id"]


def dataset(folder):
    if folder.is_file():
        codes = np.load(folder, allow_pickle=False)
        if (
            codes.ndim != 2
            or codes.shape[1] != MODEL["block_size"] - 2
            or codes.dtype.kind != "i"
            or not len(codes)
            or codes.min() < -1
            or codes.max() >= MODEL["bos_token_id"]
            or (codes[:, 0] < 0).any()
            or ((codes[:, :-1] < 0) & (codes[:, 1:] >= 0)).any()
        ):
            raise ValueError(f"Invalid compact token matrix in {folder}")
        rows = np.full((len(codes), MODEL["block_size"]), PAD, dtype=np.int32)
        rows[:, 0] = MODEL["bos_token_id"]
        rows[:, 1:-1] = np.where(codes < 0, PAD, codes)
        rows[np.arange(len(rows)), (codes >= 0).sum(1) + 1] = MODEL["eos_token_id"]
        return rows
    paths = sorted(folder.glob("*_tokens.npy"))
    if not paths:
        raise ValueError(f"No *_tokens.npy files in {folder}")
    rows = np.full((len(paths), MODEL["block_size"]), PAD, dtype=np.int32)
    for row, path in zip(rows, paths):
        x = np.load(path, allow_pickle=False)
        if x.ndim == 2 and x.shape[0] == 1:
            x = x[0]
        if (
            x.ndim != 1
            or not 1 <= x.size <= len(row) - 2
            or x.dtype.kind not in "iu"
            or x.min() < 0
            or x.max() >= MODEL["bos_token_id"]
        ):
            raise ValueError(f"Expected 1..512 integer DF1 codes in [0,4095] in {path}")
        row[0] = MODEL["bos_token_id"]
        row[1 : 1 + x.size] = x
        row[1 + x.size] = MODEL["eos_token_id"]
    return rows


def decoder(training):
    config = GptConfig(
        **{k: v for k, v in MODEL.items() if k in GptConfig.__dataclass_fields__},
        max_position_embeddings=MODEL["block_size"],
        norm_type="layer_norm",
        parallel_attention_ff=False,
        dropout_rate=MODEL["dropout"] if training else 0.0,
    )
    return hk.transform(build_gpt_fn(config))


def objective(model, params, key, batch):
    logits = model.apply(params, key, batch[:, :-1])["logits"]
    targets = batch[:, 1:]
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, targets)
    return jnp.where(targets != PAD, losses, 0.0).sum()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        pickle.dump(jax.device_get(value), stream, protocol=5)
    tmp.replace(path)


def train(args):
    devices = jax.local_devices()
    size = len(devices)
    if args.batch % (args.micro * size):
        raise ValueError("Global batch must be divisible by devices * micro")
    rows = dataset(args.tokens)
    valid = dataset(args.valid) if args.valid else None
    model = decoder(True)
    inference = decoder(False)
    schedule = optax.linear_schedule(0.0, 5e-5, 1000)
    optimizer = optax.adamw(
        lambda n: schedule(n + 1), b1=0.95, b2=0.9, weight_decay=0.1
    )
    rng = np.random.default_rng(args.seed)
    key = jax.random.PRNGKey(args.seed)
    checkpoint = args.output / "state.pkl"
    args.output.mkdir(parents=True, exist_ok=True)
    start = 0
    if args.resume:
        with checkpoint.open("rb") as stream:
            start, params, state, key, rng.bit_generator.state = pickle.load(stream)
        params, state = jax.device_put((params, state))
    else:
        if checkpoint.exists():
            raise FileExistsError("Use --resume or a fresh output directory")
        key, init_key = jax.random.split(key)
        params = model.init(init_key, rows[:1, :-1])
        state = optimizer.init(params)
    print(
        jax.devices(),
        len(rows),
        "examples",
        sum(x.size for x in jax.tree_util.tree_leaves(params)),
        "parameters",
    )

    params, state = jax.device_put_replicated((params, state), devices)

    def first(tree):
        return jax.tree_util.tree_map(lambda x: x[0], tree)

    @partial(jax.pmap, axis_name="data", donate_argnums=(0, 1))
    def step(params, state, key, batch):
        count = jax.lax.psum((batch[:, 1:] != PAD).sum(), "data")

        def loss(p):
            def micro(k, x):
                k, subkey = jax.random.split(k)
                return k, objective(model, p, subkey, x)

            chunks = batch.reshape(-1, args.micro, batch.shape[1])
            _, sums = jax.lax.scan(jax.checkpoint(micro), key, chunks)
            return sums.sum() / count

        value, grads = jax.value_and_grad(loss)(params)
        value, grads = jax.lax.psum((value, grads), "data")
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, value

    @jax.pmap
    def evaluate(params, batch):
        return objective(inference, params, None, batch)

    def validation_loss():
        width = args.micro * size
        padded = np.pad(valid, ((0, -len(valid) % width), (0, 0)), constant_values=PAD)
        total = 0.0
        for batch in padded.reshape(-1, size, args.micro, valid.shape[1]):
            total += float(evaluate(params, batch).sum())
        return total / (valid[:, 1:] != PAD).sum()

    if start >= args.steps:
        raise ValueError("--steps must exceed the restored step")

    for n in range(start + 1, args.steps + 1):
        tick = time.monotonic()
        batch = rows[rng.choice(len(rows), args.batch, replace=len(rows) < args.batch)]
        key, subkey = jax.random.split(key)
        params, state, losses = step(
            params,
            state,
            jax.random.split(subkey, size),
            batch.reshape(size, -1, rows.shape[1]),
        )
        loss = losses[0]
        if not np.isfinite(float(loss)):
            raise FloatingPointError(f"Nonfinite training loss at step {n}")
        print(
            f"step={n} loss={float(loss):.6f} lr={float(schedule(n)):.3g} seconds={time.monotonic() - tick:.2f}",
            flush=True,
        )
        if n % args.interval == 0 or n == args.steps:
            save(
                checkpoint,
                (n, first(params), first(state), key, rng.bit_generator.state),
            )
            if valid is not None:
                print(f"validation_loss={validation_loss():.6f}", flush=True)
    save(args.output / "params.joblib", first(params))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--valid", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (
        min(args.steps, args.interval, args.batch, args.micro) <= 0
        or args.batch % args.micro
    ):
        parser.error("Use positive counts and a batch divisible by micro")
    train(args)
