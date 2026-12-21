"""4K DF1 from random initialization. Run with python -m training.train."""
import argparse
import json
import math
import os
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from training.data import Chains
from training.objective import build


def log(**metrics):
    print(json.dumps(metrics, allow_nan=False), flush=True)


def save(path, state):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(state, f, protocol=5)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load(path, config):
    with path.open("rb") as f:
        state = pickle.load(f)
    if state["config"] != config:
        raise ValueError("Resume configuration mismatch")
    return state


def run(data, out, micro, seed, warmup, batch, epochs, resume):
    out.mkdir(exist_ok=True, parents=True)
    latest = out/"latest.pkl"
    if latest.exists() and not resume:
        raise FileExistsError("Use --resume or select a new output directory")
    devices = jax.local_devices(backend="gpu")
    count = len(devices)
    width = count * micro
    if batch % width:
        raise ValueError("Batch must be divisible by devices * micro")
    accum = batch // width
    chains = Chains(data)
    steps = math.ceil(epochs * len(chains.rows) / batch)
    cfg = dict(seed=seed, warmup=warmup, batch=batch, dataset=str(data.resolve()),
               examples=len(chains.rows), model="4k_df1")
    log(**cfg, gpus=count, micro=micro, accum=accum, steps=steps)
    model = build()
    schedule = optax.linear_schedule(1e-6, 1e-3, warmup)
    optimizer = optax.adamw(schedule, b1=.9, b2=.95, weight_decay=.1)

    def mapped(fn):
        return jax.pmap(fn, axis_name="p", devices=devices)

    @mapped
    def backward(params, key, xyz, lengths, sums):
        (loss, (final, tokens, _)), grad = jax.value_and_grad(
            model.apply, has_aux=True)(params, key, xyz, lengths)
        sums = jax.tree.map(jnp.add, sums, grad)
        return sums, loss, final, tokens

    @mapped
    def update(params, opt, sums):
        grad = jax.lax.pmean(jax.tree.map(lambda g: g/accum, sums), "p")
        updates, opt = optimizer.update(grad, opt, params)
        return optax.apply_updates(params, updates), opt, optax.global_norm(grad)

    @mapped
    def validate(params, key, xyz, lengths):
        loss, (final, _, ca) = model.apply(params, key, xyz, lengths, False)
        return loss, final, ca

    def replicate(x):
        return jax.device_put_replicated(x, devices)

    def restore():
        state = load(latest, cfg)
        return state["step"], replicate(state["params"]), replicate(state["opt"])

    key = jax.random.PRNGKey(seed)
    if resume:
        start, params, opt = restore()
    else:
        x, n = chains.sample(seed, 0, width)
        params = mapped(model.init)(replicate(key), x.reshape(count,micro,512,4,3),
                                    n.reshape(count,micro))
        # The input to down_proj has unit L2 norm. Compensate for fan-in
        # scaling on random initialization so FSQ sees order-one logits.
        proj, = [v for k, v in params.items() if k.endswith("/down_proj")]
        proj["w"] = proj["w"] * math.sqrt(proj["w"].shape[-2])
        opt = mapped(optimizer.init)(params)
        start = 0
    jax.block_until_ready(params)
    log(start=start, parameters=sum(x.size//count for x in jax.tree.leaves(params)))
    zeros = jax.tree.map(jnp.zeros_like, params)
    for step in range(start+1, steps+1):
        begin = time.monotonic()
        x, n = chains.sample(seed, step, batch)
        keys = jax.random.split(jax.random.fold_in(key, step), (accum, count))
        sums = zeros
        metrics = []
        for i in range(accum):
            sl = slice(i*width, (i+1)*width)
            sums, loss, final, codes = backward(
                params, keys[i], x[sl].reshape(count,micro,512,4,3),
                n[sl].reshape(count,micro), sums)
            metrics.append((loss, final, codes))
            if step == start+1 and i in (0, 9, 99):
                jax.block_until_ready(sums)
                log(microbatch=i+1, loss=float(loss.mean()), seconds=time.monotonic()-begin)
        params, opt, norm = update(params, opt, sums)
        norm = float(norm[0])
        if not np.isfinite(norm) or norm == 0:
            raise FloatingPointError(f"step {step} invalid grad norm {norm}")
        losses, finals, codes = map(np.asarray, zip(*jax.device_get(metrics)))
        tokens = codes.reshape(batch, 512)[np.arange(512) < n[:, None]]
        hist = np.bincount(tokens.astype(int), minlength=4096)
        if not np.isfinite(losses).all() or len(hist) != 4096 or np.count_nonzero(hist) < 2:
            raise FloatingPointError(f"step {step} invalid loss or collapsed quantizer")
        p = hist[hist>0] / len(tokens)
        log(step=step, loss=float(losses.mean()), final=float(finals.mean()), grad=norm,
            lr=float(schedule(step-1)), codes=len(p), entropy=float(-p@np.log2(p)),
            seconds=round(time.monotonic()-begin, 3))

        if step in (1, 10, 200, steps) or step % 100 == 0:
            flat_params, flat_opt = jax.device_get(jax.tree.map(lambda t: t[0], (params, opt)))
            state = dict(config=cfg, step=step, params=flat_params, opt=flat_opt)
            save(latest, state)
            if step == 1:
                _, params, opt = restore()
                log(restored=step)
            if step % 1000 == 0 or step == steps:
                save(out/f"step-{step}.pkl", state)
                from training.evaluate import evaluate
                evaluate(chains, validate, params, replicate(key), count, micro, step, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    run(**vars(parser.parse_args()))
