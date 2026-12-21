"""Encode cached PDB backbones with frozen 4K DF1 weights."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from scripts.inference_runner import InferenceRunner
from structure_tokenizer.types import ProteinGraph
from structure_tokenizer.utils.utils import load_config


def backbone_graph(xyz, length):
    # Frame columns in make_transform_from_reference are u, v, n.
    def normalize(x):
        return x * jax.lax.rsqrt(jnp.sum(x * x, -1, keepdims=True) + 1e-10)

    n, ca, c, _ = xyz.transpose(1, 0, 2)
    u = normalize(c - ca)
    normal = normalize(jnp.cross(u, n - ca))
    v = jnp.cross(normal, u)
    basis = jnp.stack([normal, u, v], axis=1)
    ids = jnp.arange(len(xyz))
    mask = ids < length
    centers = xyz.mean(1)
    d2 = jnp.sum((centers[:, None] - centers[None]) ** 2, -1)
    # As in compute_nearest_neighbors_graph, include self only for length 50.
    valid = mask[None] & ((length == 50) | (ids[:, None] != ids[None]))
    _, src = jax.lax.top_k(jnp.where(valid, -d2, -jnp.inf), 50)
    src = jnp.where(mask[:, None], src, ids[:, None]).reshape(-1)
    dst = jnp.repeat(ids, 50)
    radial = jnp.exp(-d2[dst, src, None] / (1.5 ** jnp.arange(15)))
    vectors = jnp.concatenate([(ca[src] - ca[dst])[:, None], basis[src]], axis=1)
    orient = jnp.einsum("eij,ekj->eki", basis[dst], vectors).reshape(-1, 12)
    edge = jnp.concatenate([radial, orient], axis=-1) * mask[dst, None]
    size = length[None]
    graph = ProteinGraph(
        size, size * 50, mask[:, None], ca, ca, edge, mask[:, None], src, dst
    )
    return graph


def encode(folder, batch):
    cfg = load_config(
        "vq3d_inference",
        "encode",
        ["model=gnn/ablation_4k_df_1.yaml", "data=ablation_df_1.yaml"],
        "../../config/structure_tokenizer",
    )
    devices = jax.local_devices()
    params = InferenceRunner.load_params("ckpt/4k_df_1", devices)
    tokenize = InferenceRunner.prepare_tokenize_fn(cfg, devices)
    keys = jax.random.split(jax.random.PRNGKey(42), len(devices))
    graphs = jax.pmap(jax.vmap(backbone_graph))
    xyz = np.fromfile(folder / "xyz.bin", np.float32).reshape(-1, 4, 3)
    width = batch * len(devices)
    for split in ("val", "train"):
        rows = np.load(folder / f"{split}.npy")
        result = np.full((len(rows), 512), -1, np.int16)
        for start in range(0, len(rows), width):
            chunk = rows[start : start + width]
            lengths = np.full(width, 50, np.int32)
            coords = np.zeros((width, 512, 4, 3), np.float32)
            for i, (offset, length, _) in enumerate(chunk):
                coords[i, :length] = xyz[offset : offset + length]
                lengths[i] = length
            graph = graphs(
                coords.reshape(-1, batch, 512, 4, 3), lengths.reshape(-1, batch)
            )
            codes = np.asarray(tokenize(params, keys, graph)["tokens"]).reshape(
                width, 512
            )
            for i, (_, length, _) in enumerate(chunk):
                result[start + i, :length] = codes[i, :length]
            if start % (100 * width) == 0:
                print(split, start, len(rows), flush=True)
        np.save(folder / f"{split}_codes.npy", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    encode(**vars(parser.parse_args()))
