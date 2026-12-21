"""Run with XLA_FLAGS=--xla_force_host_platform_device_count=2 JAX_PLATFORMS=cpu."""

from argparse import Namespace
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import jax
import numpy as np
import jax.numpy as jnp

from generation_training.train import MODEL, dataset, train, objective, decoder


class TrainingTest(unittest.TestCase):
    def test_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            codes = np.full((1, 512), -1, np.int16)
            codes[0, :2] = [0, 4095]
            np.save(folder / "matrix.npy", codes)
            np.save(folder / "a_tokens.npy", codes[:, :2])
            row = dataset(folder)
            np.testing.assert_array_equal(row[0, :5], [4096, 0, 4095, 4097, 4098])
            np.testing.assert_array_equal(row, dataset(folder / "matrix.npy"))
            np.save(folder / "a_tokens.npy", [4096])
            with self.assertRaises(ValueError):
                dataset(folder)

    @patch.dict(
        MODEL, embed_dim=16, ffn_embed_dim=32, num_heads=2, num_layers=1, block_size=8
    )
    def test_padding_and_causality(self):
        model = decoder(False)
        batch = jnp.array([[4096, 12, 0, 4097, 4098, 4098]])
        params = model.init(jax.random.PRNGKey(0), batch)
        unpadded = objective(model, params, None, batch[:, :4])
        padded = objective(model, params, None, batch)
        np.testing.assert_allclose(padded, unpadded, rtol=1e-6)
        logits = model.apply(params, None, batch)["logits"]
        changed = model.apply(params, None, batch.at[0, 2].set(4095))["logits"]
        np.testing.assert_array_equal(logits[:, :2], changed[:, :2])

    @patch.dict(
        MODEL, embed_dim=16, ffn_embed_dim=32, num_heads=2, num_layers=1, block_size=8
    )
    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i in range(4):
                np.save(folder / f"{i}_tokens.npy", np.arange(i + 2))
            args = Namespace(
                tokens=folder,
                valid=folder,
                output=folder / "split",
                micro=1,
                batch=4,
                steps=1,
                interval=2,
                seed=42,
                resume=False,
            )
            train(args)
            args.steps = 2
            args.resume = True
            train(args)
            args.resume = False
            args.output = folder / "full"
            train(args)

            def read(name):
                with (folder / name / "params.joblib").open("rb") as f:
                    return jax.tree_util.tree_leaves(pickle.load(f))

            for a, b in zip(read("split"), read("full")):
                np.testing.assert_array_equal(a, b)
