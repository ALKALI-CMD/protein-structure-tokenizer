"""Deterministic cluster-balanced chain sampling for each optimizer step."""
import numpy as np


class Chains:
    def __init__(self, folder):
        self.xyz = np.fromfile(folder / "xyz.bin", np.float32).reshape(-1, 4, 3)
        train = np.load(folder / "train.npy")
        self.val = np.load(folder / "val.npy")
        self.rows = train[train[:, 2].argsort()]
        _, self.start, self.size = np.unique(
            self.rows[:, 2], return_index=True, return_counts=True)

    def sample(self, seed, step, batch):
        rng = np.random.default_rng([seed, step])
        clusters = rng.integers(len(self.size), size=batch)
        indices = self.start[clusters] + rng.integers(self.size[clusters])
        return self.pack(self.rows[indices], rng)

    def pack(self, rows, rng):
        xyz = np.zeros((len(rows), 512, 4, 3), np.float32)
        lengths = np.minimum(rows[:, 1], 512).astype(np.int32)
        offsets = rows[:, 0] + rng.integers(rows[:, 1] - lengths + 1)
        for i, (offset, size) in enumerate(zip(offsets, lengths)):
            xyz[i, :size] = self.xyz[offset:offset+size]
        return xyz, lengths
