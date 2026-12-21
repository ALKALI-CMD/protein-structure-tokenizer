"""Cache single-chain N, CA, C, O coordinates with cluster-disjoint splits."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def parse(item):
    i, line = item
    record = json.loads(line)
    coords = np.stack([record["coords"][k] for k in ("N", "CA", "C", "O")], 1).astype(
        "f"
    )
    assert len(coords) == sum(record["chain_length"].values()) == len(record["seq"])
    n, ca, c, o = coords.transpose(1, 0, 2)
    good = np.isfinite(coords).all((1, 2))
    good &= np.linalg.norm(np.cross(n - ca, c - ca), axis=1) > 0.01
    chains = []
    start = 0
    for j, size in enumerate(record["chain_length"].values()):
        end = start + size
        xyz = coords[start:end][good[start:end]]
        if 50 <= len(xyz) <= 512:
            chains.append((f"tr_{i}__c{j}", record["seq"][start:end], xyz))
        start = end
    return chains


def prepare(source, clusters, out, workers):
    from Bio.SeqUtils import seq1

    # Exclude clusters containing a 30-residue exact CASP14 sequence match.
    kmers = set()
    for path in Path("casp14_pdbs").glob("*.pdb"):
        seq = seq1(
            "".join(
                line[17:20]
                for line in path.open()
                if line.startswith("ATOM") and line[12:16].strip() == "CA"
            )
        )
        kmers.update(seq[i : i + 30] for i in range(len(seq) - 29))
    assert kmers
    mapping = {}
    with clusters.open() as f:
        for line in f:
            rep, member = line.split()
            mapping[member] = rep

    from Bio.SeqIO.FastaIO import SimpleFastaParser

    with (clusters.parent / "chains.fasta").open() as fasta:
        by_sequence = {
            seq: mapping[key]
            for key, seq in SimpleFastaParser(fasta)
            if key.startswith("tr_")
        }

    out.mkdir(parents=True, exist_ok=True)
    excluded, rows = set(), []
    with (
        source.open("rb") as f,
        (out / "xyz.bin").open("wb") as dest,
        Pool(workers) as pool,
    ):
        for chains in pool.imap(parse, enumerate(f), chunksize=32):
            for key, seq, xyz in chains:
                rep = by_sequence[seq]
                if any(seq[i : i + 30] in kmers for i in range(len(seq) - 29)):
                    excluded.add(rep)
                rows.append((dest.tell() // 48, len(xyz), rep))
                dest.write(xyz.tobytes())
    ids = sorted({r for _, _, r in rows} - excluded)
    np.random.default_rng(42).shuffle(ids)
    splits = {
        r: "train"
        if i < int(0.9 * len(ids))
        else "val"
        if i < int(0.92 * len(ids))
        else "test"
        for i, r in enumerate(ids)
    }
    indices = {r: i for i, r in enumerate(ids)}
    print("Excluded clusters", len(excluded))
    for split in ("train", "val", "test"):
        arr = np.array(
            [
                (pos, size, indices[r])
                for pos, size, r in rows
                if splits.get(r) == split
            ],
            dtype=np.int64,
        )
        np.save(out / f"{split}.npy", arr)
        print(split, "chains", len(arr), "clusters", len(np.unique(arr[:, 2])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("clusters", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    prepare(**vars(parser.parse_args()))
