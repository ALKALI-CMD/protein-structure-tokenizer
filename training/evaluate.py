"""Fixed validation subsample and the bundled CASP14 C-alpha benchmark."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import jax
import numpy as np


def write_ca(path, xyz):
    with path.open("w") as f:
        for i, (x, y, z) in enumerate(xyz, 1):
            f.write(f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
        f.write("TER\nEND\n")


def compare(ref, pred, path):
    from scipy.spatial.transform import Rotation
    ref = ref - ref.mean(0)
    pred = pred - pred.mean(0)
    rotation, _ = Rotation.align_vectors(ref, pred)
    aligned = rotation.apply(pred)
    write_ca(path.with_suffix(".ref.pdb"), ref)
    write_ca(path.with_suffix(".pred.pdb"), aligned)
    result = dict(name=path.name, rmsd=float(np.sqrt(((ref-aligned)**2).sum(-1).mean())))
    if shutil.which("TMscore"):
        output = subprocess.check_output(
            ["TMscore", str(path.with_suffix(".pred.pdb")), str(path.with_suffix(".ref.pdb"))],
            text=True, timeout=30)
        result["tm"] = float(re.search(r"TM-score\s+=\s*([0-9.]+)", output)[1])
    return result


def casp():
    from Bio.PDB import PDBParser
    for file in sorted(Path("casp14_pdbs").glob("*.pdb")):
        structure = PDBParser(QUIET=True).get_structure(file.stem, file)
        atoms = ("N", "CA", "C", "O")
        xyz = [[r[a].coord for a in atoms] for r in structure[0].get_residues()
               if all(a in r for a in atoms)]
        assert 50 <= len(xyz) <= 512
        yield file.stem, np.array(xyz, np.float32)


def evaluate(chains, validate, params, key, count, micro, step, out):
    width = count*micro

    def predict(x, n):
        return jax.device_get(validate(params, key, x.reshape(count,micro,512,4,3),
                                       n.reshape(count,micro)))

    rng = np.random.default_rng(0)
    rows = rng.permutation(chains.val)[:max(width, 128//width*width)]
    scores = []
    for group in np.split(rows, len(rows)//width):
        loss, final, _ = predict(*chains.pack(group, rng))
        scores.append([loss.mean(), final.mean()])
    print(json.dumps(dict(step=step, val_loss=float(np.mean(scores, 0)[0]),
                          val_final=float(np.mean(scores, 0)[1]))), flush=True)
    if step % 5000:
        return
    folder = out/f"casp14-{step}"
    folder.mkdir(exist_ok=True)
    targets = list(casp())
    results = []
    for start in range(0, len(targets), width):
        batch = targets[start:start+width]
        x = np.zeros((width,512,4,3), np.float32)
        n = np.empty(width, np.int32)
        for i in range(width):
            _, coords = batch[i % len(batch)]
            x[i, :len(coords)] = coords
            n[i] = len(coords)
        _, _, ca = predict(x, n)
        for (name, coords), pred in zip(batch, ca.reshape(width,512,3)):
            results.append(compare(coords[:, 1], pred[:len(coords)], folder/name))
    (folder/"scores.json").write_text(json.dumps(results, indent=2))
    means = {k:float(np.mean([r[k] for r in results])) for k in results[0] if k != "name"}
    print(json.dumps(dict(step=step, casp14=means)), flush=True)
