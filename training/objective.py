"""GPU graph construction and backbone supervision for the released 4K DF1 model."""
import haiku as hk
import jax
import jax.numpy as jnp
import jmp

from structure_tokenizer.model import all_atom, quat_affine, r3
from structure_tokenizer.model.model import Vq3D
from structure_tokenizer.types import ProteinGraph, BatchDataVQ3D
from structure_tokenizer.utils.utils import load_config


def graph_and_basis(xyz, length):
    # Frame columns in make_transform_from_reference are u, v, n.
    def normalize(x):
        return x * jax.lax.rsqrt(jnp.sum(x*x, -1, keepdims=True) + 1e-10)

    n, ca, c, _ = xyz.transpose(1, 0, 2)
    u = normalize(c - ca)
    normal = normalize(jnp.cross(u, n - ca))
    v = jnp.cross(normal, u)
    basis = jnp.stack([normal, u, v], axis=1)
    ids = jnp.arange(len(xyz))
    mask = ids < length
    centers = xyz.mean(1)
    d2 = jnp.sum((centers[:, None] - centers[None])**2, -1)
    # As in compute_nearest_neighbors_graph, include self only for length 50.
    valid = mask[None] & ((length == 50) | (ids[:, None] != ids[None]))
    _, src = jax.lax.top_k(jnp.where(valid, -d2, -jnp.inf), 50)
    src = jnp.where(mask[:, None], src, ids[:, None]).reshape(-1)
    dst = jnp.repeat(ids, 50)
    radial = jnp.exp(-d2[dst, src, None] / (1.5**jnp.arange(15)))
    vectors = jnp.concatenate([(ca[src]-ca[dst])[:, None], basis[src]], axis=1)
    orient = jnp.einsum("eij,ekj->eki", basis[dst], vectors).reshape(-1, 12)
    edge = jnp.concatenate([radial, orient], axis=-1) * mask[dst, None]
    size = length[None]
    graph = ProteinGraph(size, size*50, mask[:, None], ca, ca, edge,
                         mask[:, None], src, dst)
    return graph, basis


def losses(pred, xyz, basis, valid):
    mask = valid.astype(jnp.float32)
    ca = xyz[:, 1]
    rotation = basis[:, [1, 2, 0]].transpose(0, 2, 1)
    target = r3.rigids_from_tensor_flat12(
        jnp.concatenate([rotation.reshape(-1, 9), ca], axis=1))
    trajectory = r3.rigids_from_quataffine(
        quat_affine.QuatAffine.from_tensor(pred["traj"]))

    def fape(frame, pos, ref, weights):
        return all_atom.frame_aligned_point_error(
            frame, target, mask, pos, ref, weights,
            length_scale=10., l1_clamp_distance=10.)

    intermediate = jax.vmap(lambda f: fape(f, f.trans, target.trans, mask))(
        jax.tree.map(lambda x: x[:-1], trajectory))
    final = fape(jax.tree.map(lambda x: x[-1], trajectory),
                 r3.vecs_from_tensor(pred["final_atom_positions"][:, [0, 1, 2, 4]].reshape(-1, 3)),
                 r3.vecs_from_tensor(xyz.reshape(-1, 3)), jnp.repeat(mask, 4))
    return intermediate.mean(), final


def build():
    cfg = load_config("vq3d_inference", "train",
                      ["model=gnn/ablation_4k_df_1.yaml", "data=ablation_df_1.yaml"],
                      "../../config/structure_tokenizer")
    # Keep layer norms, geometry, quantization and optimizer states in FP32.
    hk.mixed_precision.set_policy(hk.Linear, jmp.Policy(
        param_dtype=jnp.float32, compute_dtype=jnp.bfloat16, output_dtype=jnp.float32))

    def forward(xyz, lengths, training=True):
        graph, basis = jax.vmap(graph_and_basis)(xyz, lengths)
        mask = graph.nodes_mask
        features = dict(aatype=jax.nn.one_hot(jnp.zeros(mask.shape[:2], int), 21),
                        atom37_gt_exists=mask * jnp.isin(jnp.arange(37), jnp.array([0, 1, 2, 4])))
        pred, codes = Vq3D(cfg.model, cfg.data)(BatchDataVQ3D(graph, features), training)
        mid, final = jax.vmap(losses)(pred, xyz, basis, mask[..., 0])
        return (mid.mean()+final.mean())*.5, (final.mean(), codes["tokens"],
                                              pred["final_atom_positions"][:, :, 1])
    return hk.transform(forward)
