"""Check accelerated graph construction against upstream backbone preprocessing."""

import unittest
from pathlib import Path

import numpy as np

from generation_training.encode import backbone_graph
from structure_tokenizer.data.preprocessing import preprocess_sample
from structure_tokenizer.data.protein_structure_sample import (
    protein_structure_from_pdb_string,
)


class GraphTest(unittest.TestCase):
    def test_backbone(self):
        sample = protein_structure_from_pdb_string(
            sorted(Path("casp14_pdbs").glob("*.pdb"))[0].read_text()
        )
        keep = np.isin(np.arange(37), [0, 1, 2, 4])
        sample = sample._replace(atom37_gt_exists=sample.atom37_gt_exists & keep)
        xyz = sample.atom37_positions[~sample.get_missing_backbone_coords_mask()][
            :, keep
        ]
        length = len(xyz)
        padded = np.pad(xyz, ((0, 512 - length), (0, 0), (0, 0)))
        actual = backbone_graph(padded, np.int32(length))
        expected = preprocess_sample(
            sample=sample,
            num_neighbor=50,
            downsampling_ratio=1,
            residue_loc_is_alphac=True,
            padding_num_residue=512,
            crop_index=512,
            noise_level=0.0,
        ).graph
        np.testing.assert_array_equal(
            actual.senders[: length * 50], expected.senders[: length * 50]
        )
        np.testing.assert_allclose(
            actual.edge_features, expected.edge_features, atol=2e-4
        )
