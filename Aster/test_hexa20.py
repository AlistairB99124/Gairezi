"""HEXA8-to-HEXA20 topology and ordering regressions."""
from __future__ import annotations

import unittest

import numpy as np

from Aster.hexa20 import HEX_EDGES, elevate_hexa8, elevate_quad4


class Hexa20ElevationTests(unittest.TestCase):
    def setUp(self):
        self.nodes = np.asarray([
            [0., 0., 0.], [1., 0., 0.], [1., 1., 0.],
            [0., 1., 0.], [0., 0., 1.], [1., 0., 1.],
            [1., 1., 1.], [0., 1., 1.],
            [2., 0., 0.], [2., 1., 0.],
            [2., 0., 1.], [2., 1., 1.],
        ])
        self.left = np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]])
        self.right = np.asarray([[1, 8, 9, 2, 5, 10, 11, 6]])

    def test_shared_edges_receive_one_midside_node(self):
        elevated = elevate_hexa8(self.nodes, (self.left, self.right))
        self.assertEqual(elevated.blocks[0].shape, (1, 20))
        self.assertEqual(elevated.blocks[1].shape, (1, 20))
        self.assertEqual(len(elevated.nodes), len(self.nodes) + 20)
        for edge_index, edge in enumerate(HEX_EDGES):
            left_mid = elevated.blocks[0][0, 8 + edge_index]
            np.testing.assert_allclose(
                elevated.nodes[left_mid],
                self.nodes[list(edge)].mean(axis=0),
            )
        left_shared = elevated.blocks[0][0, [9, 13, 17, 18]]
        right_shared = elevated.blocks[1][0, [11, 15, 16, 19]]
        np.testing.assert_array_equal(
            np.sort(left_shared), np.sort(right_shared)
        )

    def test_quad4_surface_uses_elevated_edge_nodes(self):
        elevated = elevate_hexa8(self.nodes, (self.left, self.right))
        quad = elevate_quad4(np.asarray([[0, 1, 2, 3]]), elevated.edge_nodes)
        self.assertEqual(quad.shape, (1, 8))
        np.testing.assert_allclose(
            elevated.nodes[quad[0, 4:]],
            (
                self.nodes[np.asarray([1, 2, 3, 0])]
                + self.nodes[np.asarray([0, 1, 2, 3])]
            ) / 2.0,
        )


if __name__ == "__main__":
    unittest.main()
