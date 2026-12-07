import unittest

import numpy as np

from Aster import automatic_cohesive as native
from Aster.cohesive_continuation import assess_round
from Aster.mixed_topology import (
    interior_wall_faces, mixed_interior_faces, native_screening,
)


def two_hexes() -> dict:
    # z face numbering follows MED NORM_HEXA8.
    points = np.array([
        [0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
        [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.],
        [1., 0., 0.], [2., 0., 0.], [2., 1., 0.], [1., 1., 0.],
        [1., 0., 1.], [2., 0., 1.], [2., 1., 1.], [1., 1., 1.],
    ])
    # Distinct coincident source nodes make the interface explicit.
    return {
        "nodes": points,
        "hexa8_wall": np.array([list(range(8)), list(range(8, 16))], dtype=np.int64),
        "tetra4_foundation": np.empty((0, 4), dtype=np.int64),
        "tetra4_bedrock": np.empty((0, 4), dtype=np.int64),
        "source_node_ids": np.arange(len(points), dtype=np.int64),
        "source_cell_rows": np.array([10, 11], dtype=np.int64),
        "tri3_upstream": np.empty((0, 3), dtype=np.int64),
        "tri3_downstream": np.empty((0, 3), dtype=np.int64),
        "tri3_crest": np.empty((0, 3), dtype=np.int64),
        "quad4_upstream": np.empty((0, 4), dtype=np.int64),
        "quad4_downstream": np.empty((0, 4), dtype=np.int64),
        "quad4_crest": np.empty((0, 4), dtype=np.int64),
        "support_nodes": np.empty(0, dtype=np.int64),
    }


class NativeHexa8Tests(unittest.TestCase):
    def test_orphan_outer_support_nodes_are_not_written_as_negative_med_ids(self):
        from Aster.build_three_body_mesh_arrays import _retained_support

        dense = np.array([0, 1, -1, 2], dtype=np.int64)
        nodes = np.array([0, 2, 3], dtype=np.int64)
        matrices = np.arange(27, dtype=float).reshape(3, 3, 3)

        retained_nodes, retained_matrices = _retained_support(
            dense, nodes, matrices
        )

        np.testing.assert_array_equal(retained_nodes, [0, 2])
        np.testing.assert_array_equal(
            retained_matrices, matrices[[0, 2]]
        )

    def test_weak_bedrock_pruning_removes_free_pin_nodes_but_keeps_protected_tips(self):
        from Aster.build_three_body_mesh_arrays import (
            _prune_weakly_supported_free_nodes,
        )
        bedrock = np.array([
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [5, 6, 8, 9],
        ], dtype=np.int64)
        concrete = np.empty((0, 1), dtype=np.int64)
        protected = np.zeros(10, dtype=bool)
        protected[[5, 6, 7, 8, 9]] = True

        kept, dropped, retained = _prune_weakly_supported_free_nodes(
            bedrock, concrete, protected, min_support=3, node_count=10
        )

        np.testing.assert_array_equal(kept, bedrock[2:])
        np.testing.assert_array_equal(retained, [False, False, True, True])
        self.assertEqual(dropped, 2)

    def test_weak_bedrock_pruning_keeps_contact_owner_cells(self):
        from Aster.build_three_body_mesh_arrays import (
            _prune_weakly_supported_free_nodes,
        )
        bedrock = np.array([
            [0, 1, 2, 3],
            [1, 2, 3, 4],
        ], dtype=np.int64)
        kept, dropped, retained = _prune_weakly_supported_free_nodes(
            bedrock,
            np.empty((0, 1), dtype=np.int64),
            np.zeros(5, dtype=bool),
            min_support=3,
            node_count=5,
            protected_cells=np.asarray([True, False]),
        )
        np.testing.assert_array_equal(kept, bedrock[:1])
        np.testing.assert_array_equal(retained, [True, False])
        self.assertEqual(dropped, 1)

    def test_contact_surface_accepts_coincident_opposite_diagonal(self):
        from Aster.build_three_body_mesh_arrays import (
            _matching_contact_surface,
        )
        points = np.asarray([
            [0., 0., 0.], [1., 0., 0.],
            [1., 1., 0.], [0., 1., 0.],
            [0., 0., 0.], [1., 0., 0.],
            [1., 1., 0.], [0., 1., 0.],
        ])
        matches, diagnostics = _matching_contact_surface(
            points,
            np.asarray([[0, 1, 2], [0, 2, 3]]),
            np.asarray([[4, 5, 7], [5, 6, 7]]),
        )
        self.assertTrue(matches, diagnostics)
        self.assertGreaterEqual(diagnostics["area_coverage"], .999)
        self.assertEqual(diagnostics["missing_nodes"], 0)

        matches, diagnostics = _matching_contact_surface(
            points,
            np.asarray([[0, 1, 2], [0, 2, 3]]),
            np.asarray([[4, 5, 7]]),
        )
        self.assertFalse(matches)
        self.assertLess(diagnostics["area_coverage"], .6)

    def test_high_refinement_contact_tolerance_keeps_zero_missing_nodes(self):
        from Aster.build_three_body_mesh_arrays import (
            _matching_contact_surface,
        )
        quads = 85
        points = np.asarray([
            [float(index), 0., 0.]
            for index in range(quads + 1)
        ] + [
            [float(index), 1., 0.]
            for index in range(quads + 1)
        ])
        points = np.vstack((points, points))
        count = quads + 1
        expected = []
        actual = []
        for index in range(quads):
            expected.extend((
                [index, index + 1, index + count + 1],
                [index, index + count + 1, index + count],
            ))
            actual.extend((
                [index + count * 2, index + 1 + count * 2,
                 index + count + 1 + count * 2],
                [index + count * 2, index + count + 1 + count * 2,
                 index + count + count * 2],
            ))
        del actual[0]
        strict, diagnostics = _matching_contact_surface(
            points, np.asarray(expected), np.asarray(actual)
        )
        relaxed, _ = _matching_contact_surface(
            points,
            np.asarray(expected),
            np.asarray(actual),
            relative_area_tolerance=1.0e-2,
        )
        self.assertFalse(strict)
        self.assertTrue(relaxed)
        self.assertEqual(diagnostics["missing_nodes"], 0)
        self.assertGreater(diagnostics["area_coverage"], .994)

    def test_mixed_wall_inventory_has_quad_and_tri_interfaces(self):
        arrays = two_hexes()
        arrays["hexa8_wall"] = arrays["hexa8_wall"][:1]
        arrays["tetra4_wall"] = np.array([[1, 5, 6, 8], [1, 6, 2, 9]])
        arrays["nodes"] = np.vstack((
            arrays["nodes"][:8],
            np.array([[.5, .5, 2.], [.5, 1.5, 1.]]),
        ))
        quads, _, triangles, tri_owners, _ = mixed_interior_faces(arrays)
        self.assertEqual(quads.shape, (0, 4))
        self.assertGreater(len(triangles), 0)
        self.assertEqual(tri_owners.shape, (len(triangles), 2))

    def test_foundation_wedge_is_not_a_crackable_wall_cell(self):
        arrays = two_hexes()
        arrays["hexa8_wall"] = arrays["hexa8_wall"][:1]
        arrays["tetra4_wall"] = np.array([[1, 5, 6, 8]])
        arrays["nodes"] = np.vstack((
            arrays["nodes"][:8],
            np.array([[.5, .5, 2.], [.5, 1.5, 1.]]),
        ))
        _, _, expected_triangles, expected_owners, _ = mixed_interior_faces(arrays)
        arrays["tetra4_foundation"] = np.array([[1, 6, 2, 9]])

        _, _, triangles, owners, _ = mixed_interior_faces(arrays)

        np.testing.assert_array_equal(triangles, expected_triangles)
        np.testing.assert_array_equal(owners, expected_owners)
        self.assertNotIn("tetra4_riser", arrays)

    def test_foundation_is_not_a_crackable_wall_cell(self):
        arrays = two_hexes()
        arrays["hexa8_wall"] = arrays["hexa8_wall"][:1]
        arrays["tetra4_foundation"] = np.array([[1, 5, 6, 8]])
        arrays["nodes"] = np.vstack((
            arrays["nodes"][:8],
            np.array([[.5, .5, 2.]]),
        ))

        _, _, triangles, owners, _ = mixed_interior_faces(arrays)

        self.assertEqual(triangles.shape, (0, 3))
        self.assertEqual(owners.shape, (0, 2))

    def test_crest_is_part_of_the_crackable_wall_topology(self):
        arrays = two_hexes()
        arrays["hexa8_wall"] = arrays["hexa8_wall"][:1]
        arrays["hexa8_crest"] = arrays["hexa8_wall"].copy()
        arrays["hexa8_crest"] = np.array([
            [1, 9, 10, 2, 5, 13, 14, 6]
        ])

        quads, owners, triangles, triangle_owners, unused = (
            mixed_interior_faces(arrays)
        )

        self.assertEqual(quads.shape, (1, 4))
        np.testing.assert_array_equal(owners, [[0, 1]])
        self.assertEqual(triangles.shape, (0, 3))
        self.assertEqual(triangle_owners.shape, (0, 2))
        self.assertEqual(len(unused), 2)

        arrays["source_node_ids"] = np.arange(len(arrays["nodes"]))
        split = native.split_for_joints(arrays, {
            "quad": quads, "tri": triangles,
        })
        np.testing.assert_array_equal(
            np.sort(split["quad_joints"][0, :4]),
            np.sort(split["arrays"]["hexa8_wall"][0][[1, 2, 5, 6]]),
        )
        np.testing.assert_array_equal(
            split["arrays"]["source_node_ids"][
                split["arrays"]["hexa8_crest"][0]
            ],
            [1, 9, 10, 2, 5, 13, 14, 6],
        )

    def test_mixed_split_creates_quad_and_tri_joints(self):
        arrays = two_hexes()
        arrays["hexa8_wall"] = np.array([[0, 1, 2, 3, 4, 5, 6, 7]])
        arrays["tetra4_wall"] = np.array([[1, 5, 6, 8], [1, 6, 2, 9]])
        arrays["nodes"] = np.vstack((
            arrays["nodes"][:8],
            np.array([[.5, .5, 2.], [.5, 1.5, 1.]]),
        ))
        arrays["source_node_ids"] = np.arange(len(arrays["nodes"]))
        quad, _, tri, _, _ = mixed_interior_faces(arrays)
        split = native.split_for_joints(arrays, {
            "quad": np.sort(quad, axis=1), "tri": np.sort(tri, axis=1),
        })
        self.assertEqual(split["quad_joints"].shape[1], 8)
        self.assertEqual(split["tri_joints"].shape[1], 6)
        native.integrate_joint_faces(split)
        np.testing.assert_array_equal(
            split["arrays"]["hexa8_joints"], split["quad_joints"])
        np.testing.assert_array_equal(
            split["arrays"]["penta6_joints"], split["tri_joints"])
        quad_points = split["arrays"]["nodes"][split["quad_joints"][:, :4]]
        twice_area = np.linalg.norm(np.sum(
            np.cross(quad_points, np.roll(quad_points, -1, axis=1)), axis=1
        ), axis=1)
        self.assertTrue(np.all(twice_area > 0.0))

    def test_mixed_split_remaps_loaded_face_to_its_exterior_component(self):
        arrays = two_hexes()
        arrays["hexa8_wall"] = arrays["hexa8_wall"][:1]
        arrays["tetra4_wall"] = np.array([[1, 5, 6, 8], [1, 6, 2, 9]])
        arrays["nodes"] = np.vstack((
            arrays["nodes"][:8],
            np.array([[.5, .5, 2.], [.5, 1.5, 1.]]),
        ))
        arrays["source_node_ids"] = np.arange(len(arrays["nodes"]))
        arrays["quad4_upstream"] = np.array([[0, 1, 5, 4]])
        quad, _, tri, _, _ = mixed_interior_faces(arrays)

        split = native.split_for_joints(arrays, {"quad": quad, "tri": tri})

        loaded = split["arrays"]["quad4_upstream"][0]
        crackable_blocks = [
            split["arrays"][key]
            for key in ("hexa8_wall", "tetra4_wall")
        ]
        owners = sum(
            np.isin(loaded, cell).all()
            for block in crackable_blocks
            for cell in block
        )
        self.assertEqual(owners, 1)

    def test_quad_interior_inventory_uses_two_native_hex_owners(self):
        arrays = two_hexes()
        # Coincident nodes are welded for topology identity in the source contract.
        arrays["hexa8_wall"][1] = [1, 9, 10, 2, 5, 13, 14, 6]
        faces, owners = interior_wall_faces(arrays["hexa8_wall"])
        self.assertEqual(faces.shape, (1, 4))
        np.testing.assert_array_equal(owners, [[0, 1]])
        points = arrays["nodes"][faces[0]]
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        normal += np.cross(points[2] - points[0], points[3] - points[0])
        self.assertGreater(np.linalg.norm(normal), 0.)

    def test_screening_consumes_native_cell_tensors_without_p1_recovery(self):
        arrays = two_hexes()
        arrays["hexa8_wall"][1] = [1, 9, 10, 2, 5, 13, 14, 6]
        stress = np.zeros((2, 3, 3))
        stress[:, 0, 0] = [3., 1.]
        result = native_screening(
            arrays, stress, arrays["source_cell_rows"], tensile_strength_pa=2.)
        self.assertEqual(result["peak_source_row"], 10)
        self.assertEqual(result["selection"]["selected_source_rows"], [10, 11])
        self.assertEqual(result["facet_check"]["critical_facets"], 1)

    def test_native_split_creates_one_hexa8_joint_per_quad(self):
        arrays = two_hexes()
        arrays["hexa8_wall"][1] = [1, 9, 10, 2, 5, 13, 14, 6]
        faces, _ = interior_wall_faces(arrays["hexa8_wall"])
        split = native.split_for_joints(arrays, np.sort(faces, axis=1))
        self.assertEqual(split["joints"].shape, (1, 8))
        native.integrate_joint_faces(split)
        np.testing.assert_array_equal(split["arrays"]["hexa8_joints"], split["joints"])
        np.testing.assert_array_equal(split["arrays"]["joint_parent_faces"], [0])
        self.assertEqual(split["arrays"]["nodes"].shape[0], 20)
        quad = split["arrays"]["nodes"][split["joints"][0, :4]]
        area = np.cross(quad[1] - quad[0], quad[2] - quad[0])
        area += np.cross(quad[2] - quad[0], quad[3] - quad[0])
        self.assertGreater(np.linalg.norm(area), 0.)

    def test_continuation_refuses_to_recover_hex_stress_from_displacement(self):
        arrays = two_hexes()
        with self.assertRaisesRegex(ValueError, "Code_Aster cell stress"):
            assess_round(
                arrays["nodes"], arrays["hexa8_wall"], np.ones(2, dtype=bool),
                np.zeros_like(arrays["nodes"]), np.array([[0, 1]]), np.array([False]),
                1., 30e9, .2)

    def test_crack_water_accepts_quad8_joint_and_connectivity(self):
        from Aster.hydraulic_loads import CrackWater
        nodes = np.array([
            [0., 0., 0.], [0., 1., 0.], [0., 1., 1.], [0., 0., 1.],
            [0., 0., 0.], [0., 1., 0.], [0., 1., 1.], [0., 0., 1.],
        ])
        arrays = {
            "nodes": nodes, "quad8_joints": np.array([list(range(8))]),
            "source_node_ids": np.arange(8),
            "tri3_upstream": np.empty((0, 3), dtype=int),
            "quad4_upstream": np.array([[0, 1, 2, 3]]),
            "tri3_downstream": np.empty((0, 3), dtype=int),
            "quad4_downstream": np.empty((0, 4), dtype=int),
        }
        water = CrackWater(arrays, upstream_z=2., gradient=9810., tolerance=1.e-9)
        displacement = np.zeros_like(nodes)
        displacement[:4, 0] = 1.e-6
        wet, forces = water.evaluate(displacement)
        np.testing.assert_array_equal(wet, [True])
        self.assertTrue(np.isfinite(forces).all())
        self.assertGreater(np.linalg.norm(forces), 0.)


if __name__ == "__main__":
    unittest.main()
