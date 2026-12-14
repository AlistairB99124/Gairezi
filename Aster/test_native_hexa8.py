import unittest

import numpy as np

from Aster import automatic_cohesive as native
from Aster.cohesive_continuation import assess_round
from Aster.mixed_topology import (
    interior_wall_faces, mixed_interior_faces, native_screening,
)
from Aster.wall_regions import (
    add_bonded_wall_regions,
    downstream_wall_region_joint_faces,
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
    def test_selected_wall_joints_limit_center_sections_and_base_courses(self):
        from Aster.mixed_topology import selected_wall_joint_faces

        def point(chainage: float, radius: float, z: float):
            angle = chainage / 80.0
            return (
                radius * np.sin(angle),
                radius * np.cos(angle),
                z,
            )

        nodes = []
        index = {}

        def node(chainage, radius, z):
            key = (round(chainage, 9), round(radius, 9), round(z, 9))
            if key not in index:
                index[key] = len(nodes)
                nodes.append(point(chainage, radius, z))
            return index[key]

        cells = []
        for station in (99.5, 100.5, 130.0, 131.0):
            for level in range(3):
                rows = {}
                for chainage, radial, vertical in (
                    (station, 78.0, level),
                    (station + 1.0, 78.0, level),
                    (station + 1.0, 80.0, level),
                    (station, 80.0, level),
                    (station, 78.0, level + 1),
                    (station + 1.0, 78.0, level + 1),
                    (station + 1.0, 80.0, level + 1),
                    (station, 80.0, level + 1),
                ):
                    rows[(chainage, radial, vertical)] = node(
                        chainage, radial, float(vertical)
                    )
                cells.append([
                    rows[(station, 78.0, level)],
                    rows[(station + 1.0, 78.0, level)],
                    rows[(station + 1.0, 80.0, level)],
                    rows[(station, 80.0, level)],
                    rows[(station, 78.0, level + 1)],
                    rows[(station + 1.0, 78.0, level + 1)],
                    rows[(station + 1.0, 80.0, level + 1)],
                    rows[(station, 80.0, level + 1)],
                ])
        arrays = {"nodes": np.asarray(nodes), "hexa8_wall": np.asarray(cells)}
        selected = selected_wall_joint_faces(
            arrays,
            [
                {"chainage": 99.0, "height": 0.0},
                {"chainage": 133.0, "height": 0.0},
            ],
            radial_section_chainage_min_m=100.0,
            radial_section_chainage_max_m=101.0,
            horizontal_courses_above_seat=2,
        )
        flags = np.vstack((
            selected["quad_flags"], selected["triangle_flags"]
        ))
        self.assertEqual(int(flags[:, 0].sum()), 3)
        self.assertEqual(int(flags[:, 2].sum()), 8)
        self.assertEqual(len(selected["quads"]), 11)
        self.assertEqual(len(selected["triangles"]), 0)
        radial_chainages = selected["quad_chainages_m"][
            selected["quad_flags"][:, 0]
        ]
        self.assertTrue(np.all(radial_chainages >= 99.999999))
        self.assertTrue(np.all(radial_chainages <= 101.000001))
        self.assertTrue(np.any(
            selected["quad_chainages_m"][
                selected["quad_flags"][:, 2]
            ] > 120.0
        ))
        from Aster.automatic_cohesive import split_for_joints
        split = split_for_joints(
            arrays,
            {
                "quad": selected["quads"],
                "tri": selected["triangles"],
            },
        )
        changed = split["arrays"]["hexa8_wall"]
        outside_shared = []
        for level in range(3):
            left = changed[6 + level]
            right = changed[9 + level]
            outside_shared.append(
                len(set(map(int, left)) & set(map(int, right)))
            )
        self.assertEqual(outside_shared, [4, 4, 4])

    def test_each_native_wall_element_can_become_its_own_jointed_body(self):
        from Aster.wall_element_bodies import split_wall_into_element_bodies

        nodes = np.asarray([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
            [2, 0, 0], [2, 1, 0], [2, 0, 1], [2, 1, 1],
        ], dtype=float)
        arrays = {
            "nodes": nodes,
            "hexa8_wall": np.asarray([
                [0, 1, 2, 3, 4, 5, 6, 7],
                [1, 8, 9, 2, 5, 10, 11, 6],
            ]),
            "tetra4_wall": np.empty((0, 4), dtype=np.int64),
            "hexa8_crest": np.empty((0, 8), dtype=np.int64),
            "tetra4_crest": np.empty((0, 4), dtype=np.int64),
            "tri3_upstream": np.empty((0, 3), dtype=np.int64),
            "tri3_downstream": np.empty((0, 3), dtype=np.int64),
            "tri3_crest": np.empty((0, 3), dtype=np.int64),
            "quad4_upstream": np.empty((0, 4), dtype=np.int64),
            "quad4_downstream": np.empty((0, 4), dtype=np.int64),
            "quad4_crest": np.empty((0, 4), dtype=np.int64),
            "seg2_wall_foundation_springs": np.empty((0, 2), dtype=np.int64),
            "wall_foundation_tributary_area_m2": np.empty(0),
            "interface_stiffness_n_per_m": np.empty((0, 3)),
            "interface_names": np.empty(0, dtype=object),
            "joint_slave_tri3": np.empty((0, 3), dtype=np.int64),
            "joint_master_tri3": np.empty((0, 3), dtype=np.int64),
            "joint_coefficients_n_per_m3": np.empty((0, 3)),
            "source_node_ids": np.arange(1, len(nodes) + 1),
            "compact_interface_spring_groups": np.asarray(True),
        }
        split, report = split_wall_into_element_bodies(
            arrays, {"x": 10.0, "y": 20.0, "z": 30.0}
        )

        self.assertEqual(report["body_count"], 2)
        self.assertEqual(report["joint_face_count"], 1)
        self.assertEqual(report["joint_spring_count"], 4)
        self.assertEqual(len(split["nodes"]), len(nodes) + 4)
        np.testing.assert_array_equal(
            split["element_body_id_hexa8_wall"], [1, 2]
        )
        joint = split["wall_element_joint_hexa8"][0]
        normal = np.cross(
            split["nodes"][joint[1]] - split["nodes"][joint[0]],
            split["nodes"][joint[2]] - split["nodes"][joint[0]],
        )
        plus_body = int(split["wall_element_joint_body_pairs"][0, 1]) - 1
        plus_centre = split["nodes"][
            split["hexa8_wall"][plus_body]
        ].mean(axis=0)
        self.assertLess(
            float(normal @ (
                plus_centre
                - split["nodes"][joint[:4]].mean(axis=0)
            )),
            0.0,
        )
        self.assertEqual(
            int(split["wall_element_joint_spring_count"]), 4
        )
        self.assertEqual(len(split["wall_element_joint_hexa8"]), 1)
        np.testing.assert_array_equal(
            split["wall_element_joint_body_pairs"], [[1, 2]]
        )
        np.testing.assert_allclose(
            split["interface_stiffness_n_per_m"],
            np.tile([2.5, 5.0, 7.5], (4, 1)),
        )
        left, right = (
            split["seg2_wall_foundation_springs"][:, 0],
            split["seg2_wall_foundation_springs"][:, 1],
        )
        np.testing.assert_allclose(
            split["nodes"][left], split["nodes"][right]
        )
        self.assertTrue(np.all(left != right))

    def test_yz_region_selects_circle_joints_but_only_damages_base_cells(self):
        from Aster.mixed_topology import selected_wall_joint_region_faces

        nodes, index = [], {}
        for iz in range(3):
            for iy in range(2):
                for ix in range(3):
                    index[ix, iy, iz] = len(nodes)
                    nodes.append((ix, iy, iz))
        cells = []
        for iz in range(2):
            for ix in range(2):
                cells.append([
                    index[ix, 0, iz],
                    index[ix + 1, 0, iz],
                    index[ix + 1, 1, iz],
                    index[ix, 1, iz],
                    index[ix, 0, iz + 1],
                    index[ix + 1, 0, iz + 1],
                    index[ix + 1, 1, iz + 1],
                    index[ix, 1, iz + 1],
                ])
        arrays = {
            "nodes": np.asarray(nodes, dtype=float),
            "hexa8_wall": np.asarray(cells, dtype=np.int64),
            "tetra4_wall": np.empty((0, 4), dtype=np.int64),
            "hexa8_crest": np.empty((0, 8), dtype=np.int64),
            "tetra4_crest": np.empty((0, 4), dtype=np.int64),
        }
        result = selected_wall_joint_region_faces(
            arrays,
            [
                {"chainage": 0.0, "height": 0.0},
                {"chainage": 160.0, "height": 0.0},
            ],
            center_y_m=0.5,
            center_z_m=0.5,
            radius_m=0.1,
            horizontal_courses_above_seat=2,
        )

        self.assertEqual(len(result["base_cell_ids"]), 4)
        self.assertEqual(len(result["circle_cell_ids"]), 2)
        self.assertEqual(
            len(result["quads"]) + len(result["triangles"]), 1
        )
        self.assertFalse(result["quad_flags"][:, 2].any())

    def test_only_true_exterior_concrete_faces_are_exported(self):
        from Aster.build_three_body_mesh_arrays import (
            _exterior_concrete_faces,
        )

        cells = np.asarray([
            [0, 1, 2, 3, 4, 5, 6, 7],
            [8, 9, 10, 11, 12, 13, 14, 15],
        ], dtype=np.int64)
        external = _exterior_concrete_faces(
            np.asarray([[0, 1, 5, 4]], dtype=np.int64),
            (cells,),
        )
        np.testing.assert_array_equal(external, [[0, 1, 5, 4]])
        adjacent = np.asarray([
            [0, 1, 2, 3, 4, 5, 6, 7],
            [1, 16, 17, 2, 5, 18, 19, 6],
        ], dtype=np.int64)
        internal = _exterior_concrete_faces(
            np.asarray([[1, 2, 6, 5]], dtype=np.int64),
            (adjacent,),
        )
        self.assertEqual(len(internal), 0)

    def test_six_bonded_wall_regions_follow_native_vertical_chainages(self):
        points = []
        node_ids = {}
        stations = [10.0, 54.8, 76.2, 97.0, 117.8, 139.2, 160.0]
        radii = [76.0, 78.0, 80.0]
        elevations = [-30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0]
        for station_index, station in enumerate(stations):
            angle = station / 80.0
            for radial_index, radius in enumerate(radii):
                for elevation_index, z in enumerate(elevations):
                    node_ids[
                        (station_index, radial_index, elevation_index)
                    ] = len(points)
                    points.append([
                        radius * np.sin(angle),
                        radius * np.cos(angle),
                        z,
                    ])
        cells = []
        for station_index in range(len(stations) - 1):
            for radial_index in range(len(radii) - 1):
                for elevation_index in range(len(elevations) - 1):
                    cells.append([
                        node_ids[(station_index, radial_index, elevation_index)],
                        node_ids[(station_index + 1, radial_index, elevation_index)],
                        node_ids[(station_index + 1, radial_index + 1, elevation_index)],
                        node_ids[(station_index, radial_index + 1, elevation_index)],
                        node_ids[(station_index, radial_index, elevation_index + 1)],
                        node_ids[(station_index + 1, radial_index, elevation_index + 1)],
                        node_ids[(station_index + 1, radial_index + 1, elevation_index + 1)],
                        node_ids[(station_index, radial_index + 1, elevation_index + 1)],
                    ])
        downstream = []
        upstream = []
        crest = []
        for station_index in range(len(stations) - 1):
            for zi, z in enumerate(elevations):
                del z
                if zi == len(elevations) - 1:
                    continue
                downstream.append([
                    node_ids[(station_index, 0, zi)],
                    node_ids[(station_index + 1, 0, zi)],
                    node_ids[(station_index + 1, 0, zi + 1)],
                    node_ids[(station_index, 0, zi + 1)],
                ])
                upstream.append([
                    node_ids[(station_index, 2, zi)],
                    node_ids[(station_index + 1, 2, zi)],
                    node_ids[(station_index + 1, 2, zi + 1)],
                    node_ids[(station_index, 2, zi + 1)],
                ])
            for radial_index in range(len(radii) - 1):
                crest.append([
                    node_ids[(station_index, radial_index, len(elevations) - 1)],
                    node_ids[(station_index + 1, radial_index, len(elevations) - 1)],
                    node_ids[(station_index + 1, radial_index + 1, len(elevations) - 1)],
                    node_ids[(station_index, radial_index + 1, len(elevations) - 1)],
                ])
        arrays = {
            "nodes": np.asarray(points, dtype=float),
            "hexa8_wall": np.asarray(cells, dtype=np.int64),
            "tri3_downstream": np.empty((0, 3), dtype=np.int64),
            "tri3_upstream": np.empty((0, 3), dtype=np.int64),
            "tri3_crest": np.empty((0, 3), dtype=np.int64),
            "quad4_downstream": np.asarray(downstream, dtype=np.int64),
            "quad4_upstream": np.asarray(upstream, dtype=np.int64),
            "quad4_crest": np.asarray(crest, dtype=np.int64),
        }

        regions = add_bonded_wall_regions(arrays)

        np.testing.assert_array_equal(
            regions["wall_region_id_hexa8_wall"],
            np.repeat(np.arange(1, 7), 2 * 6),
        )
        np.testing.assert_allclose(
            regions["wall_region_requested_chainage_m"],
            [55.0, 76.0, 97.0, 118.0, 139.0],
        )
        np.testing.assert_allclose(
            regions["wall_region_actual_chainage_m"],
            [54.8, 76.2, 97.0, 117.8, 139.2],
        )
        np.testing.assert_allclose(
            regions["wall_region_chainage_snap_error_m"],
            [-0.2, 0.2, 0.0, -0.2, 0.2],
        )
        self.assertEqual(len(regions["dormant_wall_region_quad_faces"]), 60)
        np.testing.assert_array_equal(
            regions["dormant_wall_region_quad_boundary_ids"],
            np.repeat(np.arange(1, 6), 12),
        )
        selected = downstream_wall_region_joint_faces(
            regions, [2, 4], 0.5
        )
        np.testing.assert_array_equal(
            selected["selected_joint_ids"], [2, 4]
        )
        np.testing.assert_array_equal(
            np.unique(selected["quad_line_indices"]), [1, 3]
        )
        selected_stations = 80.0 * np.arctan2(
            regions["nodes"][selected["quads"], 0],
            regions["nodes"][selected["quads"], 1],
        )
        self.assertLess(np.ptp(selected_stations), 84.0)
        self.assertTrue(np.all(
            np.ptp(selected_stations, axis=1) < 1.0e-6
        ))

        regions.update({
            "source_node_ids": np.arange(
                len(regions["nodes"]), dtype=np.int64
            ),
            "seg2_wall_foundation_springs": np.asarray(
                [[0, 1]], dtype=np.int64
            ),
            "wall_foundation_tributary_area_m2": np.asarray([1.0]),
            "interface_stiffness_n_per_m": np.asarray(
                [[1.0e8, 1.0e8, 2.5e8]]
            ),
            "interface_names": np.asarray(["foundation"]),
            "tetra4_bedrock": np.empty((0, 4), dtype=np.int64),
            "support_nodes": np.empty(0, dtype=np.int64),
            "heel_contact_pairs": np.empty((0, 2), dtype=np.int64),
            "heel_contact_normals": np.empty((0, 3), dtype=float),
            "tri3_heel_wall": np.empty((0, 3), dtype=np.int64),
            "tri3_heel_foundation": np.empty((0, 3), dtype=np.int64),
        })
        from Aster.dam_joint_baseline import with_vertical_downstream_crack

        controlled = with_vertical_downstream_crack(
            regions,
            97.0,
            0.5,
            youngs_modulus_pa=35.0e9,
            poisson_ratio=0.2,
            element_size_m=0.5,
            prescribed_opening_m=0.004,
            wall_region_joint_ids=[2],
        )
        self.assertTrue(bool(
            controlled["controlled_crack_unilateral_joints"]
        ))
        self.assertEqual(
            len(controlled["controlled_crack_spring_rows"]),
            len(controlled["heel_contact_pairs"]),
        )
        self.assertGreater(
            len(controlled["controlled_crack_spring_rows"]), 0
        )
        from Aster.mixed_topology import crackable_cell_inventory

        without_foundation, unused_bodies, unused_widths = (
            crackable_cell_inventory(regions)
        )
        del unused_bodies, unused_widths
        regions["hexa8_foundation"] = np.asarray(
            [regions["hexa8_wall"][0]], dtype=np.int64
        )
        with_foundation, bodies, widths = crackable_cell_inventory(regions)
        self.assertEqual(len(with_foundation), len(without_foundation) + 1)
        self.assertEqual(int(bodies[-1]), 3)
        self.assertEqual(int(widths[-1]), 8)

        configured = add_bonded_wall_regions(
            arrays,
            {
                "damage_selection": {
                    "damaged_downstream_joints_m": {
                        "joint_1": 118,
                        "joint_2": None,
                        "joint_3": 76,
                        "joint_4": 55,
                        "joint_5": None,
                    }
                }
            },
        )
        np.testing.assert_array_equal(
            configured["wall_region_active_joint_ids"], [1, 3, 4]
        )
        np.testing.assert_allclose(
            configured["wall_region_actual_chainage_m"],
            [117.8, np.nan, 76.2, 54.8, np.nan],
            equal_nan=True,
        )
        self.assertTrue(np.all(np.isin(
            np.concatenate([
                configured["wall_region_id_hexa8_wall"],
            ]),
            [1, 2, 3, 4],
        )))
        unjointed = add_bonded_wall_regions(
            arrays,
            {
                "damage_selection": {
                    "damaged_downstream_joints_m": {
                        f"joint_{index}": None for index in range(1, 6)
                    }
                }
            },
        )
        self.assertEqual(len(unjointed["dormant_wall_region_quad_faces"]), 0)
        np.testing.assert_array_equal(
            np.unique(unjointed["wall_region_id_hexa8_wall"]), [1]
        )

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
