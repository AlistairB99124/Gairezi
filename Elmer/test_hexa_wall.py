"""Native HEXA8 smooth wall and foundation regression tests."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from Elmer.foundation_trench import build_foundation
from Elmer.bedrock_preview import survey_coordinates
from Elmer.graded_bedrock import (
    positive_tetrahedron_orientation,
    projected_boundary_loop,
    separate_coincident_shell_edges,
)
from Elmer.model_config import load_config
from Elmer.regions.bedrock_contours import SmoothBedrockProfile
from Elmer.regions.combined_structure import build_combined_structure
from Elmer.regions.model_groups import CREST_REGION_ID, FACE_GROUP_IDS
from Elmer.three_body_diagnostic import config_for_wall_element_size
from Elmer.three_body_diagnostic import prepare


class NativeHexaWallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        config = load_config(Path(__file__).resolve().parents[1] / "config.json")
        config["geometry"]["target_wall_elements"] = 1000
        (cls.root / "config.json").write_text(json.dumps(config))
        cls.config = config
        cls.mesh = build_combined_structure(cls.root, split_wall_joints=False)
        cls.mesh.nodes = [
            tuple(point) for point in survey_coordinates(
                np.asarray(cls.mesh.nodes),
                config["geometry"]["wall"]["centerline_radius_m"],
                80.0,
            )
        ]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_wall_is_mixed_at_abutments_and_under_every_survey_interval(self):
        self.assertEqual(
            {kind for kind, _ in self.mesh.cells},
            {4, 5},
        )
        points = np.asarray(self.mesh.nodes)
        contours = self.config["geometry"]["bedrock"]["contours"]
        profile = SmoothBedrockProfile(contours)
        for boundary, face in self.mesh.boundaries:
            if boundary != FACE_GROUP_IDS["FOUNDATION"] or len(face) != 4:
                continue
            xyz = points[list(face)]
            for x, y, z in xyz:
                station = 80.0 * math.atan2(x, y)
                self.assertAlmostEqual(
                    z, profile.elevation(float(station)), places=7
                )

    def test_crest_is_flat_and_fills_every_wall_tooth(self):
        points = np.asarray(self.mesh.nodes)
        crest_cells = [
            (kind, cell)
            for (kind, cell), region in zip(
                self.mesh.cells, self.mesh.region_ids
            )
            if region == CREST_REGION_ID
        ]
        self.assertTrue(crest_cells)
        wall_tooth_tetrahedra = [
            cell
            for (kind, cell), region in zip(
                self.mesh.cells, self.mesh.region_ids
            )
            if region == 1 and kind == 4
        ]
        self.assertGreater(len(wall_tooth_tetrahedra), 0)
        crest_nodes = np.unique([
            node for _, cell in crest_cells for node in cell
        ])
        crest = points[crest_nodes]
        self.assertAlmostEqual(crest[:, 2].min(), 0.0, places=7)
        self.assertAlmostEqual(
            crest[:, 2].max(),
            self.mesh.crest_thickness_m,
            places=7,
        )
        station = 80.0 * np.arctan2(crest[:, 0], crest[:, 1])
        self.assertEqual(self.mesh.crest_overhang_m, 0.0)
        self.assertAlmostEqual(
            station.min(), min(self.mesh.wall_chainages_m), places=6,
        )
        self.assertAlmostEqual(
            station.max(), max(self.mesh.wall_chainages_m), places=6,
        )
        for left, right in zip(
            self.mesh.wall_chainages_m,
            self.mesh.wall_chainages_m[1:],
        ):
            midpoint = 0.5 * (left + right)
            self.assertTrue(np.any(
                (80.0 * np.arctan2(
                    np.asarray([
                        self.mesh.nodes[node][0]
                        for _, cell in crest_cells
                        for node in cell
                    ]),
                    np.asarray([
                        self.mesh.nodes[node][1]
                        for _, cell in crest_cells
                        for node in cell
                    ]),
                ) >= left)
                & (80.0 * np.arctan2(
                    np.asarray([
                        self.mesh.nodes[node][0]
                        for _, cell in crest_cells
                        for node in cell
                    ]),
                    np.asarray([
                        self.mesh.nodes[node][1]
                        for _, cell in crest_cells
                        for node in cell
                    ]),
                ) <= right)
                & (np.abs(
                    np.asarray([
                        self.mesh.nodes[node][2]
                        for _, cell in crest_cells
                        for node in cell
                    ]) - self.mesh.crest_thickness_m
                ) <= 1e-8)
            ), msg=f"Missing flat crest over station interval {midpoint:g} m")
        wall_radii = np.linalg.norm(
            points[np.unique([
                node
                for (kind, cell), region in zip(
                    self.mesh.cells, self.mesh.region_ids
                )
                if region == 1
                for node in cell
            ])][:, :2],
            axis=1,
        )
        crest_radii = np.linalg.norm(crest[:, :2], axis=1)
        self.assertAlmostEqual(crest_radii.min(), wall_radii.min(), places=7)
        self.assertAlmostEqual(crest_radii.max(), wall_radii.max(), places=7)
        exterior_crest = [
            face for boundary, face in self.mesh.boundaries
            if boundary == FACE_GROUP_IDS["CREST"]
        ]
        self.assertTrue(exterior_crest)
        for face in exterior_crest:
            np.testing.assert_allclose(
                np.asarray(self.mesh.nodes)[list(face), 2],
                self.mesh.crest_thickness_m,
                atol=1e-8,
            )
        self.assertGreater(self.mesh.wall_crest_contact_faces, 0)
        hydraulic = replace(self.mesh.loads, apply_hydraulic=True)
        self.assertAlmostEqual(
            hydraulic.crest_surcharge_pa,
            hydraulic.water_density_kg_m3
            * abs(hydraulic.gravity_z_m_s2)
            * (hydraulic.upstream_surface_z_m - self.mesh.crest_thickness_m),
            places=7,
        )
        self.assertAlmostEqual(
            self.mesh.loads.crest_z_m,
            self.mesh.crest_thickness_m,
            places=7,
        )

    def test_foundation_is_built_from_the_same_wall_seat_blocks(self):
        foundation = build_foundation(
            config_for_wall_element_size(self.config, self.mesh.element_size_target_m),
            self.mesh,
        )
        self.assertGreater(len(foundation.hexahedra), 0)
        self.assertGreater(len(foundation.wall_faces), 0)
        seat = {
            tuple(np.round(point, 7))
            for face in foundation.wall_faces
            for point in foundation.points[list(face)]
        }
        wall = {
            tuple(np.round(self.mesh.nodes[node], 7))
            for node in range(len(self.mesh.nodes))
        }
        self.assertTrue(seat <= wall)
        exact_wall = {tuple(point) for point in self.mesh.nodes}
        exact_seat = {
            tuple(point)
            for face in foundation.wall_faces
            for point in foundation.points[list(face)]
        }
        self.assertTrue(exact_seat <= exact_wall)

    def test_foundation_springs_cover_the_complete_wall_underside(self):
        foundation = build_foundation(
            config_for_wall_element_size(self.config, self.mesh.element_size_target_m),
            self.mesh,
        )

        def triangle_area(points, face):
            a, b, c = np.asarray(points)[list(face)]
            return float(np.linalg.norm(np.cross(b - a, c - a)) / 2.)

        foundation_area = sum(
            triangle_area(foundation.points, face)
            for face in foundation.wall_faces
        )
        wall_area = 0.
        for boundary, face in self.mesh.boundaries:
            if boundary != FACE_GROUP_IDS["FOUNDATION"]:
                continue
            if len(face) == 4:
                wall_area += triangle_area(
                    self.mesh.nodes, (face[0], face[1], face[2])
                )
                wall_area += triangle_area(
                    self.mesh.nodes, (face[0], face[2], face[3])
                )
            else:
                wall_area += triangle_area(self.mesh.nodes, face)
        self.assertAlmostEqual(foundation_area, wall_area, places=6)

    def test_only_configured_end_bands_are_tetrahedral(self):
        from Elmer.regions.tetrahedral import _CELL_FACES

        kinds = Counter(kind for kind, _ in self.mesh.cells)
        self.assertGreater(kinds[4], 0)
        self.assertGreater(kinds[5], 0)
        left_tet, right_tet = (
            self.mesh.end_tetrahedral_transition_chainages_m
        )
        points = np.asarray(self.mesh.nodes)
        for kind, cell in self.mesh.cells:
            centre = points[np.asarray(cell)].mean(axis=0)
            chainage = 80.0 * math.atan2(centre[0], centre[1])
            if kind == 4:
                self.assertTrue(
                    chainage <= left_tet + 1.0
                    or chainage >= right_tet - 1.0
                )
            else:
                self.assertGreaterEqual(chainage, left_tet - 1.0)
                self.assertLessEqual(chainage, right_tet + 1.0)
        face_counts = Counter(
            tuple(sorted(cell[index] for index in pattern))
            for kind, cell in self.mesh.cells
            for pattern in _CELL_FACES[kind]
        )
        self.assertFalse(any(count > 2 for count in face_counts.values()))

    def test_upper_wall_rows_are_crest_truncated_to_station_teeth(self):
        points = np.asarray(self.mesh.nodes)
        wall_nodes = np.unique([
            node
            for (_, cell), region in zip(
                self.mesh.cells, self.mesh.region_ids
            )
            if region == 1
            for node in cell
        ])
        profile = SmoothBedrockProfile(
            self.config["geometry"]["bedrock"]["contours"]
        )
        station_by_node = 80.0 * np.arctan2(points[:, 0], points[:, 1])
        offsets = np.asarray([
            point[2] - profile.elevation(float(station))
            for point, station in zip(points, station_by_node)
        ])
        course_groups = {}
        for index in wall_nodes:
            offset = round(float(offsets[index]), 6)
            station = station_by_node[index]
            if offset <= 1e-6:
                continue
            course_groups.setdefault(float(offset), set()).add(
                round(float(station), 6)
            )
        active_counts = sorted(
            (offset, len(stations))
            for offset, stations in course_groups.items()
            if stations
        )
        self.assertGreater(len(active_counts), 3)
        self.assertTrue(any(
            upper_count < lower_count
            for (_, lower_count), (_, upper_count) in zip(
                active_counts, active_counts[1:]
            )
            if lower_count > 20
        ))
        crest_stations = {
            round(float(station), 6)
            for station, point in zip(
                station_by_node[wall_nodes], points[wall_nodes]
            )
            if abs(point[2]) <= 1e-8
        }
        lattice_stations = {
            round(float(station), 6)
            for station in self.mesh.wall_chainages_m
        }
        self.assertTrue(crest_stations <= lattice_stations)

    def test_zero_end_band_limits_tetrahedra_to_crest_tooth_closure(self):
        config = json.loads(json.dumps(self.config))
        config["geometry"]["wall"]["end_tetrahedral_band_m"] = 0.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            mesh = build_combined_structure(root, split_wall_joints=False)
        tetrahedra = [
            (cell, region)
            for (kind, cell), region in zip(mesh.cells, mesh.region_ids)
            if kind == 4
        ]
        self.assertTrue(tetrahedra)
        self.assertTrue(all(region == 1 for _, region in tetrahedra))
        self.assertTrue(all(
            any(abs(mesh.nodes[node][2]) <= 1e-8 for node in cell)
            for cell, _ in tetrahedra
        ))

    def test_foundation_and_wall_interfaces_follow_smooth_slopes(self):
        foundation = build_foundation(
            config_for_wall_element_size(self.config, self.mesh.element_size_target_m),
            self.mesh,
        )
        points = np.asarray(foundation.points)
        wall_faces = points[foundation.wall_faces]
        contact_faces = points[foundation.contact_faces]
        horizontal_wall = np.ptp(wall_faces[:, :, 2], axis=1) <= 1e-8
        horizontal_contact = np.ptp(contact_faces[:, :, 2], axis=1) <= 1e-8
        self.assertTrue(np.any(horizontal_wall))
        self.assertTrue(np.any(~horizontal_wall))
        self.assertTrue(np.any(horizontal_contact))
        self.assertTrue(np.any(~horizontal_contact))
        self.assertGreater(len(np.unique(np.round(
            contact_faces[horizontal_contact, :, 2], 6
        ))), 1)
        self.assertGreater(len(foundation.terrain_faces), 0)

    def test_foundation_depth_is_local_to_each_wall_course(self):
        foundation = build_foundation(
            config_for_wall_element_size(self.config, self.mesh.element_size_target_m),
            self.mesh,
        )
        depth = float(
            self.config["geometry"]["foundation"].get(
                "depth_m", foundation.report["depth_m"]
            )
        )
        self.assertTrue(foundation.report["column_depths_m"])
        self.assertTrue(np.all(
            (np.asarray(foundation.report["column_depths_m"]) - depth >= -1e-9)
        ))
        self.assertLessEqual(
            foundation.report["maximum_column_depth_error_m"],
            foundation.report["junction_overlap_m"] + 1e-9,
        )
        self.assertEqual(foundation.report["junction_overlap_m"], 0.0)
        self.assertLess(foundation.report["volume_m3"], 2500.)

    def test_foundation_dimensions_round_up_to_wall_element_lattice(self):
        config = dict(self.config)
        config["geometry"] = dict(self.config["geometry"])
        config["geometry"]["foundation"] = dict(
            self.config["geometry"]["foundation"]
        )
        config["geometry"]["foundation"]["depth_m"] = .6
        config["geometry"]["foundation"]["side_margin_m"] = .6
        foundation = build_foundation(
            config_for_wall_element_size(config, self.mesh.element_size_target_m),
            self.mesh,
        )
        lattice_size = self.config["geometry"]["global_element_size_m"]
        self.assertAlmostEqual(
            foundation.report["requested_depth_m"], .6
        )
        self.assertAlmostEqual(
            foundation.report["quantized_depth_m"],
            np.ceil(.6 / lattice_size - 1e-9) * lattice_size,
        )
        self.assertAlmostEqual(
            foundation.report["quantized_side_margin_m"],
            np.ceil(.6 / lattice_size - 1e-9) * lattice_size,
        )

    def test_lego_foundation_never_rises_above_the_surveyed_contour(self):
        foundation = build_foundation(
            config_for_wall_element_size(self.config, self.mesh.element_size_target_m),
            self.mesh,
        )
        points = np.asarray(foundation.points)
        radius = 80.0
        contours = self.config["geometry"]["bedrock"]["contours"]
        profile = SmoothBedrockProfile(contours)
        for face in foundation.terrain_faces:
            for node_id in np.unique(face):
                x, y, z = points[node_id]
                chainage = radius * np.arctan2(x, y)
                self.assertLessEqual(
                    z,
                    profile.elevation(float(chainage)) + 1e-7,
                )

    def test_lego_roof_has_one_closed_projected_footprint(self):
        foundation = build_foundation(
            config_for_wall_element_size(self.config, self.mesh.element_size_target_m),
            self.mesh,
        )
        loop = projected_boundary_loop(
            foundation.points,
            foundation.terrain_faces,
            "smooth foundation test footprint",
        )
        self.assertGreater(len(loop), 4)
        self.assertEqual(len(loop), len(set(loop)))

    def test_projected_footprint_ignores_zero_area_riser_faces(self):
        points = np.asarray([
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
        ])
        faces = np.asarray([
            [0, 1, 2],
            [0, 2, 3],
            [4, 1, 0],
        ])
        self.assertEqual(
            len(projected_boundary_loop(points, faces, "synthetic footprint")),
            4,
        )

    def test_full_assembly_has_conforming_hexa8_interfaces_without_hanging_faces(self):
        output = self.root / "full-conforming"
        report = prepare(
            self.root, output, joints="spring", integrated=True,
        )
        audit = report["conforming_interface_audit"]
        self.assertEqual(audit["hanging_faces"], 0)
        self.assertGreater(audit["wall_foundation_faces"], 0)
        self.assertGreater(audit["foundation_bedrock_faces"], 0)
        self.assertEqual(audit["solver_cell_types"], {
            "wall": "MIXED_HEXA8_TETRA4",
            "foundation": "HEXA8",
            "bedrock": "TETRA4",
        })
        self.assertEqual(report["foundation"]["solver_cell_type"], "hexahedron")
        self.assertEqual(report["geometry"]["solver_cell_type"], "tetrahedron")
        self.assertGreater(report["geometry"]["locked_contact_oblique_faces"], 0)
        self.assertGreater(
            audit["foundation_bedrock_shared_node_ids"], 0
        )
        self.assertEqual(audit["wall_bedrock_shared_node_ids"], 0)
        self.assertGreater(audit["locked_contact_oblique_faces"], 0)
        self.assertGreater(report["wall_rock_seat_triangles"], 0)
        self.assertTrue((output / "three_body.msh").is_file())

    def test_bonded_wall_foundation_merges_only_supported_contact(self):
        config = json.loads(json.dumps(self.config))
        config["geometry"]["foundation"]["support"] = {"model": "bonded"}
        root = self.root / "bonded-config"
        root.mkdir(exist_ok=True)
        (root / "config.json").write_text(json.dumps(config))
        report = prepare(
            root, root / "model", joints="spring", integrated=True,
        )
        audit = report["conforming_interface_audit"]
        self.assertEqual(report["wall_foundation_connection"], "bonded")
        self.assertEqual(
            report["foundation_bedrock_connection"], "bonded"
        )
        self.assertEqual(report["wall_bedrock_connection"], "not_in_contact")
        self.assertNotIn("wall_foundation", report["spring_pairs"])
        self.assertEqual(audit["wall_foundation_faces"], 0)
        self.assertGreater(audit["foundation_bedrock_faces"], 0)

    def test_coincident_inner_and_outer_shells_are_separated(self):
        points = np.asarray([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        faces = [
            (0, 1, 2),
            (0, 1, 3),
            (0, 2, 3),
            (1, 2, 3),
            (0, 1, 2),
            (0, 1, 3),
            (0, 2, 3),
            (1, 2, 3),
        ]
        separated, updated, count = separate_coincident_shell_edges(
            points,
            faces,
            4,
        )
        edge_counts = {}
        for face in updated:
            for a, b in zip(face, face[1:] + face[:1]):
                edge = tuple(sorted((a, b)))
                edge_counts[edge] = edge_counts.get(edge, 0) + 1
        self.assertEqual(count, 4)
        self.assertTrue(all(value == 2 for value in edge_counts.values()))
        self.assertTrue(np.allclose(
            separated[4:, 2] - points[:, 2],
            1e-2,
        ))

    def test_gmsh_tetrahedron_winding_is_normalized(self):
        points = np.asarray([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        oriented, count, valid = positive_tetrahedron_orientation(
            points,
            np.asarray([[0, 2, 1, 3]]),
        )
        p = points[oriented[0]]
        volume = np.dot(
            np.cross(p[1] - p[0], p[2] - p[0]),
            p[3] - p[0],
        ) / 6.
        self.assertEqual(count, 1)
        self.assertTrue(np.all(valid))
        self.assertGreater(volume, 0)

    def test_exact_zero_volume_tetrahedra_are_removed(self):
        points = np.asarray([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        oriented, _, valid = positive_tetrahedron_orientation(
            points,
            np.asarray([
                [0, 1, 2, 3],
                [0, 1, 2, 0],
            ]),
        )
        self.assertEqual(valid.tolist(), [False, False])
        self.assertEqual(len(oriented), 0)


if __name__ == "__main__":
    unittest.main()
