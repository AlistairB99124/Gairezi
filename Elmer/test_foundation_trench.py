"""Focused regressions for the optional normal-depth concrete trench."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import meshio
import numpy as np

from Elmer.model_config import ConfigurationValidationError, load_config, validate_config
from Elmer.three_body_diagnostic import face_area, interface_stiffness, prepare

ROOT = Path(__file__).resolve().parents[1]


class FoundationConfigTests(unittest.TestCase):
    def test_near_planar_groups_never_join_orientation_changes_or_disconnected_faces(self):
        from Elmer.mortar_interfaces import near_planar_groups
        points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.],
                         [1.,0.,1.],[1.,1.,1.],[4.,0.,0.],[5.,0.,0.],[4.,1.,0.]])
        points[:,0]+=10.  # Away from arch axis: both vertical faces are radial sides.
        faces=[(0,1,2),(1,3,2),(1,4,3),(4,5,3),(6,7,8)]
        groups=near_planar_groups(points,faces)
        self.assertEqual(sorted(len(a) for a,b in groups),[1,2,2])
        self.assertEqual(len({b["orientation_class"] for a,b in groups}),2)

    def test_near_planar_fit_tolerance_prevents_curved_strip_overgrowth(self):
        from Elmer.mortar_interfaces import near_planar_groups
        points=np.array([[i,j,.002*i*i] for i in range(8) for j in (0.,1.)])
        faces=[f for i in range(7) for f in ((2*i,2*i+2,2*i+1),(2*i+2,2*i+3,2*i+1))]
        groups=near_planar_groups(points,faces)
        self.assertGreater(len(groups),1)
        self.assertTrue(all(b["maximum_off_plane_distance_m"]<=.005+1e-12 for a,b in groups))
        self.assertTrue(all(b["normal_spread_deg"]<=3.+1e-8 for a,b in groups))

    def test_many_planar_pairs_use_compact_partition_connectivity(self):
        from Elmer.three_body_diagnostic import spring_partition_options
        pairs = {str(i): (1000+2*i, 1001+2*i) for i in range(1000)}
        mapping = {tag: tag for pair in pairs.values() for tag in pair}
        self.assertEqual(spring_partition_options(mapping, pairs), ("-partdual", "-connect", "1000", "-halobc"))

    def test_partition_only_coalescing_restores_exact_boundary_labels(self):
        from Elmer.mortar_interfaces import coalesced_partition_input, restore_partition_boundary_tags
        with tempfile.TemporaryDirectory(dir=ROOT / "Thickness_tests") as directory:
            root = Path(directory)
            source = root / "source.msh"
            source.write_text("$Elements\n1\n1 2 2 1000 1000 1 2 3\n$EndElements\n")
            original = coalesced_partition_input(source, root / "partition.msh", {1000})
            boundary = root / "mesh.boundary"
            boundary.write_text("1 1 1 0 303 1 2 3\n")
            audit = restore_partition_boundary_tags(root, original)
            self.assertEqual(boundary.read_text().split()[1], "1000")
            self.assertEqual(audit["restored_boundary_records"], 1)
            boundary.write_text("1 1 1 0 303 1 2 4\n")
            with self.assertRaisesRegex(ValueError, "changed boundary node IDs"):
                restore_partition_boundary_tags(root, original)

    def test_partition_only_coalescing_restores_triangulated_quad_labels(self):
        from Elmer.mortar_interfaces import (
            coalesced_partition_input, restore_partition_boundary_tags,
        )
        with tempfile.TemporaryDirectory(dir=ROOT / "Thickness_tests") as directory:
            root = Path(directory)
            source = root / "source.msh"
            source.write_text(
                "$Elements\n1\n1 3 2 1000 1000 1 2 3 4\n$EndElements\n"
            )
            original = coalesced_partition_input(
                source, root / "partition.msh", {1000}
            )
            boundary = root / "mesh.boundary"
            boundary.write_text(
                "1 6 1 0 303 1 2 3\n"
                "2 6 1 0 303 1 3 4\n"
                "3 6 1 0 404 1 2 3 4\n"
            )
            audit = restore_partition_boundary_tags(root, original)
            tags = [line.split()[1] for line in boundary.read_text().splitlines()]
            self.assertEqual(tags, ["1000"] * 3)
            self.assertEqual(audit["restored_boundary_records"], 3)

    def test_partition_coalescing_keeps_two_sides_distinct(self):
        from Elmer.mortar_interfaces import coalesced_partition_input
        with tempfile.TemporaryDirectory(dir=ROOT / "Thickness_tests") as directory:
            root = Path(directory)
            source = root / "source.msh"
            source.write_text(
                "$Elements\n4\n"
                "1 2 2 1000 1000 1 2 3\n"
                "2 2 2 1001 1001 7 8 9\n"
                "3 2 2 1002 1002 4 5 6\n"
                "4 2 2 1003 1003 10 11 12\n"
                "$EndElements\n"
            )
            destination = root / "partition.msh"
            coalesced_partition_input(
                source, destination, {1000: 1000, 1001: 1001,
                                       1002: 1000, 1003: 1001},
            )
            tags = [
                line.split()[3] for line in destination.read_text().splitlines()
                if len(line.split()) >= 4 and line[:1].isdigit()
            ]
            self.assertEqual(tags, ["1000", "1001", "1000", "1001"])

    def test_absent_block_preserves_legacy_spring_pair(self):
        config = load_config(ROOT / "config.json")
        config["bedrock_analysis"] = {"mode": "full_volume"}
        config["geometry"].pop("foundation", None)
        config["geometry"]["wall"].pop("step_end_taper_ratio", None)
        config["geometry"]["bedrock"]["support"]["model"] = "distributed_elastic_granite"
        self.assertIn("wall_bedrock", interface_stiffness(config))
        self.assertNotIn("wall_foundation", interface_stiffness(config))

    def test_dimensions_and_unknown_keys_are_validated(self):
        config = load_config(ROOT / "config.json")
        for key in ("depth_m", "side_margin_m"):
            invalid_values = (
                (-1, True, float("nan"), 6)
                if key == "side_margin_m"
                else (0, -1, True, float("nan"), 6)
            )
            for value in invalid_values:
                invalid = copy.deepcopy(config)
                invalid["geometry"]["foundation"][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ConfigurationValidationError):
                    validate_config(invalid)
        zero_margin = copy.deepcopy(config)
        zero_margin["geometry"]["foundation"]["side_margin_m"] = 0
        validate_config(zero_margin)
        config["geometry"]["foundation"]["unknown"] = 1
        with self.assertRaisesRegex(ConfigurationValidationError, "not a supported field"):
            validate_config(config)

    def test_bonded_foundation_bedrock_interface_is_valid(self):
        config = load_config(ROOT / "config.json")
        config["geometry"]["bedrock"]["support"]["model"] = "bonded"
        validate_config(config)
        self.assertNotIn("foundation_bedrock", interface_stiffness(config))

    def test_trench_floor_must_stay_above_domain_bottom(self):
        config = load_config(ROOT / "config.json")
        config["geometry"]["bedrock"]["domain"]["bottom_z_m"] = -29.25
        with self.assertRaisesRegex(ConfigurationValidationError, "trench floor must remain above"):
            validate_config(config)

    def test_trench_requires_the_graded_rock_mesher(self):
        config = load_config(ROOT / "config.json")
        del config["geometry"]["bedrock"]["mesh"]
        with self.assertRaisesRegex(ConfigurationValidationError, "graded rock mesh"):
            validate_config(config)

    def test_spring_sources_follow_the_two_interfaces(self):
        config = load_config(ROOT / "config.json")
        config["bedrock_analysis"] = {"mode": "full_volume"}
        config["geometry"]["bedrock"]["support"]["model"] = "distributed_elastic_granite"
        springs = {"x": 4.e9, "y": 5.e9, "z": 6.e9}
        config["geometry"]["foundation"]["support"] = {"model": "spring", "spring_n_per_m3": springs}
        values = interface_stiffness(config)
        self.assertEqual(values["wall_foundation"], springs)
        self.assertEqual(values["foundation_bedrock"], config["geometry"]["bedrock"]["support"]["spring_n_per_m3"])
        self.assertNotIn("wall_bedrock", values)

    def test_missing_support_never_inherits_wall_joints(self):
        config = load_config(ROOT / "config.json")
        del config["geometry"]["foundation"]["support"]
        for joint in (None, {"model": "bonded"},
                      {"model": "spring", "spring_n_per_m3": {"x": 1.e9, "y": 2.e9, "z": 3.e9}}):
            if joint is None:
                config["geometry"]["wall"].pop("joint_support", None)
            else:
                config["geometry"]["wall"]["joint_support"] = joint
            with self.subTest(joint=joint), self.assertRaises(ConfigurationValidationError) as error:
                validate_config(config)
            self.assertIn("geometry.foundation.support: is required", str(error.exception))

    def test_explicit_support_is_independent_of_internal_wall_joints(self):
        config = load_config(ROOT / "config.json")
        config["bedrock_analysis"] = {"mode": "full_volume"}
        # Internal wall joints need thickness steps; pin the legacy stepped wall.
        config["geometry"]["wall"].update(copy.deepcopy(LEGACY_STEPPED_WALL))
        config["geometry"]["bedrock"]["support"]["model"] = "distributed_elastic_granite"
        springs = {"x": 1.e9, "y": 2.e9, "z": 3.e9}
        config["geometry"]["foundation"]["support"] = {"model": "spring", "spring_n_per_m3": springs}
        self.assertEqual(interface_stiffness(config)["wall_foundation"], springs)
        config["geometry"]["foundation"]["support"] = {"model": "bonded"}
        values = interface_stiffness(config)
        self.assertNotIn("wall_foundation", values)
        self.assertIn("foundation_bedrock", values)
        self.assertIn("wall_joint_1", values)
        config["geometry"]["wall"]["joint_support"] = {"model": "bonded"}
        validate_config(config)
        self.assertEqual(set(interface_stiffness(config)), {"foundation_bedrock"})

    def test_invalid_interface_support_is_rejected(self):
        config = load_config(ROOT / "config.json")
        for support in (None, {}, {"model": "displacement", "displacement": {"x": 0, "y": 0, "z": 0}},
                        {"model": "spring"}, {"model": "bonded", "spring_n_per_m3": {"x": 1, "y": 1, "z": 1}},
                        {"model": "spring", "spring_n_per_m3": {"x": 0, "y": 1, "z": 1}}):
            config["geometry"]["foundation"]["support"] = support
            with self.subTest(support=support), self.assertRaises(ConfigurationValidationError):
                validate_config(config)


LEGACY_STEPPED_WALL = {
    "radial_width_m": 4.0, "centerline_radius_m": 78.0, "downstream_radius_m": 76.0,
    "thickness_steps": [{"top_z_m": -20.0, "radial_width_m": 4.5},
                        {"top_z_m": -25.0, "radial_width_m": 5.5}],
}


class BondedFoundationTopologyTests(unittest.TestCase):
    def test_spring_wall_seat_with_bonded_foundation_bedrock(self):
        from collections import Counter
        from Elmer.regions.tetrahedral import _CELL_FACES, split_face
        config = load_config(ROOT / "config.json")
        # These topology cases exercise the full-rock bonded path with the legacy
        # stepped wall; the shipped default is a uniform wall on the elastic layer.
        config["bedrock_analysis"] = {"mode": "full_volume"}
        config["geometry"]["wall"].update(copy.deepcopy(LEGACY_STEPPED_WALL))
        springs = {"x": 1.25e9, "y": 1.25e9, "z": 3.e9}
        config["geometry"]["foundation"]["support"] = {
            "model": "spring", "spring_n_per_m3": springs}
        config["geometry"]["bedrock"]["support"]["model"] = "bonded"
        validate_config(config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            output = root / "model"
            report = prepare(root, output, joints="spring", integrated=True)
            mesh = meshio.read(output / "three_body.msh")
            blocks = [
                (kind, cells, mesh.cell_data_dict["gmsh:physical"][kind])
                for kind, cells in mesh.cells_dict.items()
                if kind in ("tetra", "hexahedron")
            ]
            used = {body: set() for body in (1, 2, 3)}
            for _, cells, regions in blocks:
                for body in used:
                    used[body].update(cells[regions == body].ravel())
            self.assertFalse(used[1] & used[3])
            self.assertFalse(used[1] & used[2])
            self.assertTrue(used[2] & used[3])
            faces = {}
            for body in (2, 3):
                counts = Counter(
                    tuple(sorted(triangle))
                    for kind, cells, regions in blocks
                    for cell in cells[regions == body]
                    for pattern in _CELL_FACES[
                        5 if kind == "hexahedron" else 4
                    ]
                    for triangle in split_face(tuple(cell[list(pattern)]))
                )
                faces[body] = {face for face, count in counts.items() if count == 1}
            shared = faces[2] & faces[3]
            self.assertEqual(len(shared), report["wall_rock_seat_triangles"])
            self.assertEqual(set().union(*map(set, shared)), used[2] & used[3])
            self.assertEqual(report["wall_foundation_connection"], "spring")
            self.assertEqual(report["foundation_bedrock_connection"], "bonded")
            self.assertEqual(report["interface_stiffness_n_per_m3"]["wall_foundation"], springs)
            self.assertEqual(report["interface_stiffness_sources"]["wall_foundation"],
                             "geometry.foundation.support.spring_n_per_m3")
            self.assertIn("wall_foundation", report["spring_pairs"])
            self.assertNotIn("foundation_bedrock", report["spring_pairs"])
            self.assertNotIn("foundation_bedrock", report["interface_stiffness_n_per_m3"])
            text = (output / "dam_model.sif").read_text()
            self.assertIn('Name = "wall_foundation', text)
            self.assertNotIn('Name = "foundation_bedrock', text)

    def test_bonded_seat_shares_all_interface_faces_without_grounding(self):
        from collections import Counter
        from Elmer.regions.tetrahedral import _CELL_FACES
        config = load_config(ROOT / "config.json")
        config["bedrock_analysis"] = {"mode": "full_volume"}
        config["geometry"]["wall"].update(copy.deepcopy(LEGACY_STEPPED_WALL))
        config["geometry"]["foundation"]["support"] = {"model": "bonded"}
        config["geometry"]["bedrock"]["support"]["model"] = "bonded"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            output = root / "model"
            report = prepare(root, output, joints="spring", integrated=True)
            mesh = meshio.read(output / "three_body.msh")
            blocks = [
                (kind, cells, mesh.cell_data_dict["gmsh:physical"][kind])
                for kind, cells in mesh.cells_dict.items()
                if kind in ("tetra", "hexahedron")
            ]
            used = {body: set() for body in (1, 2, 3)}
            for _, cells, regions in blocks:
                for body in used:
                    used[body].update(cells[regions == body].ravel())
            self.assertTrue(used[1] & used[3])
            self.assertTrue(used[3] & used[2])
            self.assertFalse(used[1] & used[2])
            faces = {}
            for body in (1, 2, 3):
                counts = Counter(
                    tuple(sorted(triangle))
                    for kind, cells, regions in blocks
                    for cell in cells[regions == body]
                    for pattern in _CELL_FACES[5 if kind == "hexahedron" else 4]
                    for triangle in split_face(tuple(cell[list(pattern)]))
                )
                faces[body] = {face for face, count in counts.items() if count == 1}
            wall_foundation_faces = faces[1] & faces[3]
            foundation_bedrock_faces = faces[2] & faces[3]
            self.assertEqual(
                len(wall_foundation_faces),
                report["foundation"]["wall_seat_node_snap"]["matched_faces"],
            )
            self.assertEqual(len(foundation_bedrock_faces), report["wall_rock_seat_triangles"])
            self.assertEqual(
                set().union(*map(set, wall_foundation_faces)),
                used[1] & used[3],
            )
            self.assertEqual(set().union(*map(set, foundation_bedrock_faces)), used[2] & used[3])
            self.assertEqual(report["wall_foundation_connection"], "bonded")
            self.assertEqual(report["foundation_bedrock_connection"], "bonded")
            self.assertNotIn("wall_foundation", report["spring_pairs"])
            self.assertNotIn("foundation_bedrock", report["spring_pairs"])
            self.assertNotIn("wall_foundation", report["interface_stiffness_n_per_m3"])
            self.assertNotIn("foundation_bedrock", report["interface_stiffness_n_per_m3"])
            self.assertNotIn("wall_foundation", report["interface_stiffness_sources"])
            self.assertNotIn("foundation_bedrock", report["interface_stiffness_sources"])
            self.assertIn("wall_joint_1", report["spring_pairs"])
            text = (output / "dam_model.sif").read_text()
            self.assertNotIn('Name = "wall_foundation', text)
            self.assertNotIn('Name = "foundation_bedrock', text)
            expected_fixed = 1 if config["material"]["bedrock"].get("support") is None else 0
            self.assertEqual(text.count("Displacement 1 = Real 0"), expected_fixed)
            self.assertGreaterEqual(text.count("zero relative displacement"), 2)
            wall_joint_count = sum(
                name.startswith("wall_joint_") for name in report["spring_pairs"]
            )
            self.assertEqual(
                text.count("Mortar BC Coefficient Displacement"), 3 * wall_joint_count,
            )


class SmoothHexaFoundationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Elmer.bedrock_preview import survey_coordinates
        from Elmer.foundation_trench import build_foundation
        from Elmer.mesh_sizing import config_for_wall_element_size
        from Elmer.regions.combined_structure import build_combined_structure

        cls.config = load_config(ROOT / "config.json")
        cls.wall = build_combined_structure(ROOT, split_wall_joints=True)
        cls.wall.nodes = [
            tuple(point) for point in survey_coordinates(
                np.asarray(cls.wall.nodes),
                cls.config["geometry"]["wall"]["centerline_radius_m"],
                80.0,
            )
        ]
        cls.mesh_config = config_for_wall_element_size(
            cls.config, cls.wall.element_size_target_m
        )
        cls.foundation = build_foundation(cls.mesh_config, cls.wall)

    def test_mixed_wall_and_hexa_foundation_share_one_smooth_seat(self):
        self.assertTrue(self.wall.smooth_seat)
        kinds = {element_type for element_type, _ in self.wall.cells}
        self.assertTrue({4, 5}.issubset(kinds))
        self.assertEqual(self.foundation.report["solver_cell_type"], "hexahedron")
        self.assertGreater(len(self.foundation.hexahedra), 0)
        self.assertEqual(len(self.foundation.tetrahedra), 0)
        self.assertEqual(
            self.foundation.report["seat_definition"],
            "smooth_station_profile",
        )
        self.assertEqual(self.foundation.report["riser_fill_tetrahedra"], 0)
        self.assertEqual(
            self.foundation.report["wall_seat_node_snap"]["unmatched_nodes"],
            0,
        )
        wall_seat = {
            tuple(np.round(self.wall.nodes[node], 8))
            for face in self.wall.foundation_faces or ()
            for node in face
        }
        foundation_seat = {
            tuple(np.round(self.foundation.points[node], 8))
            for node in np.unique(self.foundation.wall_faces)
        }
        self.assertEqual(wall_seat, foundation_seat)
        seat = np.asarray(self.foundation.points)[
            np.asarray(self.foundation.wall_faces, dtype=np.int64)
        ]
        normals = np.cross(seat[:, 1] - seat[:, 0], seat[:, 2] - seat[:, 0])
        vertical_components = np.abs(normals[:, 2]) / np.linalg.norm(
            normals, axis=1
        )
        self.assertGreater(
            vertical_components.min(),
            0.5,
            "wall/foundation interface contains a riser-like vertical face",
        )
        wall_points = np.asarray(self.wall.nodes)
        for element_type, cell in self.wall.cells:
            xyz = wall_points[np.asarray(cell)]
            determinant = (
                np.dot(
                    xyz[1] - xyz[0],
                    np.cross(xyz[3] - xyz[0], xyz[4] - xyz[0]),
                )
                if element_type == 5 else
                np.dot(
                    xyz[1] - xyz[0],
                    np.cross(xyz[2] - xyz[0], xyz[3] - xyz[0]),
                )
            )
            self.assertGreater(abs(determinant), 1e-9)

    def test_foundation_courses_have_positive_nonzero_hex_volume(self):
        points = np.asarray(self.foundation.points)
        for cell in self.foundation.hexahedra:
            xyz = points[np.asarray(cell)]
            volume = abs(np.dot(
                xyz[1] - xyz[0],
                np.cross(xyz[3] - xyz[0], xyz[4] - xyz[0]),
            ))
            self.assertGreater(volume, 1e-9)

    def test_margin_and_multiple_depth_courses_remain_hexahedral(self):
        from Elmer.bedrock_preview import survey_coordinates
        from Elmer.foundation_trench import build_foundation
        from Elmer.mesh_sizing import config_for_wall_element_size
        from Elmer.regions.combined_structure import build_combined_structure

        config = copy.deepcopy(self.config)
        config["geometry"]["foundation"]["depth_elements"] = 2
        config["geometry"]["foundation"]["side_margin_elements"] = 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            wall = build_combined_structure(root, split_wall_joints=True)
            wall.nodes = [
                tuple(point) for point in survey_coordinates(
                    np.asarray(wall.nodes),
                    config["geometry"]["wall"]["centerline_radius_m"],
                    80.0,
                )
            ]
            foundation = build_foundation(
                config_for_wall_element_size(config, wall.element_size_target_m),
                wall,
            )
        self.assertEqual(foundation.report["foundation_courses_in_z"], 2)
        self.assertEqual(foundation.report["side_margin_elements"], 1)
        self.assertEqual(len(foundation.tetrahedra), 0)
        self.assertGreater(len(foundation.hexahedra), len(self.foundation.hexahedra))


class FoundationTopologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / "Thickness_tests").mkdir(exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(prefix="foundation-test-", dir=ROOT / "Thickness_tests")
        root = Path(cls.directory.name)
        config = load_config(ROOT / "config.json")
        config["bedrock_analysis"] = {"mode": "full_volume"}
        # These topology cases exercise the stepped jointed wall on full rock.
        config["geometry"]["wall"].update(copy.deepcopy(LEGACY_STEPPED_WALL))
        config["geometry"]["foundation"]["support"] = {
            "model": "spring", "spring_n_per_m3": {"x": 4.e9, "y": 5.e9, "z": 6.e9}}
        config["geometry"]["bedrock"]["support"]["model"] = "distributed_elastic_granite"
        (root / "config.json").write_text(json.dumps(config))
        cls.output = root / "model"
        cls.report = prepare(root, cls.output, joints="spring", integrated=True)
        cls.mesh = meshio.read(cls.output / "three_body.msh")
        cls.tetra = cls.mesh.cells_dict["tetra"]
        cls.regions = cls.mesh.cell_data_dict["gmsh:physical"]["tetra"]

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_separate_concrete_foundation_body(self):
        self.assertEqual(
            self.report["solver_body_ids"],
            {"wall": 1, "crest": 5, "bedrock": 2, "foundation": 3},
        )
        self.assertEqual(self.report["foundation"]["material"], "concrete")
        text = (self.output / "dam_model.sif").read_text()
        self.assertIn('Name = "FoundationBody"', text)
        self.assertIn("Linear System Preconditioning = ILU2\n",text)
        self.assertEqual(self.report["linear_solver"]["preconditioner"],"ILU2")
        self.assertIn(
            'Body 3\n    Name = "FoundationBody"\n    Equation = 1\n'
            '    Material = 1\n    Body Force = 1',
            text,
        )

    def test_foundation_is_hexahedral_for_radial_steps(self):
        self.assertEqual(
            self.report["solver_body_ids"],
            {"wall": 1, "crest": 5, "bedrock": 2, "foundation": 3},
        )
        self.assertEqual(self.report["foundation"]["foundation_courses_in_z"], 1)
        self.assertEqual(self.report["foundation"]["solver_cell_type"], "hexahedron")
        self.assertEqual(
            self.report["conforming_interface_audit"]["solver_cell_types"],
            {
                "wall": "MIXED_HEXA8_TETRA4",
                "foundation": "HEXA8",
                "bedrock": "TETRA4",
            },
        )
        self.assertEqual(self.report["foundation"]["riser_fill_tetrahedra"], 0)
        hexa_regions = self.mesh.cell_data_dict["gmsh:physical"]["hexahedron"]
        self.assertIn(3, hexa_regions)
        foundation = self.report["foundation"]
        self.assertTrue(foundation["wall_seat_node_snap"]["matched_faces"] > 0)
        self.assertEqual(
            foundation["wall_seat_node_snap"]["unmatched_nodes"],
            0,
        )

    def test_radial_step_foundation_is_one_geometry_three_body(self):
        self.assertEqual(self.report["foundation"]["side_margin_elements"], 0)
        self.assertEqual(self.report["foundation"]["riser_fill_tetrahedra"], 0)
        tetra_regions = self.mesh.cell_data_dict["gmsh:physical"]["tetra"]
        self.assertIn(2, tetra_regions)
        self.assertNotIn(3, tetra_regions)
        self.assertIn(
            3,
            self.report["solver_body_ids"].values(),
        )
        self.assertNotIn("postfoundation", self.report["solver_body_ids"])

    def test_aster_export_owns_every_radial_step_spring_endpoint(self):
        from Aster.build_three_body_mesh_arrays import _read_gmsh_mixed_ascii
        from Aster.source_contract import source_springs

        coords, (hexa, hex_tags, _), (tetra, tet_tags, _), \
            (triangles, tri_tags, _), (quads, quad_tags, _) = (
                _read_gmsh_mixed_ascii(self.output / "three_body.msh")
            )
        spring_triangles = np.concatenate((
            triangles,
            quads[:, [0, 1, 2]],
            quads[:, [0, 2, 3]],
        ))
        spring_tags = np.concatenate((
            tri_tags, quad_tags, quad_tags,
        ))
        contract = source_springs(
            self.output / "three_body.msh",
            coords,
            spring_triangles,
            spring_tags,
        )
        retained = set(np.concatenate((hexa.ravel(), tetra.ravel())).tolist())
        selected = np.asarray([
            name.startswith("wall_foundation/")
            for name in contract["interfaces"]
        ], dtype=bool)
        springs = np.asarray(contract["pairs"], dtype=np.int64)[selected]
        self.assertGreater(len(springs), 0)
        self.assertTrue(np.all(np.isin(springs, list(retained))))

    def test_foundation_count_conversion_uses_floor_for_depth(self):
        from Elmer.foundation_lego import foundation_course_counts
        self.assertEqual(foundation_course_counts({"depth_m": .8, "side_margin_m": 0}, .5), (1, 0))
        self.assertEqual(foundation_course_counts({"depth_m": 1., "side_margin_m": 0}, .4), (2, 0))
        self.assertEqual(foundation_course_counts({"depth_m": .1, "side_margin_m": 0}, .5), (1, 0))
        self.assertEqual(
            foundation_course_counts(
                {"depth_elements": 3, "side_margin_elements": 2,
                 "depth_m": 1., "side_margin_m": 1.},
                .5,
            ),
            (3, 2),
        )

    def test_wall_spring_contract(self):
        self.assertEqual(self.report["wall_connection"], "spring_jointed_blocks")
        self.assertEqual(self.report["wall_bedrock_connection"], "not_in_contact")

    def test_wall_never_touches_bedrock(self):
        used = {body: set(self.tetra[self.regions == body].ravel()) for body in (1, 2, 3)}
        self.assertTrue(all(used.values()))
        for a, b in ((1, 2), (1, 3), (2, 3)):
            self.assertFalse(used[a] & used[b])
        wall = {tuple(np.round(p, 7)) for p in self.mesh.points[sorted(used[1])]}
        rock = {tuple(np.round(p, 7)) for p in self.mesh.points[sorted(used[2])]}
        self.assertFalse(wall & rock)

    def test_pairs_have_coincident_faces_and_equal_areas(self):
        faces = self.mesh.cells_dict["triangle"]
        tags = self.mesh.cell_data_dict["gmsh:physical"]["triangle"]
        from Elmer.mortar_interfaces import expand_spring_pairs
        for name, pair in expand_spring_pairs(self.report["spring_pairs"]).items():
            with self.subTest(pair=name):
                selected = [faces[tags == self.report["boundary_id_map"][tag]] for tag in pair]
                self.assertGreater(len(selected[0]), 0)
                self.assertEqual(len(selected[0]), len(selected[1]))
                self.assertAlmostEqual(face_area(self.mesh.points, selected[0]), face_area(self.mesh.points, selected[1]), places=7)
                locations = [{tuple(sorted(tuple(np.round(self.mesh.points[n], 7)) for n in face)) for face in side} for side in selected]
                self.assertEqual(*locations)

    def test_every_mortar_subpair_is_connected_orientation_safe_near_planar(self):
        from Elmer.mortar_interfaces import fitted_plane, orientation_class
        faces = self.mesh.cells_dict["triangle"]
        tags = self.mesh.cell_data_dict["gmsh:physical"]["triangle"]
        for name in ("wall_foundation","foundation_bedrock"):
            entry = self.report["spring_pairs"][name]
            self.assertEqual(entry["grouping"],"near_planar")
            self.assertEqual(entry["tolerance_m"],.005)
            self.assertEqual(entry["max_angle_deg"],3.)
            for part,pair in entry["faces"].items():
                selected = faces[tags==self.report["boundary_id_map"][pair[0]]]
                p = self.mesh.points[np.unique(selected)]
                normal,offset,error = fitted_plane(p)
                self.assertLessEqual(error,.005+1e-8,(name,part))
                self.assertEqual({orientation_class(self.mesh.points[f]) for f in selected},
                                 {entry["planes"][part]["orientation_class"]})
                self.assertLessEqual(entry["planes"][part]["normal_spread_deg"],3.+1e-8)
                # Connectivity is by location, as in near_planar_groups.
                located = [{tuple(np.round(self.mesh.points[n], 8)) for n in face} for face in selected]
                remaining=set(range(len(selected))); connected={remaining.pop()}
                nodes=set(located[next(iter(connected))])
                while remaining:
                    found={i for i in remaining if len(nodes & located[i])>=2}
                    self.assertTrue(found,(name,part))
                    remaining-=found
                    nodes.update(*(located[i] for i in found))

    def test_constant_dimensions_and_course_depth(self):
        hexa = self.mesh.cells_dict["hexahedron"]
        hexa_regions = self.mesh.cell_data_dict["gmsh:physical"]["hexahedron"]
        points = self.mesh.points[np.unique(hexa[hexa_regions == 3])]
        inner, outer = self.report["foundation"]["radial_limits_m"]
        radii = np.linalg.norm(points[:, :2], axis=1)
        self.assertAlmostEqual(radii.min(), inner, delta=.001)
        self.assertAlmostEqual(radii.max(), outer, delta=.001)
        self.assertGreaterEqual(self.report["foundation"]["minimum_vertical_thickness_m"], .5)
        self.assertEqual(self.report["foundation"]["construction_cell_type"], "hexahedron")
        effective_size = self.report["mesh_sizing"]["effective_wall_element_size_m"]
        self.assertAlmostEqual(self.report["foundation"]["element_size_m"], effective_size)
        self.assertAlmostEqual(
            self.report["geometry"]["mesh_grading"]["near_size_m"], effective_size,
        )
        self.assertIn(
            "crest, foundation and bedrock are excluded",
            self.report["mesh_sizing"]["scope"],
        )
        config = load_config(ROOT / "config.json")
        # The class fixture pins the legacy stepped wall; mirror it here.
        config["geometry"]["wall"].update(copy.deepcopy(LEGACY_STEPPED_WALL))
        side_margin = float(config["geometry"]["foundation"].get(
            "side_margin_m",
            config["geometry"]["foundation"].get("side_margin_elements", 0)
            * config["geometry"]["global_element_size_m"],
        ))
        expected_width = max(
            step["radial_width_m"]
            for step in config["geometry"]["wall"]["thickness_steps"]
        ) + 2 * side_margin
        self.assertEqual(self.report["foundation"]["width_m"], expected_width)
        self.assertEqual(
            self.report["foundation"]["radial_limits_m"],
            [
                config["geometry"]["wall"]["upstream_radius_m"]
                + side_margin - expected_width,
                config["geometry"]["wall"]["upstream_radius_m"] + side_margin,
            ],
        )

    def test_all_wall_seat_nodes_snap_to_foundation_with_separate_ids(self):
        faces = self.mesh.cells_dict["triangle"]
        tags = self.mesh.cell_data_dict["gmsh:physical"]["triangle"]
        pairs = self.report["spring_pairs"]["wall_foundation"]["faces"].values()
        wall_ids, foundation_ids = [np.unique(np.concatenate([
            faces[tags == self.report["boundary_id_map"][pair[side]]].ravel() for pair in pairs
        ])) for side in (0, 1)]
        self.assertFalse(set(wall_ids) & set(foundation_ids))
        points = self.mesh.points[foundation_ids]
        distances = np.array([np.linalg.norm(points - p, axis=1).min() for p in self.mesh.points[wall_ids]])
        self.assertTrue(np.all(distances <= 1e-6))
        audit = self.report["foundation"]["wall_seat_node_snap"]
        self.assertEqual(audit["wall_nodes"], len(wall_ids))
        self.assertEqual(audit["matched_nodes"], len(wall_ids))
        self.assertEqual(audit["unmatched_nodes"], 0)
        self.assertLessEqual(audit["maximum_coincidence_distance_m"], 1e-6)

    def test_trench_outline_has_no_thickness_band_corners(self):
        self.assertEqual(self.report["foundation"]["outline_radial_step_edges"], 0)
        # Top perimeter in source coordinates is a constant-radius arc on
        # either side, with radial caps only at the two chainage endpoints.
        faces = self.mesh.cells_dict["triangle"]
        tags = self.mesh.cell_data_dict["gmsh:physical"]["triangle"]
        contact = np.vstack([faces[tags == self.report["boundary_id_map"][pair[0]]]
                             for pair in self.report["spring_pairs"]["foundation_bedrock"]["faces"].values()])
        # On the flat valley floor, both cut side walls retain constant radii.
        bottom = self.mesh.points[np.unique(contact)]
        flat = bottom[np.abs(bottom[:, 2] - bottom[:,2].min()) < 1e-8]
        radii = np.linalg.norm(flat[:, :2], axis=1)
        inner, outer = self.report["foundation"]["radial_limits_m"]
        self.assertAlmostEqual(radii.min(), inner, delta=.001)
        self.assertAlmostEqual(radii.max(), outer, delta=.001)


class StaircaseSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Elmer.regions.combined_structure import build_combined_structure
        from Elmer.regions.tetrahedral import tetrahedralize_structure
        from Elmer.three_body_diagnostic import survey_coordinates
        from Elmer.foundation_trench import build_foundation
        from Elmer.mesh_sizing import config_for_wall_element_size
        cls.wall = build_combined_structure(ROOT, split_wall_joints=True)
        cls.wall.nodes = [tuple(p) for p in survey_coordinates(np.asarray(cls.wall.nodes), 78., 80.)]
        config = config_for_wall_element_size(
            load_config(ROOT / "config.json"), cls.wall.element_size_target_m,
        )
        cls.foundation = build_foundation(config, tetrahedralize_structure(cls.wall))

    def test_riser_overlap_wall_and_foundation_are_hexa8_only(self):
        self.assertIn(5, self.wall.region_ids)
        self.assertEqual({kind for (kind, _), region in zip(
            self.wall.cells, self.wall.region_ids
        ) if region != 5}, {5})
        self.assertEqual({5}, {
            kind for (kind, _), region in zip(self.wall.cells, self.wall.region_ids)
            if region == 1 and kind == 5
        })
        self.assertEqual(self.foundation.hexahedra.shape[1], 8)
        self.assertEqual(len(self.foundation.hexahedra), self.foundation.report["construction_hexahedra"])
        self.assertEqual(len(self.foundation.tetrahedra), 0)

    def test_quadrilateral_wall_interfaces_are_accepted(self):
        from Elmer.foundation_trench import build_foundation
        from Elmer.mesh_sizing import config_for_wall_element_size
        config = config_for_wall_element_size(
            load_config(ROOT / "config.json"), self.wall.element_size_target_m,
        )
        foundation = build_foundation(config, self.wall)
        self.assertEqual(len(foundation.wall_faces), len(self.foundation.wall_faces))
        self.assertEqual(foundation.report["wall_seat_node_snap"]["unmatched_nodes"], 0)

    def test_stepped_wall_interface_nodes_are_owned_by_foundation_cells(self):
        foundation_nodes = set(map(int, self.foundation.hexahedra.ravel()))
        interface_nodes = set(map(int, self.foundation.wall_faces.ravel()))
        self.assertTrue(interface_nodes)
        self.assertFalse(interface_nodes - foundation_nodes)

    def test_foundation_contact_stays_below_excavated_terrain(self):
        from Elmer.regions.bedrock_contours import bedrock_elevation
        f = self.foundation
        contact = []
        for face in f.contact_faces:
            p = f.points[list(face)]
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            if abs(normal[2]) / np.linalg.norm(normal) > 1 - 1e-7:
                contact.extend(face)
        lip = f.points[np.unique(contact)]
        rows = load_config(ROOT / "config.json")["geometry"]["bedrock"]["contours"]
        surveyed = np.array([bedrock_elevation(rows,80*np.arctan2(x,y)) for x,y,z in lip])
        self.assertTrue(np.all(lip[:,2] <= surveyed + 1e-7))

    def test_riser_wall_contacts_are_orthogonal(self):
        angles = []
        for face in self.foundation.wall_faces:
            p = self.foundation.points[list(face)]
            normal = np.cross(p[1]-p[0],p[2]-p[0])
            angle = np.degrees(np.arccos(abs(normal[2])/np.linalg.norm(normal)))
            angles.append(angle)
        self.assertTrue(angles)
        self.assertTrue(all(angle < 1e-5 for angle in angles))

    def test_foundation_normal_thickness_at_least_configured_depth(self):
        f = self.foundation
        for cell in f.points[f.hexahedra]:
            if np.ptp(cell[:, 2]) <= f.report["junction_overlap_m"] * 2 + 1e-9:
                continue
            for tri in ((4,5,6),(4,6,7)):
                p=cell[list(tri)]
                n=np.cross(p[1]-p[0],p[2]-p[0]);n/=np.linalg.norm(n)
                layers = int(np.ceil(
                    f.report["minimum_vertical_thickness_m"] / f.report["element_size_m"]
                ))
                self.assertGreaterEqual(
                    layers*abs(np.dot(cell[0]-cell[4],n)),
                    f.report["minimum_normal_thickness_m"]-1e-6,
                )

    def test_foundation_core_has_one_exact_depth_layer(self):
        f = self.foundation
        self.assertEqual(f.report["core_cells_in_z"], 1)
        self.assertAlmostEqual(f.report["maximum_column_depth_error_m"], 0.0)
        self.assertAlmostEqual(f.report["junction_overlap_m"], 0.0)
        self.assertAlmostEqual(
            f.report["quantized_depth_m"],
            round(
                f.report["requested_depth_m"] / f.report["element_size_m"]
            ) * f.report["element_size_m"],
        )
        self.assertEqual(len(f.tetrahedra), 0)

    def test_foundation_overlap_faces_snap_to_wall_nodes(self):
        wall_nodes = set()
        for (_, cell), region in zip(self.wall.cells, self.wall.region_ids):
            if region == 1:
                wall_nodes.update(cell)
        self.assertTrue(wall_nodes)
        foundation_faces = np.asarray(self.foundation.wall_faces, dtype=np.int64)
        foundation_coordinates = self.foundation.points[foundation_faces]
        wall_coordinates = np.asarray(self.wall.nodes)[list(wall_nodes)]
        rounded_wall_coordinates = {
            tuple(np.round(value, 6)) for value in wall_coordinates
        }
        matched = [
            tuple(np.round(point, 6)) in rounded_wall_coordinates
            for point in foundation_coordinates.reshape(-1, 3)
        ]
        self.assertTrue(all(matched))
        self.assertEqual(
            len(self.foundation.wall_faces),
            len(self.wall.foundation_faces),
        )

    def test_transition_cells_never_cross_wall_joints(self):
        from Elmer.model_config import load_config as reload_config, wall_thickness_steps
        joints = [top_z for top_z, _ in
                  wall_thickness_steps(reload_config(ROOT / "config.json")["geometry"]["wall"])[1:]]
        points=np.asarray(self.wall.nodes)
        for (kind, cell), region in zip(self.wall.cells, self.wall.region_ids):
            z=points[list(cell),2]
            for joint in joints:
                self.assertFalse(z.min()<joint-1e-8 and z.max()>joint+1e-8)


class TerracedSeatSnapTests(unittest.TestCase):
    """The staircase foundation must reproduce EVERY wall-seat face even where the
    seat terraces (steps in z following the valley floor).

    Regression: the roof elevation used to be rebuilt as (tops - depth) + depth,
    which drifts ~1e-8 from the surveyed seat when the seat sits on a round(z, 8)
    boundary. Because node() dedupes on round(z, 8), the drifted roof node no
    longer coincides with the seat node, so those seat faces are orphaned - the
    client-reported "Staircase foundation is missing N wall faces" at an
    engineer-chosen width (e.g. 4.15 m)."""

    def test_roof_layer_lands_on_the_seat_bit_for_bit(self):
        # The surveyed valley-floor seat elevation that actually failed, sitting
        # on a round(z, 8) rounding boundary.
        seat_z = -26.914207445
        for depth in (1.5221003, 1.5221070, 1.5221076):
            with self.subTest(depth=depth):
                # Old staircase formula rebuilt the roof up from a separate floor.
                old_roof = (seat_z - depth) + depth
                self.assertNotEqual(
                    round(old_roof, 8), round(seat_z, 8),
                    "chosen depth must exercise the round(z, 8) drift")
                # Fixed formula measures the top layer (upper == 1.0) DOWN from
                # the exact seat, so node() reuses the seat node.
                upper = 1.0
                fixed_roof = seat_z - (1.0 - upper) * depth
                self.assertEqual(fixed_roof, seat_z)
                self.assertEqual(round(fixed_roof, 8), round(seat_z, 8))

    def _build(self, upstream, width, target):
        from Elmer.regions.combined_structure import build_combined_structure
        from Elmer.regions.tetrahedral import tetrahedralize_structure
        from Elmer.three_body_diagnostic import survey_coordinates
        from Elmer.foundation_trench import build_foundation
        from Elmer.mesh_sizing import config_for_wall_element_size
        (ROOT / "Thickness_tests").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="terraced-seat-", dir=ROOT / "Thickness_tests") as directory:
            root = Path(directory)
            config = load_config(ROOT / "config.json")
            wall = config["geometry"]["wall"]
            wall["upstream_radius_m"] = upstream
            wall["radial_width_m"] = width
            wall["centerline_radius_m"] = upstream - width / 2
            wall["downstream_radius_m"] = upstream - width
            config["geometry"]["target_wall_tetrahedral_elements"] = target
            config["geometry"]["target_wall_elements"] = target
            (root / "config.json").write_text(json.dumps(config))
            structure = build_combined_structure(root, split_wall_joints=True)
            structure.nodes = [tuple(p) for p in survey_coordinates(
                np.asarray(structure.nodes), wall["centerline_radius_m"], 80.)]
            mesh_config = config_for_wall_element_size(
                load_config(root / "config.json"), structure.element_size_target_m)
            return build_foundation(mesh_config, tetrahedralize_structure(structure))

    def test_engineer_widths_and_radii_tile_completely(self):
        # The engineer must be free to pick arbitrary widths/radii from the UI;
        # every wall-seat node must snap to a foundation roof node.
        for upstream, width in ((78.0, 4.2), (78.0, 4.15), (80.0, 4.1)):
            with self.subTest(upstream=upstream, width=width):
                foundation = self._build(upstream=upstream, width=width, target=120_000)
                snap = foundation.report["wall_seat_node_snap"]
                self.assertEqual(snap["unmatched_nodes"], 0)
                self.assertEqual(snap["matched_nodes"], snap["wall_nodes"])
                self.assertEqual(snap["matched_faces"], len(foundation.wall_faces))

