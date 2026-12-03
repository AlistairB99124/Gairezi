"""Preparation checks for the bonded and spring-seated wall-on-bedrock diagnostics."""
import json
from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from Elmer.three_body_diagnostic import (
    SPRING_PAIRS, check_spring_gaps, check_spring_partitions, interface_stiffness, prepare,
    spring_conditions, check_active_bodies, elastic_layer_groups,
)
from Elmer.model_config import load_config


class ActiveBodyTests(unittest.TestCase):
    def test_only_exactly_identical_support_tensors_share_a_condition(self):
        import numpy as np
        tensors = np.repeat(np.eye(3)[None], 4, axis=0)
        tensors[2, 0, 0] += 1e-12
        tags, groups = elastic_layer_groups(tensors)
        self.assertEqual(len(groups), 2)
        self.assertEqual(tags[0], tags[1])
        self.assertEqual(tags[0], tags[3])
        self.assertNotEqual(tags[0], tags[2])
        np.testing.assert_array_equal(groups[tags - tags.min()], tensors)

    def test_renumbered_foundation_must_be_active(self):
        with tempfile.TemporaryDirectory() as directory:
            mesh = Path(directory)
            (mesh / "mesh.elements").write_text("1 1 504 1 2 3 4\n2 2 504 5 6 7 8\n")
            sif = mesh / "case.sif"
            for target in (3, 2):
                sif.write_text(
                    f"Body 1\n Equation = 1\nEnd\nBody 2\n Target Bodies(1) = {target}\n Equation = 1\nEnd\n"
                )
                if target == 3:
                    with self.assertRaisesRegex(RuntimeError, "body renumbering"):
                        check_active_bodies(mesh, sif)
                else:
                    check_active_bodies(mesh, sif)

    def test_partitioned_meshes_check_bodies_across_all_parts(self):
        with tempfile.TemporaryDirectory() as directory:
            mesh = Path(directory)
            parts = mesh / "partitioning.2"
            parts.mkdir()
            # Partitioned conversions write no serial mesh.elements; the body id
            # stays in the second column (first is "elementid/partition").
            (parts / "part.1.elements").write_text("1/1 1 504 1 2 3 4\n")
            (parts / "part.2.elements").write_text("2/2 2 504 5 6 7 8\n")
            sif = mesh / "case.sif"
            sif.write_text("Body 1\n Equation = 1\nEnd\nBody 2\n Equation = 1\nEnd\n")
            check_active_bodies(mesh, sif)
            sif.write_text("Body 1\n Equation = 1\nEnd\n")
            with self.assertRaisesRegex(RuntimeError, "body renumbering"):
                check_active_bodies(mesh, sif)
            with self.assertRaisesRegex(RuntimeError, "No Elmer mesh elements"):
                check_active_bodies(mesh / "missing", sif)


class ElasticLayerParallelTests(unittest.TestCase):
    def test_wall_only_report_does_not_claim_foundation_compliance(self):
        from Elmer.three_body_diagnostic import _prepare_elastic_layer

        @dataclass
        class Mesh:
            nodes: list
            boundaries: list
            cells: list
            region_ids: list

        mesh = Mesh(
            nodes=[(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)],
            boundaries=[(1, (0, 1, 2))],
            cells=[(4, (0, 1, 2, 3))],
            region_ids=[1],
        )
        config = load_config(Path(__file__).resolve().parents[1] / "config.json")
        springs = config["bedrock_analysis"]["spring_n_per_m3"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)

            def write_sif(_concrete, path):
                path.write_text("Boundary Condition 2\nEnd\n", encoding="utf-8")

            with patch("Elmer.three_body_diagnostic.write_combined_gmsh"), \
                 patch("Elmer.three_body_diagnostic.write_combined_solver_input", side_effect=write_sif):
                report = _prepare_elastic_layer(
                    output, config, mesh, mesh, None, False, [], "", {}, {}, {})
            text = (output / "dam_model.sif").read_text(encoding="utf-8")

        self.assertIn("foundation compliance is not separately calculated",
                      report["connection_assumption"])
        self.assertIn(report["connection_assumption"], report["assumptions"])
        for index, axis in enumerate(("x", "y", "z"), start=1):
            self.assertIn(f"Spring {index}{index} = Real {springs[axis]:.12g}", text)

    def test_reduced_mesh_selects_serial_before_conversion_and_records_reason(self):
        from Elmer.three_body_diagnostic import solve
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = {"rock_outer_support": {"model": "elastic_layer"},
                      "joints": "bonded", "boundary_id_map": {}}
            (output / "diagnostic.json").write_text(json.dumps(report))
            with patch("Elmer.three_body_diagnostic.os.name", "nt"), \
                 patch("Elmer.three_body_diagnostic.shutil.which", return_value="ElmerSolver_mpi.exe"), \
                 patch("Elmer.three_body_diagnostic.mpi_launcher", return_value=("mpiexec", "-n")), \
                 patch("Elmer.three_body_diagnostic.pvpython_executable", return_value="pvpython"), \
                 patch("Elmer.three_body_diagnostic.convert_with_elmergrid",
                       side_effect=RuntimeError("conversion probe")) as convert:
                with self.assertRaisesRegex(RuntimeError, "conversion probe"):
                    solve(output, partitions=4)
            self.assertIsNone(convert.call_args.args[2])
            saved = json.loads((output / "diagnostic.json").read_text())
            self.assertEqual(saved["parallel_compatibility"]["effective_partitions"], 1)
            self.assertEqual(saved["parallel_compatibility"]["requested_partitions"], 4)

    def test_explicit_rock_keeps_requested_parallelism(self):
        from Elmer.three_body_diagnostic import solve
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "diagnostic.json").write_text(json.dumps({
                "rock_outer_support": {"model": "rollers"}, "joints": "bonded", "boundary_id_map": {},
            }))
            with patch("Elmer.three_body_diagnostic.shutil.which", return_value="ElmerSolver_mpi.exe"), \
                 patch("Elmer.three_body_diagnostic.mpi_launcher", return_value=("mpiexec", "-n")), \
                 patch("Elmer.three_body_diagnostic.pvpython_executable", return_value="pvpython"), \
                 patch("Elmer.three_body_diagnostic.convert_with_elmergrid",
                       side_effect=RuntimeError("conversion probe")) as convert:
                with self.assertRaisesRegex(RuntimeError, "conversion probe"):
                    solve(output, partitions=4)
            self.assertEqual(convert.call_args.args[2], 4)

    def test_native_foundation_spring_mesh_selects_serial(self):
        from Elmer.three_body_diagnostic import solve
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "diagnostic.json").write_text(json.dumps({
                "rock_outer_support": {"model": "rollers"},
                "joints": "spring",
                "foundation": {"solver_cell_type": "hexahedron"},
                "boundary_id_map": {},
            }))
            with patch("Elmer.three_body_diagnostic.shutil.which", return_value="ElmerSolver_mpi.exe"), \
                 patch("Elmer.three_body_diagnostic.mpi_launcher", return_value=("mpiexec", "-n")), \
                 patch("Elmer.three_body_diagnostic.pvpython_executable", return_value="pvpython"), \
                 patch("Elmer.three_body_diagnostic.convert_with_elmergrid",
                       side_effect=RuntimeError("conversion probe")) as convert:
                with self.assertRaisesRegex(RuntimeError, "conversion probe"):
                    solve(output, partitions=4)
            self.assertIsNone(convert.call_args.args[2])
            saved = json.loads((output / "diagnostic.json").read_text())
            self.assertEqual(saved["parallel_compatibility"]["effective_partitions"], 1)


class SpringProjectorTests(unittest.TestCase):
    def test_normal_galerkin_projector_for_planar_and_grouped_springs(self):
        pairs = {"wall_joint_1": (21, 22), "wall_foundation/tread_0001": (17, 18)}
        stiffness = {name: {"x": 1.e9, "y": 2.e9, "z": 3.e9} for name in pairs}
        text = spring_conditions("Boundary Condition 1\nEnd\n",
                                 {tag: tag for pair in pairs.values() for tag in pair},
                                 stiffness, pairs)
        self.assertEqual(text.count("Normal Projector = Logical True"), 2)
        self.assertEqual(text.count("Galerkin Projector = Logical True"), 2)
        self.assertEqual(text.count("Save Projector = Logical True"), 1)
        for axis, value in enumerate((1.e9, 2.e9, 3.e9), start=1):
            self.assertEqual(text.count(
                f"Mortar BC Coefficient Displacement {axis} = Real {value:.12g}"), 2)
        self.assertNotIn("Normal-Tangential Displacement", text)
        self.assertNotIn("Level Projector", text)

    def test_benchmark_uses_normal_galerkin_projector(self):
        from Elmer.interface_spring_benchmark import write_sif
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.sif"
            write_sif(path, 7.e11, {"youngs_modulus": 35.e9, "poisson_ratio": .2, "density": 2400.})
            text = path.read_text()
        self.assertIn("Normal Projector = Logical True", text)
        self.assertIn("Galerkin Projector = Logical True", text)


class ThreeBodyDiagnosticTests(unittest.TestCase):
    def setUp(self):
        # Keep full-dam SIF/topology checks bounded; surface refinement has its
        # own geometry tests and full export verification.
        refinement = patch(
            "Elmer.bedrock_preview.parallel_rock_surface",
            side_effect=lambda points, triangles, seat_edges, outline, size, **kwargs: (points, triangles),
        )
        refinement.start()
        self.addCleanup(refinement.stop)
        # Exercise legacy-config compatibility without regenerating a large
        # Gmsh volume in each SIF test. Graded-mesh tests cover the new mesher.
        config = load_config(Path(__file__).resolve().parents[1] / "config.json")
        config["bedrock_analysis"] = {"mode": "full_volume"}
        config["geometry"]["wall"].update({
            "radial_width_m": 4.0, "centerline_radius_m": 78.0, "downstream_radius_m": 76.0,
            "thickness_steps": [{"top_z_m": -20.0, "radial_width_m": 4.5},
                                {"top_z_m": -25.0, "radial_width_m": 5.5}],
        })
        config["geometry"].pop("foundation", None)
        config["geometry"]["bedrock"]["support"]["model"] = "distributed_elastic_granite"
        del config["geometry"]["bedrock"]["mesh"]
        loader = patch("Elmer.three_body_diagnostic.load_config", return_value=config)
        self.config = config
        loader.start()
        self.addCleanup(loader.stop)
        wall_loader = patch("Elmer.regions.uniform_wall.load_config", return_value=config)
        wall_loader.start()
        self.addCleanup(wall_loader.stop)
        structure_loader = patch("Elmer.regions.combined_structure.load_config", return_value=config)
        structure_loader.start()
        self.addCleanup(structure_loader.stop)

    def test_prepared_model_has_connected_rock_and_explicit_assumptions(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = prepare(root, output)
            text = (output / "diagnostic.sif").read_text()
            self.assertEqual(
                report["solver_body_ids"],
                {"wall": 1, "crest": 5, "bedrock": 2},
            )
            self.assertGreater(report["wall_rock_seat_triangles"], 0)
            self.assertEqual(report["wall_underside"]["profile"], "piecewise_linear_bedrock_contours")
            self.assertEqual(report["joints"], "bonded")
            self.assertEqual(report["geometry"]["element_size_m"], .5)
            self.assertGreater(report["geometry"]["vertical_layers"], 72)
            self.assertEqual(report["geometry"]["bottom_z_m"], -87.)
            self.assertEqual(report["geometry"]["stream_margin_m"], 58.)
            self.assertEqual(report["geometry"]["bank_margin_m"], 58.)
            self.assertNotIn("fixed rock bottom z=-87 m", report["assumptions"])
            self.assertTrue(any("roller springs" in item for item in report["assumptions"]))
            self.assertNotIn("Mortar", text)
            self.assertIn("Body 2\n", text)
            self.assertNotIn("Body 3\n", text)
            self.assertNotIn("plinth", text.lower())
            self.assertIn('Name = "Granite"', text)
            self.assertIn("Youngs Modulus = Real 50000000000", text)
            rock_weight = self.config["material"]["bedrock"]["density"] * self.config["loads"]["gravity"] + 0.
            self.assertIn(f"Stress Bodyforce 3 = Real {rock_weight:.12g}\n", text)
            self.assertNotIn("Real -0\n", text)
            self.assertNotIn("Displacement 3 = Real 0", text)
            self.assertNotIn("DiagnosticFixedRockBottom", text)
            self.assertNotIn("Spring 1 =", text)
            self.assertIn("zero uplift", text)
            self.assertIn("Target Boundaries(1) = 7", text)
            self.assertEqual(
                (output / "config.json").read_bytes(), (root / "config.json").read_bytes(),
            )
            with self.assertRaisesRegex(ValueError, "new empty"):
                prepare(root, output)

    def test_rollers_put_normal_springs_on_bottom_and_all_four_sides(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = prepare(root, output)
            text = (output / "diagnostic.sif").read_text()
            mesh = (output / "three_body.msh").read_text()
        support = report["rock_outer_support"]
        self.assertEqual(support["model"], "rollers")
        self.assertEqual(set(support["faces"]), {"10", "13", "14", "15", "16"})
        boundary_map = {int(k): v for k, v in report["boundary_id_map"].items()}
        sections = dict(re.findall(r"Boundary Condition (\d+)\n(.*?)End\n", text, re.S))
        geometry = report["geometry"]
        across = geometry["rock_across_limits_m"][1] - geometry["rock_across_limits_m"][0]
        depth = geometry["rock_depth_limits_m"][1] - geometry["rock_depth_limits_m"][0]
        self.assertAlmostEqual(support["faces"]["10"]["area_m2"], across * depth, delta=1e-6 * across * depth)
        for tag, face in support["faces"].items():
            body = next(b for b in sections.values() if f'"RockRoller_{face["name"]}"' in b)
            self.assertIn(f"Target Boundaries(1) = {boundary_map[int(tag)]}\n", body)
            self.assertNotIn("Displacement", body)
            self.assertGreater(face["area_m2"], 0.)
            k = face["normal_stiffness_n_per_m3"]
            n = face["outward_normal"]
            self.assertAlmostEqual(sum(v * v for v in n), 1., places=12)
            values = {(int(i), int(j)): float(v) for i, j, v in
                      re.findall(r"Spring (\d)(\d) = Real (\S+)\n", body)}
            for i in range(3):
                for j in range(3):
                    expected = k * n[i] * n[j]
                    self.assertAlmostEqual(values.get((i + 1, j + 1), 0.), expected,
                                           delta=1e-9 * k, msg=(tag, i, j))
            # Rock boundary faces must be present in the mesh for every support tag.
            self.assertRegex(mesh, rf"\n\d+ [23] 2 {boundary_map[int(tag)]} {boundary_map[int(tag)]} ")
        k = self.config["material"]["bedrock"]["support"]["spring_n_per_m3"]
        self.assertEqual(support["faces"]["10"]["normal_stiffness_n_per_m3"], k["z"])
        self.assertEqual(support["faces"]["13"]["normal_stiffness_n_per_m3"], k["x"])
        self.assertEqual(support["faces"]["15"]["normal_stiffness_n_per_m3"], k["y"])
        self.assertEqual(text.count("RockRoller_"), 5)

    def test_missing_support_block_keeps_fixed_bottom(self):
        del self.config["material"]["bedrock"]["support"]
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = prepare(root, output)
            text = (output / "diagnostic.sif").read_text()
        self.assertEqual(report["rock_outer_support"]["model"], "fixed_bottom")
        self.assertIn("fixed rock bottom z=-87 m", report["assumptions"])
        self.assertIn("free rock sides", report["assumptions"])
        self.assertIn("DiagnosticFixedRockBottom", text)
        self.assertIn("Displacement 3 = Real 0", text)
        self.assertNotIn("RockRoller_", text)
        self.assertNotIn("Spring 11", text)

    def test_spring_seat_splits_nodes_between_wall_and_rock(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            bonded = prepare(root, Path(directory) / "bonded")
            output = Path(directory) / "spring"
            report = prepare(root, output, joints="spring")
        self.assertEqual(report["joints"], "spring")
        geometry = json.loads((root / "config.json").read_text(encoding="utf-8"))["geometry"]
        joint_springs = geometry["wall"]["joint_support"]["spring_n_per_m3"]
        self.assertEqual(report["interface_stiffness_n_per_m3"], {
            "wall_bedrock": geometry["bedrock"]["support"]["spring_n_per_m3"],
            "wall_joint_1": joint_springs, "wall_joint_2": joint_springs,
        })
        self.assertEqual(report["interface_stiffness_sources"], {
            "wall_bedrock": "geometry.bedrock.support.spring_n_per_m3",
            "wall_joint_1": "geometry.wall.joint_support.spring_n_per_m3",
            "wall_joint_2": "geometry.wall.joint_support.spring_n_per_m3",
        })
        self.assertEqual(report["wall_bedrock_connection"], "spring")
        self.assertEqual(bonded["wall_bedrock_connection"], "bonded")
        self.assertEqual(report["wall_rock_seat_triangles"], bonded["wall_rock_seat_triangles"])
        # Bonded joints keep one monolithic wall; spring joints split it at each step.
        self.assertEqual(bonded["wall_connection"], "single_monolithic_body")
        self.assertEqual(bonded["wall_joints"], [])
        self.assertEqual(report["wall_connection"], "spring_jointed_blocks")
        self.assertEqual([(j["name"], j["z_m"], j["tags"]) for j in report["wall_joints"]],
                         [("wall_joint_1", -10.0, [21, 22]), ("wall_joint_2", -20.0, [23, 24])])
        self.assertEqual(report["spring_pairs"],
                         {"wall_bedrock": [11, 12], "wall_joint_1": [21, 22], "wall_joint_2": [23, 24]})
        self.assertTrue(any("thickness blocks" in item for item in report["assumptions"]))
        # Each seat node now exists once on the wall and once on the rock.
        self.assertGreater(report["nodes"], bonded["nodes"])
        self.assertEqual(report["cells_by_body"], bonded["cells_by_body"])

    def test_spring_sif_declares_mortar_pairs_with_configured_stiffness(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = prepare(root, output, joints="spring", integrated=True)
            text = (output / "dam_model.sif").read_text()
        self.assertEqual(text.count("Apply Mortar BCs = Logical True"), 1)
        self.assertEqual(text.count("Mortar BC Coefficient Displacement"), 9)
        self.assertNotIn("700000000000", text)
        boundary_map = {int(k): v for k, v in report["boundary_id_map"].items()}
        sections = dict(re.findall(r"Boundary Condition (\d+)\n(.*?)End\n", text, re.S))
        self.assertEqual(set(report["spring_pairs"]), {"wall_bedrock", "wall_joint_1", "wall_joint_2"})
        for name, (slave, master) in report["spring_pairs"].items():
            slave_bc = next(n for n, body in sections.items() if f'"{name}_spring"' in body)
            master_bc = re.search(r"Mortar BC = Integer (\d+)", sections[slave_bc]).group(1)
            self.assertIn(f"Target Boundaries(1) = {boundary_map[slave]}\n", sections[slave_bc])
            self.assertIn(f"Target Boundaries(1) = {boundary_map[master]}\n", sections[master_bc])
            for i, axis in enumerate(("x", "y", "z"), start=1):
                value = report["interface_stiffness_n_per_m3"][name][axis]
                self.assertIn(
                    f"Mortar BC Coefficient Displacement {i} = Real {value:.12g}\n",
                    sections[slave_bc],
                )
        self.assertIn("directional springs (global x/y/z)", text)
        self.assertNotIn("Spring 1 =", text)
        self.assertNotIn("Spring 2 =", text)
        self.assertNotIn("Spring 3 =", text)
        self.assertIn('Output File Name = "three_body_results"', text)
        self.assertNotIn("Foundation support only", text)
        self.assertNotIn("Single wall body seated", text)
        self.assertNotIn("BedrockBaseSpring", text)
        self.assertIn("WALL-BEDROCK ANALYSIS", text)
        self.assertEqual(report["solver_input"], "dam_model.sif")
        self.assertEqual(report["concrete_element_types"], [4])
        self.assertIn("Linear System Preconditioning = ILU1\n", text)
        self.assertIn("Linear System ILU Factor = Real 0.01", text)
        self.assertIn("Linear System Residual Output = 20", text)
        self.assertNotIn("ILUT Tolerance", text)
        self.assertEqual(report["linear_solver"]["preconditioner"], "ILU1")

    def test_bonded_seat_shares_nodes_without_springs(self):
        import meshio
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "config.json")
        config["bedrock_analysis"] = {"mode": "full_volume"}
        config["geometry"]["wall"].update({
            "radial_width_m": 4.0, "centerline_radius_m": 78.0, "downstream_radius_m": 76.0,
            "thickness_steps": [{"top_z_m": -20.0, "radial_width_m": 4.5},
                                {"top_z_m": -25.0, "radial_width_m": 5.5}],
        })
        config["geometry"].pop("foundation", None)
        config["geometry"]["bedrock"]["support"]["model"] = "bonded"
        del config["geometry"]["bedrock"]["mesh"]
        with tempfile.TemporaryDirectory() as directory, patch(
            "Elmer.three_body_diagnostic.load_config", return_value=config,
        ), patch(
            "Elmer.regions.uniform_wall.load_config", return_value=config,
        ), patch(
            "Elmer.regions.combined_structure.load_config", return_value=config,
        ):
            output = Path(directory)
            report = prepare(root, output, joints="spring", integrated=True)
            source = meshio.read(output / "three_body.msh")
            text = (output / "dam_model.sif").read_text()
        nodes = {region: set() for region in (1, 2)}
        for block, tags in zip(source.cells, source.cell_data["gmsh:physical"], strict=True):
            if block.type == "tetra":
                for cell, tag in zip(block.data, tags, strict=True):
                    nodes[int(tag)].update(int(n) for n in cell)
        self.assertTrue(nodes[1] & nodes[2])
        self.assertEqual(report["wall_bedrock_connection"], "bonded")
        # Only the wall block joints remain springs.
        self.assertEqual(set(report["interface_stiffness_n_per_m3"]), {"wall_joint_1", "wall_joint_2"})
        self.assertEqual(text.count("Mortar BC Coefficient Displacement"), 6)
        self.assertNotIn("wall_bedrock_spring", text)
        self.assertEqual(text.count("Displacement 1 = Real 0"), 0)
        self.assertEqual(text.count("RockRoller_"), 5)
        self.assertNotIn(11, report["boundary_id_map"])
        self.assertNotIn(12, report["boundary_id_map"])

    def test_partition_check_rejects_split_joint_sides(self):
        boundary_map = {11: 11, 12: 12}
        with tempfile.TemporaryDirectory() as directory:
            mesh = Path(directory)
            folder = mesh / "partitioning.2"
            folder.mkdir()
            (folder / "part.1.boundary").write_text("2 11 6 0 303 1 2 3\n")
            (folder / "part.2.boundary").write_text("4 12 8 0 303 1 2 3\n")
            with self.assertRaisesRegex(RuntimeError, "wall_bedrock"):
                check_spring_partitions(mesh, 2, boundary_map)
            (folder / "part.1.boundary").write_text("2 11 6 0 303 1 2 3\n4 12 8 0 303 1 2 3\n")
            (folder / "part.2.boundary").write_text("5 1 9 0 303 1 2 3\n")
            check_spring_partitions(mesh, 2, boundary_map)

    def test_gap_check_rejects_missing_joints_and_runaway_openings(self):
        stiffness = interface_stiffness(self.config)
        stiffness["wall_joint_2"] = dict(stiffness["wall_bedrock"])
        sane = {"locations": 10, "max_abs_gap_by_axis_m": [2e-6, 2e-6, 2e-6]}
        all_sane = {name: sane for name in stiffness}
        check_spring_gaps({"joints": all_sane}, stiffness)
        with self.assertRaisesRegex(RuntimeError, "No wall_foundation"):
            check_spring_gaps({"joints": {}}, {"wall_foundation": stiffness["wall_bedrock"]})
        with self.assertRaisesRegex(RuntimeError, "No wall_bedrock"):
            check_spring_gaps({"joints": {**all_sane, "wall_bedrock": {"locations": 0}}}, stiffness)
        with self.assertRaisesRegex(RuntimeError, "No wall_joint_2"):
            check_spring_gaps({"joints": {**all_sane, "wall_joint_2": {"locations": 0}}}, stiffness)
        with self.assertRaisesRegex(RuntimeError, "100 MPa"):
            check_spring_gaps({"joints": {**all_sane, "wall_bedrock": {"locations": 10,
                                                         "max_abs_gap_by_axis_m": [0., 0., 1e10]}}},
                              stiffness)

    def test_gap_check_validates_each_partitioned_interface_face(self):
        stiffness = {
            "wall_foundation/tread_0000": {"x": 1e9, "y": 2e9, "z": 3e9},
            "wall_foundation/chamfer_0001": {"x": 1e9, "y": 2e9, "z": 3e9},
        }
        sane = {"locations": 8, "max_abs_gap_by_axis_m": [2e-6, 2e-6, 2e-6]}
        faces = {"tread_0000": sane, "chamfer_0001": sane}
        check_spring_gaps({"joints": {"wall_foundation": {**sane, "faces": faces}}}, stiffness)
        for invalid_faces in (
            {"tread_0000": sane},
            {"tread_0000": sane, "chamfer_0001": {"locations": 0}},
        ):
            with self.subTest(faces=invalid_faces), self.assertRaisesRegex(RuntimeError, "chamfer_0001"):
                check_spring_gaps({"joints": {"wall_foundation": {**sane, "faces": invalid_faces}}}, stiffness)
        with self.assertRaisesRegex(RuntimeError, "chamfer_0001.*100 MPa"):
            check_spring_gaps({"joints": {"wall_foundation": {"faces": {
                **faces, "chamfer_0001": {"locations": 1, "max_abs_gap_by_axis_m": [0., 0., .1]},
            }}}}, stiffness)

    def test_directional_springs_use_snapshot_values_in_axis_order(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "config.json")
        config["bedrock_analysis"] = {"mode": "full_volume"}
        config["geometry"].pop("foundation", None)
        del config["geometry"]["bedrock"]["mesh"]
        config["geometry"]["bedrock"]["support"]["model"] = "distributed_elastic_granite"
        config["geometry"]["bedrock"]["support"]["spring_n_per_m3"] = {
            "y": 5e8, "z": 6e8, "x": 0.,
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input"
            source.mkdir()
            (source / "config.json").write_text(json.dumps(config))
            with patch("Elmer.three_body_diagnostic.load_config", side_effect=load_config):
                report = prepare(source, Path(directory) / "model", joints="spring", integrated=True)
            text = (Path(directory) / "model" / "dam_model.sif").read_text()
            self.assertEqual(report["interface_stiffness_n_per_m3"]["wall_bedrock"],
                             {"x": 0., "y": 5e8, "z": 6e8})
            sections = dict(re.findall(r'Name = "(\w+)_spring"\n(.*?)End\n', text, re.S))
            for name, values in (("wall_bedrock", (0., 5e8, 6e8)),):
                for i, value in enumerate(values, start=1):
                    self.assertIn(
                        f"Mortar BC Coefficient Displacement {i} = Real {value:.12g}\n",
                        sections[name],
                    )

    def test_gap_checks_use_each_axis_stiffness_and_reject_invalid_measurements(self):
        stiffness = {name: {"x": 1e9, "y": 2e9, "z": 5e9} for name in SPRING_PAIRS}
        sane = {"locations": 1, "max_abs_gap_by_axis_m": [.09, 0., 0.]}
        check_spring_gaps({"joints": {name: sane for name in SPRING_PAIRS}}, stiffness)
        for axis in range(3):
            values = [0., 0., 0.]
            values[axis] = 100e6 / stiffness["wall_bedrock"][("x", "y", "z")[axis]] * 1.01
            with self.subTest(axis=axis), self.assertRaisesRegex(RuntimeError, "100 MPa"):
                check_spring_gaps({"joints": {
                    "wall_bedrock": {"locations": 1, "max_abs_gap_by_axis_m": values},
                }}, stiffness)
        for values in ([0., 0.], [0., float("nan"), 0.], [-1., 0., 0.], None):
            with self.subTest(values=values), self.assertRaisesRegex(RuntimeError, "Invalid"):
                check_spring_gaps({"joints": {
                    "wall_bedrock": {"locations": 1, "max_abs_gap_by_axis_m": values},
                }}, stiffness)


if __name__ == "__main__":
    unittest.main()
