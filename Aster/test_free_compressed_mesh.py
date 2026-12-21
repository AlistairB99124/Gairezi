import unittest
import tempfile
import json
import hashlib
import subprocess
from pathlib import Path
from math import cos, sin
from unittest.mock import patch

import numpy as np

from Aster.free_compressed_mesh import (
    FreeCompressedMeshError,
    prepare_free_compressed,
)
from Aster.free_compressed import (
    GRAVITY_RESTART_DIR,
    NATIVE_RESTART_FILES,
    SOLVE_STATUS_NAME,
    reconcile_wall_element_target,
    solve,
    summarize,
)
from Aster.generate_three_body_case import render_comm


class FreeCompressedMeshTests(unittest.TestCase):
    def fixture(self):
        nodes = np.asarray([
            [0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [0., 0., 0.],
            [1., 1., 2.],
            [0., 0., 1.], [1., 0., 1.], [0., 0., 0.], [0., 1., -1.],
        ])
        return {
            "nodes": nodes,
            "tetra4_concrete": np.asarray([[0, 1, 2, 3], [1, 0, 2, 4], [5, 6, 7, 8]]),
            "tetra4_bedrock": np.empty((0, 4), dtype=int),
            "concrete_body_ids": np.asarray([1, 1, 3]),
            "seg2_wall_foundation_springs": np.asarray([[7, 5]]),
            "interface_stiffness_n_per_m": np.asarray([[1., 2., 3.]]),
            "tri3_upstream": np.asarray([[0, 1, 3]]),
            "tri3_downstream": np.asarray([[1, 0, 2]]),
            "tri3_crest": np.asarray([[0, 1, 2]]),
            "tri3_rock_bottom": np.empty((0, 3), dtype=int),
            "tri3_rock_sides": np.empty((0, 3), dtype=int),
            "support_nodes": np.empty(0, dtype=int),
        }

    def region_fixture(self):
        wall_points = np.asarray([
            [80.0 * cos(index * 0.05), 80.0 * sin(index * 0.05),
             1.0 + (index % 2) * 0.7]
            for index in range(9)
        ])
        foundation_points = np.asarray([
            wall_points[0], wall_points[1], wall_points[2], [10.0, 0.0, 0.0],
        ])
        wall = np.asarray([
            [index, index + 1, index + 2, index + 3]
            for index in range(6)
        ])
        foundation = np.asarray([[9, 10, 11, 12]])
        return {
            "nodes": np.vstack((wall_points, foundation_points)),
            "tetra4_concrete": np.vstack((wall, foundation)),
            "tetra4_bedrock": np.empty((0, 4), dtype=int),
            "concrete_body_ids": np.asarray([1] * len(wall) + [3]),
            "seg2_wall_foundation_springs": np.asarray([[2, 11]]),
            "interface_stiffness_n_per_m": np.asarray([[2.0, 2.0, 4.8]]),
            "tri3_upstream": np.asarray([[0, 1, 3]]),
            "tri3_downstream": np.asarray([[6, 7, 8]]),
            "tri3_crest": np.asarray([[5, 6, 7]]),
            "tri3_rock_bottom": np.empty((0, 3), dtype=int),
            "tri3_rock_sides": np.empty((0, 3), dtype=int),
            "support_nodes": np.empty(0, dtype=int),
        }

    @staticmethod
    def region_settings(region_count=3):
        return {
            "mode": "macroblocks",
            "profile": "mesh_aligned_regions",
            "chainage_spacing_m": 2.0,
            "lift_height_m": 1000.0,
            "seat": "tied",
            "partition": {
                "chainage_regions": region_count,
                "lift_regions": 1,
                "physical_interfaces": "all_region_boundaries",
            },
        }

    def test_every_wall_tetrahedron_gets_four_private_nodes(self):
        source = self.fixture()
        arrays, manifest = prepare_free_compressed(source)

        self.assertEqual(manifest["wall_blocks"], 2)
        self.assertEqual(manifest["added_wall_nodes"], 8)
        wall = arrays["tetra4_concrete"][:2]
        self.assertFalse(set(wall[0]) & set(wall[1]))
        self.assertTrue(all(len(set(row)) == 4 for row in wall))
        np.testing.assert_array_equal(arrays["tetra4_concrete"][2], source["tetra4_concrete"][2])
        self.assertEqual(len(arrays["seg2_wall_foundation_springs"]), 0)

    def test_internal_and_seat_faces_are_paired_and_exterior_faces_are_remapped(self):
        arrays, manifest = prepare_free_compressed(self.fixture())

        self.assertEqual(manifest["internal_contact_faces"], 1)
        self.assertEqual(manifest["seat_contact_faces"], 1)
        self.assertEqual(len(arrays["tri3_block_contact_mait"]), 1)
        self.assertEqual(len(arrays["tri3_block_contact_escl"]), 1)
        self.assertEqual(len(arrays["tri3_seat_wall"]), 1)
        self.assertEqual(len(arrays["tri3_seat_foundation"]), 1)
        self.assertTrue(set(arrays["tri3_seat_foundation"].ravel()) <= {5, 6, 7, 8})
        self.assertTrue(set(arrays["tri3_upstream"].ravel()) >= {9})
        self.assertEqual(manifest["spring_elements_removed"], 1)
        slave_nodes = []
        for zone in range(int(arrays["block_contact_zone_count"])):
            mait = set(arrays[f"tri3_block_contact_mait_{zone:02d}"].ravel())
            escl = set(arrays[f"tri3_block_contact_escl_{zone:02d}"].ravel())
            self.assertFalse(mait & escl)
            for previous in slave_nodes:
                self.assertFalse(previous & escl)
            slave_nodes.append(escl)

    def test_requires_a_foundation(self):
        arrays = self.fixture()
        arrays["concrete_body_ids"][-1] = 1
        with self.assertRaisesRegex(FreeCompressedMeshError, "foundation"):
            prepare_free_compressed(arrays)

    def test_macroblocks_keep_tetrahedra_connected_inside_each_block(self):
        arrays, manifest = prepare_free_compressed(
            self.fixture(),
            {"mode": "macroblocks", "chainage_spacing_m": 100.0, "lift_height_m": 100.0},
        )
        self.assertEqual(manifest["mode"], "macroblocks")
        self.assertEqual(manifest["internal_contact_faces"], 0)
        self.assertEqual(manifest["wall_blocks"], 1)
        self.assertEqual(len(set(arrays["tetra4_concrete"][0]) & set(arrays["tetra4_concrete"][1])), 3)

    def test_mesh_aligned_regions_assign_every_element_once_and_stay_connected(self):
        source = self.region_fixture()
        arrays, manifest = prepare_free_compressed(
            source, self.region_settings(region_count=3))

        self.assertEqual(manifest["profile"], "mesh_aligned_regions")
        self.assertEqual(manifest["region_count"], 3)
        self.assertLess(manifest["region_count"], manifest["fine_block_count"])
        self.assertEqual(len(arrays["tetra4_concrete"]), len(source["tetra4_concrete"]))
        assignment = arrays["tetrahedron_region_id"]
        self.assertEqual(len(assignment), 6)
        self.assertEqual(sorted(
            row for region in manifest["regions"] for row in region["source_cell_rows"]),
            list(range(6)))
        for region in manifest["regions"]:
            self.assertEqual(region["element_count"], len(region["source_cell_rows"]))
            cells = arrays["tetra4_concrete"][region["source_cell_rows"]]
            adjacency = set(map(int, cells.ravel()))
            seen = {min(adjacency)}
            queue = list(seen)
            while queue:
                node = queue.pop()
                for cell in cells:
                    if node in cell:
                        for neighbour in cell:
                            if int(neighbour) not in seen:
                                seen.add(int(neighbour))
                                queue.append(int(neighbour))
            self.assertEqual(seen, adjacency)

    def test_region_interfaces_are_matching_complete_faces_and_internal_boundaries_stay_continuous(self):
        source = self.region_fixture()
        arrays, manifest = prepare_free_compressed(
            source, self.region_settings(region_count=3))

        master = arrays["tri3_block_contact_mait"]
        slave = arrays["tri3_block_contact_escl"]
        self.assertEqual(len(master), 2)
        self.assertEqual(len(arrays["tri3_continuous_internal"]), 3)
        self.assertEqual(manifest["internal_contact_faces"], 2)
        self.assertEqual(manifest["contact_point_count"], 6)
        self.assertEqual(manifest["continuous_internal_boundary_faces"], 3)
        self.assertEqual(manifest["physical_interfaces"], [
            {"first_region": 0, "second_region": 1, "face_count": 1,
             "contact_point_count": 3, "master_node_count": 3, "slave_node_count": 3},
            {"first_region": 1, "second_region": 2, "face_count": 1,
             "contact_point_count": 3, "master_node_count": 3, "slave_node_count": 3},
        ])
        for first, second in zip(master, slave):
            self.assertFalse(set(first) & set(second))
            np.testing.assert_allclose(
                sorted(tuple(point) for point in arrays["nodes"][first]),
                sorted(tuple(point) for point in arrays["nodes"][second]),
            )
        for face in arrays["tri3_continuous_internal"]:
            owner_rows = [
                index for index, cell in enumerate(source["tetra4_concrete"][:6])
                if set(map(int, face)) <= set(map(int, cell))
            ]
            self.assertEqual(len(owner_rows), 2)
            mapped_faces = []
            for owner in owner_rows:
                positions = {
                    int(node): position
                    for position, node in enumerate(source["tetra4_concrete"][owner])
                }
                mapped_faces.append(tuple(sorted(
                    int(arrays["tetra4_concrete"][owner, positions[int(node)]])
                    for node in face
                )))
            self.assertEqual(mapped_faces[0], mapped_faces[1])
        self.assertEqual(len({
            tuple(sorted(map(int, row)))
            for row in arrays["tetra4_concrete"]
        }), 7)

    def test_region_profile_reduces_contacts_without_changing_support_or_elements(self):
        source = self.region_fixture()
        legacy_settings = {
            "mode": "macroblocks",
            "chainage_spacing_m": 2.0,
            "lift_height_m": 1000.0,
            "seat": "tied",
        }
        legacy, old = prepare_free_compressed(source, legacy_settings)
        regions, new = prepare_free_compressed(
            source, self.region_settings(region_count=3))

        self.assertGreater(old["region_count"], new["region_count"])
        self.assertEqual(old["region_count"], 6)
        self.assertEqual(new["region_count"], 3)
        self.assertEqual(old["internal_contact_faces"], 5)
        self.assertEqual(new["internal_contact_faces"], 2)
        self.assertEqual(old["contact_point_count"], 15)
        self.assertEqual(new["contact_point_count"], 6)
        self.assertGreater(
            old["duplicated_interface_nodes"],
            new["duplicated_interface_nodes"],
        )
        self.assertEqual(
            new["continuous_internal_boundary_faces"], 3)
        self.assertEqual(
            old["concrete_element_count"],
            new["concrete_element_count"],
        )
        self.assertEqual(
            len(legacy["tetra4_concrete"]),
            len(regions["tetra4_concrete"]),
        )
        for generated in (legacy, regions):
            spring_nodes = generated["seg2_wall_foundation_springs"]
            foundation_nodes = set(map(
                int, generated["tetra4_concrete"][-1].ravel()))
            wall_nodes = set(map(
                int, generated["tetra4_concrete"][:-1].ravel()))
            self.assertTrue(set(map(int, spring_nodes[:, 0])) <= wall_nodes)
            self.assertTrue(set(map(int, spring_nodes[:, 1])) <= foundation_nodes)
        np.testing.assert_allclose(
            legacy["interface_stiffness_n_per_m"].sum(axis=0),
            regions["interface_stiffness_n_per_m"].sum(axis=0),
        )

    def test_wall_target_is_reconciled_separately_from_foundation(self):
        topology = {
            "wall_element_count": 150_012,
            "foundation_tetrahedra": 9_120,
            "concrete_element_count": 159_132,
        }
        reconcile_wall_element_target(topology, {
            "geometry": {"target_wall_tetrahedral_elements": 150_000},
        })
        self.assertEqual(topology["wall_element_target"], 150_000)
        self.assertEqual(topology["wall_element_target_delta"], 12)
        self.assertAlmostEqual(
            topology["wall_element_target_relative_delta"], 12 / 150_000)
        self.assertEqual(
            topology["wall_element_count"] + topology["foundation_tetrahedra"],
            topology["concrete_element_count"],
        )

    def test_region_profile_does_not_add_predictor_ties_or_respecify_elements(self):
        source = self.region_fixture()
        arrays, manifest = prepare_free_compressed(
            source, self.region_settings(region_count=3))

        self.assertEqual(arrays["predictor_tie_pairs"].shape, (0, 2))
        self.assertEqual(manifest["wall_element_count"], 6)
        self.assertEqual(manifest["concrete_element_count"], 7)
        self.assertEqual(sum(item["element_count"] for item in manifest["regions"]), 6)
        np.testing.assert_array_equal(
            np.sort(arrays["tetra4_concrete"][-1]),
            np.sort(source["tetra4_concrete"][-1]),
        )
        np.testing.assert_allclose(
            arrays["interface_stiffness_n_per_m"].sum(axis=0),
            source["interface_stiffness_n_per_m"].sum(axis=0),
        )

    def test_generated_command_contains_only_selected_region_contacts(self):
        source = self.region_fixture()
        arrays, topology = prepare_free_compressed(
            source, self.region_settings(region_count=3))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.json"
            config = json.loads(
                (Path(__file__).resolve().parents[1] / "config.json").read_text(
                    encoding="utf-8"))
            config["free_compressed"]["profile"] = "mesh_aligned_regions"
            config["free_compressed"]["partition"] = {
                "chainage_regions": 3,
                "lift_regions": 1,
                "physical_interfaces": "all_region_boundaries",
            }
            config["free_compressed"]["execution_mode"] = "full"
            config["free_compressed"].pop("pre_mumps_capture", None)
            config_path.write_text(json.dumps(config), encoding="utf-8")
            np.savez_compressed(root / "three_body_mesh_arrays.npz", **arrays)
            manifest = {
                "source_config": str(config_path),
                "source_mesh": str(root / "unused.msh"),
                "source_hashes": {
                    "config.json": hashlib.sha256(
                        config_path.read_bytes()).hexdigest(),
                },
                "rigid_seat_sensitivity": False,
                "bedrock_analysis_mode": "elastic_layer",
                "source_pressures": {
                    "UpstreamHydrostaticPressure": {
                        "surface_z_m": 3.0, "gradient_pa_per_m": 9810.0,
                    },
                    "DownstreamTailwater": {
                        "surface_z_m": -27.0, "gradient_pa_per_m": 9810.0,
                    },
                },
                "groups": {
                    "CONCRETE": {"min_xyz_m": [0.0, 0.0, -30.0]},
                    "ROCK_BOTTOM": {"area_m2": 1.0},
                },
                "source_crest_pressure_pa": 29430.0,
                "support_springs": [{
                    "group": "SPR_OUT_00000",
                    "matrix_n_per_m": np.diag([11.0, 22.0, 33.0]).tolist(),
                }],
                "wall_foundation_springs": [{
                    "group": "SPR_WF_00000",
                    "interface": "wall_foundation/test",
                    "tributary_area_m2": 1.0,
                    "stiffness_n_per_m": [2.0, 2.0, 4.8],
                }],
                "wall_foundation_spring_group_all": "WALL_FOUNDATION_SPRINGS",
                "wall_foundation_spring_total_area_m2": 1.0,
                "simplifications_vs_elmer": [],
                "free_compressed": {
                    **topology,
                    "friction": "coulomb",
                    "friction_coefficient": 0.7,
                },
            }
            manifest_path = root / "mesh_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch("Aster.source_contract.audit_source_materials"):
                comm, inputs = render_comm(
                    root, manifest_path, free_compressed=True)
                config["free_compressed"]["execution_mode"] = "gravity_only"
                config_path.write_text(json.dumps(config), encoding="utf-8")
                manifest["source_hashes"]["config.json"] = hashlib.sha256(
                    config_path.read_bytes()).hexdigest()
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                gravity_comm, gravity_inputs = render_comm(
                    root, manifest_path, free_compressed=True)
                config["free_compressed"]["pre_mumps_capture"] = {
                    "enabled": True,
                    "target_node": "N31270",
                    "target_component": "DY",
                }
                config_path.write_text(json.dumps(config), encoding="utf-8")
                manifest["source_hashes"]["config.json"] = hashlib.sha256(
                    config_path.read_bytes()).hexdigest()
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                capture_comm, capture_inputs = render_comm(
                    root, manifest_path, free_compressed=True)
                config["free_compressed"]["pre_mumps_capture"].update({
                    "implementation": "native",
                    "runtime_root": (
                        "/home/aster/lags_build/"
                        "diagnostic-runtime-16.9-capture"),
                })
                config_path.write_text(json.dumps(config), encoding="utf-8")
                manifest["source_hashes"]["config.json"] = hashlib.sha256(
                    config_path.read_bytes()).hexdigest()
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                native_capture_comm, _ = render_comm(
                    root, manifest_path, free_compressed=True)
                del config["free_compressed"]["pre_mumps_capture"]
                config["free_compressed"]["execution_mode"] = "full"
                config_path.write_text(json.dumps(config), encoding="utf-8")
                manifest["source_hashes"]["config.json"] = hashlib.sha256(
                    config_path.read_bytes()).hexdigest()
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                explicit_full_comm, explicit_full_inputs = render_comm(
                    root, manifest_path, free_compressed=True)

        self.assertEqual(inputs["free_compressed"]["seat"], "tied")
        self.assertEqual(inputs["free_compressed"]["region_count"], 3)
        self.assertEqual(inputs["free_compressed"]["contact_faces"], 2)
        self.assertIn(
            "Profile mesh_aligned_regions: 3 wall regions; 2 selected contact faces",
            comm,
        )
        symmetric_k_t_n = (11.0, 0.0, 22.0, 0.0, 0.0, 33.0)
        reconstructed = np.asarray([
            [symmetric_k_t_n[0], symmetric_k_t_n[1], symmetric_k_t_n[3]],
            [symmetric_k_t_n[1], symmetric_k_t_n[2], symmetric_k_t_n[4]],
            [symmetric_k_t_n[3], symmetric_k_t_n[4], symmetric_k_t_n[5]],
        ])
        np.testing.assert_array_equal(
            reconstructed, np.diag([11.0, 22.0, 33.0]))
        self.assertNotEqual(reconstructed[0, 2], 22.0)
        self.assertNotEqual(reconstructed[1, 1], 0.0)
        self.assertIn(
            "CARA='K_T_N', "
            "VALE=(11, 0.0, 22, 0.0, 0.0, 33))",
            comm,
        )
        self.assertNotIn(
            "CARA='K_T_N', "
            "VALE=(11, 0.0, 0.0, 22, 0.0, 33))",
            comm,
        )
        self.assertIn("WALL_FOUNDATION_SPRINGS", comm)
        self.assertNotIn("GROUP_MA_MAIT='SEAT_WALL'", comm)
        self.assertNotIn("PREDICTOR_TIE", comm)
        self.assertNotIn("CONTINUOUS_INTERNAL", comm)
        zone_count = int(arrays["block_contact_zone_count"])
        self.assertEqual(
            comm.count("GROUP_MA_MAIT='BLOCK_CONTACT_MAIT_"), zone_count)
        self.assertEqual(
            comm.count("GROUP_MA_ESCL='BLOCK_CONTACT_ESCL_"), zone_count)
        self.assertEqual(
            gravity_inputs["free_compressed"]["execution_mode"], "gravity_only")
        self.assertEqual(gravity_comm.count("STAT_NON_LINE("), 1)
        self.assertNotIn("WATER_LIST", gravity_comm)
        self.assertNotIn("WATER_RAMP", gravity_comm)
        self.assertNotIn("ETAT_INIT", gravity_comm)
        self.assertNotIn("INST=2.0", gravity_comm)
        self.assertNotIn("_F(CHARGE=PRESSIONS", gravity_comm)
        self.assertNotIn("_F(CHARGE=CREST_SURCHARGE", gravity_comm)
        self.assertIn("RESU = STAT_NON_LINE(", gravity_comm)
        self.assertIn("INST=1.0", gravity_comm)
        self.assertIn(
            "install_pre_mumps_capture(", capture_comm)
        self.assertIn("target_node='N31270'", capture_comm)
        self.assertIn("target_component='DY'", capture_comm)
        self.assertIn(
            "pre_mumps_tangent_capture.npz", capture_comm)
        self.assertIn("uninstall_pre_mumps_capture()", capture_comm)
        self.assertNotIn("_PRE_MUMPS_CAPTURE", capture_comm)
        self.assertNotIn("WATER_LIST", capture_comm)
        self.assertNotIn(
            "install_pre_mumps_capture(", native_capture_comm)
        self.assertNotIn("_CAPTURE_SOURCE_ROOT", native_capture_comm)
        self.assertEqual(native_capture_comm.count("STAT_NON_LINE("), 1)
        self.assertNotIn("WATER_LIST", native_capture_comm)
        self.assertEqual(
            capture_inputs["free_compressed"]["pre_mumps_capture"][
                "target_component"], "DY")
        self.assertEqual(explicit_full_comm, comm)
        self.assertEqual(
            explicit_full_inputs["free_compressed"]["execution_mode"], "full")
        self.assertIn("WATER_LIST", explicit_full_comm)
        self.assertIn("ETAT_INIT", explicit_full_comm)

    def test_gravity_only_solve_preserves_result_and_restart_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            run = output / "run"
            run.mkdir()
            (output / "case.comm").write_text("GRAVITY_ONLY", encoding="utf-8")
            (output / "case_inputs.json").write_text(json.dumps({
                "free_compressed": {
                    "execution_mode": "gravity_only",
                    "expected_gravity_final_instant": 1.0,
                },
            }), encoding="utf-8")
            med = output / "mesh.med"
            med.write_bytes(b"mesh")

            def complete_run(_distribution, _installation, _directory,
                             command, _timeout, _log_path):
                if "run_aster" in command[0]:
                    (run / "result.med").write_bytes(b"result")
                    restart = run / GRAVITY_RESTART_DIR
                    restart.mkdir()
                    for name in NATIVE_RESTART_FILES:
                        (restart / name).write_bytes(name.encode("ascii"))
                else:
                    np.savez_compressed(
                        run / "result_fields.npz",
                        result_time_s=np.asarray(1.0),
                    )
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch(
                    "Aster.free_compressed._wsl_paths",
                    return_value=("installation", med, run)), patch(
                    "Aster.run_case.run_wsl_solver",
                    side_effect=complete_run) as runner:
                result = solve(output, 300)

            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["execution_mode"], "gravity_only")
            self.assertFalse(result["reservoir_started"])
            self.assertEqual(result["final_gravity_instant_s"], 1.0)
            self.assertEqual(
                set(result["restart_evidence"]["files"]),
                set(NATIVE_RESTART_FILES),
            )
            self.assertEqual(runner.call_count, 2)
            export = (run / "free_compressed.export").read_text(encoding="utf-8")
            self.assertIn(f"R base ", export)
            solve_status = json.loads(
                (run / SOLVE_STATUS_NAME).read_text(encoding="utf-8"))
            self.assertEqual(solve_status["status"], "completed")

    def test_gravity_only_failure_stops_before_extraction_or_reservoir(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            run = output / "run"
            run.mkdir()
            (output / "case.comm").write_text("GRAVITY_ONLY", encoding="utf-8")
            (output / "case_inputs.json").write_text(json.dumps({
                "free_compressed": {
                    "execution_mode": "gravity_only",
                    "expected_gravity_final_instant": 1.0,
                },
            }), encoding="utf-8")
            med = output / "mesh.med"
            med.write_bytes(b"mesh")
            with patch(
                    "Aster.free_compressed._wsl_paths",
                    return_value=("installation", med, run)), patch(
                    "Aster.run_case.run_wsl_solver",
                    return_value=subprocess.CompletedProcess([], 1, "", "FACTOR_11"),
                    ) as runner:
                result = solve(output, 300)

            self.assertEqual(result["status"], "failed")
            self.assertIsNone(result["final_gravity_instant_s"])
            self.assertFalse(result["reservoir_started"])
            self.assertEqual(runner.call_count, 1)
            solve_status = json.loads(
                (run / SOLVE_STATUS_NAME).read_text(encoding="utf-8"))
            self.assertEqual(solve_status["status"], "failed")

    def test_native_capture_selects_runtime_and_job_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            run = output / "run"
            run.mkdir()
            (output / "case.comm").write_text(
                "NATIVE_CAPTURE", encoding="utf-8")
            runtime_root = (
                "/home/aster/lags_build/"
                "diagnostic-runtime-16.9-capture")
            (output / "case_inputs.json").write_text(json.dumps({
                "free_compressed": {
                    "execution_mode": "gravity_only",
                    "expected_gravity_final_instant": 1.0,
                    "pre_mumps_capture": {
                        "enabled": True,
                        "implementation": "native",
                        "runtime_root": runtime_root,
                        "target_node": "N31270",
                        "target_component": "DY",
                    },
                },
            }), encoding="utf-8")
            med = output / "mesh.med"
            med.write_bytes(b"mesh")
            with patch(
                    "Aster.free_compressed._wsl_paths",
                    return_value=(runtime_root, med, run)) as paths, patch(
                    "Aster.run_case.run_wsl_solver",
                    return_value=subprocess.CompletedProcess(
                        [], 1, "", "FACTOR_11"),
                    ) as runner:
                result = solve(output, 300)

            self.assertEqual(paths.call_args.args[2], runtime_root)
            command = runner.call_args.args[3]
            self.assertEqual(command[0], "env")
            self.assertTrue(command[1].startswith(
                "LAMB_PRE_MUMPS_PATH=/mnt/"))
            self.assertTrue(command[1].endswith(
                "/run/pre_mumps_tangent_capture.bin"))
            self.assertEqual(command[2], f"{runtime_root}/bin/run_aster")
            self.assertEqual(result["runtime_root"], runtime_root)
            self.assertEqual(
                result["capture_implementation"], "native")
            self.assertTrue(result["capture_path"].endswith(
                "pre_mumps_tangent_capture.bin"))

    def test_contact_tangent_capture_propagates_only_job_scoped_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            run = output / "run"
            run.mkdir()
            (output / "case.comm").write_text(
                "CONTACT_TANGENT_CAPTURE", encoding="utf-8")
            runtime_root = (
                "/home/aster/lags_build/"
                "diagnostic-runtime-16.9-capture")
            (output / "case_inputs.json").write_text(json.dumps({
                "free_compressed": {
                    "execution_mode": "gravity_only",
                    "expected_gravity_final_instant": 1.0,
                    "pre_mumps_capture": {
                        "enabled": True,
                        "mode": "contact_tangent",
                        "implementation": "native",
                        "runtime_root": runtime_root,
                        "target_iteration": 24,
                        "target_instant": 0.2,
                        "target_node": "N57776",
                        "target_component": "LAGS_F1",
                        "output_directory": "run",
                    },
                },
            }), encoding="utf-8")
            med = output / "mesh.med"
            med.write_bytes(b"mesh")
            with patch(
                    "Aster.free_compressed._wsl_paths",
                    return_value=(runtime_root, med, run)), patch(
                    "Aster.run_case.run_wsl_solver",
                    return_value=subprocess.CompletedProcess(
                        [], 1, "", "FACTOR_11"),
                    ) as runner:
                result = solve(output, 300)

            command = runner.call_args.args[3]
            self.assertEqual(command[0], "env")
            self.assertTrue(command[1].startswith(
                "LAMB_PRE_MUMPS_PATH=/mnt/"))
            self.assertEqual(command[2], "LAMB_CONTACT_STATE_CAPTURE=1")
            self.assertEqual(
                command[3], "LAMB_CONTACT_STATE_TARGET_ITERATION=24")
            self.assertEqual(
                command[4], "LAMB_CONTACT_STATE_TARGET_INSTANT=0.2")
            self.assertEqual(
                command[5], "LAMB_CONTACT_STATE_TARGET_NODE=N57776")
            self.assertEqual(
                command[6], "LAMB_CONTACT_STATE_TARGET_COMPONENT=LAGS_F1")
            self.assertEqual(command[7], f"{runtime_root}/bin/run_aster")
            self.assertTrue(command[8].startswith("/mnt/"))
            self.assertTrue(command[8].endswith(
                "/run/free_compressed.export"))
            self.assertFalse(any(item.startswith("LAMB_CONTACT_STATE_PATH=")
                                 for item in command))
            self.assertEqual(result["capture_mode"], "contact_tangent")
            self.assertEqual(result["capture_output_directory"], "run")
            self.assertEqual(result["capture_target_node"], "N57776")
            self.assertEqual(result["capture_target_component"], "LAGS_F1")

    def test_full_solve_export_remains_without_gravity_restart_base(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            run = output / "run"
            run.mkdir()
            (output / "case.comm").write_text("FULL", encoding="utf-8")
            (output / "case_inputs.json").write_text(json.dumps({
                "free_compressed": {"execution_mode": "full"},
            }), encoding="utf-8")
            med = output / "mesh.med"
            med.write_bytes(b"mesh")
            with patch(
                    "Aster.free_compressed._wsl_paths",
                    return_value=("installation", med, run)), patch(
                    "Aster.run_case.run_wsl_solver",
                    return_value=subprocess.CompletedProcess([], 1, "", "failed"),
                    ):
                solve(output, 300)
            export = (run / "free_compressed.export").read_text(encoding="utf-8")
            self.assertNotIn("R base ", export)
            self.assertFalse((run / SOLVE_STATUS_NAME).is_file())

    def test_summary_reports_stress_displacement_and_contact_opening(self):
        arrays, _ = prepare_free_compressed(self.fixture())
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "run").mkdir()
            np.savez_compressed(output / "three_body_mesh_arrays.npz", **arrays)
            (output / "mesh_manifest.json").write_text(json.dumps({
                "free_compressed": {"friction": "coulomb", "friction_coefficient": 0.7},
            }), encoding="utf-8")
            displacement = np.zeros_like(arrays["nodes"])
            for node in np.unique(arrays["tri3_block_contact_escl"]):
                displacement[node, 0] += 0.002
            stress = np.zeros((len(arrays["nodes"]), 6))
            stress[:, 0] = -2.0e6
            np.savez_compressed(
                output / "run" / "result_fields.npz",
                points_m=arrays["nodes"], displacement_m=displacement, stress_pa=stress,
            )
            np.savez_compressed(
                output / "aster_full_displacement.npz",
                coordinates_m=arrays["nodes"], displacement_m=displacement,
            )
            report = summarize(output)
        self.assertGreaterEqual(report["maximum_separation_mm"], 0.0)
        self.assertEqual(report["maximum_compressive_principal_stress"]["value_pa"], -2.0e6)
        self.assertEqual(report["maximum_wall_displacement_m"], 0.002)
        self.assertEqual(report["internal_contact_faces"], 1)


if __name__ == "__main__":
    unittest.main()
