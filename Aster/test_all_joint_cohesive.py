from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from Aster.all_joint_cohesive import (
    _selected_candidate_mask,
    _jointing_selection_enabled,
    postprocess,
)
from Aster.automatic_cohesive import STATUS_NAME, STEPS_NAME


class AllJointCohesiveReportTests(unittest.TestCase):
    def test_complete_bank_expands_configured_ceiling(self):
        from Aster.all_joint_cohesive import _selected_candidate_mask

        arrays = {
            "hexa8_wall": np.zeros((5, 8), dtype=np.int64),
            "wall_element_joint_cell_pairs": np.asarray([
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 4],
            ]),
            "all_joint_face_normals": np.tile(
                np.asarray([[1.0, 0.0, 0.0]]), (4, 1)
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory)
            np.savez(
                baseline / "aster_result_fields.npz",
                wall_cell_stress_pa=np.tile(np.eye(3), (5, 1, 1)),
            )
            mask = _selected_candidate_mask(
                baseline, arrays, maximum_candidates=1
            )
        np.testing.assert_array_equal(mask, np.ones(4, dtype=bool))

    def test_wall_foundation_face_maps_to_one_wall_owner(self):
        from Aster.all_joint_cohesive import _wall_face_owner_indices

        arrays = {
            "hexa8_wall": np.asarray([[
                0, 1, 2, 3, 4, 5, 6, 7
            ]]),
            "tetra4_wall": np.empty((0, 4), dtype=np.int64),
        }
        owners = _wall_face_owner_indices(
            arrays, np.asarray([[0, 3, 4]])
        )
        np.testing.assert_array_equal(owners, [0])

    def test_aster_baseline_selection_map_uses_native_wall_stress(self):
        from Aster.baseline_selection_map import build

        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory)
            run = baseline / "run"
            run.mkdir()
            config_path = baseline / "config.json"
            config_path.write_text(
                (Path(__file__).resolve().parents[1] / "config.json")
                .read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (baseline / "mesh_manifest.json").write_text(
                json.dumps({"source_config": str(config_path)}),
                encoding="utf-8",
            )
            points = np.asarray([
                [0.0, 80.0, -30.0],
                [20.0, 77.46, -20.0],
                [40.0, 69.28, -10.0],
            ])
            stress = np.zeros((3, 6), dtype=float)
            stress[:, 0] = [1.0e6, 9.0e6, 2.0e6]
            np.savez(
                run / "aster_result_fields.npz",
                points_m=points,
                stress_pa=stress,
                body_1_mask=np.ones(3, dtype=bool),
            )

            result = build(baseline)

        self.assertEqual(
            result["source"], "accepted_code_aster_elastic_baseline"
        )
        self.assertAlmostEqual(
            result["peaks"][0]["value_mpa"], 9.0
        )
        self.assertAlmostEqual(
            result["peaks"][0]["z_m"], -20.0
        )

    def test_jointing_selection_follows_damage_selection(self):
        self.assertTrue(_jointing_selection_enabled({}))
        self.assertTrue(
            _jointing_selection_enabled(
                {"damage_selection": {"enabled": True}}
            )
        )
        self.assertFalse(
            _jointing_selection_enabled(
                {"damage_selection": {"enabled": False}}
            )
        )

    def test_generated_jointing_case_uses_sparse_med_archives(self):
        from Aster.cohesive_continuation import RUNTIME_ROUND

        self.assertIn("med_archive_interval", RUNTIME_ROUND)
        self.assertIn("if archive_med:", RUNTIME_ROUND)
        self.assertIn("'med_archived': bool(archive_med)", RUNTIME_ROUND)

    def test_candidate_mask_keeps_every_selected_concrete_face(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory)
            np.savez(
                baseline / "aster_result_fields.npz",
                wall_cell_stress_pa=np.asarray([
                    np.eye(3) * 2.0e6,
                    np.eye(3) * 2.0e6,
                ]),
            )
            arrays = {
                "wall_element_joint_cell_pairs": np.asarray([
                    [0, 1],
                    [0, 2],
                ]),
                "all_joint_face_normals": np.asarray([
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                ]),
                "hexa8_wall": np.zeros((3, 8), dtype=np.int64),
            }

            candidate = _selected_candidate_mask(
                baseline, arrays, maximum_candidates=10
            )

        np.testing.assert_array_equal(candidate, [True, True])
        self.assertTrue(np.isfinite(
            arrays["wall_element_joint_baseline_traction_pa"][0]
        ))
        self.assertTrue(np.isfinite(
            arrays["wall_element_joint_baseline_traction_pa"][1]
        ))

    def test_reports_the_face_with_the_largest_normal_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            run.mkdir()
            inputs = {
                "schema_version": 1,
                "candidate_faces": 2,
                "load_factors": [0.5, 1.0],
                "joint": {
                    "elastic_limit_opening_m": 1.0e-6,
                    "crack_water_pressure": False,
                    "continuation": {
                        "candidate_joint_count": 1024,
                        "maximum_active_joints": 64,
                        "target_pa": 800000.0,
                    },
                },
            }
            (root / "all_joint_cohesive_inputs.json").write_text(
                json.dumps(inputs), encoding="utf-8"
            )
            np.savez(
                root / "three_body_mesh_arrays.npz",
                all_joint_face_centroids_m=np.asarray([
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                ]),
                all_joint_face_normals=np.asarray([
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ]),
                all_joint_body_pairs=np.asarray([
                    [1, 2],
                    [7, 8],
                ]),
                all_joint_face_areas_m2=np.asarray([0.25, 0.5]),
            )
            np.savez(
                run / STEPS_NAME,
                load_factor=np.asarray([0.5, 1.0]),
                damage_state=np.asarray([
                    [0.0, 0.0],
                    [1.2, 2.0],
                ]),
                normal_jump_m=np.asarray([
                    [-1.0e-5, 2.0e-6],
                    [4.0e-5, 7.0e-4],
                ]),
                normal_traction_pa=np.asarray([
                    [0.0, 1.0],
                    [2.0e6, 1.0e5],
                ]),
            )
            (run / STATUS_NAME).write_text(
                json.dumps({
                    "status": "completed",
                    "continuation_stop_reason": "active_joint_limit",
                    "activation_history_complete": False,
                    "reached_water_depth_m": 33.0,
                    "target_water_depth_m": 33.0,
                    "activation_warnings": [
                        "Eligible dormant facets remain."
                    ],
                    "continuation_rounds": [{
                        "active_faces": 64,
                        "new_eligible_faces": 215,
                        "maximum_principal_tensile_stress_pa": 1968695.0,
                    }],
                }), encoding="utf-8"
            )

            report = postprocess(root)

        self.assertEqual(report["maximum_opening"]["face_id"], 1)
        self.assertEqual(report["maximum_opening"]["body_pair"], [7, 8])
        self.assertEqual(report["maximum_opening"]["centroid_m"], [4.0, 5.0, 6.0])
        self.assertAlmostEqual(report["maximum_opening"]["opening_mm"], 0.7)
        self.assertEqual(report["opening_counts"]["separated_faces"], 1)
        self.assertEqual(report["steps"][1]["initiated_faces"], 2)
        self.assertFalse(report["activation_history_complete"])
        self.assertEqual(report["continuation_stop_reason"], "active_joint_limit")
        self.assertEqual(report["active_candidate_faces"], 64)
        self.assertEqual(
            report["jointing_outcome"]["eligible_unresolved_faces"], 215
        )
        self.assertFalse(
            report["jointing_outcome"]["residual_target_reached"]
        )


if __name__ == "__main__":
    unittest.main()
