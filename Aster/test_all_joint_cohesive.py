from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from Aster.all_joint_cohesive import postprocess
from Aster.automatic_cohesive import STATUS_NAME, STEPS_NAME


class AllJointCohesiveReportTests(unittest.TestCase):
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
                json.dumps({"status": "completed"}), encoding="utf-8"
            )

            report = postprocess(root)

        self.assertEqual(report["maximum_opening"]["face_id"], 1)
        self.assertEqual(report["maximum_opening"]["body_pair"], [7, 8])
        self.assertEqual(report["maximum_opening"]["centroid_m"], [4.0, 5.0, 6.0])
        self.assertAlmostEqual(report["maximum_opening"]["opening_mm"], 0.7)
        self.assertEqual(report["opening_counts"]["separated_faces"], 1)
        self.assertEqual(report["steps"][1]["initiated_faces"], 2)


if __name__ == "__main__":
    unittest.main()
