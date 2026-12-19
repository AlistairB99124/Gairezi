import unittest
import tempfile
import json
from pathlib import Path

import numpy as np

from Aster.free_compressed_mesh import (
    FreeCompressedMeshError,
    prepare_free_compressed,
)
from Aster.free_compressed import summarize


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
