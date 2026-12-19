import tempfile
from pathlib import Path
import unittest

import numpy as np

from Aster.factor11_diagnostics import diagnose


class Factor11DiagnosticTests(unittest.TestCase):
    def test_maps_factor_row_to_support_relation_and_counts_rigid_modes(self):
        arrays = {
            "nodes": np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
            "tetra4_concrete": np.asarray([[0, 1, 2, 3]]),
            "concrete_body_ids": np.asarray([1]),
            "support_interpolation_nodes": np.asarray([0]),
            "support_interpolation_parents": np.asarray([[0, 1, 2]]),
            "support_interpolation_weights": np.asarray([[1., 0., 0.]]),
            "support_nodes": np.asarray([0]),
            "support_matrices_n_per_m": np.ones((1, 3, 3)),
            "block_contact_pairs": np.empty((0, 5), dtype=int),
            "seat_contact_pairs": np.empty((0, 5), dtype=int),
            "block_contact_common_nodes": np.empty(0, dtype=int),
        }
        # One support node creates 3 relations and 6 Lagrange parameters. The
        # failed row is the second parameter of relation DZ.
        log = """
Le système linéaire à résoudre a 8 degrés de liberté:
   - 2 sont des degrés de liberté physiques
   - 6 sont les couples de paramètres de Lagrange associés
     aux 3 relations linéaires dualisées.
(pivot nul ou presque nul) à la ligne 8 qui correspond au degré de liberté donné
"""
        with tempfile.TemporaryDirectory() as temporary:
            arrays_path = Path(temporary) / "arrays.npz"
            log_path = Path(temporary) / "solver.log"
            np.savez_compressed(arrays_path, **arrays)
            log_path.write_text(log, encoding="utf-8")
            report = diagnose(arrays_path, log_path, arrays_path)
        self.assertEqual(report["pivot_location"]["linear_relation"], 3)
        self.assertEqual(report["pivot_location"]["axis"], "DZ")
        self.assertTrue(report["support_trace"]["identical_to_baseline"])
        self.assertEqual(report["frictionless_rigid_motion_bound"]["minimum_unconstrained_rigid_dofs"], 6)


if __name__ == "__main__":
    unittest.main()
