import unittest
from pathlib import Path

from Aster import endo_orth_beton
from Elmer.model_config import load_config


class EndoOrthBetonTests(unittest.TestCase):
    def test_reference_strength_seed_is_scaled_in_pa(self):
        parameters = endo_orth_beton.initial_parameters(35.0e9, 2.0e6, 30.0e6)
        self.assertAlmostEqual(parameters.k0_pa, 205.078125)
        self.assertAlmostEqual(parameters.k1_pa, 10_834_316.03773585)
        self.assertAlmostEqual(parameters.ecrob_pa, 683.59375)
        self.assertAlmostEqual(parameters.ecrod_pa, 61_910.377358490564)
        self.assertEqual(parameters.alpha, 0.87)
        self.assertEqual(parameters.k2, 6.0e-4)

    def test_explicit_calibration_parameters_override_strength_seed(self):
        config = {
            "material": {
                "concrete": {
                    "youngs_modulus": 35.0e9,
                    "tensile_strength_pa": 2.0e6,
                    "compressive_strength_pa": 30.0e6,
                }
            },
            "damage_selection": {
                "endo_orth_beton": {
                    "alpha": 0.86,
                    "k0_pa": 200.0,
                    "k1_pa": 10.0e6,
                    "k2": 5.0e-4,
                    "ecrob_pa": 600.0,
                    "ecrod_pa": 60.0e3,
                }
            },
        }
        parameters = endo_orth_beton.parameters_from_config(config)
        self.assertEqual(parameters.alpha, 0.86)
        self.assertEqual(parameters.k0_pa, 200.0)
        self.assertEqual(parameters.ecrod_pa, 60.0e3)

    def test_calibration_case_records_both_strength_curves_and_damage(self):
        parameters = endo_orth_beton.initial_parameters(35.0e9, 2.0e6, 30.0e6)
        case = endo_orth_beton.calibration_case(parameters, 35.0e9, 0.2)
        compile(case, "endo_orth_calibration.comm", "exec")
        self.assertIn("ENDO_ORTH_BETON=_F(", case)
        self.assertIn("TENSION = STAT_NON_LINE(", case)
        self.assertIn("COMPRESSION = STAT_NON_LINE(", case)
        self.assertIn('"tensile": peak(TENSION, True)', case)
        self.assertIn('"compressive": peak(COMPRESSION, False)', case)
        self.assertIn("V7", case)

    def test_fracture_energy_sets_postpeak_calibration_strain(self):
        config = {
            "geometry": {"global_element_size_m": 0.5},
            "material": {
                "concrete": {
                    "youngs_modulus": 35.0e9,
                    "tensile_strength_pa": 2.0e6,
                    "cohesive_fracture_energy_j_m2": 150.0,
                }
            },
            "residual_target_tensile_stress_pa": 0.8e6,
        }
        strain = endo_orth_beton.postpeak_tensile_strain(config)
        self.assertAlmostEqual(strain, 0.00023714285714285713)
        parameters = endo_orth_beton.initial_parameters(35.0e9, 2.0e6, 30.0e6)
        case = endo_orth_beton.calibration_case(
            parameters, 35.0e9, 0.2, strain
        )
        compile(case, "endo_orth_postpeak_calibration.comm", "exec")
        self.assertIn('"tensile_postpeak": stress_at(TENSION', case)

    def test_invalid_parameters_are_rejected(self):
        parameters = endo_orth_beton.Parameters(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        with self.assertRaisesRegex(ValueError, "alpha"):
            parameters.validate()
        parameters = endo_orth_beton.Parameters(0.87, 0.0, 1.0, 1.0, 1.0, 1.0)
        with self.assertRaisesRegex(ValueError, "k0_pa"):
            parameters.validate()

    def test_repository_config_selects_verified_endo_orth_calibration(self):
        config = load_config(Path(__file__).resolve().parents[1] / "config.json")
        self.assertEqual(
            config["material"]["concrete"]["tensile_strength_pa"],
            2.0e6,
        )
        self.assertEqual(
            config["damage_selection"]["compression_constitutive_law"],
            "ENDO_ORTH_BETON",
        )
        parameters = endo_orth_beton.parameters_from_config(config)
        self.assertAlmostEqual(parameters.k0_pa, 64.03878406749661)
        self.assertAlmostEqual(parameters.k1_pa, 9_689_062.134414412)


if __name__ == "__main__":
    unittest.main()
