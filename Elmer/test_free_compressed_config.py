import copy
import json
from pathlib import Path
import unittest

from Elmer.model_config import ConfigurationValidationError, validate_config


CONFIG = Path(__file__).resolve().parents[1] / "config.json"


class FreeCompressedConfigTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads(CONFIG.read_text(encoding="utf-8"))

    def test_default_is_coulomb_tied_seat_and_external_only(self):
        result = validate_config(copy.deepcopy(self.payload))
        self.assertTrue(result["free_compressed"]["enabled"])
        self.assertEqual(result["free_compressed"]["mode"], "macroblocks")
        self.assertEqual(result["free_compressed"]["chainage_spacing_m"], 5.0)
        self.assertEqual(result["free_compressed"]["lift_height_m"], 1000.0)
        self.assertEqual(result["free_compressed"]["contact"]["friction"], "coulomb")
        self.assertEqual(result["free_compressed"]["contact"]["coefficient"], 0.7)
        self.assertEqual(result["free_compressed"]["seat"], "tied")
        self.assertEqual(result["free_compressed"]["water"]["mode"], "external_upstream_only")
        self.assertEqual(
            result["free_compressed"]["profile"], "mesh_aligned_regions")
        self.assertEqual(
            result["free_compressed"]["execution_mode"], "gravity_only")
        self.assertEqual(
            result["free_compressed"]["partition"], {
                "chainage_regions": 6,
                "lift_regions": 1,
                "physical_interfaces": "all_region_boundaries",
            })

    def test_rejects_friction_or_internal_water(self):
        for path in ("friction", "water"):
            with self.subTest(path=path):
                payload = copy.deepcopy(self.payload)
                if path == "friction":
                    payload["free_compressed"]["contact"]["friction"] = "invalid"
                else:
                    payload["free_compressed"]["water"]["mode"] = "internal_openings"
                with self.assertRaises(ConfigurationValidationError):
                    validate_config(payload)

    def test_mesh_aligned_profile_is_optional_and_strict(self):
        payload = copy.deepcopy(self.payload)
        payload["free_compressed"]["profile"] = "mesh_aligned_regions"
        payload["free_compressed"]["partition"] = {
            "chainage_regions": 6,
            "lift_regions": 1,
            "physical_interfaces": "all_region_boundaries",
        }
        result = validate_config(payload)
        self.assertEqual(
            result["free_compressed"]["profile"], "mesh_aligned_regions")
        self.assertEqual(
            result["free_compressed"]["partition"]["chainage_regions"], 6)

        payload["free_compressed"]["partition"]["physical_interfaces"] = "selected"
        with self.assertRaises(ConfigurationValidationError):
            validate_config(payload)

    def test_legacy_profile_rejects_unused_partition(self):
        payload = copy.deepcopy(self.payload)
        payload["free_compressed"]["profile"] = "legacy_macroblocks"
        with self.assertRaises(ConfigurationValidationError):
            validate_config(payload)

    def test_gravity_only_execution_mode_is_optional_and_strict(self):
        payload = copy.deepcopy(self.payload)
        payload["free_compressed"]["execution_mode"] = "gravity_only"
        result = validate_config(payload)
        self.assertEqual(
            result["free_compressed"]["execution_mode"], "gravity_only")

        payload["free_compressed"]["execution_mode"] = "gravity_then_stop_maybe"
        with self.assertRaises(ConfigurationValidationError):
            validate_config(payload)

    def test_pre_mumps_capture_is_opt_in_and_job_scoped(self):
        payload = copy.deepcopy(self.payload)
        payload["free_compressed"]["execution_mode"] = "gravity_only"
        payload["free_compressed"]["pre_mumps_capture"] = {
            "enabled": True,
            "target_node": "N31270",
            "target_component": "DY",
        }
        result = validate_config(payload)
        self.assertTrue(
            result["free_compressed"]["pre_mumps_capture"]["enabled"])

        payload["free_compressed"]["execution_mode"] = "full"
        with self.assertRaises(ConfigurationValidationError):
            validate_config(payload)

    def test_capture_is_disabled_when_legacy_config_omits_it(self):
        payload = copy.deepcopy(self.payload)
        payload["free_compressed"].pop("pre_mumps_capture")
        result = validate_config(payload)
        self.assertNotIn("pre_mumps_capture", result["free_compressed"])

    def test_contact_tangent_capture_is_strict_and_job_local(self):
        payload = copy.deepcopy(self.payload)
        payload["free_compressed"]["execution_mode"] = "gravity_only"
        payload["free_compressed"]["pre_mumps_capture"] = {
            "enabled": True,
            "mode": "contact_tangent",
            "implementation": "native",
            "runtime_root": "/home/aster/lags_build/diagnostic-runtime-16.9-capture",
            "target_iteration": 24,
            "target_instant": 0.2,
            "target_node": "N57776",
            "target_component": "LAGS_F1",
            "output_directory": "run",
        }
        result = validate_config(payload)
        capture = result["free_compressed"]["pre_mumps_capture"]
        self.assertEqual(capture["mode"], "contact_tangent")
        self.assertEqual(capture["target_component"], "LAGS_F1")

        invalid_values = {
            "target_component": "DY",
            "target_node": "N31270",
            "target_iteration": -1,
            "target_instant": -0.1,
            "output_directory": "/tmp/out",
            "implementation": "python",
        }
        for name, value in invalid_values.items():
            with self.subTest(name=name):
                invalid = copy.deepcopy(payload)
                invalid["free_compressed"]["pre_mumps_capture"][name] = value
                with self.assertRaises(ConfigurationValidationError):
                    validate_config(invalid)


if __name__ == "__main__":
    unittest.main()
