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


if __name__ == "__main__":
    unittest.main()
