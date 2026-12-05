import json
from pathlib import Path
import unittest

from Aster import compression_only


BASE_CASE = """
DEBUT(LANG='EN')
CONCRETE_MAT = DEFI_MATERIAU(
    ELAS=_F(E=35e9, NU=.2, RHO=2300),
)

BEDROCK_MAT = DEFI_MATERIAU(
    ELAS=_F(E=50e9, NU=.25, RHO=2700),
)
GRAVITE = AFFE_CHAR_MECA(MODELE=MODELE)
PRESSIONS = AFFE_CHAR_MECA(MODELE=MODELE)
CREST_SURCHARGE = AFFE_CHAR_MECA(MODELE=MODELE)
RESU = MECA_STATIQUE(
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM=CARA_ROCK,
)
RESU = CALC_CHAMP(
    reuse=RESU,
    RESULTAT=RESU,
    CONTRAINTE=('SIEF_ELGA', 'SIGM_NOEU'),
)
IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=RESU))
FIN()
"""


def config() -> dict:
    return {
        "material": {
            "concrete": {
                "youngs_modulus": 35.0e9,
                "poisson_ratio": 0.2,
                "density": 2300.0,
                "compressive_strength_pa": 30.0e6,
            }
        },
        "loads": {"water_height": 30.0, "overflow_head": 3.0},
        "bedrock_analysis": {"mode": "full_volume"},
        "damage_selection": {"use_compression_only": True},
        "fracture_debug": {"aster": {"maximum_iterations": 100}},
    }


class CompressionOnlyTests(unittest.TestCase):
    def test_mode_is_opt_in(self):
        draft = config()
        self.assertTrue(compression_only.enabled(draft))
        draft["damage_selection"]["use_compression_only"] = False
        self.assertFalse(compression_only.enabled(draft))

    def test_material_uses_small_positive_practical_tensile_limit(self):
        material = compression_only.material_parameters(config())
        self.assertGreater(material["tensile_limit_pa"], 0.0)
        self.assertLess(
            material["tensile_limit_pa"],
            0.01 * material["compressive_strength_pa"],
        )
        self.assertLess(
            material["compression_onset_pa"],
            material["compressive_strength_pa"],
        )

    def test_generated_case_replaces_cohesive_workflow_with_full_volume_damage(self):
        report = Path("C:/Temp/compression_report.json")
        case = compression_only.render_case(BASE_CASE, config(), report)
        compile(case, "compression.comm", "exec")
        self.assertIn("ENDO_LOCA_TC", case)
        self.assertIn("STAT_NON_LINE", case)
        self.assertNotIn("TYPE='PRED_ELAS'", case)
        self.assertNotIn("TYPE_CHARGE='FIXE_PILO'", case)
        self.assertIn(
            "_F(CHARGE=CREST_SURCHARGE, TYPE_CHARGE='FIXE_CSTE')", case
        )
        self.assertIn("FULL_LOAD_TIMES", case)
        self.assertIn("JUSQU_A=2.0, NOMBRE=1", case)
        self.assertNotIn("CZM_LIN_REG", case)
        self.assertNotIn("3D_JOINT", case)
        self.assertIn("GROUP_MA=('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION')", case)
        self.assertIn("FT=100000", case)
        self.assertNotIn("SIGM_REFE", case)
        self.assertNotIn("VARI_REFE", case)
        self.assertIn("/mnt/c/Temp/compression_report.json", case)
        self.assertIn("'analysis_mode': 'compression_only'", case)

    def test_elastic_layer_case_omits_missing_bedrock_group(self):
        draft = config()
        draft["bedrock_analysis"]["mode"] = "elastic_layer"
        case = compression_only.render_case(
            BASE_CASE, draft, Path("C:/Temp/compression_report.json")
        )
        self.assertIn(
            "_F(RELATION='ELAS', GROUP_MA='OUTER_SPRINGS')", case
        )
        self.assertNotIn(
            "RELATION='ELAS', GROUP_MA=('BEDROCK', 'OUTER_SPRINGS')", case
        )

    def test_zero_tensile_strength_is_rejected_before_generation(self):
        draft = config()
        draft["material"]["concrete"]["compressive_strength_pa"] = 0.0
        with self.assertRaisesRegex(ValueError, "compressive strength"):
            compression_only.material_parameters(draft)


if __name__ == "__main__":
    unittest.main()
