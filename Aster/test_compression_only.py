import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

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
IMPR_RESU(
    FORMAT='MED',
    UNITE=80,
    RESU=_F(RESULTAT=RESU, NOM_CHAM=('DEPL', 'SIGM_NOEU')),
)
FIN()
"""
JOINT_BASE_CASE = """
DEBUT(LANG='EN')
MAIL = MODI_MAILLAGE(
    reuse=MAIL,
    MAILLAGE=MAIL,
    ORIE_PEAU_3D=_F(GROUP_MA=('UPSTREAM', 'DOWNSTREAM', 'CREST')),
)
MODELE = AFFE_MODELE(
    MAILLAGE=MAIL,
    AFFE=(
        _F(GROUP_MA='OUTER_SPRINGS', PHENOMENE='MECANIQUE', MODELISATION='DIS_T'),
        _F(GROUP_MA='WALL_FOUNDATION_SPRINGS', PHENOMENE='MECANIQUE', MODELISATION='DIS_T'),
    ),
)
CONCRETE_MAT = DEFI_MATERIAU(
    ELAS=_F(E=35e9, NU=.2, RHO=2300),
)
BEDROCK_MAT = DEFI_MATERIAU(
    ELAS=_F(E=50e9, NU=.25, RHO=2700),
)
CHMAT = AFFE_MATERIAU(
    MAILLAGE=MAIL,
    AFFE=(
        _F(GROUP_MA=('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION'), MATER=CONCRETE_MAT),
        _F(GROUP_MA='BEDROCK', MATER=BEDROCK_MAT),
    ),
)
GRAVITE = AFFE_CHAR_MECA(MODELE=MODELE)
PRESSIONS = AFFE_CHAR_MECA(MODELE=MODELE)
CREST_SURCHARGE = AFFE_CHAR_MECA(MODELE=MODELE)
CARA_ROCK = AFFE_CARA_ELEM(
    MODELE=MODELE,
    DISCRET=(
        _F(GROUP_MA='K_IF_00000', REPERE='GLOBAL', CARA='K_T_D_L', VALE=(1e8, 1e8, 1e9)),
        _F(GROUP_MA='K_OUT_00000', REPERE='GLOBAL', CARA='K_T_N', SYME='NON', VALE=(1e8,)*9),
    ),
)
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
        "residual_target_tensile_stress_pa": 800_000.0,
        "geometry": {
            "global_element_size_m": 0.5,
            "wall": {"height_m": 30.0},
        },
        "material": {
            "concrete": {
                "youngs_modulus": 35.0e9,
                "poisson_ratio": 0.2,
                "density": 2300.0,
                "tensile_strength_pa": 2.0e6,
                "compressive_strength_pa": 30.0e6,
                "cohesive_fracture_energy_j_m2": 150.0,
            }
        },
        "loads": {"water_height": 30.0, "overflow_head": 3.0},
        "bedrock_analysis": {"mode": "full_volume"},
        "damage_selection": {"use_compression_only": True},
        "fracture_debug": {"aster": {"maximum_iterations": 100}},
    }


class CompressionOnlyTests(unittest.TestCase):
    def test_one_joint_report_values_replace_nan_with_null(self):
        values = compression_only.finite_float_list_or_none(
            np.asarray([0.0, np.nan, 1.5, np.inf])
        )
        self.assertEqual(values, [0.0, None, 1.5, None])
        json.dumps({"values": values}, allow_nan=False)

    def test_runtime_regionalization_passes_current_job_config(self):
        draft = config()
        draft["damage_selection"].update(
            use_bonded_wall_regions=True,
            damaged_downstream_joints_m={
                "joint_1": 80,
                "joint_2": 90,
                "joint_3": 100,
                "joint_4": 110,
                "joint_5": 120,
            },
            damaged_downstream_depth_m=3.0,
        )
        arrays = {"marker": np.asarray(1)}
        expected = {"result": np.asarray(2)}
        with mock.patch(
            "Aster.wall_regions.add_bonded_wall_regions",
            return_value=expected,
        ) as partition:
            result = compression_only.configured_wall_regions(arrays, draft)
        partition.assert_called_once_with(arrays, draft)
        self.assertIs(result, expected)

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
        self.assertIn("CONTRAINTE=('SIGM_NOEU',)", case)
        self.assertIn("CRITERES=('SIEQ_NOEU',)", case)
        self.assertIn(
            "RESU=_F(RESULTAT=RESU, INST=2.0, "
            "NOM_CHAM=('DEPL', 'SIGM_NOEU', "
            "'SIEQ_NOEU'))",
            case,
        )
        self.assertNotIn("CONTRAINTE=('SIEF_ELGA', 'SIGM_NOEU')", case)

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

    def test_endo_orth_beton_uses_calibrated_pilot_and_damage_report(self):
        draft = config()
        draft["damage_selection"].update(
            compression_constitutive_law="ENDO_ORTH_BETON",
            endo_orth_beton={
                "alpha": 0.87,
                "k0_pa": 106.7042755495647,
                "k1_pa": 9679533.250611031,
                "k2": 0.0006,
                "ecrob_pa": 355.680918498549,
                "ecrod_pa": 55311.618574920176,
            },
        )
        case = compression_only.render_case(
            BASE_CASE, draft, Path("C:/Temp/compression_report.json")
        )
        compile(case, "compression_endo_orth.comm", "exec")
        self.assertIn("ENDO_ORTH_BETON=_F(", case)
        self.assertIn("TYPE='PRED_ELAS'", case)
        self.assertIn(
            "GROUP_MA=('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION'),",
            case,
        )
        self.assertIn("TYPE_CHARGE='FIXE_PILO'", case)
        self.assertEqual(case.count("FIXE_PILO"), 1)
        self.assertIn("RECU_FONCTION(", case)
        self.assertIn("NOM_PARA_RESU='ETA_PILOTAGE'", case)
        self.assertIn(".Valeurs()", case)
        self.assertIn("'status': (", case)
        self.assertIn("'capacity_limit' if _compression_pilot_descending", case)
        self.assertIn("'last_piloted_load_factor': _compression_last_reached", case)
        self.assertIn(
            "'stop_reason': (", case
        )
        self.assertIn(
            "_compression_maximum_principal <= 840000", case
        )
        self.assertIn("'tension_residual_limit'", case)
        self.assertIn("'maximum_damage_components'", case)
        self.assertIn("'postpeak_tensile_target_pa': 800000", case)
        self.assertIn("'postpeak_calibration_strain': 0.000237142857143", case)
        self.assertIn("'calibrated_tensile_strength_pa': 2000000", case)
        self.assertNotIn("TAU_REGU_VISC", case)

    def test_unknown_compression_law_is_rejected(self):
        draft = config()
        draft["damage_selection"]["compression_constitutive_law"] = "ENDO_BAD"
        with self.assertRaisesRegex(ValueError, "compression_constitutive_law"):
            compression_only.render_case(
                BASE_CASE, draft, Path("C:/Temp/compression_report.json")
            )

    def test_wall_foundation_joint_replaces_springs_and_reports_opening(self):
        draft = config()
        draft["damage_selection"].update(
            compression_constitutive_law="ENDO_ORTH_BETON",
            use_wall_foundation_joint=True,
            wall_foundation_crack_mode="upstream_heel_depth",
            heel_crack_depth_m=1.0,
            endo_orth_beton={
                "alpha": 0.87,
                "k0_pa": 103.91371458895924,
                "k1_pa": 9676828.160547769,
                "k2": 0.0006,
                "ecrob_pa": 449.94887894844123,
                "ecrod_pa": 55296.16091741581,
            },
        )
        case = compression_only.render_case(
            JOINT_BASE_CASE,
            draft,
            Path("C:/Temp/compression_report.json"),
            gravity_spring_lines=[
                "        _F(GROUP_MA='SPR_WF_00000', REPERE='GLOBAL', "
                "CARA='K_T_D_L', VALE=(1, 1, 1)),"
            ],
            crack_spring_lines=[
                "        _F(GROUP_MA='SPR_WF_00000', REPERE='GLOBAL', "
                "CARA='K_T_D_L', VALE=(0.001, 0.001, 0.001)),"
            ],
            heel_contact_pairs=[[1, 2]],
            heel_contact_normals=[[0.0, 0.0, 1.0]],
            crest_node_ids=[1],
            controlled_crack_initial_state={
                "initial_state": "closed",
                "initial_opening_m": 0.0,
            },
        )
        compile(case, "compression_heel_joint.comm", "exec")
        self.assertNotIn("DEFI_CONTACT(", case)
        self.assertNotIn("CONTACT=HEEL_CONTACT", case)
        self.assertEqual(
            compression_only.residual_stiffness_fraction(draft), 0.1
        )
        self.assertIn("WALL_FOUNDATION_SPRINGS", case)
        self.assertIn("CARA='K_T_D_L'", case)
        self.assertNotIn("MODELISATION='3D_JOINT'", case)
        self.assertIn("'maximum_wall_foundation_opening_m'", case)
        self.assertNotIn("TYPE='PRED_ELAS'", case)
        self.assertIn("CARA_ROCK_GRAVITY", case)
        self.assertNotIn(
            "_F(GROUP_MA='K_IF_00000', REPERE='GLOBAL', CARA='K_T_D_L'",
            case.split("CARA_ROCK = AFFE_CARA_ELEM(", 1)[1],
        )
        self.assertIn("activation_normal_jump_m", case)
        self.assertIn("Crack_Opening_M", case)
        self.assertIn("Crack_Opening_Vector_M", case)
        self.assertIn("Crack_Opening_Direction", case)
        self.assertIn("_relative_heel_contact_vector", case)
        self.assertIn("_pair_relative_vector.get(", case)
        self.assertIn("_pair_relative_vector", case)
        self.assertNotIn("* _point_normal[int(node)]", case)
        self.assertIn("result.vtu", case)
        self.assertIn("_display_crack_coordinates", case)
        self.assertIn("_pair_interface_ids", case)
        self.assertIn("Controlled_Crack_Interface", case)
        self.assertIn("format=\"binary\"", case)
        self.assertIn("POINT_DATA", case)
        self.assertIn("np.max([_node_opening", case)
        self.assertIn("minimum_wall_foundation_opening_m", case)
        self.assertIn("prescribed_initial_wall_foundation_opening_m", case)
        self.assertIn("TYPE_CHARGE='FIXE_CSTE'", case)
        self.assertIn("'mechanism_limit'", case)
        self.assertIn("small_strain_displacement_valid", case)

    def test_zero_heel_depth_defines_no_crack(self):
        draft = config()
        draft["damage_selection"].update(
            use_wall_foundation_joint=True,
            wall_foundation_crack_mode="upstream_heel_depth",
            heel_crack_depth_m=0.0,
        )
        self.assertFalse(compression_only.heel_joint_enabled(draft))
        case = compression_only.render_case(
            JOINT_BASE_CASE,
            draft,
            Path("C:/Temp/compression_report.json"),
        )
        compile(case, "compression_no_heel_joint.comm", "exec")
        self.assertNotIn("DEFI_CONTACT(", case)
        self.assertNotIn("maximum_wall_foundation_opening_m", case)

    def test_zero_vertical_depth_defines_no_crack(self):
        draft = config()
        draft["damage_selection"].update(
            use_wall_foundation_joint=True,
            wall_foundation_crack_mode="vertical_downstream",
            vertical_crack_chainage_m=97.0,
            vertical_crack_depth_m=0.0,
        )
        self.assertFalse(compression_only.heel_joint_enabled(draft))

    def test_horizontal_and_vertical_cracks_can_be_enabled_together(self):
        draft = config()
        draft["damage_selection"].update(
            use_wall_foundation_joint=True,
            wall_foundation_crack_mode="upstream_heel_depth",
            heel_crack_depth_m=4.5,
            use_vertical_wall_joint=True,
            vertical_crack_chainage_m=97.0,
            vertical_crack_depth_m=2.0,
        )
        self.assertTrue(compression_only.heel_joint_enabled(draft))
        self.assertTrue(compression_only.vertical_joint_enabled(draft))
        self.assertTrue(compression_only.controlled_joint_enabled(draft))

    def test_all_downstream_element_edges_has_depth_only_mode(self):
        draft = config()
        draft["damage_selection"].update(
            use_downstream_wall_cracking=True,
            use_all_downstream_element_edges=True,
            downstream_crack_radial_depth_m=2.0,
        )
        self.assertTrue(compression_only.vertical_joint_enabled(draft))
        self.assertTrue(compression_only.controlled_joint_enabled(draft))

    def test_downstream_z_contour_uses_shared_enable_and_depth(self):
        draft = config()
        draft["damage_selection"].update(
            use_downstream_wall_cracking=True,
            use_downstream_z_crack=True,
            downstream_crack_z_m=-17.5,
            downstream_crack_radial_depth_m=2.0,
        )
        self.assertTrue(compression_only.vertical_joint_enabled(draft))
        self.assertTrue(compression_only.controlled_joint_enabled(draft))

    def test_unilateral_downstream_joints_are_rendered_as_contact(self):
        draft = config()
        draft["damage_selection"].update(
            compression_constitutive_law="ENDO_ORTH_BETON",
            use_wall_foundation_joint=True,
            wall_foundation_crack_mode="upstream_heel_depth",
            heel_crack_depth_m=1.0,
            use_downstream_wall_cracking=True,
            use_all_downstream_element_edges=True,
            downstream_crack_radial_depth_m=4.5,
            endo_orth_beton={
                "alpha": 0.87,
                "k0_pa": 103.91371458895924,
                "k1_pa": 9676828.160547769,
                "k2": 0.0006,
                "ecrob_pa": 449.94887894844123,
                "ecrod_pa": 55296.16091741581,
            },
        )
        case = compression_only.render_case(
            JOINT_BASE_CASE,
            draft,
            Path("C:/Temp/compression_unilateral.comm"),
            gravity_spring_lines=(
                "        _F(GROUP_MA='SPR_WF_00000', REPERE='GLOBAL', "
                "CARA='K_T_D_L', VALE=(1, 1, 1)),",
            ),
            crack_spring_lines=(
                "        _F(GROUP_MA='SPR_WF_00000', REPERE='GLOBAL', "
                "CARA='K_T_D_L', VALE=(0.1, 0.1, 0.1)),",
            ),
            heel_contact_pairs=[[1, 2]],
            heel_contact_normals=[[0.0, 0.0, 1.0]],
            crest_node_ids=[1],
            controlled_crack_initial_state={
                "initial_state": "closed",
                "initial_opening_m": 0.0,
                "unilateral_joint_cell_count": 1,
                "pair_prescribed_openings_m": [0.0],
                "formation_interfaces": [{
                    "interface_id": 2,
                    "interface_name": "downstream_wall_region_joint_1",
                    "opening_m": 0.1,
                    "normal": [1.0, 0.0, 0.0],
                }],
            },
        )

        compile(case, "compression_unilateral.comm", "exec")
        self.assertIn("MODELISATION='3D_JOINT'", case)
        self.assertIn("JOINT_MECA_FROT", case)
        self.assertIn("GROUP_MA='JOINTS'", case)
        self.assertIn("CRACK_FORMATION = AFFE_CHAR_MECA(", case)
        self.assertIn("CRK_SLAVE_00002", case)
        self.assertIn("CRACK_FORMATION_RAMP", case)
        self.assertIn("if 0:", case)
        self.assertNotIn("RELATION='ENDO_ORTH_BETON'", case)
        self.assertIn("maximum_downstream_joint_normal_traction_pa", case)
        self.assertIn("_interface_name, {}", case)
        self.assertNotIn("_interface_name, {{}}", case)
        gravity_block = case.split("RESU = STAT_NON_LINE(", 1)[1].split(
            "FULL_LOAD_TIMES", 1
        )[0]
        full_block = case.split("FULL_LOAD_TIMES", 1)[1]
        self.assertIn(
            "RELATION='ELAS'", gravity_block
        )
        self.assertIn(
            "RELATION='ELAS'", full_block
        )
        self.assertIn("ITER_INTE_MAXI=100", case)
        self.assertIn("SUBD_NIVEAU=8", case)
        self.assertIn("CHARGE=PRESSIONS, FONC_MULT=HYDRAULIC_RAMP", case)
        self.assertEqual(case.count("RELATION='JOINT_MECA_FROT'"), 2)
        self.assertIn("JUSQU_A=2.0, NOMBRE=40", case)
        self.assertEqual(case.count("METHODE='CORDE'"), 2)

    def test_wall_region_joints_use_controlled_spring_openings(self):
        draft = config()
        draft["damage_selection"].update(
            compression_constitutive_law="ENDO_ORTH_BETON",
            use_bonded_wall_regions=True,
            wall_region_joints_to_crack=[True, False, True, False, False],
            wall_region_crack_opening_m=0.004,
            downstream_crack_radial_depth_m=2.0,
            endo_orth_beton={
                "alpha": 0.87,
                "k0_pa": 103.91371458895924,
                "k1_pa": 9676828.160547769,
                "k2": 0.0006,
                "ecrob_pa": 449.94887894844123,
                "ecrod_pa": 55296.16091741581,
            },
        )
        case = compression_only.render_case(
            JOINT_BASE_CASE,
            draft,
            Path("C:/Temp/compression_region_joints.comm"),
            gravity_spring_lines=(
                "        _F(GROUP_MA='SPR_WF_00000', REPERE='GLOBAL', "
                "CARA='K_T_D_L', VALE=(1, 1, 1)),",
            ),
            crack_spring_lines=(
                "        _F(GROUP_MA='SPR_WF_00000', REPERE='GLOBAL', "
                "CARA='K_T_D_L', VALE=(0.1, 0.1, 0.1)),",
            ),
            heel_contact_pairs=[[1, 2], [3, 4]],
            heel_contact_normals=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            crest_node_ids=[1],
            controlled_crack_initial_state={
                "initial_state": "uniform_prescribed_opening",
                "initial_opening_m": 0.004,
                "pair_prescribed_openings_m": [0.004, 0.004],
                "pair_interfaces": [
                    "downstream_horizontal_1",
                    "downstream_horizontal_2",
                ],
                "pair_interface_ids": [2, 3],
            },
        )

        compile(case, "compression_region_joints.comm", "exec")
        self.assertNotIn("MODELISATION='3D_JOINT'", case)
        self.assertNotIn("JOINT_MECA_FROT", case)
        self.assertIn("WALL_FOUNDATION_SPRINGS", case)
        self.assertIn("0.004", case)
        self.assertIn("pair_prescribed_openings_m", case)
        self.assertIn("_relative_heel_contact_vector += (", case)
        self.assertEqual(
            compression_only.residual_stiffness_fraction(draft), 0.1
        )

    def test_all_edge_compaction_is_persisted_before_med_conversion(self):
        arrays = {
            "interface_stiffness_n_per_m": np.asarray(
                [[10.0, 20.0, 30.0], [10.0, 20.0, 30.0]],
                dtype=float,
            ),
            "compact_interface_spring_groups": np.asarray(False),
        }
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "joint_mesh_arrays.npz"
            compression_only.persist_joint_mesh_arrays(
                archive_path,
                arrays,
                compact_all_edge_groups=True,
                selected_spring_rows={1},
                residual_fraction=0.1,
            )
            with np.load(archive_path, allow_pickle=True) as saved:
                self.assertTrue(bool(saved["compact_interface_spring_groups"]))
                np.testing.assert_array_equal(
                    saved["interface_compact_group_ids"], [0, 1]
                )
                np.testing.assert_allclose(
                    saved["interface_compact_crack_stiffness_n_per_m"],
                    [[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]],
                )


if __name__ == "__main__":
    unittest.main()
