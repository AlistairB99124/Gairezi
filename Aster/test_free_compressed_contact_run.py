import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from Aster.free_compressed_mesh import prepare_free_compressed
from Aster.run_case import run_wsl_solver
from Aster.whole_model_crack import DEFAULT_WSL_DISTRIBUTION, wsl_path


def _comm() -> str:
    return r"""DEBUT(LANG='EN')
MAIL = LIRE_MAILLAGE(FORMAT='MED', UNITE=20, NOM_MED='THREE_BODY')
MAIL = MODI_MAILLAGE(
    reuse=MAIL, MAILLAGE=MAIL,
    ORIE_PEAU_3D=_F(GROUP_MA=(
        'UPSTREAM', 'DOWNSTREAM', 'CREST', 'BLOCK_CONTACT_MAIT_00',
        'BLOCK_CONTACT_ESCL_00', 'SEAT_WALL', 'SEAT_FOUNDATION')))
MODELE = AFFE_MODELE(
    MAILLAGE=MAIL,
    AFFE=_F(GROUP_MA=('CONCRETE', 'UPSTREAM'), PHENOMENE='MECANIQUE', MODELISATION='3D'))
MATER = DEFI_MATERIAU(ELAS=_F(E=35.0e9, NU=0.2, RHO=2400.0))
CHMAT = AFFE_MATERIAU(MAILLAGE=MAIL, AFFE=_F(GROUP_MA='CONCRETE', MATER=MATER))
CONTACT = DEFI_CONTACT(
    MODELE=MODELE, FORMULATION='CONTINUE', FROTTEMENT='COULOMB',
    ALGO_RESO_FROT='NEWTON', CONT_STAT_ELAS=3,
    ZONE=(
        _F(GROUP_MA_MAIT='BLOCK_CONTACT_MAIT_00',
           GROUP_MA_ESCL='BLOCK_CONTACT_ESCL_00',
           ALGO_FROT='STANDARD', SEUIL_INIT=1.e-1, COEF_CONT=1.e2,
           COEF_FROT=1.e5, ADAPTATION='ADAPT_COEF', COULOMB=0.7),
        _F(GROUP_MA_MAIT='SEAT_WALL', GROUP_MA_ESCL='SEAT_FOUNDATION',
           ALGO_FROT='STANDARD', SEUIL_INIT=1.e-1, COEF_CONT=1.e2,
           COEF_FROT=1.e5, ADAPTATION='ADAPT_COEF', COULOMB=0.7)))
FIN()
"""


def has_wsl_aster():
    if os.name != "nt":
        return False
    try:
        from Aster.whole_model_crack import find_linux_installation
        find_linux_installation(DEFAULT_WSL_DISTRIBUTION)
        return True
    except (OSError, RuntimeError):
        return False


@unittest.skipUnless(has_wsl_aster(), "Code_Aster is not installed")
class FreeCompressedContactRunTests(unittest.TestCase):
    def test_coulomb_zones_are_accepted_by_code_aster_16_9(self):
        fixture = {
            "nodes": np.asarray([
                [0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [0., 0., 0.],
                [1., 1., 2.], [0., 0., 1.], [1., 0., 1.], [0., 0., 0.],
                [0., 1., -1.],
            ]),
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
        arrays, _ = prepare_free_compressed(fixture)
        arrays["fixed_support_nodes"] = np.concatenate((
            np.asarray([5, 6, 7, 8], dtype=np.int64),
        ))
        arrays["tangent_support_nodes"] = np.asarray(
            arrays["tetra4_concrete"][:2].ravel(), dtype=np.int64)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            output = Path(temporary)
            arrays_path = output / "three_body_mesh_arrays.npz"
            np.savez_compressed(arrays_path, **arrays)
            (output / "mesh_manifest.json").write_text(
                '{"bedrock_analysis_mode":"elastic_layer"}', encoding="utf-8")
            case = output / "case.comm"
            case.write_text(_comm(), encoding="utf-8")
            med = output / "mesh.med"
            result = output / "result.med"
            distribution = DEFAULT_WSL_DISTRIBUTION
            from Aster.whole_model_crack import find_linux_installation
            root = find_linux_installation(distribution)
            converter = Path(__file__).resolve().parent / "convert_three_body_to_med.py"
            converted = run_wsl_solver(
                distribution, root, output,
                [f"{root}/bin/python3", wsl_path(converter),
                 wsl_path(arrays_path), wsl_path(med)],
                120, output / "conversion.log")
            self.assertEqual(converted.returncode, 0, converted.stdout + converted.stderr)
            export = output / "fixture.export"
            export.write_text("\n".join([
                "P time_limit 300",
                "P memory_limit 4096",
                "P mpi_nbcpu 1",
                "P ncpus 1",
                f"F comm {wsl_path(case)} D 1",
                f"F libr {wsl_path(med)} D 20",
                f"F rmed {wsl_path(result)} R 80",
                "",
            ]), encoding="utf-8")
            solved = run_wsl_solver(
                distribution, root, output,
                [f"{root}/bin/run_aster", wsl_path(export)],
                None, output / "solver.log")
            log = (output / "solver.log").read_text(encoding="utf-8", errors="replace")
            exception = log.rfind("<EXCEPTION>")
            self.assertEqual(
                solved.returncode, 0,
                log[max(0, exception - 1200):exception + 2500]
                if exception >= 0 else log[-8000:]
            )


if __name__ == "__main__":
    unittest.main()
