"""Calibration and reporting support for Code_Aster ENDO_ORTH_BETON."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np


CALIBRATION_NAME = "endo_orth_beton"
DEFAULT_ALPHA = 0.87
DEFAULT_K2 = 6.0e-4
REFERENCE_YOUNGS_MODULUS_PA = 32.0e9
REFERENCE_TENSILE_STRENGTH_PA = 3.2e6
REFERENCE_COMPRESSIVE_STRENGTH_PA = 31.8e6
REFERENCE_PARAMETERS = {
    "k0_pa": 300.0,
    "k1_pa": 10.5e6,
    "ecrob_pa": 1_000.0,
    "ecrod_pa": 60_000.0,
}
DEFAULT_RELATIVE_TOLERANCE = 0.02

TETRA_MAIL = """\
 TITRE
ENDO_ORTH_BETON CALIBRATION
 FINSF
 %
 COOR_3D
 N0        0.00000000000000E+00  0.00000000000000E+00  0.00000000000000E+00
 N1        1.00000000000000E+00  0.00000000000000E+00  0.00000000000000E+00
 N2        0.00000000000000E+00  1.00000000000000E+00  0.00000000000000E+00
 N3        0.00000000000000E+00  0.00000000000000E+00  1.00000000000000E+00
 FINSF
 %
 TRIA3
 F1       N0       N3       N2
 F2       N0       N1       N3
 F3       N0       N2       N1
 F4       N1       N2       N3
 FINSF
 %
 TETRA4
 VOLUME   N0       N1       N2       N3
 FINSF
 %
 GROUP_NO
 N0
 N0
 FINSF
 %
 GROUP_NO
 N1
 N1
 FINSF
 %
 GROUP_NO
 N2
 N2
 FINSF
 %
 GROUP_NO
 N3
 N3
 FINSF
 %
 GROUP_MA
 VOLUME
 VOLUME
 FINSF
 %
 FIN
"""


@dataclass(frozen=True)
class Parameters:
    alpha: float
    k0_pa: float
    k1_pa: float
    k2: float
    ecrob_pa: float
    ecrod_pa: float

    def scaled(self, tensile: float, compression: float) -> "Parameters":
        return Parameters(
            alpha=self.alpha,
            k0_pa=self.k0_pa * tensile,
            k1_pa=self.k1_pa * compression,
            k2=self.k2,
            ecrob_pa=self.ecrob_pa * tensile,
            ecrod_pa=self.ecrod_pa * compression,
        )

    def adjusted(
        self,
        *,
        k0: float = 1.0,
        ecrob: float = 1.0,
        compression: float = 1.0,
    ) -> "Parameters":
        return Parameters(
            alpha=self.alpha,
            k0_pa=self.k0_pa * k0,
            k1_pa=self.k1_pa * compression,
            k2=self.k2,
            ecrob_pa=self.ecrob_pa * ecrob,
            ecrod_pa=self.ecrod_pa * compression,
        )

    def validate(self) -> None:
        values = asdict(self)
        for name, value in values.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"ENDO_ORTH_BETON {name} must be positive and finite")
        if self.alpha >= 1.0:
            raise ValueError("ENDO_ORTH_BETON alpha must be less than one")


def initial_parameters(
    youngs_modulus_pa: float,
    tensile_strength_pa: float,
    compressive_strength_pa: float,
) -> Parameters:
    """Scale the documented calibration as a starting point, never as a claim of fit."""
    modulus_scale = youngs_modulus_pa / REFERENCE_YOUNGS_MODULUS_PA
    tensile_scale = tensile_strength_pa / REFERENCE_TENSILE_STRENGTH_PA
    compression_scale = compressive_strength_pa / REFERENCE_COMPRESSIVE_STRENGTH_PA
    parameters = Parameters(
        alpha=DEFAULT_ALPHA,
        k0_pa=REFERENCE_PARAMETERS["k0_pa"] * modulus_scale * tensile_scale,
        k1_pa=REFERENCE_PARAMETERS["k1_pa"] * modulus_scale * compression_scale,
        k2=DEFAULT_K2,
        ecrob_pa=REFERENCE_PARAMETERS["ecrob_pa"] * modulus_scale * tensile_scale,
        ecrod_pa=REFERENCE_PARAMETERS["ecrod_pa"] * modulus_scale * compression_scale,
    )
    parameters.validate()
    return parameters


def parameters_from_config(config: dict) -> Parameters:
    selection = config.get("damage_selection") or {}
    values = selection.get("endo_orth_beton") or {}
    if not values:
        concrete = config["material"]["concrete"]
        return initial_parameters(
            float(concrete["youngs_modulus"]),
            float(concrete["tensile_strength_pa"]),
            float(concrete["compressive_strength_pa"]),
        )
    parameters = Parameters(
        alpha=float(values["alpha"]),
        k0_pa=float(values["k0_pa"]),
        k1_pa=float(values["k1_pa"]),
        k2=float(values["k2"]),
        ecrob_pa=float(values["ecrob_pa"]),
        ecrod_pa=float(values["ecrod_pa"]),
    )
    parameters.validate()
    return parameters


def postpeak_tensile_strain(config: dict) -> float:
    """Target strain on a linear 0.5 m-equivalent softening branch."""
    concrete = config["material"]["concrete"]
    youngs = float(concrete["youngs_modulus"])
    tensile = float(concrete["tensile_strength_pa"])
    fracture_energy = float(concrete["cohesive_fracture_energy_j_m2"])
    residual = float(config["residual_target_tensile_stress_pa"])
    crack_width = float(config["geometry"]["global_element_size_m"])
    if not 0.0 < residual < tensile:
        raise ValueError("Post-peak tensile target must be between zero and tensile strength")
    critical_opening = 2.0 * fracture_energy / tensile
    opening_fraction = 1.0 - residual / tensile
    strain = tensile / youngs + opening_fraction * critical_opening / crack_width
    if not 0.0 < strain < 0.002:
        raise ValueError("Derived post-peak tensile strain must lie below 0.002")
    return strain


def calibration_case(
    parameters: Parameters,
    youngs_modulus_pa: float,
    poisson_ratio: float,
    postpeak_strain: float | None = None,
) -> str:
    parameters.validate()
    residual_code = ""
    if postpeak_strain is not None:
        if not 0.0 < postpeak_strain < 0.002:
            raise ValueError("Post-peak calibration strain must lie between zero and 0.002")
        residual_code = f"""
def stress_at(result, strain):
    target_instant = strain / 0.002
    instants = np.asarray(result.getAccessParameters()["INST"], dtype=float)
    indexes = np.asarray(result.getIndexes(), dtype=np.int64)
    position = int(np.argmin(np.abs(instants - target_instant)))
    stress = result.getField("SIEF_ELGA", int(indexes[position]))
    values, unused = stress.getValuesWithDescription(["SIXX"], ["VOLUME"])
    return {{
        "stress_pa": float(values[0]),
        "strain": float(instants[position] * 0.002),
        "instant": float(instants[position]),
    }}
"""
    residual_report = (
        f'    "tensile_postpeak": stress_at(TENSION, {postpeak_strain:.12g}),\n'
        if postpeak_strain is not None
        else ""
    )
    return f"""from code_aster.Commands import *
import json
import numpy as np

DEBUT(LANG="EN")
MAIL = LIRE_MAILLAGE(FORMAT="ASTER", UNITE=20)
MODEL = AFFE_MODELE(
    MAILLAGE=MAIL,
    AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="3D"),
)
MATERIAL = DEFI_MATERIAU(
    ELAS=_F(E={youngs_modulus_pa:.12g}, NU={poisson_ratio:.12g}),
    ENDO_ORTH_BETON=_F(
        ALPHA={parameters.alpha:.12g},
        K0={parameters.k0_pa:.12g},
        K1={parameters.k1_pa:.12g},
        K2={parameters.k2:.12g},
        ECROB={parameters.ecrob_pa:.12g},
        ECROD={parameters.ecrod_pa:.12g},
    ),
)
FIELD = AFFE_MATERIAU(MAILLAGE=MAIL, AFFE=_F(TOUT="OUI", MATER=MATERIAL))
RIGID = AFFE_CHAR_MECA(
    MODELE=MODEL,
    DDL_IMPO=_F(GROUP_NO="N0", DX=0.0, DY=0.0, DZ=0.0),
    LIAISON_DDL=(
        _F(GROUP_NO=("N2", "N1"), DDL=("DX", "DY"), COEF_MULT=(1.0, -1.0), COEF_IMPO=0.0),
        _F(GROUP_NO=("N3", "N1"), DDL=("DX", "DZ"), COEF_MULT=(1.0, -1.0), COEF_IMPO=0.0),
        _F(GROUP_NO=("N3", "N2"), DDL=("DY", "DZ"), COEF_MULT=(1.0, -1.0), COEF_IMPO=0.0),
    ),
)
TIMES = DEFI_LIST_REEL(DEBUT=0.0, INTERVALLE=_F(JUSQU_A=1.0, NOMBRE=200))
STEPS = DEFI_LIST_INST(
    DEFI_LIST=_F(LIST_INST=TIMES),
    ECHEC=_F(ACTION="DECOUPE", SUBD_PAS=4, SUBD_NIVEAU=4),
)
TENSION_FUNCTION = DEFI_FONCTION(
    NOM_PARA="INST", VALE=(0.0, 0.0, 1.0, 0.002), PROL_DROITE="CONSTANT",
)
COMPRESSION_FUNCTION = DEFI_FONCTION(
    NOM_PARA="INST", VALE=(0.0, 0.0, 1.0, 0.012), PROL_DROITE="CONSTANT",
)
TENSION_LOAD = AFFE_CHAR_MECA(MODELE=MODEL, DDL_IMPO=_F(GROUP_NO="N1", DX=1.0))
COMPRESSION_LOAD = AFFE_CHAR_MECA(MODELE=MODEL, DDL_IMPO=_F(GROUP_NO="N1", DX=-1.0))
TENSION = STAT_NON_LINE(
    MODELE=MODEL,
    CHAM_MATER=FIELD,
    EXCIT=(
        _F(CHARGE=RIGID),
        _F(CHARGE=TENSION_LOAD, FONC_MULT=TENSION_FUNCTION),
    ),
    COMPORTEMENT=_F(
        RELATION="ENDO_ORTH_BETON",
        DEFORMATION="PETIT",
        RESI_INTE=1.0e-8,
        ITER_INTE_MAXI=30,
    ),
    INCREMENT=_F(LIST_INST=STEPS),
    NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1),
    CONVERGENCE=_F(RESI_GLOB_RELA=1.0e-7, ITER_GLOB_MAXI=30),
)
COMPRESSION = STAT_NON_LINE(
    MODELE=MODEL,
    CHAM_MATER=FIELD,
    EXCIT=(
        _F(CHARGE=RIGID),
        _F(CHARGE=COMPRESSION_LOAD, FONC_MULT=COMPRESSION_FUNCTION),
    ),
    COMPORTEMENT=_F(
        RELATION="ENDO_ORTH_BETON",
        DEFORMATION="PETIT",
        RESI_INTE=1.0e-8,
        ITER_INTE_MAXI=30,
    ),
    INCREMENT=_F(LIST_INST=STEPS),
    NEWTON=_F(MATRICE="TANGENTE", REAC_ITER=1),
    CONVERGENCE=_F(RESI_GLOB_RELA=1.0e-7, ITER_GLOB_MAXI=30),
)
TENSION = CALC_CHAMP(
    reuse=TENSION,
    RESULTAT=TENSION,
    CONTRAINTE=("SIGM_NOEU",),
)
COMPRESSION = CALC_CHAMP(
    reuse=COMPRESSION,
    RESULTAT=COMPRESSION,
    CONTRAINTE=("SIGM_NOEU",),
)

def peak(result, positive):
    best = None
    for index, instant in zip(
        result.getIndexes(),
        result.getAccessParameters()["INST"],
    ):
        stress = result.getField("SIEF_ELGA", index)
        values, description = stress.getValuesWithDescription(["SIXX"], ["VOLUME"])
        value = float(values[0])
        strength = value if positive else -value
        damage = result.getField("VARI_ELGA", index)
        damage_values = []
        for component in ("V1", "V2", "V3", "V4", "V5", "V6", "V7"):
            component_values, unused = damage.getValuesWithDescription(
                [component], ["VOLUME"])
            damage_values.append(float(component_values[0]))
        if best is None or strength > best["strength_pa"]:
            best = {{
                "strength_pa": strength,
                "instant": float(instant),
                "raw_stress_pa": value,
                "damage": damage_values,
            }}
    return best
{residual_code}

report = {{
    "tensile": peak(TENSION, True),
    "compressive": peak(COMPRESSION, False),
{residual_report}
}}
with open("fort.90", "w", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
FIN()
"""


def evaluate(
    parameters: Parameters,
    youngs_modulus_pa: float,
    poisson_ratio: float,
    output_root: Path,
    postpeak_tensile_strain: float | None = None,
) -> dict:
    """Run one native 17.4 uniaxial tension/compression calibration case."""
    from Aster.run_case import run_solver
    from Aster.whole_model_crack import (
        DEFAULT_WSL_DISTRIBUTION,
        DISTRIBUTION_ENVIRONMENT,
        find_linux_installation,
        linux_command,
        wsl_path,
    )

    parameters.validate()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = (output_root / timestamp).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "calibration.mail").write_text(TETRA_MAIL, encoding="utf-8")
    (run_dir / "calibration.comm").write_text(
        calibration_case(
            parameters,
            youngs_modulus_pa,
            poisson_ratio,
            postpeak_tensile_strain,
        ),
        encoding="utf-8",
    )
    export = run_dir / "calibration.export"
    export.write_text(
        "\n".join(
            (
                "P memory_limit 1024",
                "P mpi_nbcpu 1",
                "P ncpus 1",
                f"F comm {wsl_path(run_dir / 'calibration.comm')} D 1",
                f"F mail {wsl_path(run_dir / 'calibration.mail')} D 20",
                f"F libr {wsl_path(run_dir / 'calibration.json')} R 90",
                "",
            )
        ),
        encoding="utf-8",
    )
    distribution = os.environ.get(DISTRIBUTION_ENVIRONMENT, "Ubuntu")
    root = find_linux_installation(distribution)
    work = f"/var/tmp/lamb_endo_orth_calibration/{timestamp}"
    try:
        completed = run_solver(
            linux_command(
                distribution,
                root,
                run_dir,
                [f"{root}/bin/run_aster", "--wrkdir", work, wsl_path(export)],
                1,
            ),
            run_dir,
            600,
            live_log=run_dir / "solver.live.log",
        )
    finally:
        subprocess.run(
            ["wsl.exe", "-d", distribution, "--exec", "rm", "-rf", work],
            capture_output=True,
            timeout=600,
            check=False,
        )
    (run_dir / "solver.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    report = run_dir / "calibration.json"
    if completed.returncode != 0 or "<EXCEPTION>" in completed.stdout + completed.stderr or not report.is_file():
        raise RuntimeError(
            f"ENDO_ORTH_BETON calibration failed with exit {completed.returncode}; "
            f"see {run_dir / 'solver.live.log'}"
        )
    values = json.loads(report.read_text(encoding="utf-8"))
    result = {
        "parameters": asdict(parameters),
        "tensile_strength_pa": float(values["tensile"]["strength_pa"]),
        "compressive_strength_pa": float(values["compressive"]["strength_pa"]),
        "native": values,
        "run_directory": str(run_dir),
    }
    if postpeak_tensile_strain is not None:
        result["postpeak_tensile_stress_pa"] = abs(
            float(values["tensile_postpeak"]["stress_pa"])
        )
        result["postpeak_tensile_strain"] = float(
            values["tensile_postpeak"]["strain"]
        )
    return result


def calibrate(
    youngs_modulus_pa: float,
    poisson_ratio: float,
    tensile_strength_pa: float,
    compressive_strength_pa: float,
    output_root: Path,
    *,
    postpeak_tensile_strength_pa: float | None = None,
    postpeak_tensile_strain: float | None = None,
    maximum_iterations: int = 5,
    relative_tolerance: float = DEFAULT_RELATIVE_TOLERANCE,
) -> dict:
    """Fit tensile and compression peaks with finite-difference Newton updates."""
    if not 0.0 < relative_tolerance < 1.0:
        raise ValueError("Calibration relative tolerance must lie between zero and one")
    parameters = initial_parameters(
        youngs_modulus_pa, tensile_strength_pa, compressive_strength_pa
    )
    if (postpeak_tensile_strength_pa is None) != (postpeak_tensile_strain is None):
        raise ValueError("Post-peak tensile strength and strain must be provided together")
    if postpeak_tensile_strength_pa is not None:
        if not 0.0 < postpeak_tensile_strength_pa < tensile_strength_pa:
            raise ValueError("Post-peak tensile strength must be below the tensile peak")
        targets = np.array([
            tensile_strength_pa,
            postpeak_tensile_strength_pa,
            compressive_strength_pa,
        ])
    else:
        targets = np.array([tensile_strength_pa, compressive_strength_pa], dtype=float)
    history = []
    for iteration in range(maximum_iterations + 1):
        measured = evaluate(
            parameters,
            youngs_modulus_pa,
            poisson_ratio,
            output_root,
            postpeak_tensile_strain,
        )
        strength_values = [
            measured["tensile_strength_pa"],
            *(
                [measured["postpeak_tensile_stress_pa"]]
                if postpeak_tensile_strength_pa is not None
                else []
            ),
            measured["compressive_strength_pa"],
        ]
        strengths = np.asarray(strength_values, dtype=float)
        residual = np.log(strengths / targets)
        error = np.abs(strengths / targets - 1.0)
        history.append({**measured, "iteration": iteration, "relative_error": error.tolist()})
        if float(error.max()) <= relative_tolerance:
            result = {
                "status": "completed",
                "target_tensile_strength_pa": tensile_strength_pa,
                "target_postpeak_tensile_strength_pa": postpeak_tensile_strength_pa,
                "postpeak_tensile_strain": postpeak_tensile_strain,
                "target_compressive_strength_pa": compressive_strength_pa,
                "parameters": asdict(parameters),
                "measured_tensile_strength_pa": float(strengths[0]),
                "measured_postpeak_tensile_strength_pa": (
                    float(strengths[1])
                    if postpeak_tensile_strength_pa is not None
                    else None
                ),
                "measured_compressive_strength_pa": float(strengths[-1]),
                "relative_error": error.tolist(),
                "history": history,
            }
            (output_root / "calibration_result.json").write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            return result
        if iteration == maximum_iterations:
            break

        perturbation = math.log(1.05)
        k0_probe = evaluate(
            parameters.adjusted(k0=math.exp(perturbation)),
            youngs_modulus_pa,
            poisson_ratio,
            output_root,
            postpeak_tensile_strain,
        )
        tension_parameters = [k0_probe]
        if postpeak_tensile_strength_pa is not None:
            tension_parameters.append(
                evaluate(
                    parameters.adjusted(ecrob=math.exp(perturbation)),
                    youngs_modulus_pa,
                    poisson_ratio,
                    output_root,
                    postpeak_tensile_strain,
                )
            )
        compression_probe = evaluate(
            parameters.adjusted(compression=math.exp(perturbation)),
            youngs_modulus_pa,
            poisson_ratio,
            output_root,
            postpeak_tensile_strain,
        )
        probes = [*tension_parameters, compression_probe]
        jacobian = np.column_stack([
            (
                np.log(
                    np.asarray(
                        [
                            probe["tensile_strength_pa"],
                            *(
                                [probe["postpeak_tensile_stress_pa"]]
                                if postpeak_tensile_strength_pa is not None
                                else []
                            ),
                            probe["compressive_strength_pa"],
                        ],
                        dtype=float,
                    )
                    / targets
                )
                - residual
            )
            / perturbation
            for probe in probes
        ])
        try:
            update = np.linalg.solve(jacobian, -residual)
        except np.linalg.LinAlgError as error:
            raise RuntimeError("ENDO_ORTH_BETON calibration Jacobian is singular") from error
        update = np.clip(update, -0.7, 0.7)
        if postpeak_tensile_strength_pa is not None:
            parameters = parameters.adjusted(
                k0=float(math.exp(update[0])),
                ecrob=float(math.exp(update[1])),
                compression=float(math.exp(update[2])),
            )
        else:
            parameters = parameters.adjusted(
                k0=float(math.exp(update[0])),
                ecrob=float(math.exp(update[0])),
                compression=float(math.exp(update[1])),
            )

    raise RuntimeError(
        "ENDO_ORTH_BETON calibration did not reach "
        f"the {relative_tolerance:.1%} strength tolerance; "
        f"last relative errors were {error.tolist()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relative-tolerance", type=float, default=DEFAULT_RELATIVE_TOLERANCE)
    args = parser.parse_args()
    from Elmer.model_config import load_config

    config = load_config(args.config)
    concrete = config["material"]["concrete"]
    postpeak_strain = postpeak_tensile_strain(config)
    args.output.mkdir(parents=True, exist_ok=True)
    result = calibrate(
        float(concrete["youngs_modulus"]),
        float(concrete["poisson_ratio"]),
        float(concrete["tensile_strength_pa"]),
        float(concrete["compressive_strength_pa"]),
        args.output,
        postpeak_tensile_strength_pa=float(config["residual_target_tensile_stress_pa"]),
        postpeak_tensile_strain=postpeak_strain,
        relative_tolerance=args.relative_tolerance,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
