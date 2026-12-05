"""Full-volume compression/displacement assessment with no practical tensile capacity."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT_ROOT_NAME = "aster_crack_submodel"
REPORT_NAME = "crack_report.json"
SCENARIO_NAME = "Aster_Compression_Only"
CONSTITUTIVE_LAW = "ENDO_LOCA_TC"
PRACTICAL_TENSILE_LIMIT_PA = 100_000.0
NORMALIZED_TENSILE_ENERGY = 4.0
TENSILE_HARDENING = 1.0
VISCOUS_REGULARIZATION_S = 1.0e-3
COMPRESSION_ONSET_FRACTION = 0.4
DEFAULT_THREADS = 8
DEFAULT_MEMORY_MIB = 20480
GRAVITY_LOAD_STEPS = 1
DEFAULT_RELATIVE_RESIDUAL = 5.0e-6
DEFAULT_NEWTON_ITERATIONS = 100
WSL_WORK_ROOT = "/var/tmp/lamb_compression_only"


def enabled(config: dict) -> bool:
    selection = config.get("damage_selection") or {}
    return selection.get("use_compression_only") is True


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def material_parameters(config: dict) -> dict[str, float]:
    concrete = config["material"]["concrete"]
    compressive = float(concrete["compressive_strength_pa"])
    if not math.isfinite(compressive) or compressive <= 0.0:
        raise ValueError("Compression-only analysis requires positive concrete compressive strength")
    return {
        "youngs_modulus_pa": float(concrete["youngs_modulus"]),
        "poissons_ratio": float(concrete["poisson_ratio"]),
        "density": float(concrete["density"]),
        "tensile_limit_pa": PRACTICAL_TENSILE_LIMIT_PA,
        "normalized_tensile_energy": NORMALIZED_TENSILE_ENERGY,
        "tensile_hardening": TENSILE_HARDENING,
        "compression_onset_pa": COMPRESSION_ONSET_FRACTION * compressive,
        "compressive_strength_pa": compressive,
        "viscous_regularization_s": VISCOUS_REGULARIZATION_S,
    }


def _replace_once(source: str, start: str, end: str, replacement: str, label: str) -> str:
    first = source.find(start)
    if first < 0:
        raise ValueError(f"Compression-only case is missing {label} start")
    last = source.find(end, first)
    if last < 0:
        raise ValueError(f"Compression-only case is missing {label} end")
    return source[:first] + replacement + source[last:]


def _linux_report_path(path: Path) -> str:
    text = str(path.resolve())
    windows = PureWindowsPath(text)
    if not windows.drive:
        return text.replace("\\", "/")
    rest = windows.as_posix()[2:]
    return f"/mnt/{windows.drive[0].lower()}{rest}"


def render_case(
    baseline_case: str,
    config: dict,
    report_path: Path,
) -> str:
    parameters = material_parameters(config)
    elastic_groups = (
        "('BEDROCK', 'OUTER_SPRINGS')"
        if (config.get("bedrock_analysis") or {}).get("mode")
        == "full_volume"
        else "'OUTER_SPRINGS'"
    )
    controls = (config.get("fracture_debug") or {}).get("aster") or {}
    relative_residual = float(
        controls.get("relative_residual_tolerance", DEFAULT_RELATIVE_RESIDUAL)
    )
    iterations = max(
        1, int(controls.get("maximum_iterations", DEFAULT_NEWTON_ITERATIONS))
    )

    material = (
        "CONCRETE_MAT = DEFI_MATERIAU(\n"
        "    ELAS=_F(\n"
        f"        E={parameters['youngs_modulus_pa']:.12g},\n"
        f"        NU={parameters['poissons_ratio']:.12g},\n"
        f"        RHO={parameters['density']:.12g},\n"
        "    ),\n"
        "    ENDO_LOCA_TC=_F(\n"
        f"        ENER_TRAC_RUPT_N={parameters['normalized_tensile_energy']:.12g},\n"
        f"        COEF_ECRO_TRAC={parameters['tensile_hardening']:.12g},\n"
        f"        FT={parameters['tensile_limit_pa']:.12g},\n"
        f"        SIGM_COMP_SEUIL={parameters['compression_onset_pa']:.12g},\n"
        f"        FC={parameters['compressive_strength_pa']:.12g},\n"
        f"        TAU_REGU_VISC={parameters['viscous_regularization_s']:.12g},\n"
        "    ),\n"
        ")\n\n"
    )
    case = _replace_once(
        baseline_case,
        "CONCRETE_MAT = DEFI_MATERIAU(",
        "BEDROCK_MAT = DEFI_MATERIAU(",
        material,
        "concrete material",
    )

    solve = f"""
COMPRESSION_RAMP = DEFI_FONCTION(
    NOM_PARA='INST',
    VALE=(0.0, 0.0, 1.0, 1.0),
    PROL_DROITE='CONSTANT',
)
COMPRESSION_TIMES = DEFI_LIST_REEL(
    DEBUT=0.0,
    INTERVALLE=_F(JUSQU_A=1.0, NOMBRE={GRAVITY_LOAD_STEPS}),
)
COMPRESSION_STEPS = DEFI_LIST_INST(
    DEFI_LIST=_F(LIST_INST=COMPRESSION_TIMES),
    ECHEC=_F(ACTION='DECOUPE', SUBD_PAS=4, SUBD_NIVEAU=5),
)
RESU = STAT_NON_LINE(
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM=CARA_ROCK,
    EXCIT=(
        _F(CHARGE=GRAVITE, FONC_MULT=COMPRESSION_RAMP),
        _F(CHARGE=CREST_SURCHARGE, FONC_MULT=COMPRESSION_RAMP),
    ),
    COMPORTEMENT=(
        _F(RELATION='ELAS', GROUP_MA={elastic_groups}),
        _F(
            RELATION='{CONSTITUTIVE_LAW}',
            GROUP_MA=('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION'),
            DEFORMATION='PETIT',
            ITER_INTE_MAXI=20,
            RESI_INTE=1.0e-8,
        ),
    ),
    INCREMENT=_F(LIST_INST=COMPRESSION_STEPS),
    NEWTON=_F(MATRICE='TANGENTE', REAC_ITER=1),
    RECH_LINEAIRE=_F(METHODE='CORDE', ITER_LINE_MAXI=12),
    CONVERGENCE=_F(
        RESI_GLOB_RELA={relative_residual:.12g},
        ITER_GLOB_MAXI={iterations},
    ),
    SOLVEUR=_F(METHODE='MUMPS', NPREC=12),
)
FULL_LOAD_TIMES = DEFI_LIST_REEL(
    DEBUT=1.0,
    INTERVALLE=_F(JUSQU_A=2.0, NOMBRE=1),
)
FULL_LOAD_STEPS = DEFI_LIST_INST(
    DEFI_LIST=_F(LIST_INST=FULL_LOAD_TIMES),
    ECHEC=_F(ACTION='DECOUPE', SUBD_PAS=4, SUBD_NIVEAU=5),
)
RESU = STAT_NON_LINE(
    reuse=RESU,
    MODELE=MODELE,
    CHAM_MATER=CHMAT,
    CARA_ELEM=CARA_ROCK,
    ETAT_INIT=_F(EVOL_NOLI=RESU, INST=1.0),
    EXCIT=(
        _F(CHARGE=GRAVITE, TYPE_CHARGE='FIXE_CSTE'),
        _F(CHARGE=CREST_SURCHARGE, TYPE_CHARGE='FIXE_CSTE'),
        _F(CHARGE=PRESSIONS, TYPE_CHARGE='FIXE_CSTE'),
    ),
    COMPORTEMENT=(
        _F(RELATION='ELAS', GROUP_MA={elastic_groups}),
        _F(
            RELATION='{CONSTITUTIVE_LAW}',
            GROUP_MA=('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION'),
            DEFORMATION='PETIT',
            ITER_INTE_MAXI=20,
            RESI_INTE=1.0e-8,
        ),
    ),
    INCREMENT=_F(LIST_INST=FULL_LOAD_STEPS),
    NEWTON=_F(MATRICE='TANGENTE', PAS_MINI_ELAS=1.0e-8, REAC_ITER=1),
    RECH_LINEAIRE=_F(METHODE='CORDE', ITER_LINE_MAXI=12),
    CONVERGENCE=_F(
        RESI_GLOB_RELA={relative_residual:.12g},
        ITER_GLOB_MAXI={iterations},
    ),
    SOLVEUR=_F(METHODE='MUMPS', NPREC=12),
)

"""
    case = _replace_once(
        case,
        "RESU = MECA_STATIQUE(",
        "RESU = CALC_CHAMP(",
        solve,
        "nonlinear solve",
    )

    report_code = f"""
import json as _compression_json
import numpy as np

def _compression_displacement(field):
    values = np.full((MAIL.getNumberOfNodes(), 3), np.nan)
    for column, component in enumerate(('DX', 'DY', 'DZ')):
        component_values, description = field.getValuesWithDescription([component])
        values[np.asarray(description[0], dtype=np.int64), column] = np.asarray(
            component_values, dtype=float)
    return values

def _compression_group_tensors(field, group):
    cells = np.asarray(MAIL.getCells(group), dtype=np.int64)
    if not len(cells):
        return np.empty((0, 3, 3))
    positions = {{int(cell): row for row, cell in enumerate(cells)}}
    components = ('SIXX', 'SIYY', 'SIZZ', 'SIXY', 'SIXZ', 'SIYZ')
    rows = np.zeros((len(cells), 6))
    counts = np.zeros((len(cells), 6), dtype=np.int64)
    simple = field.toSimpleFieldOnCells()
    for column, component in enumerate(components):
        component_values, description = simple.getValuesWithDescription(
            [component], [group])
        for value, cell in zip(
            np.asarray(component_values, dtype=float),
            np.asarray(description[0], dtype=np.int64),
        ):
            position = positions.get(int(cell))
            if position is not None:
                rows[position, column] += value
                counts[position, column] += 1
    if np.any(counts == 0):
        raise RuntimeError('Compression-only stress is incomplete for group ' + group)
    rows /= counts
    tensors = np.empty((len(cells), 3, 3))
    tensors[:, 0, 0], tensors[:, 1, 1], tensors[:, 2, 2] = rows[:, :3].T
    tensors[:, 0, 1] = tensors[:, 1, 0] = rows[:, 3]
    tensors[:, 0, 2] = tensors[:, 2, 0] = rows[:, 4]
    tensors[:, 1, 2] = tensors[:, 2, 1] = rows[:, 5]
    return tensors

_compression_order = RESU.getLastIndex()
_compression_reached = 1.0
_compression_displacements = _compression_displacement(
    RESU.getField('DEPL', _compression_order))
_compression_stress_parts = [
    _compression_group_tensors(
        RESU.getField('SIEF_ELGA', _compression_order), group)
    for group in ('WALL', 'WALL_TETRA', 'CREST_BODY', 'FOUNDATION')
]
_compression_stress = np.concatenate([
    part for part in _compression_stress_parts if len(part)
])
_compression_principal = np.linalg.eigvalsh(_compression_stress)
_compression_maximum_displacement = float(np.linalg.norm(
    _compression_displacements, axis=1).max())
_compression_minimum_principal = float(_compression_principal[:, 0].min())
_compression_maximum_principal = float(_compression_principal[:, 2].max())
_compression_report = {{
    'schema_version': 1,
    'solver': 'Code_Aster STAT_NON_LINE',
    'analysis_mode': 'compression_only',
    'constitutive_law': '{CONSTITUTIVE_LAW}',
    'engineering_validated': False,
    'status': 'completed',
    'accepted': True,
    'reached_load_factor': _compression_reached,
    'water_depth_m': {float(config['loads']['water_height']) + float(config['loads'].get('overflow_head', 0.0)):.12g},
    'maximum_wall_displacement_m': _compression_maximum_displacement,
    'minimum_principal_stress_pa': _compression_minimum_principal,
    'maximum_principal_tensile_stress_pa': _compression_maximum_principal,
    'maximum_principal_compressive_stress_pa':
        max(0.0, -_compression_minimum_principal),
    'compressive_strength_pa': {parameters['compressive_strength_pa']:.12g},
    'compression_utilization':
        max(0.0, -_compression_minimum_principal)
        / {parameters['compressive_strength_pa']:.12g},
    'practical_tensile_limit_pa': {parameters['tensile_limit_pa']:.12g},
    'normalized_tensile_energy': {parameters['normalized_tensile_energy']:.12g},
    'viscous_regularization_s': {parameters['viscous_regularization_s']:.12g},
    'limitations': [
        'Local distributed damage is not a discrete crack prediction.',
        'Code_Aster requires a positive FT; 100 kPa is a practical cutoff below the 200 kPa nominal material strength.',
        'Tensile localization remains mesh-dependent and is not reported as cracking.',
        'Compression is bounded by the configured material strength.',
    ],
}}
with open({_linux_report_path(report_path)!r}, 'w', encoding='utf-8') as _compression_stream:
    _compression_json.dump(_compression_report, _compression_stream, indent=2)

"""
    marker = "IMPR_RESU("
    position = case.find(marker, case.find("RESU = CALC_CHAMP("))
    if position < 0:
        raise ValueError("Compression-only case is missing result export")
    case = case[:position] + report_code + case[position:]
    return case


def run(
    config_path: Path,
    model_dir: Path,
    baseline_dir: Path,
    output_root: Path,
    *,
    threads: int = DEFAULT_THREADS,
    memory_mib: int = DEFAULT_MEMORY_MIB,
) -> dict:
    from Aster.run_case import run_solver
    from Aster.whole_model_crack import (
        DEFAULT_WSL_DISTRIBUTION,
        DISTRIBUTION_ENVIRONMENT,
        find_linux_installation,
        linux_command,
        wsl_path,
    )
    from Elmer.model_config import load_config

    config_bytes = config_path.read_bytes()
    config = load_config(config_path)
    if not enabled(config):
        raise ValueError("Compression-only analysis requires damage_selection.use_compression_only=true")
    source_mesh = model_dir / "three_body.msh"
    for required in (source_mesh, baseline_dir / "case.comm", baseline_dir / "mesh.med"):
        if not required.is_file():
            raise ValueError(f"Compression-only analysis requires {required}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_root.resolve() / OUTPUT_ROOT_NAME / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_bytes(config_bytes)
    report_path = run_dir / REPORT_NAME
    case_path = run_dir / "case.comm"
    case_path.write_text(
        render_case(
            (baseline_dir / "case.comm").read_text(encoding="utf-8"),
            config,
            report_path,
        ),
        encoding="utf-8",
    )
    mesh_path = run_dir / "mesh.med"
    mesh_path.write_bytes((baseline_dir / "mesh.med").read_bytes())
    manifest = {
        "schema_version": 1,
        "status": "running",
        "scenario_name": SCENARIO_NAME,
        "analysis_scope": "whole_model",
        "analysis_mode": "compression_only",
        "engineering_validated": False,
        "configuration_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "source_mesh_sha256": file_hash(source_mesh),
        "started_at_utc": timestamp,
        "constitutive_law": CONSTITUTIVE_LAW,
        "practical_tensile_limit_pa": PRACTICAL_TENSILE_LIMIT_PA,
    }
    distribution = os.environ.get(DISTRIBUTION_ENVIRONMENT, DEFAULT_WSL_DISTRIBUTION)
    root = find_linux_installation(distribution)
    export_path = run_dir / "compression_only.export"
    export_path.write_text(
        "\n".join((
            f"P memory_limit {memory_mib}",
            "P mpi_nbcpu 1",
            f"P ncpus {threads}",
            f"F comm {wsl_path(case_path)} D 1",
            f"F libr {wsl_path(mesh_path)} D 20",
            f"F rmed {wsl_path(run_dir / 'result.med')} R 80",
            "",
        )),
        encoding="utf-8",
    )
    work = f"{WSL_WORK_ROOT}/{timestamp}"
    started = datetime.now(timezone.utc)
    try:
        completed = run_solver(
            linux_command(
                distribution,
                root,
                run_dir,
                [f"{root}/bin/run_aster", "--wrkdir", work, wsl_path(export_path)],
                threads,
            ),
            run_dir,
            None,
            live_log=run_dir / "solver.live.log",
        )
        (run_dir / "solver.log").write_text(
            completed.stdout + completed.stderr, encoding="utf-8"
        )
        if (
            completed.returncode != 0
            or "<EXCEPTION>" in completed.stdout + completed.stderr
            or not report_path.is_file()
        ):
            raise RuntimeError(
                f"Code_Aster compression-only solve failed with exit {completed.returncode}; "
                "see solver.live.log"
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("accepted") is not True or report.get("status") != "completed":
            raise RuntimeError("Compression-only report does not contain an accepted full-load state")
        manifest.update(
            status="completed_not_engineering_validated",
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            report=REPORT_NAME,
            result_med=str((run_dir / "result.med").resolve()),
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        manifest.update(
            status="failed",
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            error=str(error),
        )
    finally:
        subprocess.run(
            [
                "wsl.exe",
                "-d",
                distribution,
                "--exec",
                "rm",
                "-rf",
                work,
            ],
            capture_output=True,
            timeout=600,
            check=False,
        )
    manifest["runtime_s"] = (
        datetime.now(timezone.utc) - started
    ).total_seconds()
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = run(args.config, args.model, args.baseline, args.output)
    print(
        json.dumps(
            {key: manifest.get(key) for key in ("status", "error", "runtime_s")},
            indent=2,
        )
    )
    if manifest["status"] != "completed_not_engineering_validated":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
