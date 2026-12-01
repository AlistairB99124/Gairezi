"""Run the native Aster elastic model with hydraulic loads removed for facet screening."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from Aster.generate_three_body_case import generate
from Aster.run_case import run_case


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare_gravity_only_manifest(source: Path, output: Path) -> dict:
    manifest = json.loads((source / "mesh_manifest.json").read_text(encoding="utf-8"))
    pressures = manifest.get("source_pressures")
    if not isinstance(pressures, dict):
        raise ValueError("Aster baseline lacks saved source-pressure provenance")
    for name in ("UpstreamHydrostaticPressure", "DownstreamTailwater"):
        pressure = pressures.get(name)
        if not isinstance(pressure, dict):
            raise ValueError(f"Aster baseline lacks {name} provenance")
        pressure["gradient_pa_per_m"] = 0.0
    manifest["source_crest_pressure_pa"] = 0.0
    manifest["apply_hydraulic"] = False
    write_json(output / "mesh_manifest.json", manifest)
    return manifest


def run(
    baseline: Path,
    output: Path,
    *,
    time_limit_s: int | None,
    runtime: str = "wsl",
) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Gravity-only screening output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("three_body_mesh_arrays.npz",):
        source = baseline / name
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, output / name)
    prepare_gravity_only_manifest(baseline, output)
    generate(
        case_path=output / "case.comm",
        inputs_path=output / "case_inputs.json",
        mesh_manifest_path=output / "mesh_manifest.json",
        linear_solver="MULT_FRONT",
    )
    result = run_case(
        case_path=output / "case.comm",
        output_dir=output,
        mesh_dir=output,
        arrays_filename="three_body_mesh_arrays.npz",
        converter_filename="convert_three_body_to_med.py",
        export_name="01_gravity_only_screening",
        time_limit_s=time_limit_s,
        runtime=runtime,
    )
    if result.get("status") != "completed":
        raise RuntimeError(result.get("message") or "Gravity-only Aster screening failed")
    inputs = json.loads((output / "case_inputs.json").read_text(encoding="utf-8"))
    if (
        float(inputs["water_pressure_gradient_pa_per_m"]) != 0.0
        or float(inputs["overflow_surcharge_pa"]) != 0.0
    ):
        raise ValueError("Gravity-only Aster case still contains exterior hydraulic load")
    result["apply_hydraulic"] = False
    write_json(output / "gravity_screening_manifest.json", result)
    return result
