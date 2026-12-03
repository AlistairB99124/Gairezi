"""Run an intact elastic solve at final reservoir depth for cohesive-bank screening."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np

from Aster.generate_three_body_case import generate
from Aster.run_case import run_case
from Elmer.reservoir_loading import reservoir_loading


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def resolved_loading(source: Path, config: dict):
    loading = reservoir_loading(config)
    if loading is None:
        raise ValueError("Reservoir elastic screening requires reservoir_filling mode")
    with np.load(source / "three_body_mesh_arrays.npz", allow_pickle=False) as data:
        points = np.asarray(data["nodes"], dtype=float)
        crest_faces = [
            np.asarray(data[key], dtype=np.int64).reshape(-1)
            for key in (
                "tri3_crest", "quad4_crest", "quad8_crest",
            )
            if key in data and len(data[key])
        ]
        if not crest_faces:
            raise ValueError("Reservoir elastic screening lacks exterior crest faces")
        crest_nodes = np.unique(np.concatenate(crest_faces))
        crest_z = points[crest_nodes, 2]
    if not np.allclose(crest_z, crest_z.max(), rtol=0.0, atol=1e-7):
        raise ValueError("Reservoir crest faces are not a single raised elevation")
    return replace(loading, crest_z_m=float(crest_z.max()))


def prepare_manifest(source: Path, output: Path, config: dict) -> dict:
    loading = resolved_loading(source, config)
    manifest = json.loads(
        (source / "mesh_manifest.json").read_text(encoding="utf-8")
    )
    pressures = manifest.get("source_pressures")
    if not isinstance(pressures, dict):
        raise ValueError("Aster baseline lacks saved source-pressure provenance")
    upstream = pressures.get("UpstreamHydrostaticPressure")
    downstream = pressures.get("DownstreamTailwater")
    if not isinstance(upstream, dict) or not isinstance(downstream, dict):
        raise ValueError("Aster baseline lacks upstream/downstream pressure provenance")
    surface_z_m = loading.surface_z(loading.final_water_depth_m)
    for pressure in (upstream, downstream):
        pressure["gradient_pa_per_m"] = loading.gradient_pa_per_m
    upstream["surface_z_m"] = surface_z_m
    downstream["surface_z_m"] = loading.tailwater_surface_z_m
    manifest["source_crest_pressure_pa"] = loading.crest_pressure(
        loading.final_water_depth_m
    )
    manifest["apply_hydraulic"] = True
    manifest["reservoir_elastic_screening"] = {
        "water_depth_m": loading.final_water_depth_m,
        "water_surface_z_m": surface_z_m,
    }
    write_json(output / "mesh_manifest.json", manifest)
    return manifest


def run(
    baseline: Path,
    output: Path,
    config: dict,
    *,
    time_limit_s: int | None,
    runtime: str = "wsl",
) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Reservoir elastic screening output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    source = baseline / "three_body_mesh_arrays.npz"
    if not source.is_file():
        raise FileNotFoundError(source)
    shutil.copy2(source, output / source.name)
    prepare_manifest(baseline, output, config)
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
        export_name="01_reservoir_elastic_screening",
        time_limit_s=time_limit_s,
        runtime=runtime,
    )
    if result.get("status") != "completed":
        raise RuntimeError(result.get("message") or "Reservoir Aster screening failed")
    loading = resolved_loading(baseline, config)
    inputs = json.loads((output / "case_inputs.json").read_text(encoding="utf-8"))
    if (
        float(inputs["water_pressure_gradient_pa_per_m"])
        != loading.gradient_pa_per_m
        or float(inputs["overflow_surcharge_pa"])
        != loading.crest_pressure(loading.final_water_depth_m)
    ):
        raise ValueError("Reservoir Aster case does not contain the final-depth loads")
    result.update(
        apply_hydraulic=True,
        screened_water_depth_m=loading.final_water_depth_m,
    )
    write_json(output / "reservoir_screening_manifest.json", result)
    return result
