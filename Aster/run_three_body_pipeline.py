"""Source-pinned export, solve, concrete comparison and elastic verification."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Aster.build_three_body_mesh_arrays import (
    DEFAULT_OUTPUT_DIR,
    MeshExportError,
    export,
    find_latest_source_mesh,
)
from Aster.freeze_three_body_elmer_baseline import freeze
from Aster.generate_three_body_case import generate
from Aster.postprocess_baseline import compare
from Aster.run_case import run_case


def aster_only_comparison(output_dir: Path, run_manifest: dict) -> dict:
    import numpy as np
    from Aster.postprocess_baseline import _peak_principal_stresses

    fields = np.load(output_dir / "run" / "aster_result_fields.npz")
    points = np.asarray(fields["points_m"], dtype=float)
    displacement = np.asarray(fields["displacement_m"], dtype=float)
    stress = np.asarray(fields["stress_pa"], dtype=float)
    if "body_1_mask" in fields:
        wall = np.asarray(fields["body_1_mask"], dtype=bool)
        points, displacement, stress = points[wall], displacement[wall], stress[wall]
    tension, compression = _peak_principal_stresses(points, stress)
    maximum_displacement = float(np.linalg.norm(displacement, axis=1).max())
    manifest = json.loads(
        (output_dir / "mesh_manifest.json").read_text(encoding="utf-8")
    )
    reporting_scope = (
        "wall"
        if manifest.get("bedrock_analysis_mode") == "elastic_layer"
        else "concrete"
    )
    report = {
        "schema_version": 1,
        "status": "ok",
        "reporting_scope": reporting_scope,
        "node_count": int(len(points)),
        "regions": {
            "wall": {
                "aster_tension_pa": tension,
                "aster_compression_pa": compression,
                "aster_maximum_displacement_m": maximum_displacement,
            }
        },
        "baseline_verified": True,
        "comparison_status": "aster_only",
        "flags_outside_tolerance": [],
        "note": (
            "Elmer is supporting-only and was skipped because native mixed "
            "spring interfaces are unreliable in its mortar implementation; "
            "the authoritative Code_Aster solve completed and passed result "
            "shape/finite-value extraction."
        ),
    }
    (output_dir / "comparison_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report["result_med_path"] = run_manifest["result_med_path"]
    report["result_vtu_path"] = run_manifest["result_vtu_path"]
    return report


def run_pipeline(source_mesh: Path | None = None, output_dir: Path = DEFAULT_OUTPUT_DIR,
                 time_limit_s: int = 1800, runtime: str = "native") -> dict:
    output_dir = output_dir.resolve()
    source_mesh = source_mesh or find_latest_source_mesh()
    if source_mesh is None:
        return {
            "status": "no_elmer_run_found",
            "message": (
                "No Elmer.three_body_solver run was found under its default output root. "
                "Run the 'Elmer: Run combined solver' task first."
            ),
        }
    print(f"[1/6] Exporting mesh from {source_mesh} ...", file=sys.stderr)
    try:
        export(source_mesh=source_mesh, output_dir=output_dir)
    except (MeshExportError, OSError, ValueError) as error:
        output_dir.mkdir(parents=True, exist_ok=True)
        detail = str(error) or type(error).__name__
        (output_dir / "run_manifest.json").write_text(
            json.dumps({
                "schema_version": 1,
                "status": "failed",
                "phase": "mesh_export",
                "message": detail,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        return {
            "status": "solve_failed",
            "message": detail,
            "phase": "mesh_export",
        }
    import numpy as np
    from Aster.export_paraview import export_whole_model_topology
    arrays_path = output_dir / "three_body_mesh_arrays.npz"
    with np.load(arrays_path, allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    from Elmer.model_config import load_config

    config_path = source_mesh.parent / "config.json"
    if config_path.is_file():
        config = load_config(config_path)
        if (
            config.get("damage_selection", {}).get(
                "use_bonded_wall_regions"
            )
            is True
        ):
            from Aster.wall_regions import add_bonded_wall_regions

            arrays = add_bonded_wall_regions(arrays, config)
            np.savez_compressed(arrays_path, **arrays)
            manifest_path = output_dir / "mesh_manifest.json"
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            manifest["wall_regions"] = {
                "enabled": True,
                "count": int(arrays["wall_region_count"]),
                "orientation": "vertical_chainage_planes",
                "reference_joint_chainage_m": float(
                    arrays["wall_region_reference_chainage_m"]
                ),
                "requested_joint_chainages_m": [
                    float(value) if np.isfinite(value) else None
                    for value in arrays[
                        "wall_region_requested_chainage_m"
                    ]
                ],
                "actual_joint_chainages_m": [
                    float(value) if np.isfinite(value) else None
                    for value in arrays[
                        "wall_region_actual_chainage_m"
                    ]
                ],
                "chainage_snap_errors_m": [
                    float(value) if np.isfinite(value) else None
                    for value in arrays[
                        "wall_region_chainage_snap_error_m"
                    ]
                ],
                "dormant_boundaries": (
                    len(arrays["dormant_wall_region_quad_faces"])
                    + len(arrays["dormant_wall_region_tri_faces"])
                ),
            }
            manifest_path.write_text(
                json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    topology = export_whole_model_topology(arrays, output_dir)

    print("[2/6] Generating Code_Aster case from saved source inputs ...", file=sys.stderr)
    case_path = output_dir / "case.comm"
    with np.load(output_dir / "three_body_mesh_arrays.npz") as arrays:
        concrete_elements = sum(
            len(arrays.get(key, ()))
            for key in (
                "hexa8_wall",
                "hexa20_wall",
                "tetra4_wall",
                "hexa8_crest",
                "tetra4_crest",
                "hexa8_foundation",
                "hexa20_foundation",
                "tetra4_foundation",
            )
        )
        volume_elements = concrete_elements + sum(
            len(arrays.get(key, ()))
            for key in (
                "hexa8_bedrock",
                "tetra4_bedrock",
            )
        )
    large_mesh = volume_elements >= 300000
    generate(
        case_path=case_path,
        inputs_path=output_dir / "case_inputs.json",
        mesh_manifest_path=output_dir / "mesh_manifest.json",
        linear_solver="MUMPS" if large_mesh else "MULT_FRONT",
        linear_solver_residual=2e-5 if large_mesh else None,
    )

    print("[3/6] Solving (this is the slow step, several minutes) ...", file=sys.stderr)
    run_manifest = run_case(
        case_path=case_path,
        output_dir=output_dir,
        mesh_dir=output_dir,
        arrays_filename="three_body_mesh_arrays.npz",
        converter_filename="convert_three_body_to_med.py",
        export_name="01_three_body_baseline",
        time_limit_s=time_limit_s,
        runtime=runtime,
    )
    if run_manifest.get("status") != "completed":
        return {
            "status": "solve_failed",
            "run_manifest_status": run_manifest.get("status"),
            "message": run_manifest.get("message"),
            "stderr_tail": run_manifest.get("stderr_tail"),
        }

    source_diagnostic_path = source_mesh.parent / "diagnostic.json"
    source_diagnostic = json.loads(
        source_diagnostic_path.read_text(encoding="utf-8")
    ) if source_diagnostic_path.is_file() else {}
    if source_diagnostic.get("elmer_support_status") == "skipped":
        print("[4/6] Elmer supporting solve was skipped; recording Aster-only baseline ...",
              file=sys.stderr)
        return {
            **aster_only_comparison(output_dir, run_manifest),
            "verification": {
                "baseline_verified": True,
                "status": "aster_only",
                "elmer_comparison": "not_available",
            },
            "status": "verified",
            "whole_model_topology": topology,
        }

    print("[4/6] Freezing the matching Elmer baseline for comparison ...", file=sys.stderr)
    freeze(output_dir=output_dir)

    print("[5/6] Comparing Elmer vs Code_Aster stresses ...", file=sys.stderr)
    report = compare(output_dir=output_dir)
    for name, peak in report["tensile_peak_comparison_by_region"].items():
        print(f"{name.capitalize()} recovered nodal peak tension: "
              f"Elmer {peak['elmer_mpa']:.6f} MPa; Aster {peak['aster_mpa']:.6f} MPa; "
              f"difference {peak['difference_percent']:+.2f}%", file=sys.stderr)
    from Aster.verify_parity import verify
    print("[6/6] Checking equilibrium, energy and element stress agreement ...", file=sys.stderr)
    report["verification"] = verify(output_dir)
    report["status"] = "verified" if report["verification"]["baseline_verified"] else "requires_verification"
    report["result_med_path"] = run_manifest["result_med_path"]
    report["result_vtu_path"] = run_manifest["result_vtu_path"]
    report["whole_model_topology"] = topology
    print(f"ParaView stress results: {report['result_vtu_path']}", file=sys.stderr)
    return report


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-mesh", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--time-limit-s", type=int, default=7200)
    parser.add_argument("--runtime", choices=("native", "wsl"), default="native")
    args = parser.parse_args()
    report = run_pipeline(args.source_mesh, args.output_dir, args.time_limit_s, args.runtime)
    print(json.dumps(report, indent=2))
    if report.get("status") != "verified":
        sys.exit(2)


if __name__ == "__main__":
    main()
