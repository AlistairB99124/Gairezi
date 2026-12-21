"""Prepare, run and summarize the post-baseline free-compressed dam model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Aster.free_compressed_mesh import prepare_free_compressed  # noqa: E402
from Aster.generate_three_body_case import generate  # noqa: E402
from Aster.run_case import MESH_UNIT, RESULT_UNIT  # noqa: E402

ARRAYS_NAME = "three_body_mesh_arrays.npz"
MANIFEST_NAME = "mesh_manifest.json"
CASE_NAME = "case.comm"
CASE_INPUTS_NAME = "case_inputs.json"
MED_NAME = "mesh.med"
RESULT_MED_NAME = "result.med"
REPORT_NAME = "free_compressed_report.json"
SOLVE_STATUS_NAME = "solve_status.json"
GRAVITY_RESTART_DIR = "gravity_restart_base"
NATIVE_RESTART_FILES = (
    "glob.1",
    "pick.code_aster.infos",
    "pick.code_aster.objects",
    "pick.code_aster.sha",
)


class FreeCompressedError(RuntimeError):
    """The free-compressed stage could not produce an accepted result."""


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_solve_status(run_dir: Path, status: dict) -> Path:
    path = run_dir / SOLVE_STATUS_NAME
    path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return path


def _restart_evidence(path: Path) -> dict | None:
    if not path.is_dir():
        return None
    files = {}
    for name in NATIVE_RESTART_FILES:
        item = path / name
        if not item.is_file() or item.stat().st_size == 0:
            return None
        files[name] = int(item.stat().st_size)
    return {
        "path": str(path),
        "files": files,
    }


def reconcile_wall_element_target(topology: dict, source_config: dict) -> None:
    wall_count = int(topology["wall_element_count"])
    foundation_count = int(topology["foundation_tetrahedra"])
    concrete_count = int(topology["concrete_element_count"])
    if concrete_count != wall_count + foundation_count:
        raise FreeCompressedError(
            "Concrete element count does not reconcile wall and foundation bodies")
    wall_target = int(
        source_config.get("geometry", {}).get(
            "target_wall_tetrahedral_elements", 150_000))
    topology["wall_element_target"] = wall_target
    topology["wall_element_target_delta"] = wall_count - wall_target
    topology["wall_element_target_relative_delta"] = (
        (wall_count - wall_target) / wall_target)


def prepare_free_compressed_inputs(baseline_dir: Path, output_dir: Path) -> dict:
    source_arrays = baseline_dir / ARRAYS_NAME
    source_manifest = baseline_dir / MANIFEST_NAME
    for required in (source_arrays, source_manifest, baseline_dir / "case_inputs.json"):
        if not required.is_file():
            raise FreeCompressedError(f"Accepted Aster baseline is incomplete: {required.name}")

    output_dir.mkdir(parents=True, exist_ok=False)
    source_manifest_values = json.loads(source_manifest.read_text(encoding="utf-8"))
    source_config = json.loads(Path(source_manifest_values["source_config"]).read_text(encoding="utf-8"))
    free_settings = source_config.get("free_compressed") or {
        "contact": {"friction": "coulomb", "coefficient": 0.7},
    }
    arrays, topology = prepare_free_compressed(source_arrays, free_settings)
    execution_mode = free_settings.get("execution_mode", "full")
    topology["execution_mode"] = execution_mode
    reconcile_wall_element_target(topology, source_config)
    topology["friction"] = free_settings["contact"]["friction"]
    topology["friction_coefficient"] = (
        float(free_settings["contact"]["coefficient"])
        if free_settings["contact"]["friction"] == "coulomb" else None
    )
    np.savez_compressed(output_dir / ARRAYS_NAME, **arrays)
    topology["source_config_sha256"] = file_hash(
        Path(source_manifest_values["source_config"]))
    topology["source_mesh_sha256"] = file_hash(
        Path(source_manifest_values["source_mesh"]))
    topology["source_arrays_sha256"] = file_hash(source_arrays)
    topology["partitioned_arrays_sha256"] = file_hash(output_dir / ARRAYS_NAME)

    manifest = dict(source_manifest_values)
    if topology["seat"] == "tied":
        original_springs = manifest["wall_foundation_springs"]
        parent_rows = arrays["free_wall_foundation_parent_rows"]
        fractions = arrays["free_wall_foundation_fractions"]
        remapped = []
        for new_row, (parent, fraction) in enumerate(zip(parent_rows, fractions)):
            entry = dict(original_springs[int(parent)])
            entry["group"] = f"SPR_WF_{new_row:05d}"
            entry["tributary_area_m2"] = (
                float(entry["tributary_area_m2"]) * float(fraction))
            entry["stiffness_n_per_m"] = [
                float(value) * float(fraction) for value in entry["stiffness_n_per_m"]]
            remapped.append(entry)
        manifest["wall_foundation_springs"] = remapped
        manifest["wall_foundation_spring_group_all"] = "WALL_FOUNDATION_SPRINGS"
        manifest["wall_foundation_spring_pairs"] = len(remapped)
        manifest["wall_foundation_spring_total_area_m2"] = float(sum(
            entry["tributary_area_m2"] for entry in remapped))
    manifest.update({
        "free_compressed": topology,
        "free_compressed_source_arrays_sha256": file_hash(source_arrays),
        "free_compressed_baseline_case_inputs_sha256": file_hash(baseline_dir / "case_inputs.json"),
    })
    (output_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    generate(
        ROOT,
        output_dir / CASE_NAME,
        output_dir / CASE_INPUTS_NAME,
        output_dir / MANIFEST_NAME,
        linear_solver="MUMPS",
        free_compressed=True,
    )
    return {
        "status": "prepared",
        "output_dir": str(output_dir),
        "topology": topology,
        "case_sha256": file_hash(output_dir / CASE_NAME),
        "source_baseline_sha256": file_hash(baseline_dir / "case_inputs.json"),
    }


def prepare(baseline_dir: Path, output_dir: Path) -> dict:
    for required in (
        baseline_dir / ARRAYS_NAME,
        baseline_dir / MANIFEST_NAME,
        baseline_dir / "case_inputs.json",
        baseline_dir / "aster_baseline_report.json",
    ):
        if not required.is_file():
            raise FreeCompressedError(
                f"Accepted Aster baseline is incomplete: {required.name}")
    return prepare_free_compressed_inputs(baseline_dir, output_dir)


def write_free_compressed_export(
    output_dir: Path,
    case_path: Path,
    med_path: Path,
    execution_mode: str,
    time_limit_s: int | None = None,
) -> Path:
    from Aster.whole_model_crack import wsl_path

    run_dir = output_dir / "run"
    run_dir.mkdir(exist_ok=True)
    result_path = run_dir / RESULT_MED_NAME
    restart_path = run_dir / GRAVITY_RESTART_DIR
    limit = int(time_limit_s) if time_limit_s is not None else 86400
    export_lines = [
        f"P time_limit {limit}",
        "P memory_limit 24000",
        "P mpi_nbcpu 1",
        "P ncpus 4",
        f"F comm {wsl_path(case_path)} D 1",
        f"F libr {wsl_path(med_path)} D {MESH_UNIT}",
        f"F rmed {wsl_path(result_path)} R {RESULT_UNIT}",
    ]
    if execution_mode == "gravity_only":
        export_lines.append(f"R base {wsl_path(restart_path)} R 0")
    export_lines.append("")
    export_path = run_dir / "free_compressed.export"
    export_path.write_text("\n".join(export_lines), encoding="utf-8")
    return export_path


def _wsl_paths(
        output_dir: Path,
        distribution: str,
        installation_override: str | None = None,
) -> tuple[str, Path, Path]:
    from Aster.whole_model_crack import find_linux_installation, wsl_path

    installation = installation_override or find_linux_installation(distribution)
    converter = ROOT / "Aster" / "convert_three_body_to_med.py"
    run_dir = output_dir / "run"
    run_dir.mkdir(exist_ok=True)
    med_path = output_dir / MED_NAME
    med_path.unlink(missing_ok=True)
    from Aster.run_case import run_wsl_solver
    converted = run_wsl_solver(
        distribution, installation, output_dir,
        [f"{installation}/bin/python3", wsl_path(converter),
         wsl_path(output_dir / ARRAYS_NAME), wsl_path(med_path)],
        120, run_dir / "conversion.log",
    )
    if converted.returncode != 0 or not med_path.is_file():
        raise FreeCompressedError(
            f"WSL Code_Aster mesh conversion failed: {converted.stdout}\n{converted.stderr}"
        )
    return installation, med_path, run_dir


def solve(output_dir: Path, time_limit_s: int | None = None) -> dict:
    from Aster.run_case import run_wsl_solver
    from Aster.whole_model_crack import DEFAULT_WSL_DISTRIBUTION, DISTRIBUTION_ENVIRONMENT, wsl_path

    if os.name != "nt":
        raise FreeCompressedError("This application path requires the configured WSL Code_Aster runtime")
    distribution = os.environ.get(DISTRIBUTION_ENVIRONMENT, DEFAULT_WSL_DISTRIBUTION)
    case_path = output_dir / CASE_NAME
    case_inputs = json.loads(
        (output_dir / CASE_INPUTS_NAME).read_text(encoding="utf-8"))
    free_settings = case_inputs.get("free_compressed") or {}
    capture_settings = free_settings.get("pre_mumps_capture") or {}
    capture_enabled = capture_settings.get("enabled") is True
    capture_implementation = capture_settings.get("implementation", "python")
    capture_mode = capture_settings.get("mode", "initial")
    capture_output_directory = capture_settings.get("output_directory", "run")
    if capture_mode not in ("initial", "contact_tangent"):
        raise FreeCompressedError(f"Unsupported pre-MUMPS capture mode: {capture_mode!r}")
    if capture_output_directory != "run":
        raise FreeCompressedError(
            "pre-MUMPS capture output_directory must be 'run' for a job-local output")
    if capture_enabled and capture_mode == "contact_tangent":
        if capture_implementation != "native":
            raise FreeCompressedError(
                "Contact tangent capture requires native pre-MUMPS capture")
        target_iteration = capture_settings.get("target_iteration")
        target_instant = capture_settings.get("target_instant")
        if (isinstance(target_iteration, bool)
                or not isinstance(target_iteration, int)
                or not 0 <= target_iteration <= 100000):
            raise FreeCompressedError(
                "Contact tangent target_iteration must be an integer from 0 to 100000")
        if (isinstance(target_instant, bool)
                or not isinstance(target_instant, (int, float))
                or not math.isfinite(target_instant)
                or target_instant < 0.0):
            raise FreeCompressedError(
                "Contact tangent target_instant must be finite and nonnegative")
        if capture_settings.get("target_node") != "N57776":
            raise FreeCompressedError(
                "Contact tangent target_node must be N57776")
        if capture_settings.get("target_component") != "LAGS_F1":
            raise FreeCompressedError(
                "Contact tangent target_component must be LAGS_F1")
    runtime_override = (
        capture_settings.get("runtime_root")
        if capture_enabled and capture_implementation == "native"
        else None
    )
    installation, med_path, run_dir = _wsl_paths(
        output_dir, distribution, runtime_override)
    execution_mode = free_settings.get("execution_mode", "full")
    result_path = run_dir / RESULT_MED_NAME
    result_path.unlink(missing_ok=True)
    restart_path = run_dir / GRAVITY_RESTART_DIR
    export_path = write_free_compressed_export(
        output_dir, case_path, med_path, execution_mode, time_limit_s)
    heartbeat_stop = threading.Event()
    started = time.monotonic()

    def heartbeat() -> None:
        while not heartbeat_stop.wait(30.0):
            with (run_dir / "solver.log").open("a", encoding="utf-8") as stream:
                stream.write(
                    f"FREE_COMPRESSED_PROGRESS elapsed_s={time.monotonic() - started:.0f} "
                    f"phase={'gravity_only' if execution_mode == 'gravity_only' else 'gravity_or_reservoir'} "
                    "Code_Aster process is alive; "
                    "MUMPS/contact may not emit a line during factorization.\n"
                )

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()
    try:
        program = [f"{installation}/bin/run_aster", wsl_path(export_path)]
        capture_path = run_dir / "pre_mumps_tangent_capture.bin"
        if capture_enabled and capture_implementation == "native":
            for path in (
                    capture_path,
                    Path(f"{capture_path}.status"),
                    Path(f"{capture_path}.tmp"),
                    Path(f"{capture_path}.status.tmp"),
                    Path(f"{capture_path}.contact.context"),
                    Path(f"{capture_path}.contact.context.tmp"),
                    Path(f"{capture_path}.contact.context.error"),
                    Path(f"{capture_path}.failing_tangent.bin"),
                    Path(f"{capture_path}.failing_tangent.bin.status"),
                    Path(f"{capture_path}.failing_tangent.bin.tmp"),
                    Path(f"{capture_path}.failing_tangent.bin.contact_state.txt"),
                    Path(f"{capture_path}.failing_tangent.bin.contact_state.txt.tmp")):
                path.unlink(missing_ok=True)
            for path in run_dir.glob(
                    "pre_mumps_tangent_capture.bin.contact_state.rank*.thread*.txt*"):
                path.unlink(missing_ok=True)
            program = [
                "env",
                f"LAMB_PRE_MUMPS_PATH={wsl_path(capture_path)}",
            ]
            if capture_mode == "contact_tangent":
                program.extend([
                    "LAMB_CONTACT_STATE_CAPTURE=1",
                    f"LAMB_CONTACT_STATE_TARGET_ITERATION={target_iteration}",
                    f"LAMB_CONTACT_STATE_TARGET_INSTANT={float(target_instant)!r}",
                    "LAMB_CONTACT_STATE_TARGET_NODE=N57776",
                    "LAMB_CONTACT_STATE_TARGET_COMPONENT=LAGS_F1",
                ])
            program.extend([
                f"{installation}/bin/run_aster",
                wsl_path(export_path),
            ])
        solved = run_wsl_solver(
            distribution, installation, output_dir, program,
            None, run_dir / "solver.log",
        )
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=5.0)
    status = {
        "status": "completed" if solved.returncode == 0 and result_path.is_file() else "failed",
        "returncode": solved.returncode,
        "result_med": str(result_path),
        "execution_mode": execution_mode,
        "final_gravity_instant_s": None,
        "reservoir_started": False,
        "restart_evidence": None,
        "runtime_root": installation,
        "capture_path": str(capture_path) if (
            capture_enabled and capture_implementation == "native"
        ) else None,
        "capture_implementation": capture_implementation if capture_enabled else None,
        "capture_mode": capture_mode if capture_enabled else None,
        "capture_output_directory": (
            capture_output_directory if capture_enabled else None
        ),
        "capture_target_node": (
            capture_settings.get("target_node") if capture_enabled else None
        ),
        "capture_target_component": (
            capture_settings.get("target_component") if capture_enabled else None
        ),
    }
    if status["status"] == "failed":
        status["message"] = (
            "Free-compressed gravity-only solve did not produce the expected Code_Aster result"
            if execution_mode == "gravity_only"
            else "Free-compressed solve did not produce the expected Code_Aster result"
        )
        if execution_mode == "gravity_only":
            _write_solve_status(run_dir, status)
        return status
    if execution_mode == "gravity_only":
        status["restart_evidence"] = _restart_evidence(restart_path)
        if status["restart_evidence"] is None:
            status["status"] = "failed"
            status["message"] = (
                "Gravity converged but the native Code_Aster restart base is incomplete")
            _write_solve_status(run_dir, status)
            return status

    extractor = ROOT / "Aster" / "extract_result_fields.py"
    fields_path = run_dir / "result_fields.npz"
    extracted = run_wsl_solver(
        distribution, installation, output_dir,
        [f"{installation}/bin/python3", wsl_path(extractor),
         wsl_path(result_path), wsl_path(fields_path)],
        180, run_dir / "extraction.log",
    )
    if extracted.returncode != 0 or not fields_path.is_file():
        status["status"] = "failed"
        status["message"] = (
            f"Free-compressed field extraction failed: {extracted.stdout}\n{extracted.stderr}"
        )
        if execution_mode == "gravity_only":
            _write_solve_status(run_dir, status)
        return status
    status["fields"] = str(fields_path)
    if execution_mode == "gravity_only":
        with np.load(fields_path, allow_pickle=False) as fields:
            final_gravity = (
                float(fields["result_time_s"])
                if "result_time_s" in fields else None
            )
        expected_gravity = float(
            free_settings.get("expected_gravity_final_instant", 1.0))
        if (final_gravity is None
                or not np.isclose(final_gravity, expected_gravity, rtol=0.0, atol=1.0e-12)):
            status["status"] = "failed"
            status["message"] = (
                f"Gravity result ended at {final_gravity}, expected {expected_gravity}")
            _write_solve_status(run_dir, status)
            return status
        status["final_gravity_instant_s"] = final_gravity
        _write_solve_status(run_dir, status)
    return status


def _principal_stress_metrics(stress: np.ndarray) -> tuple[dict, dict]:
    tensor = np.empty((len(stress), 3, 3), dtype=float)
    tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2] = stress[:, :3].T
    tensor[:, 0, 1] = tensor[:, 1, 0] = stress[:, 3]
    tensor[:, 0, 2] = tensor[:, 2, 0] = stress[:, 4]
    tensor[:, 1, 2] = tensor[:, 2, 1] = stress[:, 5]
    principal = np.linalg.eigvalsh(tensor)
    tension_index = int(np.argmax(principal[:, 2]))
    compression_index = int(np.argmin(principal[:, 0]))
    return (
        {"value_pa": float(principal[tension_index, 2]), "node_index": tension_index},
        {"value_pa": float(principal[compression_index, 0]), "node_index": compression_index},
    )


def summarize(output_dir: Path) -> dict:
    fields_path = output_dir / "run" / "result_fields.npz"
    full_fields_path = output_dir / "aster_full_displacement.npz"
    contact_fields_path = output_dir / "run" / "aster_contact_fields.npz"
    arrays_path = output_dir / ARRAYS_NAME
    if not all(path.is_file() for path in (fields_path, full_fields_path, arrays_path)):
        raise FreeCompressedError("Free-compressed fields are incomplete")
    topology = json.loads((output_dir / MANIFEST_NAME).read_text(encoding="utf-8"))["free_compressed"]
    with np.load(fields_path, allow_pickle=False) as fields, np.load(
            full_fields_path, allow_pickle=False) as full_fields, np.load(
            arrays_path, allow_pickle=False) as arrays:
        points = np.asarray(fields["points_m"], dtype=float)
        displacement = np.asarray(fields["displacement_m"], dtype=float)
        stress = np.asarray(fields["stress_pa"], dtype=float)
        result_time_s = (
            float(fields["result_time_s"])
            if "result_time_s" in fields else None
        )
        if not (len(points) == len(displacement) and len(points) == len(stress)):
            raise FreeCompressedError("Free-compressed result supports have different lengths")
        tensile, compressive = _principal_stress_metrics(stress)
        displacement_norm = np.linalg.norm(displacement, axis=1)
        peak = int(np.argmax(displacement_norm))
        full_displacement = np.asarray(full_fields["displacement_m"])
        all_points = np.asarray(arrays["nodes"], dtype=float)
        if len(full_displacement) < len(all_points):
            raise FreeCompressedError("Full-node displacement was not preserved for contact pairing")
        crest_faces = np.asarray(arrays["tri3_crest"], dtype=np.int64)
        crest_nodes = np.unique(crest_faces)
        crest_displacement_norm = np.linalg.norm(full_displacement[crest_nodes], axis=1)
        crest_peak = int(np.argmax(crest_displacement_norm)) if len(crest_nodes) else 0

        master_faces = np.asarray(arrays["tri3_block_contact_mait"], dtype=np.int64)
        slave_faces = np.asarray(arrays["tri3_block_contact_escl"], dtype=np.int64)
        seat_wall = np.asarray(arrays["tri3_seat_wall"], dtype=np.int64)
        seat_foundation = np.asarray(arrays["tri3_seat_foundation"], dtype=np.int64)
        internal_pairs = np.asarray(arrays["block_contact_pairs"], dtype=np.int64)
        seat_pairs = np.asarray(arrays["seat_contact_pairs"], dtype=np.int64)
        source_tets = np.asarray(arrays["tetra4_concrete"], dtype=np.int64)

        def openings_for(faces_a, faces_b, cell_a, cell_b):
            ua = full_displacement[faces_a].mean(axis=1)
            ub = full_displacement[faces_b].mean(axis=1)
            left = all_points[source_tets[cell_a]].mean(axis=1)
            right = all_points[source_tets[cell_b]].mean(axis=1)
            normals = right - left
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            return np.einsum("ij,ij->i", ub - ua, normals)

        internal_openings = openings_for(
            master_faces, slave_faces, internal_pairs[:, 0], internal_pairs[:, 1])
        seat_openings = openings_for(
            seat_wall, seat_foundation, seat_pairs[:, 0], seat_pairs[:, 1])
        openings = np.concatenate((internal_openings, seat_openings))
        triangles = all_points[np.concatenate((master_faces, seat_wall))]
        face_areas = 0.5 * np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            axis=1,
        )
        opening_tolerance = 1.0e-7
        separated = openings > opening_tolerance
        contact_metrics = {}
        if contact_fields_path.is_file():
            with np.load(contact_fields_path, allow_pickle=False) as contact:
                names = list(map(str, contact["component_names"]))
                values = np.asarray(contact["values"], dtype=float)
                if "JEU" in names:
                    contact_metrics["solver_maximum_opening_mm"] = (
                        float(values[:, names.index("JEU")].max(initial=0.0)) * 1000.0
                    )
                if "RN" in names:
                    contact_metrics["maximum_contact_pressure_pa"] = float(np.max(
                        np.abs(values[:, names.index("RN")]), initial=0.0))

    report = {
        "schema_version": 1,
        "status": "completed",
        "maximum_wall_displacement_m": float(displacement_norm[peak]),
        "maximum_wall_displacement_node_index": peak,
        "maximum_tensile_principal_stress": tensile,
        "maximum_compressive_principal_stress": compressive,
        "maximum_separation_mm": float(max(0.0, openings.max(initial=0.0)) * 1000.0),
        "minimum_separation_mm": float(openings.min(initial=0.0) * 1000.0),
        "separated_faces": int(separated.sum()),
        "separated_area_m2": float(face_areas[separated].sum()),
        "internal_contact_faces": int(len(internal_openings)),
        "seat_contact_faces": int(len(seat_openings)),
        "opening_tolerance_m": opening_tolerance,
        "contact_law": (
            f"coulomb_unilateral_mu_{topology['friction_coefficient']}"
            if topology["friction"] == "coulomb" else "frictionless_unilateral"
        ),
        "water_loading": "external_upstream_only",
        "execution_mode": topology.get("execution_mode", "full"),
        "final_gravity_instant_s": (
            result_time_s
            if topology.get("execution_mode", "full") == "gravity_only"
            else None
        ),
        "reservoir_started": topology.get("execution_mode", "full") != "gravity_only",
        "restart_evidence": (
            json.loads((output_dir / "run" / SOLVE_STATUS_NAME).read_text(
                encoding="utf-8")).get("restart_evidence")
            if topology.get("execution_mode", "full") == "gravity_only"
            and (output_dir / "run" / SOLVE_STATUS_NAME).is_file()
            else None
        ),
        "model_profile": topology.get("profile", "legacy_macroblocks"),
        "seat_treatment": topology.get("seat"),
        "region_count": topology.get(
            "region_count", topology.get("wall_blocks")),
        "concrete_element_count": topology.get("concrete_element_count"),
        "wall_element_count": topology.get("wall_element_count"),
        "foundation_element_count": topology.get("foundation_tetrahedra"),
        "wall_element_target": topology.get("wall_element_target"),
        "wall_element_target_delta": topology.get("wall_element_target_delta"),
        "wall_element_target_relative_delta": topology.get(
            "wall_element_target_relative_delta"),
        "contact_point_count": topology.get("contact_point_count"),
        "duplicated_interface_nodes": topology.get(
            "duplicated_interface_nodes"),
        "continuous_internal_boundary_faces": topology.get(
            "continuous_internal_boundary_faces", 0),
        "physical_interfaces": topology.get("physical_interfaces", []),
        "partition": topology.get("partition"),
        "configuration_sha256": topology.get("source_config_sha256"),
        "source_mesh_sha256": topology.get("source_mesh_sha256"),
        "partitioned_arrays_sha256": topology.get("partitioned_arrays_sha256"),
        **contact_metrics,
        "crest_displacement": {
            "node_index": int(crest_nodes[crest_peak]) if len(crest_nodes) else None,
            "value_m": float(crest_displacement_norm[crest_peak]) if len(crest_nodes) else None,
        },
    }
    (output_dir / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run(baseline_dir: Path, output_dir: Path, time_limit_s: int | None = None) -> dict:
    prepared = prepare(baseline_dir, output_dir)
    solved = solve(output_dir, time_limit_s)
    if solved["status"] != "completed":
        return {**prepared, **solved}
    report = summarize(output_dir)
    return {**prepared, **solved, "report": report}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subcommands.add_parser("prepare")
    prepare_parser.add_argument("--baseline-dir", type=Path, required=True)
    prepare_parser.add_argument("--output-dir", type=Path, required=True)
    solve_parser = subcommands.add_parser("solve")
    solve_parser.add_argument("--output-dir", type=Path, required=True)
    solve_parser.add_argument("--time-limit-s", type=int)
    run_parser = subcommands.add_parser("run")
    run_parser.add_argument("--baseline-dir", type=Path, required=True)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--time-limit-s", type=int)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        result = prepare(arguments.baseline_dir.resolve(), arguments.output_dir.resolve())
    elif arguments.command == "solve":
        result = solve(arguments.output_dir.resolve(), arguments.time_limit_s)
        if result.get("status") == "completed":
            result["report"] = summarize(arguments.output_dir.resolve())
    else:
        result = run(arguments.baseline_dir.resolve(), arguments.output_dir.resolve(), arguments.time_limit_s)
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
