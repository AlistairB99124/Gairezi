"""Prepare an inspectable free-compressed diagnostic without running a solver."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Aster.build_three_body_mesh_arrays import export as export_aster_arrays  # noqa: E402
from Aster.free_compressed import (  # noqa: E402
    prepare_free_compressed_inputs,
    write_free_compressed_export,
)
from Aster.generate_three_body_case import generate as generate_three_body_case  # noqa: E402
from Aster.whole_model_crack import (  # noqa: E402
    DEFAULT_WSL_DISTRIBUTION,
    DISTRIBUTION_ENVIRONMENT,
    linux_command,
    wsl_path,
)
from Elmer.three_body_diagnostic import prepare as prepare_elmer_model  # noqa: E402


SNAPSHOT_SCHEMA_VERSION = 1
MANIFEST_NAME = "snapshot_manifest.json"
CONVERTER_NAME = "convert_three_body_to_med.py"
CONVERSION_TIMEOUT_S = 120
TEMP_MANIFEST_NAME = f".{MANIFEST_NAME}.tmp"
EXPECTED_CAPTURE = {
    "enabled": True,
    "mode": "contact_tangent",
    "implementation": "native",
    "runtime_root": "/home/aster/lags_build/diagnostic-runtime-16.9-capture",
    "target_iteration": 24,
    "target_instant": 0.2,
    "target_node": "N57776",
    "target_component": "LAGS_F1",
    "output_directory": "run",
}
REQUIRED_ARTIFACT_PATHS = (
    "elmer_model/config.json",
    "elmer_model/three_body.msh",
    "elmer_model/dam_model.sif",
    "elmer_model/diagnostic.json",
    "aster_baseline/three_body_mesh_arrays.npz",
    "aster_baseline/mesh_manifest.json",
    "aster_baseline/case.comm",
    "aster_baseline/case_inputs.json",
    "aster_baseline/mesh.med",
    "free_compressed/three_body_mesh_arrays.npz",
    "free_compressed/mesh_manifest.json",
    "free_compressed/case.comm",
    "free_compressed/case_inputs.json",
    "free_compressed/mesh.med",
    "free_compressed/run/free_compressed.export",
)
# partition_input.msh, mesh/partitioning.*, p*.dat, and *_rsum.dat are created
# later by ElmerGrid/ElmerSolver execution and are intentionally not pre-solve
# requirements for this preparation-only snapshot.


class SnapshotPreparationError(RuntimeError):
    def __init__(self, step: str, message: str):
        super().__init__(f"{step}: {message}")
        self.step = step


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def default_output_parent() -> Path:
    if os.name == "nt":
        base = Path(os.environ["LOCALAPPDATA"])
    else:
        base = Path.home() / ".local" / "share"
    return base / "Lamb" / "DamAnalysisWorkbench" / "diagnostic-preparations"


def allocate_snapshot_directory(
    output_parent: Path,
    *,
    token: str | None = None,
    now: datetime | None = None,
) -> Path:
    output_parent = output_parent.resolve()
    if any(part.lower() == "jobs" for part in output_parent.parts):
        raise ValueError("Snapshot output cannot be created inside an existing jobs directory")
    output_parent.mkdir(parents=True, exist_ok=True)
    timestamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    unique = token or uuid.uuid4().hex[:12]
    directory = output_parent / f"contact-diagnostic-{timestamp}-{unique}"
    directory.mkdir(parents=False, exist_ok=False)
    return directory


def validate_diagnostic_capture(capture: dict | None) -> dict:
    if capture != EXPECTED_CAPTURE:
        differences = {
            key: {
                "actual": None if capture is None else capture.get(key),
                "expected": value,
            }
            for key, value in EXPECTED_CAPTURE.items()
            if capture is None or capture.get(key) != value
        }
        raise SnapshotPreparationError(
            "configuration",
            f"pre_mumps_capture does not match the approved diagnostic target: {differences}",
        )
    return dict(capture)


def validate_diagnostic_config(config: dict) -> dict:
    return validate_diagnostic_capture(
        (config.get("free_compressed") or {}).get("pre_mumps_capture"))


def validate_generated_case_inputs(
    baseline_inputs: dict,
    free_compressed_inputs: dict,
    expected_capture: dict,
) -> None:
    if "free_compressed" in baseline_inputs:
        raise SnapshotPreparationError(
            "configuration",
            "The ordinary baseline case must not contain a free_compressed block",
        )
    free_settings = free_compressed_inputs.get("free_compressed") or {}
    validate_diagnostic_capture(free_settings.get("pre_mumps_capture"))
    if free_settings.get("pre_mumps_capture") != expected_capture:
        raise SnapshotPreparationError(
            "configuration",
            "The free-compressed capture settings differ from the source configuration",
        )


def _wsl_host_path(distribution: str, posix_path: str) -> Path | None:
    if os.name != "nt":
        return Path(posix_path)
    pure = PurePosixPath(posix_path)
    if not pure.is_absolute():
        return None
    relative = str(pure)[1:].replace("/", "\\")
    return Path(rf"\\wsl.localhost\{distribution}\{relative}")


def runtime_identity(runtime_root: str, distribution: str) -> dict:
    paths = {
        "library": "/lib64/aster/libbibfor.so",
        "manifest": "/MANIFEST.txt",
    }
    identity: dict[str, object] = {
        "root": runtime_root,
        "distribution": distribution,
        "python_executable": f"{runtime_root}/bin/python3",
    }
    resolved_files: dict[str, Path] = {}
    for name, relative in paths.items():
        source_path = _wsl_host_path(distribution, runtime_root + relative)
        if source_path is None or not source_path.is_file():
            raise SnapshotPreparationError(
                "runtime identity",
                f"Required runtime file is unavailable: {runtime_root + relative}",
            )
        resolved_files[name] = source_path
        identity[f"{name}_path"] = runtime_root + relative
        identity[f"{name}_sha256"] = file_hash(source_path)
    library_hash = str(identity["library_sha256"])
    manifest_path = resolved_files["manifest"]
    expected_hash_match = re.search(
        r"Expected SHA256:\s*\n\s*([0-9a-fA-F]{64})",
        manifest_path.read_text(encoding="utf-8"),
    )
    if (
        expected_hash_match is None
        or expected_hash_match.group(1).lower() != library_hash.lower()
    ):
        raise SnapshotPreparationError(
            "runtime identity",
            "Runtime manifest does not identify the diagnostic overlay library",
        )
    identity["manifest_expected_library_sha256"] = (
        expected_hash_match.group(1).lower()
    )
    return identity


def convert_to_med(
    runtime_root: str,
    distribution: str,
    arrays_path: Path,
    med_path: Path,
    timeout_s: int = CONVERSION_TIMEOUT_S,
) -> Path:
    converter = ROOT / "Aster" / CONVERTER_NAME
    if converter.name != CONVERTER_NAME:
        raise SnapshotPreparationError(
            "MED conversion", f"Unexpected converter script: {converter}")
    med_path.unlink(missing_ok=True)
    log_path = med_path.parent / "conversion.log"
    program = [
        f"{runtime_root}/bin/python3",
        wsl_path(converter),
        wsl_path(arrays_path),
        wsl_path(med_path),
    ]
    command = linux_command(
        distribution, runtime_root, med_path.parent, program, threads=1)
    if any("run_aster" in part or part.endswith(".comm") for part in command):
        raise SnapshotPreparationError(
            "MED conversion", "Conversion command is not solver-free")
    try:
        completed = subprocess.run(
            command,
            cwd=med_path.parent,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        log_path.write_text(
            (error.stdout or "") + (error.stderr or ""),
            encoding="utf-8",
        )
        raise SnapshotPreparationError(
            "MED conversion", f"Timed out after {timeout_s} seconds") from error
    log_path.write_text(
        completed.stdout + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise SnapshotPreparationError(
            "MED conversion",
            f"Converter exited with {completed.returncode}; see {log_path}",
        )
    if not med_path.is_file() or med_path.stat().st_size == 0:
        raise SnapshotPreparationError(
            "MED conversion", f"Converter did not produce non-empty {med_path}")
    return med_path


def _artifact_records(snapshot_dir: Path) -> list[dict]:
    records = []
    for path in sorted(snapshot_dir.rglob("*")):
        if (
            not path.is_file()
            or path.name in (MANIFEST_NAME, TEMP_MANIFEST_NAME)
        ):
            continue
        relative = path.relative_to(snapshot_dir).as_posix()
        records.append({
            "path": relative,
            "size": path.stat().st_size,
            "sha256": file_hash(path),
        })
    return records


def _manifest_path(record: dict) -> str:
    value = record.get("path")
    if not isinstance(value, str) or not value:
        raise SnapshotPreparationError(
            "manifest verification", "Artifact path must be a non-empty string")
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if posix.is_absolute() or windows.is_absolute():
        raise SnapshotPreparationError(
            "manifest verification", f"Absolute artifact path: {value}")
    if "\\" in value:
        raise SnapshotPreparationError(
            "manifest verification", f"Non-canonical artifact path: {value}")
    parts = posix.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise SnapshotPreparationError(
            "manifest verification", f"Artifact path traversal: {value}")
    canonical = posix.as_posix()
    if canonical != value:
        raise SnapshotPreparationError(
            "manifest verification", f"Non-canonical artifact path: {value}")
    return canonical


def _verify_artifacts(snapshot_dir: Path, records: list[dict]) -> None:
    if not records:
        raise SnapshotPreparationError(
            "manifest verification", "Artifact inventory is empty")
    paths: list[str] = []
    root = snapshot_dir.resolve()
    for record in records:
        if not isinstance(record, dict):
            raise SnapshotPreparationError(
                "manifest verification", "Artifact record is not an object")
        canonical = _manifest_path(record)
        paths.append(canonical)
        relative = Path(*PurePosixPath(canonical).parts)
        candidate = root
        for part in relative.parts:
            candidate = candidate / part
            if candidate.is_symlink():
                raise SnapshotPreparationError(
                    "manifest verification",
                    f"Artifact path contains a symlink: {canonical}",
                )
        path = candidate.resolve()
        if root not in path.parents:
            raise SnapshotPreparationError(
                "manifest verification", f"Artifact escapes snapshot: {canonical}")
        if not path.is_file():
            raise SnapshotPreparationError(
                "manifest verification",
                f"Artifact is missing or not a regular file: {canonical}",
            )
        size = path.stat().st_size
        if not isinstance(record.get("size"), int) or size != record["size"]:
            raise SnapshotPreparationError(
                "manifest verification", f"Artifact size changed: {canonical}")
        if size == 0:
            raise SnapshotPreparationError(
                "manifest verification", f"Artifact is empty: {canonical}")
        if not isinstance(record.get("sha256"), str) or file_hash(path) != record["sha256"]:
            raise SnapshotPreparationError(
                "manifest verification", f"Artifact hash changed: {canonical}")
    if len(paths) != len(set(paths)):
        raise SnapshotPreparationError(
            "manifest verification", "Duplicate artifact paths")


def _verify_complete_inventory(
    snapshot_dir: Path,
    records: list[dict],
) -> None:
    listed = {_manifest_path(record) for record in records}
    actual = {
        record["path"] for record in _artifact_records(snapshot_dir)
    }
    missing = sorted(actual - listed)
    unknown = sorted(listed - actual)
    if missing or unknown:
        raise SnapshotPreparationError(
            "manifest verification",
            f"Artifact inventory mismatch; unlisted={missing}, missing={unknown}",
        )
    missing_required = sorted(set(REQUIRED_ARTIFACT_PATHS) - listed)
    if missing_required:
        raise SnapshotPreparationError(
            "manifest verification",
            f"Missing required artifact roles: {missing_required}",
        )


def _verify_manifest_document(
    snapshot_dir: Path,
    manifest: dict,
    *,
    expected_status: str,
) -> None:
    if manifest.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise SnapshotPreparationError(
            "manifest verification", "Unsupported snapshot manifest version")
    if manifest.get("status") != expected_status:
        raise SnapshotPreparationError(
            "manifest verification",
            f"Manifest status must be {expected_status!r}",
        )
    records = manifest.get("artifacts")
    if not isinstance(records, list):
        raise SnapshotPreparationError(
            "manifest verification", "Artifact inventory must be a list")
    if manifest.get("required_artifacts") != list(REQUIRED_ARTIFACT_PATHS):
        raise SnapshotPreparationError(
            "manifest verification", "Required artifact roles changed")
    _verify_artifacts(snapshot_dir, records)
    _verify_complete_inventory(snapshot_dir, records)


def write_and_verify_manifest(snapshot_dir: Path, manifest: dict) -> Path:
    manifest_path = snapshot_dir / MANIFEST_NAME
    temporary_path = snapshot_dir / TEMP_MANIFEST_NAME
    manifest_path.unlink(missing_ok=True)
    temporary_path.unlink(missing_ok=True)
    records = _artifact_records(snapshot_dir)
    verifying = {
        **manifest,
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "status": "verifying",
        "artifacts": records,
        "required_artifacts": list(REQUIRED_ARTIFACT_PATHS),
    }
    try:
        _atomic_json(temporary_path, verifying)
        stored_verifying = json.loads(
            temporary_path.read_text(encoding="utf-8"))
        _verify_manifest_document(
            snapshot_dir, stored_verifying, expected_status="verifying")
        complete = {**stored_verifying, "status": "complete"}
        _atomic_json(temporary_path, complete)
        stored_complete = json.loads(
            temporary_path.read_text(encoding="utf-8"))
        _verify_manifest_document(
            snapshot_dir, stored_complete, expected_status="complete")
        temporary_path.replace(manifest_path)
        return manifest_path
    except Exception:
        temporary_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        raise


def verify_snapshot_manifest(snapshot_dir: Path) -> dict:
    manifest_path = snapshot_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise SnapshotPreparationError(
            "manifest verification", "Completed snapshot manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _verify_manifest_document(
        snapshot_dir, manifest, expected_status="complete")
    return manifest


def _write_preparation_failure(
    snapshot_dir: Path,
    step: str,
    error: Exception,
) -> None:
    (snapshot_dir / TEMP_MANIFEST_NAME).unlink(missing_ok=True)
    (snapshot_dir / MANIFEST_NAME).unlink(missing_ok=True)
    failure = {
        "status": "failed",
        "step": step,
        "error": str(error),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_directory": str(snapshot_dir),
    }
    _atomic_json(snapshot_dir / "preparation_failure.json", failure)


def _reference_comparison(reference_job: Path, snapshot: dict) -> dict:
    reference_config = json.loads(
        (reference_job / "config.json").read_text(encoding="utf-8"))
    reference_case_inputs = json.loads(
        (reference_job / "free_compressed" / "case_inputs.json").read_text(
            encoding="utf-8"))
    current_config = snapshot["diagnostic_configuration"]
    current_inputs = snapshot["free_compressed_case_inputs"]
    expected = validate_diagnostic_config(reference_config)
    return {
        "reference_job_id": reference_job.name,
        "reference_capture_equal": expected == current_config,
        "reference_free_case_inputs_equal": (
            reference_case_inputs["free_compressed"]["pre_mumps_capture"]
            == current_inputs["free_compressed"]["pre_mumps_capture"]
        ),
        "reference_contact_faces": reference_case_inputs["free_compressed"].get(
            "contact_faces"),
        "current_contact_faces": current_inputs["free_compressed"].get(
            "contact_faces"),
        "reference_contact_points": reference_case_inputs["free_compressed"].get(
            "contact_points"),
        "current_contact_points": current_inputs["free_compressed"].get(
            "contact_points"),
    }


def prepare_snapshot(
    config_path: Path,
    *,
    output_parent: Path | None = None,
    distribution: str | None = None,
    converter_timeout_s: int = CONVERSION_TIMEOUT_S,
    reference_job: Path | None = None,
) -> Path:
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    capture = validate_diagnostic_config(config)
    distribution = (
        distribution
        or os.environ.get(DISTRIBUTION_ENVIRONMENT, DEFAULT_WSL_DISTRIBUTION)
    )
    snapshot_dir = allocate_snapshot_directory(
        output_parent or default_output_parent())
    current_step = "snapshot allocation"
    try:
        _atomic_json(snapshot_dir / "config.json", config)

        current_step = "Elmer model preparation"
        elmer_dir = snapshot_dir / "elmer_model"
        prepare_elmer_model(
            config_path.parent,
            elmer_dir,
            joints="spring",
            integrated=True,
        )

        current_step = "Aster baseline array export"
        baseline_dir = snapshot_dir / "aster_baseline"
        baseline_dir.mkdir()
        export_aster_arrays(
            output_dir=baseline_dir,
            source_mesh=elmer_dir / "three_body.msh",
        )

        current_step = "Aster baseline case generation"
        generate_three_body_case(
            ROOT,
            baseline_dir / "case.comm",
            baseline_dir / "case_inputs.json",
            baseline_dir / "mesh_manifest.json",
            linear_solver="MUMPS",
        )

        current_step = "Aster baseline MED conversion"
        convert_to_med(
            capture["runtime_root"],
            distribution,
            baseline_dir / "three_body_mesh_arrays.npz",
            baseline_dir / "mesh.med",
            converter_timeout_s,
        )

        current_step = "free-compressed input preparation"
        free_dir = snapshot_dir / "free_compressed"
        free_result = prepare_free_compressed_inputs(
            baseline_dir, free_dir)
        if free_result.get("status") != "prepared":
            raise SnapshotPreparationError(
                current_step, f"Unexpected preparation result: {free_result!r}")

        current_step = "free-compressed MED conversion"
        convert_to_med(
            capture["runtime_root"],
            distribution,
            free_dir / "three_body_mesh_arrays.npz",
            free_dir / "mesh.med",
            converter_timeout_s,
        )

        current_step = "free-compressed export generation"
        free_inputs = json.loads(
            (free_dir / "case_inputs.json").read_text(encoding="utf-8"))
        write_free_compressed_export(
            free_dir,
            free_dir / "case.comm",
            free_dir / "mesh.med",
            free_inputs["free_compressed"].get("execution_mode", "full"),
            86400,
        )

        current_step = "snapshot verification"
        baseline_inputs = json.loads(
            (baseline_dir / "case_inputs.json").read_text(encoding="utf-8"))
        validate_generated_case_inputs(
            baseline_inputs, free_inputs, capture,
        )

        generated = {
            "diagnostic_configuration": capture,
            "source_config": str(config_path),
            "source_config_sha256": file_hash(config_path),
            "source_mesh_path": str((elmer_dir / "three_body.msh").resolve()),
            "source_mesh_sha256": file_hash(elmer_dir / "three_body.msh"),
            "runtime": runtime_identity(capture["runtime_root"], distribution),
            "generator_files": [
                {
                    "path": str(path),
                    "sha256": file_hash(path),
                }
                for path in (
                    Path(__file__).resolve(),
                    (ROOT / "Elmer" / "three_body_diagnostic.py"),
                    (ROOT / "Aster" / "build_three_body_mesh_arrays.py"),
                    (ROOT / "Aster" / "generate_three_body_case.py"),
                    (ROOT / "Aster" / "free_compressed.py"),
                    (ROOT / "Aster" / "free_compressed_mesh.py"),
                    (ROOT / "Aster" / CONVERTER_NAME),
                )
            ],
            "python": {
                "executable": sys.executable,
                "version": sys.version,
            },
            "baseline_case_inputs": baseline_inputs,
            "free_compressed_case_inputs": free_inputs,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "snapshot_mode": "preparation_only",
            "solver_started": False,
        }
        if reference_job is not None:
            generated["reference_comparison"] = _reference_comparison(
                reference_job.resolve(), generated)
        write_and_verify_manifest(snapshot_dir, generated)
        return snapshot_dir
    except Exception as error:
        _write_preparation_failure(snapshot_dir, current_step, error)
        if isinstance(error, SnapshotPreparationError):
            raise
        raise SnapshotPreparationError(current_step, str(error)) from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config.json",
    )
    parser.add_argument("--output-parent", type=Path, default=default_output_parent())
    parser.add_argument("--reference-job", type=Path)
    parser.add_argument(
        "--distribution",
        default=os.environ.get(DISTRIBUTION_ENVIRONMENT, DEFAULT_WSL_DISTRIBUTION),
    )
    parser.add_argument("--conversion-timeout-s", type=int, default=CONVERSION_TIMEOUT_S)
    args = parser.parse_args()
    snapshot = prepare_snapshot(
        args.config,
        output_parent=args.output_parent,
        distribution=args.distribution,
        converter_timeout_s=args.conversion_timeout_s,
        reference_job=args.reference_job,
    )
    print(snapshot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
