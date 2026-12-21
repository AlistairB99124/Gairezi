"""Disconnected prepared-diagnostic worker contract and synthetic execution."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Protocol


class PreparedDiagnosticWorkerError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedDiagnosticWorkerRequest:
    job_id: str
    job_directory: Path
    execution_root: Path
    descriptor_sha256: str
    receipt_sha256: str
    registered_manifest_sha256: str
    runtime_identity: dict
    artifact_inventory: tuple[dict, ...]
    stage_identity: str


@dataclass(frozen=True)
class PreparedDiagnosticExecutionSpecification:
    schema_version: int
    job_id: str
    case_file: str
    med_mesh: str
    case_inputs: str
    mesh_manifest: str
    output_directory: str
    runtime_root: str
    runtime_profile: str
    runtime_library_sha256: str
    runtime_manifest_sha256: str
    execution_mode: str
    time_limit_s: int
    memory_limit_mb: int
    mpi_rank_count: int
    cpu_count: int
    capture: dict
    capture_environment: dict
    input_hashes: dict
    launch_descriptor_sha256: str
    input_receipt_sha256: str
    expected_output_paths: dict


@dataclass(frozen=True)
class PreparedDiagnosticLaunchContext:
    job_id: str
    launch_intent_id: str
    attempt_id: str
    capacity_ownership_token: str
    attempt_ownership_token: str
    execution_specification_sha256: str
    requested_at: float


@dataclass(frozen=True)
class PreparedDiagnosticProcessIdentity:
    synthetic_id: str
    launcher: str
    attempt_id: str | None = None
    attempt_ownership_token: str | None = None
    synthetic: bool = True
    identity_source: str = "synthetic"
    verification_status: str = "synthetic_unverified"
    observed_at: float | None = None
    windows: dict = field(default_factory=dict)
    wsl: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedDiagnosticArtifactEvidence:
    relative_path: str
    role: str
    size: int
    sha256: str


@dataclass(frozen=True)
class PreparedDiagnosticProcessOutcome:
    process_identity: PreparedDiagnosticProcessIdentity
    exit_code: int | None
    timed_out: bool = False
    cancelled: bool = False
    ambiguous: bool = False
    synthetic: bool = True
    artifacts: tuple[PreparedDiagnosticArtifactEvidence, ...] = ()
    loader_evidence: dict | None = None


class PreparedDiagnosticProcess(Protocol):
    @property
    def identity(self) -> PreparedDiagnosticProcessIdentity:
        ...

    def wait(self) -> PreparedDiagnosticProcessOutcome:
        ...

    def cancel(self) -> None:
        ...


class PreparedDiagnosticProcessLauncher(Protocol):
    def launch(
        self,
        specification: PreparedDiagnosticExecutionSpecification,
        launch_context: PreparedDiagnosticLaunchContext,
    ) -> PreparedDiagnosticProcess:
        ...


@dataclass(frozen=True)
class PreparedDiagnosticEvidenceManifest:
    path: Path
    sha256: str
    synthetic: bool


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def specification_sha256(
    specification: PreparedDiagnosticExecutionSpecification,
) -> str:
    payload = json.dumps(
        asdict(specification),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path, label: str) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PreparedDiagnosticWorkerError(
            f"{label} is unreadable: {error}") from error
    if not isinstance(payload, dict):
        raise PreparedDiagnosticWorkerError(f"{label} must be an object")
    return payload


def _path_contains_symlink(path: Path) -> bool:
    current = Path(path.anchor) if path.anchor else Path()
    for part in path.parts[1:] if path.anchor else path.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _contained_file(
    root: Path,
    path: Path,
    label: str,
) -> Path:
    if not path.is_absolute():
        raise PreparedDiagnosticWorkerError(f"{label} must be absolute")
    if _path_contains_symlink(path):
        raise PreparedDiagnosticWorkerError(
            f"{label} contains a symlink")
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise PreparedDiagnosticWorkerError(
            f"{label} is unavailable: {error}") from error
    if root != resolved and root not in resolved.parents:
        raise PreparedDiagnosticWorkerError(f"{label} escapes its job root")
    if not resolved.is_file():
        raise PreparedDiagnosticWorkerError(f"{label} is not a file")
    return resolved


def _verify_file_record(
    root: Path,
    path: Path,
    record: dict,
    label: str,
) -> dict:
    resolved = _contained_file(root, path, label)
    size = record.get("size")
    digest = record.get("sha256")
    if not isinstance(size, int) or not isinstance(digest, str):
        raise PreparedDiagnosticWorkerError(f"{label} record is malformed")
    if resolved.stat().st_size != size or file_sha256(resolved) != digest:
        raise PreparedDiagnosticWorkerError(f"{label} changed")
    return {
        "path": str(resolved),
        "size": size,
        "sha256": digest,
    }


def _capture_environment(
    output_directory: Path,
    capture: dict,
) -> dict:
    return {
        "LAMB_PRE_MUMPS_PATH": str(
            output_directory / "pre_mumps_tangent_capture.bin"),
        "LAMB_CONTACT_STATE_CAPTURE": "1",
        "LAMB_CONTACT_STATE_TARGET_ITERATION": str(
            capture["target_iteration"]),
        "LAMB_CONTACT_STATE_TARGET_INSTANT": repr(
            float(capture["target_instant"])),
        "LAMB_CONTACT_STATE_TARGET_NODE": capture["target_node"],
        "LAMB_CONTACT_STATE_TARGET_COMPONENT": capture["target_component"],
    }


def prepare_execution_specification(
    request: PreparedDiagnosticWorkerRequest,
    *,
    approved_runtime_profile_id: str,
    approved_library_sha256: str,
    approved_stage: str,
    approved_capture: dict,
    approved_execution: dict,
    approved_input_paths: tuple[str, ...],
) -> PreparedDiagnosticExecutionSpecification:
    raw_job_root = request.job_directory
    raw_execution_root = request.execution_root
    if (
        not raw_job_root.is_absolute()
        or not raw_execution_root.is_absolute()
        or _path_contains_symlink(raw_job_root)
        or _path_contains_symlink(raw_execution_root)
    ):
        raise PreparedDiagnosticWorkerError(
            "Prepared job and execution roots must be canonical absolute paths")
    job_root = raw_job_root.resolve()
    execution_root = raw_execution_root.resolve()
    if (
        not job_root.is_dir()
        or execution_root == job_root
        or job_root not in execution_root.parents
    ):
        raise PreparedDiagnosticWorkerError(
            "Prepared execution root is not contained by the job")
    descriptor_path = _contained_file(
        execution_root,
        execution_root / "launch" / "launch_descriptor.json",
        "launch descriptor",
    )
    receipt_path = _contained_file(
        execution_root,
        execution_root / "input_receipt.json",
        "input receipt",
    )
    if file_sha256(descriptor_path) != request.descriptor_sha256:
        raise PreparedDiagnosticWorkerError(
            "Launch descriptor changed after reservation")
    if file_sha256(receipt_path) != request.receipt_sha256:
        raise PreparedDiagnosticWorkerError(
            "Input receipt changed after reservation")
    descriptor = _read_json(descriptor_path, "launch descriptor")
    receipt = _read_json(receipt_path, "input receipt")
    if (
        descriptor.get("schema_version") != 1
        or descriptor.get("kind") != "prepared_diagnostic_launch_descriptor"
        or descriptor.get("executable") is not False
        or descriptor.get("uses_source_export") is not False
        or descriptor.get("job_id") != request.job_id
        or descriptor.get("stage") != approved_stage
        or request.stage_identity != approved_stage
        or descriptor.get("runtime_profile") != approved_runtime_profile_id
    ):
        raise PreparedDiagnosticWorkerError(
            "Launch descriptor violates the prepared diagnostic contract")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("job_id") != request.job_id
        or receipt.get("registered_manifest_sha256")
        != request.registered_manifest_sha256
        or receipt.get("launch_descriptor_sha256") != request.descriptor_sha256
    ):
        raise PreparedDiagnosticWorkerError(
            "Input receipt does not match the prepared reservation")
    runtime = descriptor.get("runtime")
    if not isinstance(runtime, dict):
        raise PreparedDiagnosticWorkerError(
            "Descriptor runtime identity is malformed")
    if runtime != request.runtime_identity:
        raise PreparedDiagnosticWorkerError(
            "Descriptor runtime identity changed")
    if (
        runtime.get("library_sha256")
        != approved_library_sha256
        or descriptor.get("expected_library_sha256")
        != approved_library_sha256
        or runtime.get("manifest_sha256") != request.runtime_identity.get(
            "manifest_sha256")
    ):
        raise PreparedDiagnosticWorkerError(
            "Descriptor runtime/library identity is not approved")
    if descriptor.get("execution") != approved_execution:
        raise PreparedDiagnosticWorkerError(
            "Descriptor execution policy is not server-approved")
    if descriptor.get("capture") != approved_capture:
        raise PreparedDiagnosticWorkerError(
            "Descriptor capture target is not approved")
    if receipt.get("runtime") != request.runtime_identity:
        raise PreparedDiagnosticWorkerError(
            "Receipt runtime identity changed")
    receipt_inputs = receipt.get("inputs")
    descriptor_inputs = descriptor.get("inputs")
    if (
        not isinstance(receipt_inputs, list)
        or not isinstance(descriptor_inputs, list)
        or len(receipt_inputs) != len(approved_input_paths)
        or len(descriptor_inputs) != len(approved_input_paths)
    ):
        raise PreparedDiagnosticWorkerError(
            "Prepared input inventory is incomplete")
    receipt_by_source = {
        item.get("source_artifact"): item
        for item in receipt_inputs
        if isinstance(item, dict)
    }
    descriptor_by_source = {
        item.get("source_artifact"): item
        for item in descriptor_inputs
        if isinstance(item, dict)
    }
    registered = {
        item.get("path"): item
        for item in request.artifact_inventory
        if isinstance(item, dict)
    }
    if set(receipt_by_source) != set(approved_input_paths):
        raise PreparedDiagnosticWorkerError(
            "Receipt input paths changed")
    if set(descriptor_by_source) != set(approved_input_paths):
        raise PreparedDiagnosticWorkerError(
            "Descriptor input paths changed")
    if not set(approved_input_paths).issubset(registered):
        raise PreparedDiagnosticWorkerError(
            "Registered artifact inventory is incomplete")
    verified_inputs: dict[str, dict] = {}
    input_directory = (execution_root / "inputs").resolve()
    for source_path in approved_input_paths:
        receipt_record = receipt_by_source[source_path]
        descriptor_record = descriptor_by_source[source_path]
        registered_record = registered[source_path]
        destination = receipt_record.get("destination")
        if (
            not isinstance(destination, str)
            or destination not in {
                "case.comm", "case_inputs.json", "mesh.med",
                "mesh_manifest.json",
            }
            or descriptor_record != {
                key: receipt_record.get(key)
                for key in (
                    "source_artifact",
                    "destination",
                    "size",
                    "sha256",
                )
            }
            or receipt_record.get("source_sha256")
            != registered_record.get("sha256")
            or receipt_record.get("size") != registered_record.get("size")
            or receipt_record.get("sha256") != registered_record.get("sha256")
        ):
            raise PreparedDiagnosticWorkerError(
                f"Prepared input record mismatch: {source_path}")
        verified_inputs[destination] = _verify_file_record(
            execution_root,
            input_directory / destination,
            receipt_record,
            f"prepared input {destination}",
        )
    input_paths = descriptor.get("input_paths")
    expected_paths = {
        "case_comm": str(input_directory / "case.comm"),
        "mesh_med": str(input_directory / "mesh.med"),
        "case_inputs": str(input_directory / "case_inputs.json"),
    }
    if input_paths != expected_paths:
        raise PreparedDiagnosticWorkerError(
            "Descriptor executable input paths changed")
    output_path = Path(descriptor.get("output_directory", ""))
    try:
        output_directory = output_path.resolve(strict=True)
    except OSError as error:
        raise PreparedDiagnosticWorkerError(
            f"Prepared output directory is unavailable: {error}") from error
    if (
        _path_contains_symlink(output_path)
        or output_directory != (execution_root / "outputs").resolve()
        or not output_directory.is_dir()
    ):
        raise PreparedDiagnosticWorkerError(
            "Descriptor output directory is not job-owned")
    capture = descriptor["capture"]
    specification = PreparedDiagnosticExecutionSpecification(
        schema_version=1,
        job_id=request.job_id,
        case_file=str(input_directory / "case.comm"),
        med_mesh=str(input_directory / "mesh.med"),
        case_inputs=str(input_directory / "case_inputs.json"),
        mesh_manifest=str(input_directory / "mesh_manifest.json"),
        output_directory=str(output_directory),
        runtime_root=runtime["root"],
        runtime_profile=approved_runtime_profile_id,
        runtime_library_sha256=runtime["library_sha256"],
        runtime_manifest_sha256=runtime["manifest_sha256"],
        execution_mode=approved_execution["execution_mode"],
        time_limit_s=approved_execution["time_limit_s"],
        memory_limit_mb=approved_execution["memory_limit_mb"],
        mpi_rank_count=approved_execution["mpi_rank_count"],
        cpu_count=approved_execution["cpu_count"],
        capture=dict(capture),
        capture_environment=_capture_environment(
            output_directory, capture),
        input_hashes={
            name: record["sha256"]
            for name, record in verified_inputs.items()
        },
        launch_descriptor_sha256=request.descriptor_sha256,
        input_receipt_sha256=request.receipt_sha256,
        expected_output_paths={
            "evidence_manifest": str(
                output_directory / "worker_evidence.json"),
            "capture_root": str(
                output_directory / "pre_mumps_tangent_capture.bin"),
        },
    )
    return specification


def launch_prepared_diagnostic(
    specification: PreparedDiagnosticExecutionSpecification,
    launch_context: PreparedDiagnosticLaunchContext,
    launcher: PreparedDiagnosticProcessLauncher,
) -> PreparedDiagnosticProcess:
    if launcher is None:
        raise PreparedDiagnosticWorkerError(
            "Prepared diagnostic launcher is unavailable")
    try:
        return launcher.launch(specification, launch_context)
    except Exception as error:
        raise PreparedDiagnosticWorkerError(
            f"Prepared diagnostic mock launch failed: {error}") from error


def validate_process_outcome(
    specification: PreparedDiagnosticExecutionSpecification,
    outcome: PreparedDiagnosticProcessOutcome,
) -> tuple[str, str | None]:
    if outcome.ambiguous:
        return "interrupted", "Prepared diagnostic process state is ambiguous"
    if outcome.cancelled:
        return "cancelled", "Prepared diagnostic process was cancelled"
    if outcome.timed_out:
        return "failed", "Prepared diagnostic process timed out"
    if outcome.exit_code is None or outcome.exit_code != 0:
        return "failed", (
            "Prepared diagnostic process exited with code "
            f"{outcome.exit_code!r}"
        )
    output_directory = Path(specification.output_directory).resolve()
    if not outcome.synthetic:
        return "failed", (
            "Disconnected prepared worker refuses non-synthetic success")
    for evidence in outcome.artifacts:
        path = (output_directory / evidence.relative_path).resolve()
        if output_directory not in path.parents or not path.is_file():
            return "failed", (
                f"Required synthetic evidence is missing: "
                f"{evidence.relative_path}"
            )
        if (
            path.stat().st_size != evidence.size
            or file_sha256(path) != evidence.sha256
        ):
            return "failed", (
                f"Synthetic evidence changed: {evidence.relative_path}"
            )
    loader = outcome.loader_evidence or {}
    if loader.get("kind") != "synthetic_unverified":
        return "failed", "Loader identity evidence is not synthetic/unverified"
    return "succeeded", None


def write_evidence_manifest(
    specification: PreparedDiagnosticExecutionSpecification,
    outcome: PreparedDiagnosticProcessOutcome | None,
    *,
    attempt_id: str | None = None,
    status: str,
    error: str | None,
    started_at: float | None,
    finished_at: float | None,
) -> PreparedDiagnosticEvidenceManifest:
    if (
        not isinstance(attempt_id, str)
        or len(attempt_id) != 32
        or any(
            character not in "0123456789abcdef"
            for character in attempt_id
        )
    ):
        raise PreparedDiagnosticWorkerError(
            "Attempt identity is invalid")
    if (
        outcome is not None
        and outcome.process_identity.attempt_id != attempt_id
    ):
        raise PreparedDiagnosticWorkerError(
            "Process outcome belongs to another attempt")
    path = Path(specification.expected_output_paths["evidence_manifest"])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "synthetic": True,
        "job_id": specification.job_id,
        "attempt_id": attempt_id,
        "status": status,
        "error": error,
        "started_at": started_at,
        "finished_at": finished_at,
        "execution_specification_sha256": specification_sha256(specification),
        "launch_descriptor_sha256": (
            specification.launch_descriptor_sha256),
        "input_receipt_sha256": specification.input_receipt_sha256,
        "runtime": {
            "profile": specification.runtime_profile,
            "root": specification.runtime_root,
            "library_sha256": specification.runtime_library_sha256,
            "manifest_sha256": specification.runtime_manifest_sha256,
            "loaded_library_identity": (
                outcome.loader_evidence
                if outcome is not None
                else {"kind": "synthetic_unverified"}
            ),
        },
        "process": (
            asdict(outcome.process_identity)
            if outcome is not None
            else None
        ),
        "exit_code": outcome.exit_code if outcome is not None else None,
        "timed_out": outcome.timed_out if outcome is not None else False,
        "cancelled": outcome.cancelled if outcome is not None else False,
        "ambiguous": outcome.ambiguous if outcome is not None else False,
        "artifacts": [
            asdict(artifact)
            for artifact in outcome.artifacts
        ] if outcome is not None else [],
        "input_hashes": dict(specification.input_hashes),
    }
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
    return PreparedDiagnosticEvidenceManifest(
        path=path,
        sha256=file_sha256(path),
        synthetic=True,
    )
