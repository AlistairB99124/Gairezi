"""Disconnected production-launch boundary for prepared diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable, Protocol

from Aster.prepared_diagnostic_worker import (
    PreparedDiagnosticExecutionSpecification,
    PreparedDiagnosticLaunchContext,
    PreparedDiagnosticProcess,
    PreparedDiagnosticWorkerError,
)
from Aster.prepared_diagnostic_wsl_client import (
    OPERATION_HEARTBEAT,
    PreparedDiagnosticWslClient,
    WslClientError,
    WslSupervisorRequest,
)
from Aster.prepared_diagnostic_evidence import (
    AttemptEvidenceError,
    attempt_evidence_paths,
)


APPROVED_RUNTIME_PROFILE = (
    "code_aster_16_9_contact_tangent_capture_v1"
)
APPROVED_DIAGNOSTIC_LIBRARY_SHA256 = (
    "54857e0bd936711c8acf6fe25616a2254d0f34f5bca5dde005d92bee925f0a5e"
)
APPROVED_PRODUCTION_LIBRARY_SHA256 = (
    "fc4eb0285c03131fd940a227e8cc7ef7e1b990703c078b6aa558eea111b5aea4"
)
APPROVED_RUNTIME_MANIFEST_SHA256 = (
    "fc421906b54d4e602c772534a8e4a74082e434cc8cfe761a2d8f85c77ac88937"
)
APPROVED_CAPTURE = {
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


class PreparedDiagnosticLauncherUnavailable(
        PreparedDiagnosticWorkerError):
    pass


class PreparedDiagnosticProcessFactory(Protocol):
    def __call__(
        self,
        specification: PreparedDiagnosticExecutionSpecification,
        plan: "PreparedDiagnosticLaunchPlan",
        launch_context: PreparedDiagnosticLaunchContext,
    ) -> PreparedDiagnosticProcess:
        ...


@dataclass(frozen=True)
class PreparedDiagnosticLaunchPlan:
    job_id: str
    runtime_root: str
    runtime_library_sha256: str
    production_library_sha256: str
    runtime_manifest_sha256: str
    case_file: str
    mesh_file: str
    output_file: str
    gravity_restart_directory: str
    working_directory: str
    log_file: str
    export_path: str
    export_case_unit: int
    export_mesh_unit: int
    export_result_unit: int
    time_limit_s: int
    memory_limit_mb: int
    mpi_rank_count: int
    cpu_count: int
    environment: dict
    specification_sha256: str
    executable: bool = False


def _absolute_path(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise PreparedDiagnosticWorkerError(
            f"{label} must be an absolute job-owned path")
    if path.is_symlink():
        raise PreparedDiagnosticWorkerError(
            f"{label} cannot be a symlink")
    return path.resolve()


def _contains(parent: Path, child: Path) -> bool:
    return child == parent or parent in child.parents


def _specification_hash(
    specification: PreparedDiagnosticExecutionSpecification,
) -> str:
    from Aster.prepared_diagnostic_worker import specification_sha256

    return specification_sha256(specification)


def build_production_launch_plan(
    specification: PreparedDiagnosticExecutionSpecification,
) -> PreparedDiagnosticLaunchPlan:
    if specification.schema_version != 1:
        raise PreparedDiagnosticWorkerError(
            "Unsupported execution specification schema")
    if specification.runtime_profile != APPROVED_RUNTIME_PROFILE:
        raise PreparedDiagnosticWorkerError(
            "Runtime profile is not approved")
    if (
        specification.runtime_library_sha256
        != APPROVED_DIAGNOSTIC_LIBRARY_SHA256
    ):
        raise PreparedDiagnosticWorkerError(
            "Diagnostic overlay library hash is not approved")
    if (
        specification.runtime_manifest_sha256
        != APPROVED_RUNTIME_MANIFEST_SHA256
    ):
        raise PreparedDiagnosticWorkerError(
            "Runtime manifest hash is not approved")
    if specification.capture != APPROVED_CAPTURE:
        raise PreparedDiagnosticWorkerError(
            "Capture configuration is not approved")
    if specification.execution_mode != "gravity_only":
        raise PreparedDiagnosticWorkerError(
            "Only the approved gravity-only profile is supported")
    if (
        specification.time_limit_s != 86400
        or specification.memory_limit_mb != 24000
        or specification.mpi_rank_count != 1
        or specification.cpu_count != 4
    ):
        raise PreparedDiagnosticWorkerError(
            "Execution limits are not server-approved")
    case_file = _absolute_path(
        specification.case_file, "case file")
    mesh_file = _absolute_path(
        specification.med_mesh, "MED mesh")
    case_inputs = _absolute_path(
        specification.case_inputs, "case inputs")
    mesh_manifest = _absolute_path(
        specification.mesh_manifest, "mesh manifest")
    output_directory = _absolute_path(
        specification.output_directory, "output directory")
    execution_root = output_directory.parent
    inputs = execution_root / "inputs"
    if not (
        case_file.name == "case.comm"
        and mesh_file.name == "mesh.med"
        and case_inputs.name == "case_inputs.json"
        and mesh_manifest.name == "mesh_manifest.json"
        and case_file.parent == inputs
        and mesh_file.parent == inputs
        and case_inputs.parent == inputs
        and mesh_manifest.parent == inputs
        and output_directory.name == "outputs"
    ):
        raise PreparedDiagnosticWorkerError(
            "Execution paths are not the approved job-owned layout")
    for path in (case_file, mesh_file, case_inputs, mesh_manifest):
        if not path.is_file():
            raise PreparedDiagnosticWorkerError(
                f"Approved input is missing: {path.name}")
    if not output_directory.is_dir():
        raise PreparedDiagnosticWorkerError(
            "Job-owned output directory is missing")
    if not _contains(inputs, case_file):
        raise PreparedDiagnosticWorkerError(
            "Case file escapes the immutable input directory")
    expected_environment = {
        "LAMB_PRE_MUMPS_PATH": str(
            output_directory / "pre_mumps_tangent_capture.bin"),
        "LAMB_CONTACT_STATE_CAPTURE": "1",
        "LAMB_CONTACT_STATE_TARGET_ITERATION": "24",
        "LAMB_CONTACT_STATE_TARGET_INSTANT": "0.2",
        "LAMB_CONTACT_STATE_TARGET_NODE": "N57776",
        "LAMB_CONTACT_STATE_TARGET_COMPONENT": "LAGS_F1",
    }
    if specification.capture_environment != expected_environment:
        raise PreparedDiagnosticWorkerError(
            "Capture environment is not server-approved")
    export_path = execution_root / "launch" / "free_compressed.export"
    output_file = output_directory / "result.med"
    restart_directory = output_directory / "gravity_restart_base"
    log_file = output_directory / "solver.log"
    return PreparedDiagnosticLaunchPlan(
        job_id=specification.job_id,
        runtime_root=specification.runtime_root,
        runtime_library_sha256=specification.runtime_library_sha256,
        production_library_sha256=APPROVED_PRODUCTION_LIBRARY_SHA256,
        runtime_manifest_sha256=specification.runtime_manifest_sha256,
        case_file=str(case_file),
        mesh_file=str(mesh_file),
        output_file=str(output_file),
        gravity_restart_directory=str(restart_directory),
        working_directory=str(execution_root),
        log_file=str(log_file),
        export_path=str(export_path),
        export_case_unit=1,
        export_mesh_unit=20,
        export_result_unit=80,
        time_limit_s=specification.time_limit_s,
        memory_limit_mb=specification.memory_limit_mb,
        mpi_rank_count=specification.mpi_rank_count,
        cpu_count=specification.cpu_count,
        environment=dict(expected_environment),
        specification_sha256=_specification_hash(specification),
        executable=False,
    )


def build_wsl_supervisor_request(
    specification: PreparedDiagnosticExecutionSpecification,
    plan: PreparedDiagnosticLaunchPlan,
    launch_context: PreparedDiagnosticLaunchContext,
    *,
    operation: str = OPERATION_HEARTBEAT,
) -> WslSupervisorRequest:
    if operation != OPERATION_HEARTBEAT:
        raise PreparedDiagnosticWorkerError(
            "Supervisor operation is not supported")
    token_pattern = r"[0-9a-f]{32}"
    if (
        specification.job_id != plan.job_id
        or launch_context.job_id != plan.job_id
        or plan.specification_sha256
        != launch_context.execution_specification_sha256
        or launch_context.requested_at <= 0
        or not re.fullmatch(
            token_pattern,
            launch_context.capacity_ownership_token,
        )
        or not re.fullmatch(
            token_pattern,
            launch_context.attempt_ownership_token,
        )
        or launch_context.capacity_ownership_token
        == launch_context.attempt_ownership_token
    ):
        raise PreparedDiagnosticWorkerError(
            "Prepared launch identities do not match")
    try:
        paths = attempt_evidence_paths(
            launch_context.attempt_id)
        request = WslSupervisorRequest(
            schema_version=3,
            attempt_id=launch_context.attempt_id,
            job_id=launch_context.job_id,
            launch_intent_id=(
                launch_context.launch_intent_id
            ),
            execution_spec_sha256=(
                launch_context.execution_specification_sha256
            ),
            attempt_ownership_token=launch_context.attempt_ownership_token,
            operation=operation,
            status_file=paths.status_file,
            log_file=paths.log_file,
            requested_at=launch_context.requested_at,
            synthetic_root=paths.root,
        )
        return request.validate()
    except (
        ValueError,
        WslClientError,
        AttemptEvidenceError,
    ) as error:
        raise PreparedDiagnosticWorkerError(
            f"WSL request mapping is invalid: {error}"
        ) from error


class PreparedDiagnosticWslProcessFactory:
    def __init__(
        self,
        wsl_client: PreparedDiagnosticWslClient,
    ) -> None:
        self._wsl_client = wsl_client

    def __call__(
        self,
        specification: PreparedDiagnosticExecutionSpecification,
        plan: PreparedDiagnosticLaunchPlan,
        launch_context: PreparedDiagnosticLaunchContext,
    ) -> PreparedDiagnosticProcess:
        request = build_wsl_supervisor_request(
            specification, plan, launch_context)
        return self._wsl_client.launch(request)


class PreparedDiagnosticProductionLauncher:
    """Validated but disconnected production launch boundary."""

    def __init__(
        self,
        process_factory: Callable[
            [
                PreparedDiagnosticExecutionSpecification,
                PreparedDiagnosticLaunchPlan,
                PreparedDiagnosticLaunchContext,
            ],
            PreparedDiagnosticProcess,
        ] | None = None,
        ownership_guard: Callable[
            [
                PreparedDiagnosticExecutionSpecification,
                PreparedDiagnosticLaunchContext,
            ],
            None,
        ] | None = None,
    ) -> None:
        self._process_factory = process_factory
        self._ownership_guard = ownership_guard

    @property
    def connected(self) -> bool:
        return (
            self._process_factory is not None
            and self._ownership_guard is not None
        )

    def launch(
        self,
        specification: PreparedDiagnosticExecutionSpecification,
        launch_context: PreparedDiagnosticLaunchContext,
    ) -> PreparedDiagnosticProcess:
        plan = build_production_launch_plan(specification)
        if (
            self._process_factory is None
            or self._ownership_guard is None
        ):
            raise PreparedDiagnosticLauncherUnavailable(
                "Prepared diagnostic production launcher is disconnected")
        self._ownership_guard(
            specification, launch_context)
        process = self._process_factory(
            specification, plan, launch_context)
        if process is None:
            raise PreparedDiagnosticWorkerError(
                "Production process factory returned no process")
        return process
