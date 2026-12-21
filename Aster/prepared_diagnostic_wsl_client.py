"""Disconnected Windows-to-WSL adapter contract for the heartbeat supervisor."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import PurePosixPath
import re
import threading
import time
import copy
from typing import Callable, Protocol
from uuid import UUID

from Aster.prepared_diagnostic_supervisor import (
    OPERATION_HEARTBEAT,
    SUPERVISOR_SCHEMA_VERSION,
)
from Aster.prepared_diagnostic_evidence import (
    AttemptOwnershipAcknowledgement,
    attempt_evidence_paths,
)
from Aster.prepared_diagnostic_worker import (
    PreparedDiagnosticProcessIdentity,
    PreparedDiagnosticProcessOutcome,
)


ADAPTER_SCHEMA_VERSION = 1
DEFAULT_WSL_DISTRIBUTION = "Debian12"
DEFAULT_PYTHON_EXECUTABLE = "/usr/bin/python3"
DEFAULT_SUPERVISOR_SCRIPT = (
    "/mnt/c/Users/alist/source/repos/Lamb/"
    "Gairezi/Aster/prepared_diagnostic_supervisor.py"
)
DEFAULT_SYNTHETIC_ROOT = "/tmp"
OBSERVATION_STATES = (
    "not_started",
    "launch_requested",
    "launch_acknowledged",
    "supervisor_identity_observed",
    "child_identity_observed",
    "exited",
    "ambiguous",
    "failed",
)
OWNERSHIP_EVENT = "ownership_established"
SUPERVISOR_EVENTS = (
    "supervisor_record_created",
    "launch_acknowledged",
    "child_starting",
    "child_created",
    "heartbeat",
    "child_exited",
    "supervisor_exiting",
    "exited",
)
EVENT_LIFECYCLE_STATE = {
    "supervisor_record_created": "supervisor_record_created",
    "launch_acknowledged": "launch_acknowledged",
    "child_starting": "child_starting",
    "child_created": "child_created",
    "heartbeat": "running",
    "child_exited": "child_exited",
    "supervisor_exiting": "supervisor_exiting",
    "exited": "exited",
}


def _next_supervisor_event(event: str) -> str | None:
    if event in ("", OWNERSHIP_EVENT):
        return SUPERVISOR_EVENTS[0]
    if event == "launch_rejected" or event == "exited":
        return None
    try:
        return SUPERVISOR_EVENTS[SUPERVISOR_EVENTS.index(event) + 1]
    except ValueError:
        return None
    except IndexError:
        return None


class WslClientError(RuntimeError):
    pass


class WslCancellationUnsupported(WslClientError):
    pass


def _hex64(value: object) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None
    )


def _attempt_ownership_token(value: object) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{32}", value) is not None
    )


def _uuid(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        UUID(value)
    except ValueError:
        try:
            UUID(hex=value)
        except ValueError:
            return False
    return True


def _positive_int(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value > 0
    )


def _posix_absolute(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise WslClientError(f"{label} must be a non-empty string")
    path = PurePosixPath(value)
    if not path.is_absolute():
        raise WslClientError(f"{label} must be an absolute POSIX path")
    if any(part in ("", ".", "..") for part in path.parts[1:]):
        raise WslClientError(f"{label} is not canonical")
    if path.as_posix() != value:
        raise WslClientError(f"{label} is not canonical")
    return value


def _contained_posix(root: str, value: str, label: str) -> str:
    canonical_root = _posix_absolute(root, "synthetic root")
    canonical = _posix_absolute(value, label)
    root_path = PurePosixPath(canonical_root)
    path = PurePosixPath(canonical)
    if path != root_path and root_path not in path.parents:
        raise WslClientError(f"{label} escapes synthetic root")
    return canonical


def _canonical_json_hash(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _request_json(request: WslSupervisorRequest) -> str:
    return json.dumps(
        request.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ) + "\n"


@dataclass(frozen=True)
class WslSupervisorConfiguration:
    distribution: str = DEFAULT_WSL_DISTRIBUTION
    python_executable: str = DEFAULT_PYTHON_EXECUTABLE
    supervisor_script: str = DEFAULT_SUPERVISOR_SCRIPT

    def validate(self) -> "WslSupervisorConfiguration":
        if (
            not isinstance(self.distribution, str)
            or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", self.distribution)
            is None
        ):
            raise WslClientError("WSL distribution is invalid")
        _posix_absolute(
            self.python_executable, "Python executable")
        if self.python_executable != DEFAULT_PYTHON_EXECUTABLE:
            raise WslClientError(
                "Python executable is not approved")
        script = _posix_absolute(
            self.supervisor_script, "supervisor script")
        if PurePosixPath(script).name != (
                "prepared_diagnostic_supervisor.py"):
            raise WslClientError(
                "Supervisor script identity is not approved")
        if script != DEFAULT_SUPERVISOR_SCRIPT:
            raise WslClientError(
                "Supervisor script location is not approved")
        return self


@dataclass(frozen=True)
class WslSupervisorRequest:
    schema_version: int
    attempt_id: str
    job_id: str
    launch_intent_id: str
    execution_spec_sha256: str
    attempt_ownership_token: str
    operation: str
    status_file: str
    log_file: str
    requested_at: float
    synthetic_root: str
    child_heartbeat_count: int = 3
    child_heartbeat_interval_s: float = 0.01

    def validate(self) -> "WslSupervisorRequest":
        if self.schema_version != SUPERVISOR_SCHEMA_VERSION:
            raise WslClientError(
                "Unsupported supervisor request schema")
        if not isinstance(self.job_id, str) or not self.job_id:
            raise WslClientError("Job ID is invalid")
        if not _attempt_ownership_token(self.attempt_id):
            raise WslClientError("Attempt identity is invalid")
        if not _uuid(self.launch_intent_id):
            raise WslClientError("Launch-intent UUID is invalid")
        if not _hex64(self.execution_spec_sha256):
            raise WslClientError(
                "Execution-specification hash is invalid")
        if not _attempt_ownership_token(self.attempt_ownership_token):
            raise WslClientError("Ownership token is invalid")
        if (
            self.attempt_id == self.attempt_ownership_token
            or self.attempt_id
            == self.launch_intent_id.replace("-", "")
            or self.attempt_id == self.job_id.replace("-", "")
        ):
            raise WslClientError(
                "Attempt identity reuses another identifier")
        if self.operation != OPERATION_HEARTBEAT:
            raise WslClientError("Supervisor operation is not permitted")
        if not isinstance(self.requested_at, (int, float)):
            raise WslClientError("Request timestamp is invalid")
        if (
            isinstance(self.child_heartbeat_count, bool)
            or not isinstance(self.child_heartbeat_count, int)
            or not 1 <= self.child_heartbeat_count <= 100
        ):
            raise WslClientError("Heartbeat count is invalid")
        if (
            isinstance(self.child_heartbeat_interval_s, bool)
            or not isinstance(
                self.child_heartbeat_interval_s, (int, float))
            or not 0.0 <= float(
                self.child_heartbeat_interval_s) <= 10.0
        ):
            raise WslClientError("Heartbeat interval is invalid")
        _posix_absolute(self.synthetic_root, "synthetic root")
        _contained_posix(
            self.synthetic_root, self.status_file, "status file")
        _contained_posix(
            self.synthetic_root, self.log_file, "log file")
        expected = attempt_evidence_paths(self.attempt_id)
        if (
            self.synthetic_root != expected.root
            or self.status_file != expected.status_file
            or self.log_file != expected.log_file
        ):
            raise WslClientError(
                "Evidence paths do not match attempt identity")
        return self

    def to_dict(self) -> dict:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "attempt_id": self.attempt_id,
            "job_id": self.job_id,
            "launch_intent_id": self.launch_intent_id,
            "execution_spec_sha256": self.execution_spec_sha256,
            "attempt_ownership_token": self.attempt_ownership_token,
            "operation": self.operation,
            "status_file": self.status_file,
            "log_file": self.log_file,
            "requested_at": self.requested_at,
            "synthetic_root": self.synthetic_root,
            "child_heartbeat_count": self.child_heartbeat_count,
            "child_heartbeat_interval_s": (
                self.child_heartbeat_interval_s
            ),
        }


@dataclass(frozen=True)
class WslLaunchSpecification:
    distribution: str
    arguments: tuple[str, ...]
    shell: bool
    stdin_transport_json: str
    request_sha256: str
    status_file: str
    log_file: str
    executable: bool = False


@dataclass(frozen=True)
class WslOwnedLaunchPlan:
    request: WslSupervisorRequest
    launch: WslLaunchSpecification


@dataclass(frozen=True)
class WslSupervisorEvent:
    schema_version: int
    attempt_id: str
    job_id: str
    launch_intent_id: str
    attempt_ownership_token: str
    execution_spec_sha256: str
    ownership_session_id: str
    request_device: int
    request_inode: int
    event: str
    generation: int
    timestamp: float
    supervisor_identity: dict | None
    child_identity: dict | None
    detail: dict


@dataclass(frozen=True)
class WslSupervisorStatus:
    schema_version: int
    attempt_id: str
    job_id: str
    launch_intent_id: str
    attempt_ownership_token: str
    execution_spec_sha256: str
    ownership_session_id: str
    request_device: int
    request_inode: int
    generation: int
    observed_at: float
    lifecycle_state: str
    last_event: str
    supervisor_identity: dict | None
    child_identity: dict | None
    exit_status: int | None
    exit_signal: int | None
    detail: dict


@dataclass(frozen=True)
class WslAdapterEvidence:
    schema_version: int
    attempt_id: str
    job_id: str
    launch_intent_id: str
    execution_spec_sha256: str
    request_sha256: str
    distribution: str
    supervisor_script: str
    windows_process_identity: dict | None
    supervisor_identity: dict | None
    child_identity: dict | None
    last_generation: int
    last_event: str
    final_status: dict | None
    observation_state: str
    observed_at: float
    integrity_sha256: str


class WslProcessFactory(Protocol):
    def __call__(
        self,
        arguments: tuple[str, ...],
        *,
        shell: bool,
        stdout: object,
        stderr: object,
        stdin: object,
    ) -> object:
        ...


class WslPreparedDiagnosticProcess:
    """Worker-compatible wrapper around one observed WSL process."""

    def __init__(
        self,
        request: WslSupervisorRequest,
        configuration: WslSupervisorConfiguration,
        raw_process: object,
        *,
        stdin_transport_json: str,
        ownership_acknowledgement: (
            AttemptOwnershipAcknowledgement | None
        ) = None,
        require_ownership_acknowledgement: bool = False,
        status_reader: Callable[[str], object] | None,
        wait_timeout_s: float,
    ) -> None:
        request.validate()
        configuration.validate()
        if (
            isinstance(wait_timeout_s, bool)
            or not isinstance(wait_timeout_s, (int, float))
            or float(wait_timeout_s) <= 0
        ):
            raise WslClientError(
                "WSL process wait timeout is invalid")
        self.request = request
        self.configuration = configuration
        self.raw_process = raw_process
        self.stdin_transport_json = stdin_transport_json
        self.status_reader = status_reader
        self.wait_timeout_s = float(wait_timeout_s)
        self.observer = WslSupervisorObservation(
            request,
            request.execution_spec_sha256,
            configuration,
            ownership_acknowledgement=(
                ownership_acknowledgement
            ),
            require_ownership_acknowledgement=True,
        )
        self.observer.mark_launch_requested()
        self.stdout = ""
        self.stderr = ""
        self.cancel_unsupported = False
        self.outcome: PreparedDiagnosticProcessOutcome | None = None
        self._state_condition = threading.Condition()
        self._wait_in_progress = False
        self._waiting_callers = 0
        self.windows_identity, self.identity_error = (
            self._read_windows_identity(raw_process)
        )
        self.observer.windows_process_identity = copy.deepcopy(
            self.windows_identity
        )

    @staticmethod
    def _read_windows_identity(
        raw_process: object,
    ) -> tuple[dict, str | None]:
        identity = getattr(raw_process, "windows_identity", None)
        if callable(identity):
            try:
                identity = identity()
            except Exception as error:
                return {}, (
                    f"Windows process identity observation failed: "
                    f"{error}"
                )
        if identity is None:
            return {}, "Windows process identity is unavailable"
        if not isinstance(identity, dict):
            return {}, "Windows process identity is not an object"
        required = {
            "pid",
            "start_identity",
            "boot_identity",
            "executable",
        }
        if set(identity) != required:
            return {}, "Windows process identity fields changed"
        if not _positive_int(identity["pid"]):
            return {}, "Windows process PID is invalid"
        for key in (
            "start_identity",
            "boot_identity",
            "executable",
        ):
            if (
                not isinstance(identity[key], str)
                or not identity[key].strip()
            ):
                return {}, (
                    f"Windows process identity {key} is invalid"
                )
        return copy.deepcopy(identity), None

    def _worker_identity(
        self,
    ) -> PreparedDiagnosticProcessIdentity:
        supervisor = self.observer.supervisor_identity
        child = self.observer.child_identity
        wsl_identity: dict = {
            "distribution": self.configuration.distribution,
        }
        if supervisor is not None:
            wsl_identity["supervisor_identity"] = copy.deepcopy(
                supervisor)
        if child is not None:
            wsl_identity["child_identity"] = copy.deepcopy(child)
        complete_linux = (
            supervisor is not None
            and child is not None
            and supervisor.get("verification") == (
                "observed_complete")
            and child.get("verification") == "observed_complete"
        )
        complete_windows = (
            _positive_int(self.windows_identity.get("pid"))
            and isinstance(
                self.windows_identity.get("start_identity"), str)
            and bool(self.windows_identity.get("start_identity"))
            and isinstance(
                self.windows_identity.get("boot_identity"), str)
            and bool(self.windows_identity.get("boot_identity"))
        )
        if complete_linux and complete_windows:
            verification = "complete"
        elif self.windows_identity or wsl_identity:
            verification = "incomplete"
        else:
            verification = "unknown"
        identity_source = (
            "combined"
            if self.windows_identity and wsl_identity
            else "windows"
            if self.windows_identity
            else "wsl"
            if wsl_identity != {
                "distribution": self.configuration.distribution
            }
            else "synthetic"
        )
        return PreparedDiagnosticProcessIdentity(
            synthetic_id=(
                "wsl-heartbeat:"
                f"{self.request.launch_intent_id}"
            ),
            launcher="PreparedDiagnosticWslClient",
            attempt_id=self.request.attempt_id,
            attempt_ownership_token=(
                self.request.attempt_ownership_token
            ),
            synthetic=True,
            identity_source=identity_source,
            verification_status=verification,
            observed_at=(
                self.observer.evidence().observed_at
            ),
            windows=copy.deepcopy(self.windows_identity),
            wsl=wsl_identity,
        )

    @property
    def identity(self) -> PreparedDiagnosticProcessIdentity:
        with self._state_condition:
            if self.outcome is not None:
                return self.outcome.process_identity
            return self._worker_identity()

    def _ambiguous_outcome(
        self,
        *,
        timed_out: bool = False,
        exit_code: int | None,
    ) -> PreparedDiagnosticProcessOutcome:
        self.observer.accept_stream_end(
            windows_exit_code=exit_code)
        return PreparedDiagnosticProcessOutcome(
            process_identity=self._worker_identity(),
            exit_code=exit_code,
            timed_out=timed_out,
            cancelled=False,
            ambiguous=True,
            synthetic=True,
            artifacts=(),
            loader_evidence={
                "kind": "synthetic_unverified",
                "approved_library_loaded": None,
                "production_library_loaded": None,
            },
        )

    @staticmethod
    def _text(value: object) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if value is None:
            return ""
        raise WslClientError(
            "Process output stream is not text or bytes")

    def _read_status(self) -> object:
        if self.status_reader is None:
            raise WslClientError(
                "Durable supervisor status reader is unavailable")
        payload = self.status_reader(
            self.request.status_file)
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError as error:
                raise WslClientError(
                    f"Durable supervisor status is malformed: {error}"
                ) from error
        return payload

    def _collect_process(
        self,
    ) -> tuple[str, str, int | None, object | None, bool, str | None]:
        stdout = ""
        stderr = ""
        raw_exit_code = None
        status_payload = None
        timed_out = False
        error = None
        try:
            stdout_value, stderr_value = (
                self.raw_process.communicate(
                    input=(
                        self.stdin_transport_json
                    ),
                    timeout=self.wait_timeout_s)
            )
            stdout = self._text(stdout_value)
            stderr = self._text(stderr_value)
            raw_exit_code = getattr(
                self.raw_process, "returncode", None)
            if (
                isinstance(raw_exit_code, bool)
                or not isinstance(raw_exit_code, int)
            ):
                raise WslClientError(
                    "Windows process exit code is unavailable")
            status_payload = self._read_status()
        except Exception as caught:
            timed_out = (
                isinstance(caught, TimeoutError)
                or caught.__class__.__name__ == "TimeoutExpired"
            )
            error = (
                f"{caught.__class__.__name__}: {caught}"
            )
        return (
            stdout,
            stderr,
            raw_exit_code,
            status_payload,
            timed_out,
            error,
        )

    def _complete_outcome(
        self,
        collected: tuple[
            str,
            str,
            int | None,
            object | None,
            bool,
            str | None,
        ],
    ) -> PreparedDiagnosticProcessOutcome:
        (
            stdout,
            stderr,
            raw_exit_code,
            status_payload,
            timed_out,
            collection_error,
        ) = collected
        self.stdout = stdout
        self.stderr = stderr
        try:
            if collection_error is not None:
                raise WslClientError(collection_error)
            event_names: list[str] = []
            for line in self.stdout.splitlines():
                if line.strip():
                    event = self.observer.accept_event(line)
                    event_names.append(
                        OWNERSHIP_EVENT
                        if isinstance(
                            event,
                            AttemptOwnershipAcknowledgement,
                        )
                        else event.event
                    )
            status = self.observer.accept_status(
                status_payload)
            if (
                event_names != [
                    OWNERSHIP_EVENT,
                    *SUPERVISOR_EVENTS,
                ]
                or self.observer.last_generation
                != len(SUPERVISOR_EVENTS)
            ):
                raise WslClientError(
                    "Supervisor event sequence is incomplete")
            if (
                self.observer.supervisor_identity is None
                or self.observer.child_identity is None
            ):
                raise WslClientError(
                    "Supervisor process identity evidence is incomplete")
            if (
                status.lifecycle_state != "exited"
                or status.last_event != "exited"
                or status.generation != len(SUPERVISOR_EVENTS)
                or status.exit_status != raw_exit_code
                or (
                    status.exit_status == 0
                    and status.exit_signal is not None
                )
            ):
                raise WslClientError(
                    "Supervisor final status contradicts the process")
            if self.identity_error is not None:
                raise WslClientError(self.identity_error)
            if self.cancel_unsupported:
                raise WslClientError(
                    "Cancellation was requested but is unsupported")
            final_state = self.observer.accept_stream_end(
                windows_exit_code=raw_exit_code)
            if final_state != "exited":
                raise WslClientError(
                    "Supervisor stream did not confirm exit")
            return PreparedDiagnosticProcessOutcome(
                process_identity=self._worker_identity(),
                exit_code=raw_exit_code,
                timed_out=False,
                cancelled=False,
                ambiguous=False,
                synthetic=True,
                artifacts=(),
                loader_evidence={
                    "kind": "synthetic_unverified",
                    "approved_library_loaded": None,
                    "production_library_loaded": None,
                },
            )
        except Exception:
            return self._ambiguous_outcome(
                timed_out=timed_out,
                exit_code=(
                    raw_exit_code
                    if raw_exit_code is not None
                    else getattr(
                        self.raw_process, "returncode", None)
                ),
            )

    def wait(self) -> PreparedDiagnosticProcessOutcome:
        with self._state_condition:
            if self.outcome is not None:
                return self.outcome
            if self._wait_in_progress:
                self._waiting_callers += 1
                self._state_condition.notify_all()
                try:
                    while self.outcome is None:
                        self._state_condition.wait()
                    return self.outcome
                finally:
                    self._waiting_callers -= 1
                    self._state_condition.notify_all()
            self._wait_in_progress = True

        collected = self._collect_process()
        with self._state_condition:
            candidate = self._complete_outcome(collected)
            if (
                self.cancel_unsupported
                and not candidate.ambiguous
            ):
                candidate = self._ambiguous_outcome(
                    exit_code=candidate.exit_code)
            if self.outcome is None:
                self.outcome = candidate
            self._wait_in_progress = False
            self._state_condition.notify_all()
            return self.outcome

    def cancel(self) -> None:
        with self._state_condition:
            if self.outcome is None:
                self.cancel_unsupported = True
        raise WslCancellationUnsupported(
            "Remote WSL supervisor cancellation is unsupported; "
            "process state remains unresolved")


def build_wsl_launch_specification(
    request: WslSupervisorRequest,
    configuration: WslSupervisorConfiguration,
) -> WslLaunchSpecification:
    validated_request = request.validate()
    validated_config = configuration.validate()
    request_json = _request_json(validated_request)
    arguments = (
        "wsl.exe",
        "-d",
        validated_config.distribution,
        "--exec",
        validated_config.python_executable,
        validated_config.supervisor_script,
    )
    return WslLaunchSpecification(
        distribution=validated_config.distribution,
        arguments=arguments,
        shell=False,
        stdin_transport_json=request_json,
        request_sha256=hashlib.sha256(
            request_json.encode("utf-8")).hexdigest(),
        status_file=validated_request.status_file,
        log_file=validated_request.log_file,
        executable=False,
    )


def validate_ownership_acknowledgement(
    request: WslSupervisorRequest,
    acknowledgement: AttemptOwnershipAcknowledgement,
) -> AttemptOwnershipAcknowledgement:
    request.validate()
    if not isinstance(
        acknowledgement,
        AttemptOwnershipAcknowledgement,
    ):
        raise WslClientError(
            "Ownership acknowledgement is invalid")
    request_bytes = _request_json(request).encode("utf-8")
    expected_request_hash = hashlib.sha256(
        request_bytes).hexdigest()
    if (
        acknowledgement.schema_version != 1
        or acknowledgement.state != "active"
        or acknowledgement.attempt_id != request.attempt_id
        or acknowledgement.job_id != request.job_id
        or acknowledgement.launch_intent_id
        != request.launch_intent_id
        or acknowledgement.attempt_ownership_token
        != request.attempt_ownership_token
        or acknowledgement.execution_spec_sha256
        != request.execution_spec_sha256
        or acknowledgement.request_sha256
        != expected_request_hash
        or acknowledgement.request_size != len(request_bytes)
        or not _positive_int(
            acknowledgement.request_device)
        or not _positive_int(
            acknowledgement.request_inode)
        or not _positive_int(
            acknowledgement.directory_device)
        or not _positive_int(
            acknowledgement.directory_inode)
        or not _hex64(
            acknowledgement.ownership_session_id)
    ):
        raise WslClientError(
            "Ownership acknowledgement does not match request")
    return acknowledgement


def build_owned_launch_plan(
    request: WslSupervisorRequest,
    configuration: WslSupervisorConfiguration,
) -> WslOwnedLaunchPlan:
    return WslOwnedLaunchPlan(
        request=request,
        launch=build_wsl_launch_specification(
            request, configuration),
    )


def _validate_identity(
    identity: object,
    label: str,
    *,
    allow_record_token: bool = False,
) -> dict | None:
    if identity is None:
        return None
    if not isinstance(identity, dict):
        raise WslClientError(f"{label} must be an object")
    required = (
        "pid",
        "linux_boot_id",
        "process_starttime",
        "process_group_id",
        "session_id",
        "executable",
        "verification",
    )
    allowed = set(required)
    if allow_record_token:
        allowed.add("supervisor_record_token")
    if set(identity) != set(required) and (
        not allow_record_token
        or set(identity) != allowed
    ):
        raise WslClientError(f"{label} fields changed")
    if not _positive_int(identity["pid"]):
        raise WslClientError(f"{label} PID is invalid")
    if not _uuid(identity["linux_boot_id"]):
        raise WslClientError(f"{label} boot ID is invalid")
    if not (
        isinstance(identity["process_starttime"], str)
        and identity["process_starttime"].isdigit()
    ):
        raise WslClientError(f"{label} start identity is invalid")
    if not _positive_int(identity["process_group_id"]):
        raise WslClientError(f"{label} PGID is invalid")
    if not _positive_int(identity["session_id"]):
        raise WslClientError(f"{label} session ID is invalid")
    if identity["verification"] not in (
        "observed_incomplete",
        "observed_complete",
    ):
        raise WslClientError(
            f"{label} verification is invalid")
    executable = identity["executable"]
    if (
        not isinstance(executable, dict)
        or set(executable) != {"path", "sha256", "verification"}
    ):
        raise WslClientError(f"{label} executable is invalid")
    if (
        not isinstance(executable.get("path"), (str, type(None)))
        or not isinstance(executable.get("sha256"), (str, type(None)))
        or executable.get("verification") not in (
            "observed_incomplete",
            "observed_complete",
        )
    ):
        raise WslClientError(f"{label} executable is malformed")
    if (
        executable["verification"] == "observed_complete"
        and not _hex64(executable.get("sha256"))
    ):
        raise WslClientError(
            f"{label} executable hash is invalid")
    if (
        executable["verification"] == "observed_complete"
        and (
            not isinstance(executable.get("path"), str)
            or not PurePosixPath(executable["path"]).is_absolute()
        )
    ):
        raise WslClientError(
            f"{label} executable path is invalid")
    if (
        label == "child identity"
        and (
            identity["process_group_id"] != identity["pid"]
            or identity["session_id"] != identity["pid"]
        )
    ):
        raise WslClientError(
            "child identity does not match its required new session")
    if (
        "supervisor_record_token" in identity
        and not _attempt_ownership_token(identity["supervisor_record_token"])
    ):
        raise WslClientError(
            f"{label} record token is invalid")
    return dict(identity)


def parse_supervisor_event(
    line: str,
    *,
    request: WslSupervisorRequest,
    ownership_acknowledgement: (
        AttemptOwnershipAcknowledgement | None
    ) = None,
) -> WslSupervisorEvent:
    try:
        payload = json.loads(line)
    except ValueError as error:
        raise WslClientError(
            f"Malformed supervisor NDJSON event: {error}") from error
    if not isinstance(payload, dict):
        raise WslClientError("Supervisor event must be an object")
    required = {
        "schema_version",
        "attempt_id",
        "job_id",
        "launch_intent_id",
        "attempt_ownership_token",
        "execution_spec_sha256",
        "ownership_session_id",
        "request_device",
        "request_inode",
        "event",
        "generation",
        "timestamp",
        "supervisor_identity",
        "child_identity",
        "detail",
    }
    if set(payload) != required:
        raise WslClientError("Supervisor event fields changed")
    if payload["schema_version"] != SUPERVISOR_SCHEMA_VERSION:
        raise WslClientError(
            "Supervisor event schema is unsupported")
    if (
        payload["attempt_id"] != request.attempt_id
        or payload["job_id"] != request.job_id
        or payload["launch_intent_id"] != request.launch_intent_id
        or payload["attempt_ownership_token"] != request.attempt_ownership_token
        or payload["execution_spec_sha256"]
        != request.execution_spec_sha256
    ):
        raise WslClientError(
            "Supervisor event does not belong to this request")
    if (
        not _hex64(payload["ownership_session_id"])
        or not _positive_int(payload["request_device"])
        or not _positive_int(payload["request_inode"])
    ):
        raise WslClientError(
            "Supervisor event ownership session is invalid")
    if ownership_acknowledgement is not None:
        acknowledgement = validate_ownership_acknowledgement(
            request, ownership_acknowledgement)
        if (
            payload.get("execution_spec_sha256")
            != acknowledgement.execution_spec_sha256
            or payload.get("ownership_session_id")
            != acknowledgement.ownership_session_id
            or payload.get("request_device")
            != acknowledgement.request_device
            or payload.get("request_inode")
            != acknowledgement.request_inode
        ):
            raise WslClientError(
                "Supervisor event ownership acknowledgement changed")
    generation = payload["generation"]
    if not _positive_int(generation):
        raise WslClientError("Supervisor event generation is invalid")
    timestamp = payload["timestamp"]
    if not isinstance(timestamp, (int, float)):
        raise WslClientError("Supervisor event timestamp is invalid")
    allowed_events = set(SUPERVISOR_EVENTS) | {"launch_rejected"}
    if payload["event"] not in allowed_events:
        raise WslClientError("Supervisor event type is invalid")
    if not isinstance(payload["detail"], dict):
        raise WslClientError("Supervisor event detail is invalid")
    supervisor_identity = _validate_identity(
        payload["supervisor_identity"],
        "supervisor identity",
        allow_record_token=True,
    )
    if (
        supervisor_identity is not None
        and supervisor_identity.get("supervisor_record_token")
        != request.attempt_ownership_token
    ):
        raise WslClientError(
            "Supervisor record token does not belong to this request")
    return WslSupervisorEvent(
        schema_version=payload["schema_version"],
        attempt_id=payload["attempt_id"],
        job_id=payload["job_id"],
        launch_intent_id=payload["launch_intent_id"],
        attempt_ownership_token=payload["attempt_ownership_token"],
        execution_spec_sha256=payload["execution_spec_sha256"],
        ownership_session_id=payload["ownership_session_id"],
        request_device=payload["request_device"],
        request_inode=payload["request_inode"],
        event=payload["event"],
        generation=generation,
        timestamp=float(timestamp),
        supervisor_identity=supervisor_identity,
        child_identity=_validate_identity(
            payload["child_identity"],
            "child identity",
        ),
        detail=dict(payload["detail"]),
    )


def parse_ownership_acknowledgement_event(
    line: str,
    *,
    request: WslSupervisorRequest,
) -> AttemptOwnershipAcknowledgement:
    try:
        payload = json.loads(line)
    except ValueError as error:
        raise WslClientError(
            f"Malformed ownership acknowledgement: {error}"
        ) from error
    required = {
        "schema_version",
        "attempt_id",
        "job_id",
        "launch_intent_id",
        "attempt_ownership_token",
        "execution_spec_sha256",
        "ownership_session_id",
        "request_sha256",
        "request_size",
        "request_device",
        "request_inode",
        "directory_device",
        "directory_inode",
        "state",
        "event",
        "generation",
        "timestamp",
        "supervisor_identity",
        "child_identity",
        "detail",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise WslClientError(
            "Ownership acknowledgement fields changed")
    if (
        payload["schema_version"] != SUPERVISOR_SCHEMA_VERSION
        or payload["event"] != OWNERSHIP_EVENT
        or payload["generation"] != 0
        or payload["supervisor_identity"] is not None
        or payload["child_identity"] is not None
        or not isinstance(payload["detail"], dict)
    ):
        raise WslClientError(
            "Ownership acknowledgement event is invalid")
    if not isinstance(payload["timestamp"], (int, float)):
        raise WslClientError(
            "Ownership acknowledgement timestamp is invalid")
    acknowledgement = AttemptOwnershipAcknowledgement(
        schema_version=1,
        attempt_id=payload["attempt_id"],
        job_id=payload["job_id"],
        launch_intent_id=payload["launch_intent_id"],
        attempt_ownership_token=payload["attempt_ownership_token"],
        execution_spec_sha256=payload[
            "execution_spec_sha256"],
        request_sha256=payload["request_sha256"],
        request_size=payload["request_size"],
        request_device=payload["request_device"],
        request_inode=payload["request_inode"],
        directory_device=payload["directory_device"],
        directory_inode=payload["directory_inode"],
        ownership_session_id=payload[
            "ownership_session_id"],
        state=payload["state"],
    )
    return validate_ownership_acknowledgement(
        request, acknowledgement)


def parse_supervisor_status(
    payload: object,
    *,
    request: WslSupervisorRequest,
    ownership_acknowledgement: (
        AttemptOwnershipAcknowledgement | None
    ) = None,
) -> WslSupervisorStatus:
    if not isinstance(payload, dict):
        raise WslClientError("Supervisor status must be an object")
    required = {
        "schema_version",
        "attempt_id",
        "job_id",
        "launch_intent_id",
        "attempt_ownership_token",
        "execution_spec_sha256",
        "ownership_session_id",
        "request_device",
        "request_inode",
        "generation",
        "observed_at",
        "lifecycle_state",
        "last_event",
        "supervisor_identity",
        "child_identity",
        "exit_status",
        "exit_signal",
        "detail",
    }
    if set(payload) != required:
        raise WslClientError("Supervisor status fields changed")
    if payload["schema_version"] != SUPERVISOR_SCHEMA_VERSION:
        raise WslClientError("Supervisor status schema is unsupported")
    if (
        payload["attempt_id"] != request.attempt_id
        or payload["job_id"] != request.job_id
        or payload["launch_intent_id"] != request.launch_intent_id
        or payload["attempt_ownership_token"] != request.attempt_ownership_token
        or payload["execution_spec_sha256"]
        != request.execution_spec_sha256
    ):
        raise WslClientError(
            "Supervisor status does not belong to this request")
    if (
        not _hex64(payload["ownership_session_id"])
        or not _positive_int(payload["request_device"])
        or not _positive_int(payload["request_inode"])
    ):
        raise WslClientError(
            "Supervisor status ownership session is invalid")
    if ownership_acknowledgement is not None:
        acknowledgement = validate_ownership_acknowledgement(
            request, ownership_acknowledgement)
        if (
            payload.get("execution_spec_sha256")
            != acknowledgement.execution_spec_sha256
            or payload.get("ownership_session_id")
            != acknowledgement.ownership_session_id
            or payload.get("request_device")
            != acknowledgement.request_device
            or payload.get("request_inode")
            != acknowledgement.request_inode
        ):
            raise WslClientError(
                "Supervisor status ownership acknowledgement changed")
    generation = payload["generation"]
    if not _positive_int(generation):
        raise WslClientError("Supervisor status generation is invalid")
    observed_at = payload["observed_at"]
    if not isinstance(observed_at, (int, float)):
        raise WslClientError(
            "Supervisor status observation time is invalid")
    if not isinstance(payload["lifecycle_state"], str):
        raise WslClientError(
            "Supervisor lifecycle state is invalid")
    if not isinstance(payload["last_event"], str):
        raise WslClientError("Supervisor last event is invalid")
    expected_state = EVENT_LIFECYCLE_STATE.get(
        payload["last_event"])
    if payload["last_event"] == "launch_rejected":
        expected_state = "launch_rejected"
    if (
        expected_state is None
        or payload["lifecycle_state"] != expected_state
    ):
        raise WslClientError(
            "Supervisor status event/state pair is invalid")
    if not isinstance(payload["detail"], dict):
        raise WslClientError("Supervisor status detail is invalid")
    for key in ("exit_status", "exit_signal"):
        value = payload[key]
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise WslClientError(
                f"Supervisor {key} is invalid")
    if (
        payload["exit_status"] == 0
        and payload["exit_signal"] is not None
    ):
        raise WslClientError(
            "Supervisor status contains both success and a signal")
    supervisor_identity = _validate_identity(
        payload["supervisor_identity"],
        "supervisor identity",
        allow_record_token=True,
    )
    if (
        supervisor_identity is not None
        and supervisor_identity.get("supervisor_record_token")
        != request.attempt_ownership_token
    ):
        raise WslClientError(
            "Supervisor record token does not belong to this request")
    return WslSupervisorStatus(
        schema_version=payload["schema_version"],
        attempt_id=payload["attempt_id"],
        job_id=payload["job_id"],
        launch_intent_id=payload["launch_intent_id"],
        attempt_ownership_token=payload["attempt_ownership_token"],
        execution_spec_sha256=payload["execution_spec_sha256"],
        ownership_session_id=payload["ownership_session_id"],
        request_device=payload["request_device"],
        request_inode=payload["request_inode"],
        generation=generation,
        observed_at=float(observed_at),
        lifecycle_state=payload["lifecycle_state"],
        last_event=payload["last_event"],
        supervisor_identity=supervisor_identity,
        child_identity=_validate_identity(
            payload["child_identity"],
            "child identity",
        ),
        exit_status=payload["exit_status"],
        exit_signal=payload["exit_signal"],
        detail=dict(payload["detail"]),
    )


class WslSupervisorObservation:
    def __init__(
        self,
        request: WslSupervisorRequest,
        specification_sha256: str,
        configuration: WslSupervisorConfiguration,
        *,
        windows_process_identity: dict | None = None,
        observed_at: float | None = None,
        ownership_acknowledgement: (
            AttemptOwnershipAcknowledgement | None
        ) = None,
        require_ownership_acknowledgement: bool = False,
    ) -> None:
        request.validate()
        configuration.validate()
        if not _hex64(specification_sha256):
            raise WslClientError(
                "Execution-specification hash is invalid")
        if (
            specification_sha256 != request.execution_spec_sha256
        ):
            raise WslClientError(
                "Request execution-specification hash changed")
        self.request = request
        self.specification_sha256 = specification_sha256
        self.configuration = configuration.validate()
        self.windows_process_identity = (
            dict(windows_process_identity)
            if windows_process_identity is not None
            else None
        )
        self.observed_at = (
            float(observed_at)
            if observed_at is not None
            else time.time()
        )
        self.ownership_acknowledgement = (
            validate_ownership_acknowledgement(
                request, ownership_acknowledgement)
            if ownership_acknowledgement is not None
            else None
        )
        self.require_ownership_acknowledgement = (
            require_ownership_acknowledgement
        )
        self.last_generation = 0
        self.last_event = ""
        self.supervisor_identity: dict | None = None
        self.child_identity: dict | None = None
        self.final_status: WslSupervisorStatus | None = None
        self.state = "not_started"

    @staticmethod
    def _set_once(
        current: dict | None,
        incoming: dict | None,
        label: str,
    ) -> dict | None:
        if incoming is None:
            return current
        if current is None:
            return dict(incoming)
        if current == incoming:
            return current
        raise WslClientError(
            f"{label} identity changed")

    def _validate_boot_identities(self) -> None:
        if (
            self.supervisor_identity is not None
            and self.child_identity is not None
            and (
                self.supervisor_identity["linux_boot_id"]
                != self.child_identity["linux_boot_id"]
            )
        ):
            raise WslClientError(
                "Supervisor and child Linux boot IDs differ")

    def mark_launch_requested(self) -> None:
        if self.state != "not_started":
            raise WslClientError(
                "Launch request state transition is invalid")
        self.state = "launch_requested"

    def accept_event(
        self,
        line: str,
    ) -> WslSupervisorEvent | AttemptOwnershipAcknowledgement:
        try:
            provisional = json.loads(line)
        except ValueError as error:
            raise WslClientError(
                f"Malformed supervisor NDJSON event: {error}"
            ) from error
        if (
            isinstance(provisional, dict)
            and provisional.get("event") == OWNERSHIP_EVENT
        ):
            if (
                self.last_event
                or self.last_generation != 0
                or self.ownership_acknowledgement is not None
            ):
                raise WslClientError(
                    "Ownership acknowledgement is duplicated "
                    "or out of order")
            acknowledgement = (
                parse_ownership_acknowledgement_event(
                    line, request=self.request)
            )
            self.ownership_acknowledgement = acknowledgement
            self.last_event = OWNERSHIP_EVENT
            self.last_generation = 0
            self.state = "ownership_established"
            return acknowledgement
        event = parse_supervisor_event(
            line,
            request=self.request,
            ownership_acknowledgement=(
                self.ownership_acknowledgement
            ),
        )
        if (
            self.require_ownership_acknowledgement
            and self.ownership_acknowledgement is None
        ):
            raise WslClientError(
                "Supervisor acknowledgement is missing before "
                "execution events")
        if self.state == "not_started":
            raise WslClientError(
                "Supervisor event arrived before launch request")
        if event.generation <= self.last_generation:
            raise WslClientError(
                "Supervisor event generation regressed or duplicated")
        if (
            event.event != "launch_rejected"
            and event.event != _next_supervisor_event(self.last_event)
        ):
            raise WslClientError(
                "Supervisor event lifecycle order is invalid")
        if (
            event.event != "launch_rejected"
            and event.supervisor_identity is None
        ):
            raise WslClientError(
                "Supervisor event is missing supervisor identity")
        if (
            event.event in (
                "child_created",
                "heartbeat",
                "child_exited",
                "supervisor_exiting",
                "exited",
            )
            and event.child_identity is None
        ):
            raise WslClientError(
                "Supervisor event is missing child identity")
        for identity, label in (
            (event.supervisor_identity, "supervisor"),
            (event.child_identity, "child"),
        ):
            if (
                identity is not None
                and identity["verification"] != "observed_complete"
            ):
                raise WslClientError(
                    f"{label} identity is not fully observed")
        self.supervisor_identity = self._set_once(
            self.supervisor_identity,
            event.supervisor_identity,
            "supervisor",
        )
        self.child_identity = self._set_once(
            self.child_identity,
            event.child_identity,
            "child",
        )
        self._validate_boot_identities()
        self.last_generation = event.generation
        self.last_event = event.event
        if event.event == "launch_acknowledged":
            self.state = "launch_acknowledged"
        elif event.event in (
            "supervisor_record_created",
            "supervisor_identity",
        ):
            if self.supervisor_identity is not None:
                self.state = "supervisor_identity_observed"
        elif event.event in ("child_created", "child_identity"):
            if self.child_identity is not None:
                self.state = "child_identity_observed"
        elif event.event == "exited":
            self.state = "exited"
        elif event.event in ("ambiguous", "launch_rejected"):
            self.state = (
                "failed"
                if event.event == "launch_rejected"
                else "ambiguous"
            )
        return event

    def accept_status(
        self,
        payload: object,
    ) -> WslSupervisorStatus:
        status = parse_supervisor_status(
            payload,
            request=self.request,
            ownership_acknowledgement=(
                self.ownership_acknowledgement
            ),
        )
        if self.state == "not_started":
            raise WslClientError(
                "Supervisor status arrived before launch request")
        if status.generation < self.last_generation:
            raise WslClientError(
                "Supervisor status generation regressed")
        if status.generation == self.last_generation:
            if (
                not self.last_event
                or status.last_event != self.last_event
            ):
                raise WslClientError(
                    "Supervisor status conflicts at the same generation")
        elif self.last_event and (
            status.generation != self.last_generation + 1
            or status.last_event != _next_supervisor_event(
                self.last_event)
        ):
            raise WslClientError(
                "Supervisor status skipped the accepted event sequence")
        for identity, label in (
            (status.supervisor_identity, "supervisor"),
            (status.child_identity, "child"),
        ):
            if (
                identity is not None
                and identity["verification"] != "observed_complete"
            ):
                raise WslClientError(
                    f"{label} status identity is not fully observed")
        self.supervisor_identity = self._set_once(
            self.supervisor_identity,
            status.supervisor_identity,
            "supervisor",
        )
        self.child_identity = self._set_once(
            self.child_identity,
            status.child_identity,
            "child",
        )
        self._validate_boot_identities()
        self.last_generation = status.generation
        self.last_event = status.last_event
        self.final_status = status
        if status.lifecycle_state == "exited":
            self.state = "exited"
        elif status.lifecycle_state in (
            "ambiguous", "launch_rejected"
        ):
            self.state = (
                "failed"
                if status.lifecycle_state == "launch_rejected"
                else "ambiguous"
            )
        elif (
            status.child_identity is not None
            and self.child_identity is not None
        ):
            self.state = "child_identity_observed"
        elif status.supervisor_identity is not None:
            self.state = "supervisor_identity_observed"
        return status

    def accept_stream_end(
        self,
        *,
        windows_exit_code: int | None,
    ) -> str:
        if (
            self.state == "exited"
            and self.final_status is not None
        ):
            return self.state
        if self.state == "failed":
            return self.state
        self.state = "ambiguous"
        if self.windows_process_identity is not None:
            self.windows_process_identity["exit_code"] = (
                windows_exit_code
            )
        return self.state

    def evidence(self) -> WslAdapterEvidence:
        payload = {
            "schema_version": ADAPTER_SCHEMA_VERSION,
            "attempt_id": self.request.attempt_id,
            "job_id": self.request.job_id,
            "launch_intent_id": self.request.launch_intent_id,
            "execution_spec_sha256": self.specification_sha256,
            "request_sha256": hashlib.sha256(
                _request_json(self.request).encode("utf-8")
            ).hexdigest(),
            "distribution": self.configuration.distribution,
            "supervisor_script": self.configuration.supervisor_script,
            "windows_process_identity": copy.deepcopy(
                self.windows_process_identity),
            "supervisor_identity": copy.deepcopy(
                self.supervisor_identity),
            "child_identity": copy.deepcopy(self.child_identity),
            "last_generation": self.last_generation,
            "last_event": self.last_event,
            "final_status": (
                asdict(self.final_status)
                if self.final_status is not None
                else None
            ),
            "observation_state": self.state,
            "observed_at": self.observed_at,
        }
        return WslAdapterEvidence(
            **payload,
            integrity_sha256=_canonical_json_hash(payload),
        )


class PreparedDiagnosticWslClient:
    """Contract-only WSL adapter; no process is created."""

    def __init__(
        self,
        configuration: WslSupervisorConfiguration,
        *,
        process_factory: Callable[..., object] | None = None,
        status_reader: Callable[[str], object] | None = None,
        wait_timeout_s: float = 45.0,
    ) -> None:
        self.configuration = configuration.validate()
        self.process_factory = process_factory
        self.status_reader = status_reader
        if (
            isinstance(wait_timeout_s, bool)
            or not isinstance(wait_timeout_s, (int, float))
            or float(wait_timeout_s) <= 0
        ):
            raise WslClientError(
                "WSL process wait timeout is invalid")
        self.wait_timeout_s = float(wait_timeout_s)

    def build_launch(
        self,
        request: WslSupervisorRequest,
    ) -> WslLaunchSpecification:
        return build_wsl_launch_specification(
            request, self.configuration)

    def create_observer(
        self,
        request: WslSupervisorRequest,
        execution_spec_sha256: str,
        *,
        windows_process_identity: dict | None = None,
        observed_at: float | None = None,
        ownership_acknowledgement: (
            AttemptOwnershipAcknowledgement | None
        ) = None,
        require_ownership_acknowledgement: bool = False,
    ) -> WslSupervisorObservation:
        return WslSupervisorObservation(
            request,
            execution_spec_sha256,
            self.configuration,
            windows_process_identity=windows_process_identity,
            observed_at=observed_at,
            ownership_acknowledgement=(
                ownership_acknowledgement
            ),
            require_ownership_acknowledgement=(
                require_ownership_acknowledgement
            ),
        )

    def process_contract(
        self,
        request: WslSupervisorRequest,
    ) -> dict:
        launch = self.build_launch(request)
        return {
            "arguments": list(launch.arguments),
            "shell": launch.shell,
            "stdin_transport_json": (
                launch.stdin_transport_json
            ),
            "stdin": "PIPE",
            "stdout": "PIPE",
            "stderr": "PIPE",
            "factory_invoked": False,
        }

    def plan_owned_launch(
        self,
        request: WslSupervisorRequest,
    ) -> WslOwnedLaunchPlan:
        return build_owned_launch_plan(
            request,
            self.configuration,
        )

    def launch(
        self,
        request: WslSupervisorRequest,
    ) -> WslPreparedDiagnosticProcess:
        if self.process_factory is None:
            raise WslClientError(
                "An injected process factory is required to launch")
        plan = build_owned_launch_plan(
            request,
            self.configuration,
        )
        launch = plan.launch
        raw_process = self.process_factory(
            launch.arguments,
            shell=launch.shell,
            stdout="PIPE",
            stderr="PIPE",
            stdin="PIPE",
        )
        return WslPreparedDiagnosticProcess(
            request,
            self.configuration,
            raw_process,
            stdin_transport_json=(
                launch.stdin_transport_json
            ),
            status_reader=self.status_reader,
            wait_timeout_s=self.wait_timeout_s,
        )
