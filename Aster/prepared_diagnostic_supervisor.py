"""Isolated Linux supervisor protocol for a harmless diagnostic test child."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import UUID
from typing import Callable

from Aster.prepared_diagnostic_evidence import (
    AttemptOwnershipAcknowledgement,
    AttemptEvidenceBootstrap,
    AttemptOwnershipAcknowledgement,
    AttemptOwnershipSession,
    AttemptRequestIdentity,
    attempt_evidence_paths,
)

SUPERVISOR_SCHEMA_VERSION = 3
OPERATION_HEARTBEAT = "builtin_heartbeat"
LIFECYCLE_STATES = (
    "request_validated",
    "supervisor_record_created",
    "launch_acknowledged",
    "child_starting",
    "child_created",
    "running",
    "child_exited",
    "supervisor_exiting",
    "exited",
    "ambiguous",
    "launch_rejected",
)


class SupervisorError(RuntimeError):
    pass


@dataclass(frozen=True)
class SupervisorRequest:
    schema_version: int
    attempt_id: str
    job_id: str
    launch_intent_id: str
    execution_spec_sha256: str
    attempt_ownership_token: str
    operation: str
    status_file: Path
    log_file: Path
    requested_at: float
    synthetic_root: Path
    child_heartbeat_count: int = 3
    child_heartbeat_interval_s: float = 0.01


@dataclass(frozen=True)
class OwnedSupervisorPreparation:
    supervisor: "PreparedDiagnosticSupervisor"
    ownership_session: AttemptOwnershipSession
    acknowledgement: AttemptOwnershipAcknowledgement


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hex64(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(
        r"[0-9a-fA-F]{64}", value
    ) is not None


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


def _token(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(
        r"[0-9a-f]{32}", value
    ) is not None


def _contains_symlink(path: Path) -> bool:
    current = Path(path.anchor) if path.anchor else Path()
    for part in path.parts[1:] if path.anchor else path.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _absolute_contained(
    value: str | Path,
    root: Path,
    label: str,
) -> Path:
    raw = Path(value)
    if not raw.is_absolute():
        raise SupervisorError(f"{label} must be absolute")
    if _contains_symlink(raw):
        raise SupervisorError(f"{label} contains a symlink")
    resolved = raw.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise SupervisorError(f"{label} escapes synthetic root")
    return resolved


def parse_request(
    payload: object,
    synthetic_root: Path,
) -> SupervisorRequest:
    if not isinstance(payload, dict):
        raise SupervisorError("Supervisor request must be an object")
    allowed = {
        "schema_version",
        "attempt_id",
        "job_id",
        "launch_intent_id",
        "execution_spec_sha256",
        "attempt_ownership_token",
        "operation",
        "status_file",
        "log_file",
        "requested_at",
        "synthetic_root",
        "child_heartbeat_count",
        "child_heartbeat_interval_s",
    }
    if set(payload) != allowed:
        raise SupervisorError(
            "Supervisor request contains unknown or missing fields")
    root = Path(synthetic_root).resolve()
    if not root.is_absolute() or _contains_symlink(root):
        raise SupervisorError("Synthetic root is invalid")
    if payload.get("schema_version") != SUPERVISOR_SCHEMA_VERSION:
        raise SupervisorError("Unsupported supervisor schema")
    launch_intent_id = payload.get("launch_intent_id")
    normalized_launch_id = (
        launch_intent_id.replace("-", "")
        if isinstance(launch_intent_id, str)
        else None
    )
    if (
        not _token(payload.get("attempt_id"))
        or payload["attempt_id"] == payload.get("attempt_ownership_token")
        or payload["attempt_id"] == normalized_launch_id
        or (
            isinstance(payload.get("job_id"), str)
            and payload["attempt_id"]
            == payload["job_id"].replace("-", "")
        )
    ):
        raise SupervisorError("Attempt identity is invalid or reused")
    paths = attempt_evidence_paths(
        payload["attempt_id"])
    expected_root = Path(paths.root).resolve(
        strict=False)
    if root != expected_root:
        raise SupervisorError(
            "Synthetic root does not match the attempt identity")
    if (
        not isinstance(payload.get("job_id"), str)
        or not payload["job_id"]
    ):
        raise SupervisorError("Job ID is invalid")
    if not _uuid(payload.get("launch_intent_id")):
        raise SupervisorError("Launch-intent UUID is invalid")
    if not _hex64(payload.get("execution_spec_sha256")):
        raise SupervisorError(
            "Execution-specification hash is invalid")
    if not _token(payload.get("attempt_ownership_token")):
        raise SupervisorError("Ownership token is invalid")
    if payload.get("operation") != OPERATION_HEARTBEAT:
        raise SupervisorError("Operation identifier is not permitted")
    supplied_root = _absolute_contained(
        payload["synthetic_root"], root, "synthetic_root")
    if supplied_root != root or Path(
            payload["synthetic_root"]
    ) != expected_root:
        raise SupervisorError("Synthetic root identity changed")
    status_file = _absolute_contained(
        payload["status_file"], root, "status_file")
    log_file = _absolute_contained(
        payload["log_file"], root, "log_file")
    if (
        status_file != Path(paths.status_file)
        or log_file != Path(paths.log_file)
    ):
        raise SupervisorError(
            "Evidence paths do not match the attempt identity")
    requested_at = payload.get("requested_at")
    if not isinstance(requested_at, (int, float)):
        raise SupervisorError("Request timestamp is invalid")
    heartbeat_count = payload.get("child_heartbeat_count")
    heartbeat_interval = payload.get("child_heartbeat_interval_s")
    if (
        isinstance(heartbeat_count, bool)
        or not isinstance(heartbeat_count, int)
        or not 1 <= heartbeat_count <= 100
    ):
        raise SupervisorError("Heartbeat count is invalid")
    if (
        isinstance(heartbeat_interval, bool)
        or not isinstance(heartbeat_interval, (int, float))
        or not 0.0 <= float(heartbeat_interval) <= 10.0
    ):
        raise SupervisorError("Heartbeat interval is invalid")
    return SupervisorRequest(
        schema_version=SUPERVISOR_SCHEMA_VERSION,
        attempt_id=payload["attempt_id"],
        job_id=payload["job_id"],
        launch_intent_id=payload["launch_intent_id"],
        execution_spec_sha256=payload["execution_spec_sha256"],
        attempt_ownership_token=payload["attempt_ownership_token"],
        operation=payload["operation"],
        status_file=status_file,
        log_file=log_file,
        requested_at=float(requested_at),
        synthetic_root=root,
        child_heartbeat_count=heartbeat_count,
        child_heartbeat_interval_s=float(heartbeat_interval),
    )


def _linux_boot_id() -> str:
    path = Path("/proc/sys/kernel/random/boot_id")
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise SupervisorError("Linux boot ID is unavailable")
    return value


def _process_starttime(pid: int) -> str:
    fields = (Path("/proc") / str(pid) / "stat").read_text(
        encoding="utf-8"
    ).split()
    if len(fields) < 22:
        raise SupervisorError("Linux process starttime is unavailable")
    return fields[21]


def _process_executable(pid: int) -> dict:
    try:
        path = (Path("/proc") / str(pid) / "exe").resolve(strict=True)
        return {
            "path": str(path),
            "sha256": _digest(path.read_bytes()),
            "verification": "observed_complete",
        }
    except OSError:
        return {
            "path": None,
            "sha256": None,
            "verification": "observed_incomplete",
        }


def observe_process_identity(pid: int) -> dict:
    process_dir = Path("/proc") / str(pid)
    if not process_dir.is_dir():
        raise SupervisorError(f"Process {pid} is unavailable")
    process_group_id = os.getpgid(pid)
    session_id = os.getsid(pid)
    executable = _process_executable(pid)
    return {
        "pid": pid,
        "linux_boot_id": _linux_boot_id(),
        "process_starttime": _process_starttime(pid),
        "process_group_id": process_group_id,
        "session_id": session_id,
        "executable": executable,
        "verification": (
            "observed_complete"
            if executable["verification"] == "observed_complete"
            else "observed_incomplete"
        ),
    }


def _event(
    request: SupervisorRequest,
    *,
    event: str,
    generation: int,
    supervisor_identity: dict,
    child_identity: dict | None = None,
    detail: dict | None = None,
    ownership_session: AttemptOwnershipSession,
) -> dict:
    return {
        "schema_version": SUPERVISOR_SCHEMA_VERSION,
        "attempt_id": request.attempt_id,
        "job_id": request.job_id,
        "launch_intent_id": request.launch_intent_id,
        "attempt_ownership_token": request.attempt_ownership_token,
        "execution_spec_sha256": request.execution_spec_sha256,
        "ownership_session_id": (
            ownership_session.ownership_session_id
        ),
        "request_device": (
            ownership_session.request_claim.device
        ),
        "request_inode": (
            ownership_session.request_claim.inode
        ),
        "event": event,
        "generation": generation,
        "timestamp": time.time(),
        "supervisor_identity": supervisor_identity,
        "child_identity": child_identity,
        "detail": detail or {},
    }


def _emit(event: dict) -> None:
    sys.stdout.write(
        json.dumps(event, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    sys.stdout.flush()


def _diagnostic(message: str) -> None:
    sys.stderr.write(message.rstrip() + "\n")
    sys.stderr.flush()


def _append_log(
    ownership_session: AttemptOwnershipSession,
    lines: str,
) -> None:
    records = []
    for line in lines.splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except ValueError as error:
            raise SupervisorError(
                f"Harmless child output is not JSON: {error}"
            ) from error
        if not isinstance(payload, dict):
            raise SupervisorError(
                "Harmless child output is not an object")
        records.append(payload)
    ownership_session.write_child_log(records)


def _child_program(
    count: int,
    interval_s: float,
) -> list[str]:
    code = (
        "import json,os,time\n"
        f"for index in range({count}):\n"
        " print(json.dumps({'heartbeat': index, 'pid': os.getpid()}), flush=True)\n"
        f" time.sleep({interval_s!r})\n"
    )
    return [sys.executable, "-c", code]


class PreparedDiagnosticSupervisor:
    def __init__(
        self,
        ownership_session: AttemptOwnershipSession,
        identity_observer: Callable[[int], dict] | None = None,
    ) -> None:
        self.ownership_session = ownership_session
        request_payload = ownership_session.consume_request()
        self.request = parse_request(
            request_payload,
            Path(ownership_session.paths.root),
        )
        self.identity_observer = identity_observer or observe_process_identity
        self.generation = 0
        self.supervisor_identity: dict = {}
        self.child_identity: dict | None = None
        self.child: subprocess.Popen | None = None
        self.stop_requested = False

    def _publish(
        self,
        *,
        lifecycle_state: str,
        last_event: str,
        exit_status: int | None = None,
        exit_signal: int | None = None,
        detail: dict | None = None,
    ) -> dict:
        self.generation += 1
        status = {
            "schema_version": SUPERVISOR_SCHEMA_VERSION,
            "attempt_id": self.request.attempt_id,
            "job_id": self.request.job_id,
            "launch_intent_id": self.request.launch_intent_id,
            "attempt_ownership_token": self.request.attempt_ownership_token,
            "execution_spec_sha256": (
                self.request.execution_spec_sha256
            ),
            "ownership_session_id": (
                self.ownership_session.ownership_session_id
            ),
            "request_device": (
                self.ownership_session.request_claim.device
            ),
            "request_inode": (
                self.ownership_session.request_claim.inode
            ),
            "generation": self.generation,
            "observed_at": time.time(),
            "lifecycle_state": lifecycle_state,
            "last_event": last_event,
            "supervisor_identity": dict(self.supervisor_identity),
            "child_identity": (
                dict(self.child_identity)
                if self.child_identity is not None
                else None
            ),
            "exit_status": exit_status,
            "exit_signal": exit_signal,
            "detail": detail or {},
        }
        try:
            self.ownership_session.publish_status(status)
        except Exception as error:
            raise SupervisorError(
                f"Could not publish owned supervisor status: {error}"
            ) from error
        return status

    def _publish_event(
        self,
        event: str,
        lifecycle_state: str,
        **kwargs,
    ) -> dict:
        status = self._publish(
            lifecycle_state=lifecycle_state,
            last_event=event,
            **kwargs,
        )
        payload = _event(
            self.request,
            event=event,
            generation=self.generation,
            supervisor_identity=self.supervisor_identity,
            child_identity=self.child_identity,
            detail=kwargs.get("detail"),
            ownership_session=self.ownership_session,
        )
        _emit(payload)
        return status

    def _create_supervisor_record(self) -> None:
        if os.name != "posix" and identity_observer_is_default(
                self.identity_observer):
            raise SupervisorError(
                "Linux supervisor requires POSIX /proc identity")
        identity = self.identity_observer(os.getpid())
        identity["supervisor_record_token"] = (
            self.request.attempt_ownership_token
        )
        self.supervisor_identity = identity
        self._publish_event(
            "supervisor_record_created",
            "supervisor_record_created",
        )

    def _start_child(self) -> None:
        self._publish_event(
            "launch_acknowledged",
            "launch_acknowledged",
        )
        self._publish_event(
            "child_starting",
            "child_starting",
        )
        child = subprocess.Popen(
            _child_program(
                self.request.child_heartbeat_count,
                self.request.child_heartbeat_interval_s,
            ),
            cwd=self.request.synthetic_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            start_new_session=True,
        )
        self.child = child
        self.child_identity = self.identity_observer(child.pid)
        if self.child_identity["session_id"] != child.pid:
            raise SupervisorError(
                "Harmless child did not create the expected session")
        if self.child_identity["process_group_id"] != child.pid:
            raise SupervisorError(
                "Harmless child did not create the expected process group")
        self._publish_event(
            "child_created",
            "child_created",
        )

    def _terminate_child(self) -> int | None:
        child = self.child
        if child is None or child.poll() is not None:
            self._close_child_streams()
            return None if child is None else child.returncode
        os.kill(child.pid, signal.SIGTERM)
        try:
            return_code = child.wait(timeout=2.0)
            self._close_child_streams()
            return return_code
        except subprocess.TimeoutExpired as error:
            raise SupervisorError(
                "Known direct child did not exit after SIGTERM"
            ) from error

    def _close_child_streams(self) -> None:
        if self.child is None:
            return
        for stream in (self.child.stdout, self.child.stderr):
            if stream is not None and not stream.closed:
                stream.close()

    def _child_still_matches(self) -> bool:
        if self.child is not None and self.child.poll() is not None:
            return False
        if self.child_identity is None:
            return False
        try:
            current = self.identity_observer(
                self.child_identity["pid"])
        except SupervisorError:
            return False
        return (
            current["linux_boot_id"]
            == self.child_identity["linux_boot_id"]
            and current["process_starttime"]
            == self.child_identity["process_starttime"]
            and current["process_group_id"]
            == self.child_identity["process_group_id"]
            and current["session_id"]
            == self.child_identity["session_id"]
        )

    def run(self) -> dict:
        try:
            self._create_supervisor_record()
            self._start_child()
            assert self.child is not None
            self._publish_event("heartbeat", "running")
            stdout, stderr = self.child.communicate(
                timeout=30.0)
            if stderr:
                _diagnostic(f"child stderr: {stderr}")
            if stdout:
                _append_log(
                    self.ownership_session,
                    stdout,
                )
            return_code = self.child.returncode
            if return_code is None:
                raise SupervisorError(
                    "Harmless child exited without a return code")
            if self._child_still_matches():
                raise SupervisorError(
                    "Exited child PID/starttime still identifies "
                    "a live process")
            self._publish_event(
                "child_exited",
                "child_exited",
                exit_status=return_code,
            )
            self._publish_event(
                "supervisor_exiting",
                "supervisor_exiting",
                exit_status=return_code,
            )
            result = self._publish_event(
                "exited",
                "exited",
                exit_status=return_code,
            )
            self.ownership_session.complete()
            return result
        except Exception:
            self.ownership_session.mark_ambiguous()
            raise

    def close(self) -> int | None:
        return self._terminate_child()

    def request(self) -> SupervisorRequest:
        return self.request


def identity_observer_is_default(observer: Callable[[int], dict]) -> bool:
    return observer is observe_process_identity


def reject_request(
    request: dict | None,
    root: Path,
    error: BaseException,
) -> dict:
    timestamp = time.time()
    event = {
        "schema_version": SUPERVISOR_SCHEMA_VERSION,
        "attempt_id": (
            request.get("attempt_id")
            if isinstance(request, dict)
            else None
        ),
        "job_id": (
            request.get("job_id")
            if isinstance(request, dict)
            else None
        ),
        "launch_intent_id": (
            request.get("launch_intent_id")
            if isinstance(request, dict)
            else None
        ),
        "attempt_ownership_token": (
            request.get("attempt_ownership_token")
            if isinstance(request, dict)
            else None
        ),
        "execution_spec_sha256": (
            request.get("execution_spec_sha256")
            if isinstance(request, dict)
            else None
        ),
        "ownership_session_id": None,
        "request_device": None,
        "request_inode": None,
        "event": "launch_rejected",
        "generation": 1,
        "timestamp": timestamp,
        "supervisor_identity": None,
        "child_identity": None,
        "detail": {
            "error": str(error),
            "synthetic_root": str(root.resolve()),
        },
    }
    _emit(event)
    _diagnostic(f"launch rejected: {error}")
    return event


def _emit_ownership_acknowledgement(
    acknowledgement: AttemptOwnershipAcknowledgement,
) -> None:
    _emit({
        "schema_version": SUPERVISOR_SCHEMA_VERSION,
        "attempt_id": acknowledgement.attempt_id,
        "job_id": acknowledgement.job_id,
        "launch_intent_id": acknowledgement.launch_intent_id,
        "attempt_ownership_token": acknowledgement.attempt_ownership_token,
        "execution_spec_sha256": (
            acknowledgement.execution_spec_sha256
        ),
        "ownership_session_id": (
            acknowledgement.ownership_session_id
        ),
        "request_sha256": acknowledgement.request_sha256,
        "request_size": acknowledgement.request_size,
        "request_device": acknowledgement.request_device,
        "request_inode": acknowledgement.request_inode,
        "directory_device": acknowledgement.directory_device,
        "directory_inode": acknowledgement.directory_inode,
        "state": acknowledgement.state,
        "event": "ownership_established",
        "generation": 0,
        "timestamp": time.time(),
        "supervisor_identity": None,
        "child_identity": None,
        "detail": {},
    })


def prepare_owned_supervisor(
    transport_payload: object,
    *,
    bootstrap_factory=AttemptEvidenceBootstrap,
    supervisor_factory=PreparedDiagnosticSupervisor,
) -> OwnedSupervisorPreparation:
    if not isinstance(transport_payload, dict):
        raise SupervisorError(
            "Transport request must be an object")
    attempt_id = transport_payload.get("attempt_id")
    if not isinstance(attempt_id, str):
        raise SupervisorError("Transport attempt identity is invalid")
    paths = attempt_evidence_paths(attempt_id)
    request = parse_request(
        transport_payload,
        Path(paths.root),
    )
    identity = AttemptRequestIdentity(
        attempt_id=request.attempt_id,
        job_id=request.job_id,
        launch_intent_id=request.launch_intent_id,
        attempt_ownership_token=request.attempt_ownership_token,
        execution_spec_sha256=(
            request.execution_spec_sha256
        ),
    )
    request_json = json.dumps(
        transport_payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    bootstrap = bootstrap_factory()
    result = bootstrap.bootstrap_request(
        request_json, identity)
    session = result.ownership_session
    acknowledgement = session.acknowledgement()
    expected = {
        "attempt_id": request.attempt_id,
        "job_id": request.job_id,
        "launch_intent_id": request.launch_intent_id,
        "attempt_ownership_token": request.attempt_ownership_token,
        "execution_spec_sha256": (
            request.execution_spec_sha256
        ),
        "request_sha256": result.request_sha256,
        "request_size": result.request_size,
        "request_device": (
            session.request_claim.device
        ),
        "request_inode": session.request_claim.inode,
        "directory_device": (
            session.directory_device
        ),
        "directory_inode": (
            session.directory_inode
        ),
        "state": "active",
    }
    for key, value in expected.items():
        if getattr(acknowledgement, key) != value:
            session.mark_ambiguous()
            raise SupervisorError(
                f"Ownership acknowledgement {key} changed")
    supervisor = supervisor_factory(session)
    return OwnedSupervisorPreparation(
        supervisor=supervisor,
        ownership_session=session,
        acknowledgement=acknowledgement,
    )


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    payload = None
    root = Path("/tmp/lamb-prepared-diagnostics")
    if arguments:
        error = SupervisorError(
            "Supervisor transport requires canonical JSON on stdin")
        reject_request(None, root, error)
        return 2
    try:
        payload = json.loads(sys.stdin.read())
        prepared = prepare_owned_supervisor(payload)
        _emit_ownership_acknowledgement(
            prepared.acknowledgement)
        result = prepared.supervisor.run()
        return 0 if result["exit_status"] == 0 else 1
    except Exception as error:
        reject_request(
            payload if isinstance(payload, dict) else None,
            root,
            error,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
