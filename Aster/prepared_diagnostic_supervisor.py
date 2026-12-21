"""Isolated Linux supervisor protocol for a harmless diagnostic test child."""
from __future__ import annotations

import argparse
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


SUPERVISOR_SCHEMA_VERSION = 1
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
    job_id: str
    launch_intent_id: str
    execution_spec_sha256: str
    ownership_token: str
    operation: str
    status_file: Path
    log_file: Path
    requested_at: float
    synthetic_root: Path
    child_heartbeat_count: int = 3
    child_heartbeat_interval_s: float = 0.01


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


def parse_request(payload: object, synthetic_root: Path) -> SupervisorRequest:
    if not isinstance(payload, dict):
        raise SupervisorError("Supervisor request must be an object")
    allowed = {
        "schema_version",
        "job_id",
        "launch_intent_id",
        "execution_spec_sha256",
        "ownership_token",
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
    if not _token(payload.get("ownership_token")):
        raise SupervisorError("Ownership token is invalid")
    if payload.get("operation") != OPERATION_HEARTBEAT:
        raise SupervisorError("Operation identifier is not permitted")
    supplied_root = _absolute_contained(
        payload["synthetic_root"], root, "synthetic_root")
    if supplied_root != root:
        raise SupervisorError("Synthetic root identity changed")
    status_file = _absolute_contained(
        payload["status_file"], root, "status_file")
    log_file = _absolute_contained(
        payload["log_file"], root, "log_file")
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
        job_id=payload["job_id"],
        launch_intent_id=payload["launch_intent_id"],
        execution_spec_sha256=payload["execution_spec_sha256"],
        ownership_token=payload["ownership_token"],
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


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = json.dumps(
        payload, indent=2, allow_nan=False
    ) + "\n"
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _event(
    request: SupervisorRequest,
    *,
    event: str,
    generation: int,
    supervisor_identity: dict,
    child_identity: dict | None = None,
    detail: dict | None = None,
) -> dict:
    return {
        "schema_version": SUPERVISOR_SCHEMA_VERSION,
        "job_id": request.job_id,
        "launch_intent_id": request.launch_intent_id,
        "ownership_token": request.ownership_token,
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


def _append_log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line.rstrip() + "\n")
        stream.flush()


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
        request: SupervisorRequest,
        identity_observer: Callable[[int], dict] | None = None,
    ) -> None:
        self.request = request
        self.identity_observer = identity_observer or observe_process_identity
        self.generation = 0
        self.supervisor_identity: dict = {}
        self.child_identity: dict | None = None
        self.child: subprocess.Popen | None = None
        self.stop_requested = False

    def record_created(self) -> bool:
        path = self.request.status_file
        return path.exists()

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
            "job_id": self.request.job_id,
            "launch_intent_id": self.request.launch_intent_id,
            "ownership_token": self.request.ownership_token,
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
            _atomic_json(self.request.status_file, status)
        except OSError as error:
            raise SupervisorError(
                f"Could not durably publish supervisor status: {error}"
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
        )
        _emit(payload)
        return status

    def _create_supervisor_record(self) -> None:
        if self.record_created():
            raise SupervisorError(
                "Existing supervisor record cannot be overwritten")
        if os.name != "posix" and identity_observer_is_default(
                self.identity_observer):
            raise SupervisorError(
                "Linux supervisor requires POSIX /proc identity")
        identity = self.identity_observer(os.getpid())
        identity["supervisor_record_token"] = (
            self.request.ownership_token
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
        self._create_supervisor_record()
        self._start_child()
        assert self.child is not None
        self._publish_event("heartbeat", "running")
        stdout, stderr = self.child.communicate(timeout=30.0)
        if stderr:
            _diagnostic(f"child stderr: {stderr}")
        if stdout:
            for line in stdout.splitlines():
                _append_log(self.request.log_file, line)
        return_code = self.child.returncode
        if return_code is None:
            raise SupervisorError(
                "Harmless child exited without a return code")
        if self._child_still_matches():
            raise SupervisorError(
                "Exited child PID/starttime still identifies a live process")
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
        return self._publish_event(
            "exited",
            "exited",
            exit_status=return_code,
        )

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
        "ownership_token": (
            request.get("ownership_token")
            if isinstance(request, dict)
            else None
        ),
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


def load_request_file(path: Path, synthetic_root: Path) -> dict:
    request_path = _absolute_contained(
        path, synthetic_root.resolve(), "request_file")
    try:
        return json.loads(request_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SupervisorError(
            f"Supervisor request is unreadable: {error}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-file", type=Path, required=True)
    parser.add_argument("--synthetic-root", type=Path, required=True)
    arguments = parser.parse_args(argv)
    root = arguments.synthetic_root.resolve()
    try:
        payload = load_request_file(
            arguments.request_file, root)
        request = parse_request(payload, root)
        supervisor = PreparedDiagnosticSupervisor(request)
        result = supervisor.run()
        return 0 if result["exit_status"] == 0 else 1
    except Exception as error:
        reject_request(None, root, error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
