"""Exclusive filesystem bootstrap for one synthetic evidence attempt."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import time
from typing import Mapping, Protocol
from uuid import UUID


ATTEMPT_EVIDENCE_ROOT = "/tmp/lamb-prepared-diagnostics"
REQUEST_FILENAME = "request.json"
STATUS_FILENAME = "status.json"
LOG_FILENAME = "child.log"
SUPERVISOR_REQUEST_SCHEMA_VERSION = 3
PERMITTED_OPERATION = "builtin_heartbeat"
ATTEMPT_FILENAMES = frozenset({
    REQUEST_FILENAME,
    STATUS_FILENAME,
    LOG_FILENAME,
})


class AttemptEvidenceError(RuntimeError):
    pass


class AttemptEvidencePlatformError(AttemptEvidenceError):
    pass


class AttemptEvidenceAcquisitionError(AttemptEvidenceError):
    def __init__(
        self,
        message: str,
        session: "AttemptOwnershipSession",
    ) -> None:
        super().__init__(message)
        self.session = session


@dataclass(frozen=True)
class AttemptEvidencePaths:
    attempt_id: str
    root: str
    request_file: str
    status_file: str
    log_file: str


@dataclass(frozen=True)
class AttemptRequestIdentity:
    attempt_id: str
    job_id: str
    launch_intent_id: str
    attempt_ownership_token: str
    execution_spec_sha256: str

    def __post_init__(self) -> None:
        validate_attempt_id(self.attempt_id)
        if (
            not isinstance(self.job_id, str)
            or not self.job_id
        ):
            raise AttemptEvidenceError("Job identity is invalid")
        try:
            UUID(self.launch_intent_id)
        except ValueError as error:
            raise AttemptEvidenceError(
                "Launch-intent identity is invalid"
            ) from error
        if not re.fullmatch(
            r"[0-9a-f]{32}", self.attempt_ownership_token
        ):
            raise AttemptEvidenceError(
                "Ownership token is invalid")
        if not re.fullmatch(
            r"[0-9a-fA-F]{64}",
            self.execution_spec_sha256,
        ):
            raise AttemptEvidenceError(
                "Execution specification hash is invalid")
        if self.attempt_id in {
            self.attempt_ownership_token,
            self.launch_intent_id.replace("-", ""),
            self.job_id.replace("-", ""),
        }:
            raise AttemptEvidenceError(
                "Attempt identity reuses another identifier")


@dataclass(frozen=True)
class AttemptEvidenceBootstrapResult:
    paths: AttemptEvidencePaths
    request_sha256: str
    request_size: int
    platform: str
    ownership_session: "AttemptOwnershipSession"


@dataclass(frozen=True)
class AttemptDirectoryClaim:
    paths: AttemptEvidencePaths
    root_fd: int
    attempt_fd: int
    directory_device: int
    directory_inode: int
    evidence_root_device: int
    evidence_root_inode: int


@dataclass(frozen=True)
class AttemptFileClaim:
    fd: int
    device: int
    inode: int
    mode: int
    owner: int
    size: int
    sha256: str


@dataclass(frozen=True)
class AttemptOwnershipAcknowledgement:
    schema_version: int
    attempt_id: str
    job_id: str
    launch_intent_id: str
    attempt_ownership_token: str
    execution_spec_sha256: str
    request_sha256: str
    request_size: int
    request_device: int
    request_inode: int
    directory_device: int
    directory_inode: int
    ownership_session_id: str
    state: str


def _valid_attempt_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{32}", value) is not None
    )


def validate_attempt_id(value: object) -> str:
    if not _valid_attempt_id(value):
        raise AttemptEvidenceError(
            "Attempt identity must be 32 lowercase hexadecimal characters"
        )
    return value


def attempt_evidence_paths(
    attempt_id: str,
) -> AttemptEvidencePaths:
    validated = validate_attempt_id(attempt_id)
    root_text = str(ATTEMPT_EVIDENCE_ROOT)
    if PurePosixPath(root_text).is_absolute():
        root = PurePosixPath(root_text) / validated
    else:
        root = Path(root_text).resolve(strict=False) / validated
    return AttemptEvidencePaths(
        attempt_id=validated,
        root=str(root),
        request_file=str(root / REQUEST_FILENAME),
        status_file=str(root / STATUS_FILENAME),
        log_file=str(root / LOG_FILENAME),
    )


class AttemptEvidenceBackend(Protocol):
    def claim_directory(
        self,
        paths: AttemptEvidencePaths,
    ) -> AttemptDirectoryClaim:
        ...

    def list_entries(
        self,
        claim: AttemptDirectoryClaim,
    ) -> tuple[str, ...]:
        ...

    def require_absent(
        self,
        claim: AttemptDirectoryClaim,
        filename: str,
    ) -> None:
        ...

    def create_request(
        self,
        claim: AttemptDirectoryClaim,
        payload: bytes,
    ) -> AttemptFileClaim:
        ...

    def create_status_exclusive(
        self,
        claim: AttemptDirectoryClaim,
        payload: bytes,
    ) -> AttemptFileClaim:
        ...

    def create_log_exclusive(
        self,
        claim: AttemptDirectoryClaim,
        payload: bytes,
    ) -> AttemptFileClaim:
        ...

    def read_file(
        self,
        claim: AttemptDirectoryClaim,
        filename: str,
    ) -> bytes:
        ...

    def close(
        self,
        claim: AttemptDirectoryClaim,
    ) -> None:
        ...

    def verify_binding(
        self,
        claim: AttemptDirectoryClaim,
    ) -> None:
        ...

    def verify_file_binding(
        self,
        claim: AttemptDirectoryClaim,
        filename: str,
        file_claim: AttemptFileClaim,
    ) -> None:
        ...

    @property
    def platform(self) -> str:
        ...

    def read_open_file(
        self,
        file_claim: AttemptFileClaim,
    ) -> bytes:
        ...

    def replace_status(
        self,
        claim: AttemptDirectoryClaim,
        status_claim: AttemptFileClaim,
        payload: bytes,
    ) -> AttemptFileClaim:
        ...

    def close_file(
        self,
        file_claim: AttemptFileClaim,
    ) -> None:
        ...


def _write_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise AttemptEvidenceError(
                "Evidence file write made no progress")
        view = view[written:]


class PosixAttemptEvidenceBackend:
    @property
    def platform(self) -> str:
        return "posix"

    @staticmethod
    def _required_flags() -> tuple[int, int, int]:
        try:
            return os.O_DIRECTORY, os.O_NOFOLLOW, os.O_CLOEXEC
        except AttributeError as error:
            raise AttemptEvidencePlatformError(
                "Linux descriptor-relative evidence operations "
                "are unavailable"
            ) from error

    @staticmethod
    def _verify_directory(descriptor: int) -> None:
        result = os.fstat(descriptor)
        if not stat.S_ISDIR(result.st_mode):
            raise AttemptEvidenceError(
                "Attempt evidence path is not a directory")
        if result.st_uid != os.geteuid():
            raise AttemptEvidenceError(
                "Attempt evidence directory is not owned by this user")
        if stat.S_IMODE(result.st_mode) != 0o700:
            raise AttemptEvidenceError(
                "Attempt evidence directory mode is not 0700")

    @staticmethod
    def _verify_file(descriptor: int) -> None:
        result = os.fstat(descriptor)
        if not stat.S_ISREG(result.st_mode):
            raise AttemptEvidenceError(
                "Attempt evidence file is not regular")
        if result.st_uid != os.geteuid():
            raise AttemptEvidenceError(
                "Attempt evidence file is not owned by this user")
        if stat.S_IMODE(result.st_mode) != 0o600:
            raise AttemptEvidenceError(
                "Attempt evidence file mode is not 0600")

    def claim_directory(
        self,
        paths: AttemptEvidencePaths,
    ) -> AttemptDirectoryClaim:
        if os.name != "posix":
            raise AttemptEvidencePlatformError(
                "Linux attempt evidence bootstrap is unavailable "
                "on this host")
        directory_flag, no_follow, close_exec = (
            self._required_flags()
        )
        root_path = Path(paths.root)
        evidence_root = root_path.parent
        try:
            os.mkdir(evidence_root, 0o700)
        except FileExistsError:
            pass
        root_fd = os.open(
            evidence_root,
            os.O_RDONLY | directory_flag | no_follow | close_exec,
        )
        attempt_fd = None
        try:
            self._verify_directory(root_fd)
            os.mkdir(
                paths.attempt_id,
                0o700,
                dir_fd=root_fd,
            )
            attempt_fd = os.open(
                paths.attempt_id,
                os.O_RDONLY
                | directory_flag
                | no_follow
                | close_exec,
                dir_fd=root_fd,
            )
            self._verify_directory(attempt_fd)
            os.fsync(root_fd)
            directory = os.fstat(attempt_fd)
            root_directory = os.fstat(root_fd)
            return AttemptDirectoryClaim(
                paths=paths,
                root_fd=root_fd,
                attempt_fd=attempt_fd,
                directory_device=directory.st_dev,
                directory_inode=directory.st_ino,
                evidence_root_device=root_directory.st_dev,
                evidence_root_inode=root_directory.st_ino,
            )
        except FileExistsError as error:
            if attempt_fd is not None:
                os.close(attempt_fd)
            os.close(root_fd)
            raise AttemptEvidenceError(
                "Attempt directory already exists"
            ) from error
        except Exception:
            if attempt_fd is not None:
                os.close(attempt_fd)
            os.close(root_fd)
            raise

    def list_entries(
        self,
        claim: AttemptDirectoryClaim,
    ) -> tuple[str, ...]:
        return tuple(sorted(os.listdir(claim.attempt_fd)))

    def require_absent(
        self,
        claim: AttemptDirectoryClaim,
        filename: str,
    ) -> None:
        if filename not in ATTEMPT_FILENAMES:
            raise AttemptEvidenceError(
                "Evidence filename is not approved")
        try:
            os.stat(
                filename,
                dir_fd=claim.attempt_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return
        raise AttemptEvidenceError(
            f"Attempt evidence entry already exists: {filename}"
        )

    def _create_file(
        self,
        claim: AttemptDirectoryClaim,
        filename: str,
        payload: bytes,
    ) -> AttemptFileClaim:
        _, no_follow, close_exec = self._required_flags()
        try:
            descriptor = os.open(
                filename,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | no_follow
                | close_exec,
                0o600,
                dir_fd=claim.attempt_fd,
            )
        except FileExistsError as error:
            raise AttemptEvidenceError(
                f"Attempt evidence entry already exists: {filename}"
            ) from error
        try:
            self._verify_file(descriptor)
            _write_all(descriptor, payload)
            os.fsync(descriptor)
            result = os.fstat(descriptor)
        except Exception:
            os.close(descriptor)
            raise
        os.fsync(claim.attempt_fd)
        return AttemptFileClaim(
            fd=descriptor,
            device=result.st_dev,
            inode=result.st_ino,
            mode=stat.S_IMODE(result.st_mode),
            owner=result.st_uid,
            size=result.st_size,
            sha256=hashlib.sha256(payload).hexdigest(),
        )

    def create_request(
        self,
        claim: AttemptDirectoryClaim,
        payload: bytes,
    ) -> AttemptFileClaim:
        return self._create_file(
            claim, REQUEST_FILENAME, payload)

    def create_status_exclusive(
        self,
        claim: AttemptDirectoryClaim,
        payload: bytes,
    ) -> AttemptFileClaim:
        return self._create_file(
            claim, STATUS_FILENAME, payload)

    def create_log_exclusive(
        self,
        claim: AttemptDirectoryClaim,
        payload: bytes,
    ) -> AttemptFileClaim:
        return self._create_file(
            claim, LOG_FILENAME, payload)

    def read_file(
        self,
        claim: AttemptDirectoryClaim,
        filename: str,
    ) -> bytes:
        if filename not in ATTEMPT_FILENAMES:
            raise AttemptEvidenceError(
                "Evidence filename is not approved")
        _, no_follow, close_exec = self._required_flags()
        descriptor = os.open(
            filename,
            os.O_RDONLY | no_follow | close_exec,
            dir_fd=claim.attempt_fd,
        )
        chunks = []
        try:
            self._verify_file(descriptor)
            while True:
                chunk = os.read(descriptor, 64 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(descriptor)

    def read_open_file(
        self,
        file_claim: AttemptFileClaim,
    ) -> bytes:
        result = os.fstat(file_claim.fd)
        if (
            result.st_dev != file_claim.device
            or result.st_ino != file_claim.inode
            or result.st_uid != file_claim.owner
            or stat.S_IMODE(result.st_mode) != file_claim.mode
            or not stat.S_ISREG(result.st_mode)
        ):
            raise AttemptEvidenceError(
                "Opened evidence file identity changed")
        os.lseek(file_claim.fd, 0, os.SEEK_SET)
        chunks = []
        while True:
            chunk = os.read(file_claim.fd, 64 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        payload = b"".join(chunks)
        if (
            len(payload) != file_claim.size
            or hashlib.sha256(payload).hexdigest()
            != file_claim.sha256
        ):
            raise AttemptEvidenceError(
                "Opened evidence file content changed")
        return payload

    def close(
        self,
        claim: AttemptDirectoryClaim,
    ) -> None:
        os.close(claim.attempt_fd)
        os.close(claim.root_fd)

    def verify_binding(
        self,
        claim: AttemptDirectoryClaim,
    ) -> None:
        opened = os.fstat(claim.attempt_fd)
        root_opened = os.fstat(claim.root_fd)
        named = os.stat(
            claim.paths.attempt_id,
            dir_fd=claim.root_fd,
            follow_symlinks=False,
        )
        named_root = os.stat(
            Path(claim.paths.root).parent,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISDIR(named.st_mode)
            or (opened.st_dev, opened.st_ino)
            != (named.st_dev, named.st_ino)
            or not stat.S_ISDIR(named_root.st_mode)
            or (root_opened.st_dev, root_opened.st_ino)
            != (named_root.st_dev, named_root.st_ino)
            or (root_opened.st_dev, root_opened.st_ino)
            != (
                claim.evidence_root_device,
                claim.evidence_root_inode,
            )
        ):
            raise AttemptEvidenceError(
                "Attempt directory binding changed")

    def verify_file_binding(
        self,
        claim: AttemptDirectoryClaim,
        filename: str,
        file_claim: AttemptFileClaim,
    ) -> None:
        if filename not in ATTEMPT_FILENAMES:
            raise AttemptEvidenceError(
                "Evidence filename is not approved")
        named = os.stat(
            filename,
            dir_fd=claim.attempt_fd,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISREG(named.st_mode)
            or (named.st_dev, named.st_ino)
            != (file_claim.device, file_claim.inode)
        ):
            raise AttemptEvidenceError(
                f"Owned {filename} identity changed")

    def close_file(
        self,
        file_claim: AttemptFileClaim,
    ) -> None:
        os.close(file_claim.fd)

    def replace_status(
        self,
        claim: AttemptDirectoryClaim,
        status_claim: AttemptFileClaim,
        payload: bytes,
    ) -> AttemptFileClaim:
        _, no_follow, close_exec = self._required_flags()
        current = os.stat(
            STATUS_FILENAME,
            dir_fd=claim.attempt_fd,
            follow_symlinks=False,
        )
        if (
            current.st_dev != status_claim.device
            or current.st_ino != status_claim.inode
        ):
            raise AttemptEvidenceError(
                "Owned status identity changed")
        temporary_name = ".status.json.owner.tmp"
        try:
            temporary_fd = os.open(
                temporary_name,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | no_follow
                | close_exec,
                0o600,
                dir_fd=claim.attempt_fd,
            )
        except FileExistsError as error:
            raise AttemptEvidenceError(
                "Status publication temporary file exists"
            ) from error
        try:
            self._verify_file(temporary_fd)
            _write_all(temporary_fd, payload)
            os.fsync(temporary_fd)
        except Exception:
            os.close(temporary_fd)
            os.unlink(
                temporary_name, dir_fd=claim.attempt_fd)
            raise
        os.close(temporary_fd)
        current = os.stat(
            STATUS_FILENAME,
            dir_fd=claim.attempt_fd,
            follow_symlinks=False,
        )
        if (
            current.st_dev != status_claim.device
            or current.st_ino != status_claim.inode
        ):
            os.unlink(
                temporary_name, dir_fd=claim.attempt_fd)
            raise AttemptEvidenceError(
                "Owned status changed before publication")
        os.replace(
            temporary_name,
            STATUS_FILENAME,
            src_dir_fd=claim.attempt_fd,
            dst_dir_fd=claim.attempt_fd,
        )
        status_fd = os.open(
            STATUS_FILENAME,
            os.O_RDONLY | no_follow | close_exec,
            dir_fd=claim.attempt_fd,
        )
        try:
            self._verify_file(status_fd)
            replacement = os.fstat(status_fd)
        except Exception:
            os.close(status_fd)
            raise
        self.close_file(status_claim)
        os.fsync(claim.attempt_fd)
        return AttemptFileClaim(
            fd=status_fd,
            device=replacement.st_dev,
            inode=replacement.st_ino,
            mode=stat.S_IMODE(replacement.st_mode),
            owner=replacement.st_uid,
            size=replacement.st_size,
            sha256=hashlib.sha256(payload).hexdigest(),
        )


class AttemptOwnershipSession:
    STATES = frozenset({
        "request_created",
        "request_verified",
        "status_claimed",
        "active",
        "completed",
        "ownership_lost",
        "ambiguous",
        "closed",
    })

    def __init__(
        self,
        *,
        backend: AttemptEvidenceBackend,
        claim: AttemptDirectoryClaim,
        identity: AttemptRequestIdentity,
        request_claim: AttemptFileClaim,
    ) -> None:
        self._backend = backend
        self._claim = claim
        self.identity = identity
        self.request_claim = request_claim
        self.status_claim: AttemptFileClaim | None = None
        self.state = "request_created"
        self._closed = False
        self._status_generation = 0
        self._supervisor_request_consumed = False
        self._child_log_created = False
        self.ownership_session_id = hashlib.sha256(
            (
                f"{identity.attempt_id}:"
                f"{self._claim.directory_device}:"
                f"{self._claim.directory_inode}:"
                f"{request_claim.device}:"
                f"{request_claim.inode}"
            ).encode("utf-8")
        ).hexdigest()

    @property
    def paths(self) -> AttemptEvidencePaths:
        return self._claim.paths

    @property
    def directory_device(self) -> int:
        return self._claim.directory_device

    @property
    def directory_inode(self) -> int:
        return self._claim.directory_inode

    def _read_verified_request(self) -> dict:
        try:
            self._backend.verify_binding(self._claim)
            self._backend.verify_file_binding(
                self._claim,
                REQUEST_FILENAME,
                self.request_claim,
            )
            request_bytes = self._backend.read_open_file(
                self.request_claim)
            payload = json.loads(
                request_bytes.decode("utf-8"))
            expected = AttemptEvidenceBootstrap._request_payload(
                json.dumps(payload),
                self.identity,
                self.paths,
            )
            if expected != request_bytes:
                raise AttemptEvidenceError(
                    "Owned request bytes changed")
        except Exception as error:
            self.state = "ambiguous"
            raise AttemptEvidenceError(
                f"Owned request verification failed: {error}"
            ) from error
        return payload

    def verify_request(self) -> dict:
        if self._closed or self.state != "request_created":
            raise AttemptEvidenceError(
                "Ownership session cannot verify the request")
        payload = self._read_verified_request()
        self.state = "request_verified"
        return payload

    def consume_request(self) -> dict:
        if (
            self._closed
            or self.state != "active"
            or self._supervisor_request_consumed
        ):
            raise AttemptEvidenceError(
                "Supervisor cannot consume this request")
        payload = self._read_verified_request()
        self._supervisor_request_consumed = True
        return payload

    def _validate_status(
        self,
        payload: object,
        *,
        initial: bool = False,
    ) -> bytes:
        if not isinstance(payload, dict):
            raise AttemptEvidenceError(
                "Supervisor status must be an object")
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
        if (
            set(payload) != required
            or payload["schema_version"]
            != SUPERVISOR_REQUEST_SCHEMA_VERSION
        ):
            raise AttemptEvidenceError(
                "Supervisor status fields changed")
        expected = {
            "attempt_id": self.identity.attempt_id,
            "job_id": self.identity.job_id,
            "launch_intent_id": (
                self.identity.launch_intent_id
            ),
            "attempt_ownership_token": self.identity.attempt_ownership_token,
            "execution_spec_sha256": (
                self.identity.execution_spec_sha256
            ),
            "request_device": self.request_claim.device,
            "request_inode": self.request_claim.inode,
            "ownership_session_id": (
                self.ownership_session_id
            ),
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                self.state = "ownership_lost"
                raise AttemptEvidenceError(
                    f"Supervisor status {key} changed")
        generation = payload.get("generation")
        if (
            not isinstance(generation, int)
            or isinstance(generation, bool)
            or (
                not initial
                and generation <= self._status_generation
            )
        ):
            raise AttemptEvidenceError(
                "Supervisor status generation is invalid")
        if initial and generation != 0:
            raise AttemptEvidenceError(
                "Ownership status claim must be generation 0")
        return (
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    def _claim_initial_status(self) -> dict:
        if self._closed or self.state != "request_verified":
            raise AttemptEvidenceError(
                "Ownership session cannot acquire status")
        payload = {
            "schema_version": SUPERVISOR_REQUEST_SCHEMA_VERSION,
            "attempt_id": self.identity.attempt_id,
            "job_id": self.identity.job_id,
            "launch_intent_id": (
                self.identity.launch_intent_id
            ),
            "attempt_ownership_token": self.identity.attempt_ownership_token,
            "execution_spec_sha256": (
                self.identity.execution_spec_sha256
            ),
            "ownership_session_id": (
                self.ownership_session_id
            ),
            "request_device": self.request_claim.device,
            "request_inode": self.request_claim.inode,
            "generation": 0,
            "observed_at": time.time(),
            "lifecycle_state": "status_claimed",
            "last_event": "ownership_session_claimed",
            "supervisor_identity": None,
            "child_identity": None,
            "exit_status": None,
            "exit_signal": None,
            "detail": {},
        }
        try:
            encoded = self._validate_status(
                payload, initial=True)
            if self._backend.list_entries(
                    self._claim) != (REQUEST_FILENAME,):
                raise AttemptEvidenceError(
                    "Attempt entries changed before status acquisition")
            self._backend.verify_binding(self._claim)
            self._backend.require_absent(
                self._claim, STATUS_FILENAME)
            self.status_claim = (
                self._backend.create_status_exclusive(
                    self._claim, encoded)
            )
            self._backend.verify_binding(self._claim)
            self._status_generation = payload["generation"]
            self.state = "active"
            return dict(payload)
        except Exception:
            self.state = "ambiguous"
            raise

    def publish_status(
        self,
        payload: object,
    ) -> dict:
        if self._closed or self.state != "active":
            raise AttemptEvidenceError(
                "Ownership session is not active")
        encoded = self._validate_status(
            payload, initial=False)
        assert self.status_claim is not None
        try:
            entries = set(self._backend.list_entries(
                self._claim))
            allowed = {REQUEST_FILENAME, STATUS_FILENAME}
            if self._child_log_created:
                allowed.add(LOG_FILENAME)
            if entries != allowed:
                raise AttemptEvidenceError(
                    "Attempt entries changed during ownership")
            self._backend.verify_binding(self._claim)
            self._backend.verify_file_binding(
                self._claim,
                STATUS_FILENAME,
                self.status_claim,
            )
            self.status_claim = (
                self._backend.replace_status(
                    self._claim,
                    self.status_claim,
                    encoded,
                )
            )
            self._backend.verify_binding(self._claim)
        except Exception:
            self.state = "ownership_lost"
            raise
        self._status_generation = payload["generation"]
        return dict(payload)

    def write_child_log(
        self,
        records: list[dict],
    ) -> None:
        if self._closed or self.state != "active":
            raise AttemptEvidenceError(
                "Ownership session is not active")
        payloads = []
        for record in records:
            if not isinstance(record, dict):
                raise AttemptEvidenceError(
                    "Child log record must be an object")
            payloads.append({
                "attempt_id": self.identity.attempt_id,
                **record,
            })
        encoded = b"".join(
            (
                json.dumps(
                    payload,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
            for payload in payloads
        )
        try:
            self._backend.verify_binding(self._claim)
            self._backend.require_absent(
                self._claim, LOG_FILENAME)
            log_claim = self._backend.create_log_exclusive(
                self._claim, encoded)
            self._backend.close_file(log_claim)
            self._backend.verify_binding(self._claim)
            self._child_log_created = True
        except Exception:
            self.state = "ownership_lost"
            raise

    def acknowledgement(
        self,
    ) -> AttemptOwnershipAcknowledgement:
        if self._closed or self.state != "active":
            raise AttemptEvidenceError(
                "Attempt ownership acknowledgement is unavailable")
        assert self.status_claim is not None
        return AttemptOwnershipAcknowledgement(
            schema_version=1,
            attempt_id=self.identity.attempt_id,
            job_id=self.identity.job_id,
            launch_intent_id=(
                self.identity.launch_intent_id
            ),
            attempt_ownership_token=(
                self.identity.attempt_ownership_token
            ),
            execution_spec_sha256=(
                self.identity.execution_spec_sha256
            ),
            request_sha256=self.request_claim.sha256,
            request_size=self.request_claim.size,
            request_device=self.request_claim.device,
            request_inode=self.request_claim.inode,
            directory_device=(
                self._claim.directory_device
            ),
            directory_inode=self._claim.directory_inode,
            ownership_session_id=self.ownership_session_id,
            state=self.state,
        )

    def complete(self) -> None:
        if self._closed:
            return
        if self.state not in ("active", "completed"):
            raise AttemptEvidenceError(
                "Ownership session cannot complete")
        self.state = "completed"
        self._close_descriptors()

    def mark_ambiguous(self) -> None:
        if self._closed:
            return
        self.state = "ambiguous"

    def mark_ownership_lost(self) -> None:
        if self._closed:
            return
        self.state = "ownership_lost"

    def _close_descriptors(self) -> None:
        if self._closed:
            return
        if self.status_claim is not None:
            self._backend.close_file(self.status_claim)
            self.status_claim = None
        self._backend.close_file(self.request_claim)
        self._backend.close(self._claim)
        self._closed = True
        self.state = "closed"


class AttemptEvidenceBootstrap:
    def __init__(
        self,
        *,
        _backend: AttemptEvidenceBackend | None = None,
    ) -> None:
        self._backend = (
            _backend or PosixAttemptEvidenceBackend()
        )

    @staticmethod
    def _request_payload(
        request_json: str,
        identity: AttemptRequestIdentity,
        paths: AttemptEvidencePaths,
    ) -> bytes:
        try:
            payload = json.loads(request_json)
        except (TypeError, ValueError) as error:
            raise AttemptEvidenceError(
                f"Supervisor request is invalid JSON: {error}"
            ) from error
        if not isinstance(payload, dict):
            raise AttemptEvidenceError(
                "Supervisor request must be an object")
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
            raise AttemptEvidenceError(
                "Supervisor request fields changed")
        if (
            payload["schema_version"]
            != SUPERVISOR_REQUEST_SCHEMA_VERSION
            or payload["operation"] != PERMITTED_OPERATION
        ):
            raise AttemptEvidenceError(
                "Supervisor request contract is not permitted")
        expected = {
            "attempt_id": identity.attempt_id,
            "job_id": identity.job_id,
            "launch_intent_id": identity.launch_intent_id,
            "attempt_ownership_token": identity.attempt_ownership_token,
            "execution_spec_sha256": (
                identity.execution_spec_sha256
            ),
            "synthetic_root": paths.root,
            "status_file": paths.status_file,
            "log_file": paths.log_file,
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise AttemptEvidenceError(
                    f"Supervisor request {key} changed")
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ) + "\n"
        return encoded.encode("utf-8")

    def bootstrap_request(
        self,
        request_json: str,
        identity: AttemptRequestIdentity,
    ) -> AttemptEvidenceBootstrapResult:
        paths = attempt_evidence_paths(identity.attempt_id)
        encoded = self._request_payload(
            request_json, identity, paths)
        claim = self._backend.claim_directory(paths)
        try:
            if self._backend.list_entries(claim):
                raise AttemptEvidenceError(
                    "New attempt directory is not empty")
            self._backend.require_absent(
                claim, REQUEST_FILENAME)
            self._backend.require_absent(
                claim, STATUS_FILENAME)
            self._backend.require_absent(
                claim, LOG_FILENAME)
            request_claim = self._backend.create_request(
                claim, encoded)
            self._backend.verify_binding(claim)
        except Exception:
            self._backend.close(claim)
            raise
        session = AttemptOwnershipSession(
            backend=self._backend,
            claim=claim,
            identity=identity,
            request_claim=request_claim,
        )
        try:
            session.verify_request()
            session._claim_initial_status()
        except Exception as error:
            session.mark_ambiguous()
            raise AttemptEvidenceAcquisitionError(
                str(error), session) from error
        return AttemptEvidenceBootstrapResult(
            paths=paths,
            request_sha256=hashlib.sha256(encoded).hexdigest(),
            request_size=len(encoded),
            platform=self._backend.platform,
            ownership_session=session,
        )

def request_only_paths(
    attempt_id: str,
) -> Mapping[str, str]:
    paths = attempt_evidence_paths(attempt_id)
    return {
        "synthetic_root": paths.root,
        "request_file": paths.request_file,
        "status_file": paths.status_file,
        "log_file": paths.log_file,
    }
