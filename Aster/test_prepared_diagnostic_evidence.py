import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

from Aster.prepared_diagnostic_evidence import (
    AttemptDirectoryClaim,
    AttemptFileClaim,
    AttemptEvidenceBootstrap,
    AttemptEvidenceError,
    AttemptRequestIdentity,
    attempt_evidence_paths,
)


class TemporaryAttemptEvidenceBackend:
    platform = "temporary-test"

    def __init__(
        self,
        *,
        preload=None,
        fail_request_write=False,
        unexpected_entry=False,
        permission_mismatch=False,
        owner_mismatch=False,
        binding_changed=False,
        request_permission_mismatch=False,
        request_owner_mismatch=False,
    ):
        self.preload = preload
        self.fail_request_write = fail_request_write
        self.unexpected_entry = unexpected_entry
        self.permission_mismatch = permission_mismatch
        self.owner_mismatch = owner_mismatch
        self.binding_changed = binding_changed
        self.request_permission_mismatch = (
            request_permission_mismatch)
        self.request_owner_mismatch = request_owner_mismatch
        self.counter = 0
        self.created_request = False
        self.closed = 0
        self.open_files = {}
        self.next_fd = 20_000

    def _claim(self, paths):
        self.counter += 1
        self.paths = paths
        return AttemptDirectoryClaim(
            paths=paths,
            root_fd=self.counter,
            attempt_fd=self.counter + 10_000,
            directory_device=100,
            directory_inode=self.counter,
            evidence_root_device=50,
            evidence_root_inode=1,
        )

    def claim_directory(self, paths):
        directory = Path(paths.root)
        try:
            directory.mkdir(mode=0o700, parents=False)
        except FileExistsError as error:
            raise AttemptEvidenceError(
                "Attempt directory already exists"
            ) from error
        directory.chmod(0o700)
        if self.permission_mismatch:
            directory.chmod(0o755)
            raise AttemptEvidenceError(
                "directory permission mismatch")
        if self.owner_mismatch:
            raise AttemptEvidenceError(
                "directory owner mismatch")
        if self.preload is not None:
            (directory / self.preload).write_text(
                "stale\n", encoding="utf-8")
        if self.unexpected_entry:
            (directory / "unexpected.txt").write_text(
                "unexpected\n", encoding="utf-8")
        return self._claim(paths)

    def open_directory(self, paths):
        directory = Path(paths.root)
        if not directory.is_dir():
            raise AttemptEvidenceError(
                "attempt directory is unavailable")
        return self._claim(paths)

    def list_entries(self, claim):
        return tuple(sorted(
            entry.name for entry in Path(
                claim.paths.root).iterdir()
        ))

    def require_absent(self, claim, filename):
        candidate = Path(claim.paths.root) / filename
        if candidate.exists() or candidate.is_symlink():
            raise AttemptEvidenceError(
                f"entry exists: {filename}")

    def _create_file(
        self,
        claim,
        filename,
        payload,
    ):
        path = Path(claim.paths.root) / filename
        try:
            with path.open("xb") as stream:
                stream.write(
                    payload[:max(1, len(payload) // 2)]
                    if self.fail_request_write
                    else payload
                )
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as error:
            raise AttemptEvidenceError(
                f"entry already exists: {filename}"
            ) from error
        path.chmod(0o600)
        if (
            filename == "request.json"
            and self.request_permission_mismatch
        ):
            raise AttemptEvidenceError(
                "request permission mismatch")
        if (
            filename == "request.json"
            and self.request_owner_mismatch
        ):
            raise AttemptEvidenceError(
                "request owner mismatch")
        if self.fail_request_write:
            raise AttemptEvidenceError(
                "injected request fsync/write failure")
        payload_size = path.stat().st_size
        self.next_fd += 1
        claim = AttemptFileClaim(
            fd=self.next_fd,
            device=100,
            inode=self.counter + int(
                hashlib.sha256(filename.encode()).hexdigest()[:4],
                16,
            ),
            mode=0o600,
            owner=os.getuid() if hasattr(os, "getuid") else 0,
            size=payload_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        self.open_files[claim.fd] = path
        return claim

    def create_request(self, claim, payload):
        result = self._create_file(
            claim, "request.json", payload)
        self.created_request = True
        return result

    def create_status_exclusive(self, claim, payload):
        return self._create_file(
            claim, "status.json", payload)

    def create_log_exclusive(self, claim, payload):
        return self._create_file(
            claim, "child.log", payload)

    def read_file(self, claim, filename):
        path = Path(claim.paths.root) / filename
        if path.is_symlink() or not path.is_file():
            raise AttemptEvidenceError(
                "evidence file is not regular")
        return path.read_bytes()

    def read_open_file(self, file_claim):
        path = self.open_files.get(file_claim.fd)
        if path is None:
            raise AttemptEvidenceError(
                "opened evidence descriptor is unavailable")
        return path.read_bytes()

    def close(self, claim):
        self.closed += 1

    def verify_binding(self, claim):
        if self.binding_changed:
            raise AttemptEvidenceError(
                "attempt directory binding changed")

    def verify_file_binding(
        self,
        claim,
        filename,
        file_claim,
    ):
        path = self.open_files.get(file_claim.fd)
        if (
            path is None
            or path.name != filename
            or path.is_symlink()
            or not path.is_file()
        ):
            raise AttemptEvidenceError(
                f"{filename} binding changed")
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != file_claim.sha256
        ):
            raise AttemptEvidenceError(
                f"{filename} content changed")

    def close_file(self, file_claim):
        self.open_files.pop(file_claim.fd, None)
        self.closed += 1

    def replace_status(self, claim, status_claim, payload):
        path = Path(claim.paths.root) / "status.json"
        current = path.read_bytes()
        if (
            hashlib.sha256(current).hexdigest()
            != status_claim.sha256
        ):
            raise AttemptEvidenceError(
                "status identity changed")
        temporary = Path(
            claim.paths.root) / ".status.json.owner.tmp"
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        self.close_file(status_claim)
        self.next_fd += 1
        result = AttemptFileClaim(
            fd=self.next_fd,
            device=100,
            inode=self.counter + 30_001,
            mode=0o600,
            owner=os.getuid() if hasattr(os, "getuid") else 0,
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        self.open_files[result.fd] = path
        return result


class AttemptEvidenceBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root_patch = patch(
            "Aster.prepared_diagnostic_evidence."
            "ATTEMPT_EVIDENCE_ROOT",
            self.temporary.name,
        )
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.attempt_id = "c" * 32
        self.paths = attempt_evidence_paths(self.attempt_id)
        self.identity = AttemptRequestIdentity(
            attempt_id=self.attempt_id,
            job_id="job-1",
            launch_intent_id=str(uuid.uuid4()),
            attempt_ownership_token="b" * 32,
            execution_spec_sha256="a" * 64,
        )
        self.payload = {
            "schema_version": 3,
            "attempt_id": self.attempt_id,
            "job_id": self.identity.job_id,
            "launch_intent_id": self.identity.launch_intent_id,
            "execution_spec_sha256": (
                self.identity.execution_spec_sha256
            ),
            "attempt_ownership_token": self.identity.attempt_ownership_token,
            "operation": "builtin_heartbeat",
            "status_file": self.paths.status_file,
            "log_file": self.paths.log_file,
            "requested_at": 1.0,
            "synthetic_root": self.paths.root,
            "child_heartbeat_count": 1,
            "child_heartbeat_interval_s": 0.01,
        }
        self.request_json = json.dumps(self.payload)

    def status_payload(
        self,
        session,
        generation=1,
    ):
        return {
            "schema_version": 3,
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
                session.ownership_session_id
            ),
            "request_device": session.request_claim.device,
            "request_inode": session.request_claim.inode,
            "generation": generation,
            "observed_at": float(generation),
            "lifecycle_state": (
                "exited" if generation > 1
                else "supervisor_record_created"
            ),
            "last_event": (
                "exited" if generation > 1
                else "supervisor_record_created"
            ),
            "supervisor_identity": {},
            "child_identity": None,
            "exit_status": None,
            "exit_signal": None,
            "detail": {},
        }

    def test_valid_attempt_derives_only_canonical_paths(self):
        self.assertEqual(
            Path(self.paths.request_file).parent,
            Path(self.paths.root),
        )
        self.assertEqual(
            Path(self.paths.status_file).name,
            "status.json",
        )
        self.assertEqual(
            Path(self.paths.log_file).name,
            "child.log",
        )
        self.assertEqual(
            Path(self.paths.root).name,
            self.attempt_id,
        )

    def test_invalid_attempt_ids_are_rejected(self):
        invalid = (
            "C" * 32,
            "a" * 31,
            "a" * 33,
            "../" + "a" * 29,
            "g" * 32,
            "abc",
            123,
        )
        for attempt_id in invalid:
            with self.subTest(attempt_id=attempt_id):
                with self.assertRaises(AttemptEvidenceError):
                    attempt_evidence_paths(attempt_id)

    def test_bootstrap_rejects_alternate_root_configuration(self):
        with self.assertRaises(TypeError):
            AttemptEvidenceBootstrap(
                evidence_root=self.temporary.name)

    def test_first_claim_succeeds_and_second_claim_fails(self):
        backend = TemporaryAttemptEvidenceBackend()
        bootstrap = AttemptEvidenceBootstrap(
            _backend=backend)
        first = bootstrap.bootstrap_request(
            self.request_json, self.identity)
        original = Path(
            self.paths.request_file).read_bytes()
        self.assertTrue(backend.created_request)
        self.assertEqual(
            first.request_sha256,
            hashlib.sha256(original).hexdigest(),
        )
        competitor = AttemptEvidenceBootstrap(
            _backend=TemporaryAttemptEvidenceBackend())
        with self.assertRaises(AttemptEvidenceError):
            competitor.bootstrap_request(
                self.request_json, self.identity)
        self.assertEqual(
            Path(self.paths.request_file).read_bytes(),
            original,
        )

    def test_existing_file_at_attempt_path_is_rejected(self):
        Path(self.paths.root).write_text(
            "existing\n", encoding="utf-8")
        backend = TemporaryAttemptEvidenceBackend()
        with self.assertRaises(AttemptEvidenceError):
            AttemptEvidenceBootstrap(
                _backend=backend,
            ).bootstrap_request(
                self.request_json, self.identity)
        self.assertEqual(
            Path(self.paths.root).read_text(
                encoding="utf-8"),
            "existing\n",
        )

    @unittest.skipUnless(
        hasattr(os, "symlink"),
        "symlink support is unavailable",
    )
    def test_symlink_at_attempt_path_is_rejected(self):
        target = Path(self.temporary.name) / "target"
        target.mkdir()
        try:
            Path(self.paths.root).symlink_to(
                target, target_is_directory=True)
        except OSError as error:
            self.skipTest(
                f"symlink creation is unavailable: {error}")
        with self.assertRaises(AttemptEvidenceError):
            AttemptEvidenceBootstrap(
                _backend=TemporaryAttemptEvidenceBackend(),
            ).bootstrap_request(
                self.request_json, self.identity)
        self.assertTrue(Path(self.paths.root).is_symlink())

    def test_existing_status_or_log_rejects_bootstrap(self):
        for filename in ("status.json", "child.log"):
            with self.subTest(filename=filename):
                current = self.request_json
                current_id = uuid.uuid4().hex
                paths = attempt_evidence_paths(current_id)
                identity = AttemptRequestIdentity(
                    attempt_id=current_id,
                    job_id=self.identity.job_id,
                    launch_intent_id=self.identity.launch_intent_id,
                    attempt_ownership_token=self.identity.attempt_ownership_token,
                    execution_spec_sha256=(
                        self.identity.execution_spec_sha256
                    ),
                )
                payload = json.loads(current)
                payload.update({
                    "attempt_id": current_id,
                    "synthetic_root": paths.root,
                    "status_file": paths.status_file,
                    "log_file": paths.log_file,
                })
                bootstrap = AttemptEvidenceBootstrap(
                    _backend=TemporaryAttemptEvidenceBackend(
                        preload=filename))
                with self.assertRaises(AttemptEvidenceError):
                    bootstrap.bootstrap_request(
                        json.dumps(payload), identity)
                self.assertFalse(
                    Path(paths.request_file).exists())

    def test_request_identity_mismatch_rejects_before_claim(self):
        for key, value in (
            ("job_id", "other-job"),
            ("attempt_ownership_token", "d" * 32),
        ):
            with self.subTest(key=key):
                backend = TemporaryAttemptEvidenceBackend()
                changed = dict(self.payload)
                changed[key] = value
                with self.assertRaises(AttemptEvidenceError):
                    AttemptEvidenceBootstrap(
                        _backend=backend,
                    ).bootstrap_request(
                        json.dumps(changed), self.identity)
                self.assertEqual(backend.counter, 0)
                self.assertFalse(Path(self.paths.root).exists())

    def test_request_schema_or_operation_mismatch_rejects(self):
        for key, value in (
            ("schema_version", 1),
            ("operation", "arbitrary"),
        ):
            with self.subTest(key=key):
                backend = TemporaryAttemptEvidenceBackend()
                changed = dict(self.payload)
                changed[key] = value
                with self.assertRaises(AttemptEvidenceError):
                    AttemptEvidenceBootstrap(
                        _backend=backend,
                    ).bootstrap_request(
                        json.dumps(changed), self.identity)
                self.assertEqual(backend.counter, 0)

    def test_partial_request_write_failure_preserves_evidence(self):
        backend = TemporaryAttemptEvidenceBackend(
            fail_request_write=True)
        with self.assertRaises(AttemptEvidenceError):
            AttemptEvidenceBootstrap(
                _backend=backend,
            ).bootstrap_request(
                self.request_json, self.identity)
        self.assertTrue(Path(self.paths.root).is_dir())
        self.assertTrue(Path(self.paths.request_file).is_file())

    def test_unexpected_entry_prevents_request_creation(self):
        backend = TemporaryAttemptEvidenceBackend(
            unexpected_entry=True)
        with self.assertRaises(AttemptEvidenceError):
            AttemptEvidenceBootstrap(
                _backend=backend,
            ).bootstrap_request(
                self.request_json, self.identity)
        self.assertFalse(Path(self.paths.request_file).exists())
        self.assertTrue(
            Path(
                self.paths.root,
                "unexpected.txt",
            ).exists()
        )

    def test_directory_binding_replacement_rejected(self):
        backend = TemporaryAttemptEvidenceBackend(
            binding_changed=True)
        with self.assertRaises(AttemptEvidenceError):
            AttemptEvidenceBootstrap(
                _backend=backend,
            ).bootstrap_request(
                self.request_json, self.identity)
        self.assertTrue(
            Path(self.paths.request_file).exists())

    def test_permission_or_owner_mismatch_fails_closed(self):
        for field in ("permission_mismatch", "owner_mismatch"):
            with self.subTest(field=field):
                attempt_id = uuid.uuid4().hex
                paths = attempt_evidence_paths(attempt_id)
                identity = AttemptRequestIdentity(
                    attempt_id=attempt_id,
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
                )
                payload = {
                    **self.payload,
                    "attempt_id": attempt_id,
                    "synthetic_root": paths.root,
                    "status_file": paths.status_file,
                    "log_file": paths.log_file,
                }
                backend = TemporaryAttemptEvidenceBackend(
                    **{field: True})
                with self.assertRaises(AttemptEvidenceError):
                    AttemptEvidenceBootstrap(
                        _backend=backend,
                    ).bootstrap_request(
                        json.dumps(payload), identity)
                self.assertFalse(
                    Path(paths.request_file).exists())

    def test_request_permission_or_owner_mismatch_fails_closed(self):
        for field in (
            "request_permission_mismatch",
            "request_owner_mismatch",
        ):
            with self.subTest(field=field):
                attempt_id = uuid.uuid4().hex
                paths = attempt_evidence_paths(attempt_id)
                identity = AttemptRequestIdentity(
                    attempt_id=attempt_id,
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
                )
                payload = {
                    **self.payload,
                    "attempt_id": attempt_id,
                    "synthetic_root": paths.root,
                    "status_file": paths.status_file,
                    "log_file": paths.log_file,
                }
                backend = TemporaryAttemptEvidenceBackend(
                    **{field: True})
                with self.assertRaises(AttemptEvidenceError):
                    AttemptEvidenceBootstrap(
                        _backend=backend,
                    ).bootstrap_request(
                        json.dumps(payload), identity)
                self.assertTrue(
                    Path(paths.request_file).exists())

    def test_status_acquisition_is_exclusive(self):
        backend = TemporaryAttemptEvidenceBackend()
        bootstrap = AttemptEvidenceBootstrap(
            _backend=backend)
        result = bootstrap.bootstrap_request(
            self.request_json, self.identity)
        session = result.ownership_session
        self.assertEqual(session.state, "active")
        self.assertEqual(
            session.consume_request()["attempt_id"],
            self.attempt_id,
        )
        original = Path(
            self.paths.status_file).read_bytes()
        session.publish_status(
            self.status_payload(session, 1))
        self.assertEqual(
            json.loads(original)["generation"], 0)
        updated = json.loads(
            Path(self.paths.status_file).read_text(
                encoding="utf-8"))
        self.assertEqual(updated["generation"], 1)
        acknowledgement = session.acknowledgement()
        self.assertEqual(
            acknowledgement.attempt_id,
            self.attempt_id,
        )
        self.assertEqual(
            acknowledgement.request_inode,
            session.request_claim.inode,
        )
        session.complete()

    def test_request_path_replacement_cannot_redirect_session_read(self):
        backend = TemporaryAttemptEvidenceBackend()
        session = (
            AttemptEvidenceBootstrap(
                _backend=backend
            ).bootstrap_request(
                self.request_json, self.identity
            ).ownership_session
        )
        Path(self.paths.request_file).write_text(
            json.dumps({
                **self.payload,
                "job_id": "replacement",
            }),
            encoding="utf-8",
        )
        with self.assertRaises(AttemptEvidenceError):
            session.consume_request()
        self.assertEqual(session.state, "ambiguous")

    def test_ownership_session_close_is_idempotent_after_completion(self):
        backend = TemporaryAttemptEvidenceBackend()
        session = (
            AttemptEvidenceBootstrap(
                _backend=backend
            ).bootstrap_request(
                self.request_json, self.identity
            ).ownership_session
        )
        session.consume_request()
        session.publish_status(
            self.status_payload(session, 1))
        session.complete()
        closed = backend.closed
        session.complete()
        self.assertEqual(backend.closed, closed)
        self.assertEqual(session.state, "closed")

    def test_request_cannot_be_consumed_twice_or_replaced(self):
        backend = TemporaryAttemptEvidenceBackend()
        session = (
            AttemptEvidenceBootstrap(
                _backend=backend
            ).bootstrap_request(
                self.request_json, self.identity
            ).ownership_session
        )
        session.consume_request()
        with self.assertRaises(AttemptEvidenceError):
            session.consume_request()

    def test_status_identity_mismatch_loses_ownership(self):
        session = (
            AttemptEvidenceBootstrap(
                _backend=TemporaryAttemptEvidenceBackend()
            ).bootstrap_request(
                self.request_json, self.identity
            ).ownership_session
        )
        session.consume_request()
        status = self.status_payload(session)
        status["attempt_ownership_token"] = "d" * 32
        with self.assertRaises(AttemptEvidenceError):
            session.publish_status(status)
        self.assertEqual(session.state, "ownership_lost")

    @unittest.skipUnless(
        os.name == "posix"
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW"),
        "Linux descriptor-relative guarantees are unavailable",
    )
    def test_posix_bootstrap_enforces_real_modes(self):
        result = AttemptEvidenceBootstrap(
        ).bootstrap_request(
            self.request_json, self.identity)
        self.assertEqual(result.platform, "posix")
        session = result.ownership_session
        session.consume_request()
        session.publish_status(
            self.status_payload(session, 1))
        session.complete()


if __name__ == "__main__":
    unittest.main()
