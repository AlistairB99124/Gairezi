import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch
import uuid

from Aster.prepared_diagnostic_supervisor import (
    OPERATION_HEARTBEAT,
    _emit_ownership_acknowledgement,
    _append_log,
    SUPERVISOR_SCHEMA_VERSION,
    PreparedDiagnosticSupervisor,
    SupervisorError,
    main,
    parse_request,
    prepare_owned_supervisor,
)
from Aster.prepared_diagnostic_evidence import (
    AttemptEvidenceBootstrap,
    AttemptEvidenceError,
    AttemptRequestIdentity,
    attempt_evidence_paths,
)
from Aster.test_prepared_diagnostic_evidence import (
    TemporaryAttemptEvidenceBackend,
)


class PreparedDiagnosticSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.evidence_root = Path(self.temporary.name).resolve()
        evidence_root = patch(
            "Aster.prepared_diagnostic_evidence."
            "ATTEMPT_EVIDENCE_ROOT",
            str(self.evidence_root),
        )
        evidence_root.start()
        self.addCleanup(evidence_root.stop)
        self.attempt_id = "c" * 32
        paths = attempt_evidence_paths(self.attempt_id)
        self.root = Path(paths.root)
        self.payload = {
            "schema_version": SUPERVISOR_SCHEMA_VERSION,
            "attempt_id": self.attempt_id,
            "job_id": "synthetic-job",
            "launch_intent_id": str(uuid.uuid4()),
            "execution_spec_sha256": "a" * 64,
            "attempt_ownership_token": "b" * 32,
            "operation": OPERATION_HEARTBEAT,
            "status_file": paths.status_file,
            "log_file": paths.log_file,
            "requested_at": 1.0,
            "synthetic_root": paths.root,
            "child_heartbeat_count": 2,
            "child_heartbeat_interval_s": 0.01,
        }
        self.request = self.parse_payload(self.payload)
        identity = AttemptRequestIdentity(
            attempt_id=self.attempt_id,
            job_id=self.payload["job_id"],
            launch_intent_id=self.payload[
                "launch_intent_id"],
            attempt_ownership_token=self.payload[
                "attempt_ownership_token"],
            execution_spec_sha256=self.payload[
                "execution_spec_sha256"],
        )
        self.bootstrap = AttemptEvidenceBootstrap(
            _backend=TemporaryAttemptEvidenceBackend())
        self.bootstrap_result = (
            self.bootstrap.bootstrap_request(
                json.dumps(self.payload), identity)
        )
        self.ownership_session = (
            self.bootstrap_result.ownership_session
        )

    def parse_payload(self, payload):
        return parse_request(
            payload,
            self.root,
        )

    def payload_for_attempt(self, attempt_id):
        paths = attempt_evidence_paths(attempt_id)
        return {
            **self.payload,
            "attempt_id": attempt_id,
            "launch_intent_id": str(uuid.uuid4()),
            "synthetic_root": paths.root,
            "status_file": paths.status_file,
            "log_file": paths.log_file,
        }

    def observe_identity(self, pid: int) -> dict:
        return {
            "pid": pid,
            "linux_boot_id": "synthetic-linux-boot",
            "process_starttime": str(1_000_000 + pid),
            "process_group_id": pid,
            "session_id": pid,
            "executable": {
                "path": str(Path(__file__).resolve()),
                "sha256": hashlib.sha256(
                    Path(__file__).read_bytes()).hexdigest(),
                "verification": "observed_complete",
            },
            "verification": "observed_complete",
        }

    def supervisor(self):
        return PreparedDiagnosticSupervisor(
            self.ownership_session,
            identity_observer=self.observe_identity,
        )

    def test_valid_request_is_accepted_and_unknown_command_rejected(self):
        self.assertEqual(self.request.operation, OPERATION_HEARTBEAT)
        invalid = dict(self.payload)
        invalid["operation"] = "arbitrary_command"
        with self.assertRaises(SupervisorError):
            self.parse_payload(invalid)
        with_command = {**self.payload, "command": "/bin/sh"}
        with self.assertRaises(SupervisorError):
            self.parse_payload(with_command)

    def test_request_rejects_path_escape_bad_hash_token_and_uuid(self):
        variants = (
            {**self.payload, "attempt_id": "not-an-attempt"},
            {
                **self.payload,
                "attempt_id": self.payload["attempt_ownership_token"],
            },
            {**self.payload, "launch_intent_id": "not-a-uuid"},
            {**self.payload, "execution_spec_sha256": "bad"},
            {**self.payload, "attempt_ownership_token": "bad"},
            {
                **self.payload,
                "status_file": str(
                    self.root.parent / "outside-status.json"),
            },
            {
                **self.payload,
                "synthetic_root": str(self.root.parent),
            },
        )
        for index, invalid in enumerate(variants):
            with self.subTest(index=index):
                with self.assertRaises(SupervisorError):
                    self.parse_payload(invalid)
        missing_attempt = dict(self.payload)
        missing_attempt.pop("attempt_id")
        with self.assertRaises(SupervisorError):
            self.parse_payload(missing_attempt)

    def test_request_rejects_paths_from_different_attempt(self):
        other = attempt_evidence_paths("d" * 32)
        invalid = {
            **self.payload,
            "status_file": other.status_file,
            "log_file": other.log_file,
        }
        with self.assertRaises(SupervisorError):
            self.parse_payload(invalid)

    def test_symlink_escape_is_rejected_without_real_symlink(self):
        status = Path(self.payload["status_file"])
        with patch.object(
            Path,
            "is_symlink",
            autospec=True,
            side_effect=lambda candidate: candidate == status,
        ):
            with self.assertRaises(SupervisorError):
                self.parse_payload(self.payload)

    def test_constructor_does_not_create_record_or_child(self):
        supervisor = self.supervisor()
        self.assertEqual(
            json.loads(
                self.request.status_file.read_text(
                    encoding="utf-8"))["generation"],
            0,
        )
        self.assertIsNone(supervisor.child)
        self.assertFalse(self.request.log_file.exists())

    def test_entrypoint_bootstraps_and_passes_exact_session(self):
        payload = self.payload_for_attempt("d" * 32)
        backend = TemporaryAttemptEvidenceBackend()
        constructed = object()
        supervisor_factory = Mock(return_value=constructed)
        preparation = prepare_owned_supervisor(
            payload,
            bootstrap_factory=lambda: AttemptEvidenceBootstrap(
                _backend=backend),
            supervisor_factory=supervisor_factory,
        )
        self.assertIs(preparation.supervisor, constructed)
        self.assertEqual(
            preparation.ownership_session.identity.attempt_id,
            payload["attempt_id"],
        )
        self.assertEqual(
            supervisor_factory.call_args.args[0],
            preparation.ownership_session,
        )
        self.assertTrue(
            Path(
                preparation.ownership_session.paths.request_file
            ).is_file()
        )
        self.assertEqual(
            preparation.ownership_session.state,
            "active",
        )
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            _emit_ownership_acknowledgement(
                preparation.acknowledgement)
        emitted = json.loads(stdout.getvalue())
        self.assertEqual(
            emitted["event"], "ownership_established")
        self.assertEqual(emitted["generation"], 0)
        self.assertEqual(
            emitted["ownership_session_id"],
            preparation.ownership_session.ownership_session_id,
        )

    def test_entrypoint_rejects_invalid_request_before_bootstrap(self):
        bootstrap_factory = Mock()
        supervisor_factory = Mock()
        invalid = {
            **self.payload_for_attempt("d" * 32),
            "command": "/bin/sh",
        }
        with self.assertRaises(SupervisorError):
            prepare_owned_supervisor(
                invalid,
                bootstrap_factory=bootstrap_factory,
                supervisor_factory=supervisor_factory,
            )
        bootstrap_factory.assert_not_called()
        supervisor_factory.assert_not_called()

    def test_entrypoint_rejects_invalid_acknowledgement(self):
        payload = self.payload_for_attempt("d" * 32)
        backend = TemporaryAttemptEvidenceBackend()
        result = AttemptEvidenceBootstrap(
            _backend=backend,
        ).bootstrap_request(
            json.dumps(payload),
            AttemptRequestIdentity(
                attempt_id=payload["attempt_id"],
                job_id=payload["job_id"],
                launch_intent_id=payload[
                    "launch_intent_id"],
                attempt_ownership_token=payload[
                    "attempt_ownership_token"],
                execution_spec_sha256=payload[
                    "execution_spec_sha256"],
            ),
        )
        invalid_ack = replace(
            result.ownership_session.acknowledgement(),
            attempt_id="e" * 32,
        )
        with patch.object(
            result.ownership_session,
            "acknowledgement",
            return_value=invalid_ack,
        ):
            bootstrap = Mock()
            bootstrap.return_value.bootstrap_request.return_value = (
                result
            )
            bootstrap_factory = Mock(
                return_value=bootstrap.return_value)
            supervisor_factory = Mock()
            with self.assertRaises(SupervisorError):
                prepare_owned_supervisor(
                    payload,
                    bootstrap_factory=bootstrap_factory,
                    supervisor_factory=supervisor_factory,
                )
        supervisor_factory.assert_not_called()

    def test_entrypoint_rejects_existing_attempt_before_supervisor(self):
        payload = self.payload_for_attempt("d" * 32)
        backend = TemporaryAttemptEvidenceBackend()
        supervisor_factory = Mock(return_value=object())
        prepare_owned_supervisor(
            payload,
            bootstrap_factory=lambda: AttemptEvidenceBootstrap(
                _backend=backend),
            supervisor_factory=supervisor_factory,
        )
        second_factory = Mock(return_value=object())
        with self.assertRaises(AttemptEvidenceError):
            prepare_owned_supervisor(
                payload,
                bootstrap_factory=lambda: AttemptEvidenceBootstrap(
                    _backend=TemporaryAttemptEvidenceBackend()),
                supervisor_factory=second_factory,
            )
        second_factory.assert_not_called()

    def test_second_supervisor_cannot_consume_same_session(self):
        first = self.supervisor()
        with self.assertRaises(AttemptEvidenceError):
            self.supervisor()
        self.assertIsNotNone(first)

    def test_existing_attempt_log_is_not_reused(self):
        self.request.log_file.write_text(
            '{"stale": true}\n', encoding="utf-8")
        original = self.request.log_file.read_bytes()
        with self.assertRaises(SupervisorError):
            self.supervisor().run()
        self.assertEqual(
            self.request.log_file.read_bytes(), original)

    def test_request_attempt_binds_status_event_and_child_log(self):
        supervisor = self.supervisor()
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            supervisor._create_supervisor_record()
        event = json.loads(stdout.getvalue())
        status = json.loads(
            self.request.status_file.read_text(
                encoding="utf-8"))
        self.assertEqual(event["attempt_id"], self.attempt_id)
        self.assertEqual(status["attempt_id"], self.attempt_id)
        _append_log(
            self.ownership_session,
            '{"heartbeat": 0, "pid": 1234}\n',
        )
        log = json.loads(
            self.request.log_file.read_text(
                encoding="utf-8"))
        self.assertEqual(log["attempt_id"], self.attempt_id)

    def test_success_records_observed_supervisor_and_child_identity(self):
        supervisor = self.supervisor()
        stdout = io.StringIO(        )
        stderr = io.StringIO()
        with (
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            final = supervisor.run()
            self.assertEqual(
                final["attempt_id"], self.attempt_id)
        self.assertEqual(final["lifecycle_state"], "exited")
        self.assertEqual(final["exit_status"], 0)
        self.assertIsNotNone(final["supervisor_identity"])
        self.assertIsNotNone(final["child_identity"])
        supervisor_identity = final["supervisor_identity"]
        self.assertGreater(supervisor_identity["pid"], 0)
        self.assertTrue(supervisor_identity["linux_boot_id"])
        self.assertTrue(supervisor_identity["process_starttime"])
        self.assertEqual(
            supervisor_identity["verification"],
            "observed_complete",
        )
        child_identity = final["child_identity"]
        self.assertGreater(child_identity["pid"], 0)
        self.assertEqual(
            child_identity["process_group_id"],
            child_identity["pid"],
        )
        self.assertEqual(
            child_identity["session_id"],
            child_identity["pid"],
        )
        self.assertTrue(child_identity["process_starttime"])
        events = [
            json.loads(line)
            for line in stdout.getvalue().splitlines()
            if line
        ]
        self.assertTrue(all(
            event["schema_version"] == SUPERVISOR_SCHEMA_VERSION
            for event in events))
        self.assertTrue(all(
            event["attempt_id"] == self.attempt_id
            for event in events))
        self.assertEqual(
            [event["event"] for event in events[:5]],
            [
                "supervisor_record_created",
                "launch_acknowledged",
                "child_starting",
                "child_created",
                "heartbeat",
            ],
        )
        self.assertEqual(
            [event["generation"] for event in events],
            sorted(event["generation"] for event in events),
        )
        self.assertEqual(
            len({event["generation"] for event in events}),
            len(events),
        )
        self.assertEqual(stderr.getvalue(), "")
        stored = json.loads(
            self.request.status_file.read_text(encoding="utf-8"))
        self.assertEqual(stored, final)
        log_lines = self.request.log_file.read_text(
            encoding="utf-8").splitlines()
        self.assertEqual(len(log_lines), 2)
        self.assertTrue(all(
            json.loads(line)["pid"] == child_identity["pid"]
            and json.loads(line)["attempt_id"] == self.attempt_id
            for line in log_lines
        ))

    def test_status_publish_failure_prevents_success_event(self):
        supervisor = self.supervisor()
        stdout = io.StringIO()
        with (
            patch("sys.stdout", stdout),
            patch.object(
                self.ownership_session,
                "publish_status",
                side_effect=OSError("status disk full"),
            ),
        ):
            with self.assertRaises(SupervisorError):
                supervisor.run()
        self.assertEqual(stdout.getvalue(), "")
        self.assertIsNone(supervisor.child)

    def test_process_starttime_mismatch_is_rejected_as_not_same_process(self):
        supervisor = self.supervisor()
        with (
            patch("sys.stdout", io.StringIO()),
            patch("sys.stderr", io.StringIO()),
        ):
            supervisor._create_supervisor_record()
            supervisor._start_child()
            assert supervisor.child_identity is not None
            supervisor.child_identity = {
                **supervisor.child_identity,
                "process_starttime": "different-starttime",
            }
            self.assertFalse(supervisor._child_still_matches())
            supervisor.close()

    def test_no_descendant_containment_claim_is_emitted(self):
        supervisor = self.supervisor()
        stdout = io.StringIO()
        with (
            patch("sys.stdout", stdout),
            patch("sys.stderr", io.StringIO()),
        ):
            final = supervisor.run()
        serialized = json.dumps(final)
        self.assertNotIn("descendants_terminated", serialized)
        self.assertNotIn("process_tree_complete", serialized)
        self.assertNotIn("termination_confirmed", serialized)

    def test_import_and_construction_have_no_process_side_effect(self):
        with patch(
            "Aster.prepared_diagnostic_supervisor.subprocess.Popen"
        ) as popen:
            supervisor = self.supervisor()
        popen.assert_not_called()
        self.assertIsNone(supervisor.child)

    def test_cli_rejects_launch_without_ownership_session(self):
        with (
            patch("sys.stdout", io.StringIO()),
            patch("sys.stderr", io.StringIO()),
            patch(
                "Aster.prepared_diagnostic_supervisor."
                "subprocess.Popen"
            ) as popen,
        ):
            result = main([
                "--request-file",
                self.payload["status_file"].replace(
                    "status.json", "request.json"),
                "--synthetic-root",
                self.payload["synthetic_root"],
            ])
        self.assertEqual(result, 2)
        popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
