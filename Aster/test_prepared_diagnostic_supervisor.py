import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

from Aster.prepared_diagnostic_supervisor import (
    OPERATION_HEARTBEAT,
    PreparedDiagnosticSupervisor,
    SupervisorError,
    parse_request,
)


class PreparedDiagnosticSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.payload = {
            "schema_version": 1,
            "job_id": "synthetic-job",
            "launch_intent_id": str(uuid.uuid4()),
            "execution_spec_sha256": "a" * 64,
            "ownership_token": "b" * 32,
            "operation": OPERATION_HEARTBEAT,
            "status_file": str(self.root / "status.json"),
            "log_file": str(self.root / "child.log"),
            "requested_at": 1.0,
            "synthetic_root": str(self.root),
            "child_heartbeat_count": 2,
            "child_heartbeat_interval_s": 0.01,
        }
        self.request = parse_request(self.payload, self.root)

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
            self.request, identity_observer=self.observe_identity)

    def test_valid_request_is_accepted_and_unknown_command_rejected(self):
        self.assertEqual(self.request.operation, OPERATION_HEARTBEAT)
        invalid = dict(self.payload)
        invalid["operation"] = "arbitrary_command"
        with self.assertRaises(SupervisorError):
            parse_request(invalid, self.root)
        with_command = {**self.payload, "command": "/bin/sh"}
        with self.assertRaises(SupervisorError):
            parse_request(with_command, self.root)

    def test_request_rejects_path_escape_bad_hash_token_and_uuid(self):
        variants = (
            {**self.payload, "launch_intent_id": "not-a-uuid"},
            {**self.payload, "execution_spec_sha256": "bad"},
            {**self.payload, "ownership_token": "bad"},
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
                    parse_request(invalid, self.root)

    def test_symlink_escape_is_rejected_without_real_symlink(self):
        status = Path(self.payload["status_file"])
        with patch.object(
            Path,
            "is_symlink",
            autospec=True,
            side_effect=lambda candidate: candidate == status,
        ):
            with self.assertRaises(SupervisorError):
                parse_request(self.payload, self.root)

    def test_constructor_does_not_create_record_or_child(self):
        supervisor = self.supervisor()
        self.assertFalse(self.request.status_file.exists())
        self.assertIsNone(supervisor.child)
        self.assertFalse(self.request.log_file.exists())

    def test_existing_record_is_not_overwritten(self):
        self.request.status_file.write_text(
            '{"existing": true}\n', encoding="utf-8")
        original = self.request.status_file.read_bytes()
        supervisor = self.supervisor()
        with self.assertRaises(SupervisorError):
            supervisor.run()
        self.assertEqual(
            self.request.status_file.read_bytes(), original)

    def test_success_records_observed_supervisor_and_child_identity(self):
        supervisor = self.supervisor()
        stdout = io.StringIO(        )
        stderr = io.StringIO()
        with (
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            final = supervisor.run()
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
            event["schema_version"] == 1 for event in events))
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
            for line in log_lines
        ))

    def test_status_publish_failure_prevents_success_event(self):
        supervisor = self.supervisor()
        stdout = io.StringIO()
        with (
            patch("sys.stdout", stdout),
            patch(
                "Aster.prepared_diagnostic_supervisor."
                "_atomic_json",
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


if __name__ == "__main__":
    unittest.main()
