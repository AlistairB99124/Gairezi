import hashlib
import json
from pathlib import PurePosixPath
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch
import uuid

from Aster.prepared_diagnostic_wsl_client import (
    DEFAULT_SUPERVISOR_SCRIPT,
    DEFAULT_WSL_DISTRIBUTION,
    PreparedDiagnosticWslClient,
    WslClientError,
    WslSupervisorConfiguration,
    WslSupervisorRequest,
    build_wsl_launch_specification,
    parse_supervisor_event,
    parse_supervisor_status,
)


class PreparedDiagnosticWslClientTests(unittest.TestCase):
    def setUp(self):
        self.request = WslSupervisorRequest(
            schema_version=1,
            job_id="synthetic-job",
            launch_intent_id=str(uuid.uuid4()),
            execution_spec_sha256="a" * 64,
            ownership_token="b" * 32,
            operation="builtin_heartbeat",
            status_file=(
                "/tmp/lamb-task48a-test/status.json"),
            log_file=(
                "/tmp/lamb-task48a-test/child.log"),
            requested_at=1.0,
            synthetic_root="/tmp/lamb-task48a-test",
        )
        self.configuration = WslSupervisorConfiguration()
        self.supervisor = {
            "pid": 1001,
            "linux_boot_id": str(uuid.uuid4()),
            "process_starttime": "12345",
            "process_group_id": 1000,
            "session_id": 1000,
            "executable": {
                "path": "/usr/bin/python3.11",
                "sha256": "c" * 64,
                "verification": "observed_complete",
            },
            "verification": "observed_complete",
            "supervisor_record_token": self.request.ownership_token,
        }
        self.child = {
            "pid": 1002,
            "linux_boot_id": self.supervisor["linux_boot_id"],
            "process_starttime": "12360",
            "process_group_id": 1002,
            "session_id": 1002,
            "executable": {
                "path": "/usr/bin/python3.11",
                "sha256": "c" * 64,
                "verification": "observed_complete",
            },
            "verification": "observed_complete",
        }

    def event(
        self,
        name,
        generation,
        *,
        supervisor=None,
        child=None,
    ):
        return json.dumps({
            "schema_version": 1,
            "job_id": self.request.job_id,
            "launch_intent_id": self.request.launch_intent_id,
            "ownership_token": self.request.ownership_token,
            "event": name,
            "generation": generation,
            "timestamp": float(generation),
            "supervisor_identity": supervisor,
            "child_identity": child,
            "detail": {},
        })

    def status(self, generation, state, event, *, child=None):
        return {
            "schema_version": 1,
            "job_id": self.request.job_id,
            "launch_intent_id": self.request.launch_intent_id,
            "ownership_token": self.request.ownership_token,
            "generation": generation,
            "observed_at": float(generation),
            "lifecycle_state": state,
            "last_event": event,
            "supervisor_identity": self.supervisor,
            "child_identity": child,
            "exit_status": 0 if state == "exited" else None,
            "exit_signal": None,
            "detail": {},
        }

    def test_valid_fixed_heartbeat_request_builds_argument_list(self):
        launch = build_wsl_launch_specification(
            self.request, self.configuration)
        self.assertFalse(launch.executable)
        self.assertFalse(launch.shell)
        self.assertEqual(launch.distribution, DEFAULT_WSL_DISTRIBUTION)
        self.assertEqual(
            launch.arguments[:3],
            ("wsl.exe", "-d", DEFAULT_WSL_DISTRIBUTION),
        )
        self.assertIn(
            DEFAULT_SUPERVISOR_SCRIPT,
            launch.arguments,
        )
        self.assertNotIn("/bin/sh", launch.arguments)
        request = json.loads(launch.request_file_json)
        self.assertEqual(request["operation"], "builtin_heartbeat")
        self.assertEqual(
            launch.request_sha256,
            hashlib.sha256(
            launch.request_file_json.encode("utf-8")
            ).hexdigest(),
        )
        self.assertEqual(
            launch.request_file,
            "/tmp/lamb-task48a-test/request.json",
        )
        self.assertIn(launch.request_file, launch.arguments)

    def test_arbitrary_operation_and_request_fields_are_rejected(self):
        with self.assertRaises(WslClientError):
            replace(
                self.request,
                operation="run_arbitrary",
            ).validate()
        invalid = self.request.to_dict()
        invalid["command"] = "/bin/sh"
        with self.assertRaises(TypeError):
            WslSupervisorRequest(**invalid)

    def test_distribution_and_supervisor_paths_are_strict(self):
        invalid_configs = (
            replace(self.configuration, distribution="Debian 12"),
            replace(
                self.configuration,
                python_executable="/usr/bin/python3 --flag",
            ),
            replace(
                self.configuration,
                supervisor_script=(
                    "/mnt/c/tmp/other_supervisor.py"),
            ),
        )
        for index, configuration in enumerate(invalid_configs):
            with self.subTest(index=index):
                with self.assertRaises(WslClientError):
                    build_wsl_launch_specification(
                        self.request, configuration)

    def test_relative_and_escaping_request_paths_are_rejected(self):
        invalid_requests = (
            replace(
                self.request,
                status_file="tmp/status.json",
            ),
            replace(
                self.request,
                log_file="/tmp/outside/child.log",
            ),
            replace(
                self.request,
                status_file=(
                    "/tmp/lamb-task48a-test/../status.json"),
            ),
        )
        for index, request in enumerate(invalid_requests):
            with self.subTest(index=index):
                with self.assertRaises(WslClientError):
                    request.validate()

    def test_parse_event_accepts_valid_ndjson_and_rejects_malformed(self):
        line = self.event(
            "child_created",
            4,
            supervisor=self.supervisor,
            child=self.child,
        )
        event = parse_supervisor_event(
            line, request=self.request)
        self.assertEqual(event.event, "child_created")
        self.assertEqual(event.generation, 4)
        with self.assertRaises(WslClientError):
            parse_supervisor_event("{bad", request=self.request)
        with_extra = json.loads(line)
        with_extra["command"] = "anything"
        with self.assertRaises(WslClientError):
            parse_supervisor_event(
                json.dumps(with_extra), request=self.request)

    def test_event_rejects_wrong_job_token_and_invalid_identity(self):
        wrong_job = json.loads(self.event(
            "child_created",
            4,
            supervisor=self.supervisor,
            child=self.child,
        ))
        wrong_job["job_id"] = "foreign"
        with self.assertRaises(WslClientError):
            parse_supervisor_event(
                json.dumps(wrong_job), request=self.request)
        invalid_identity = json.loads(self.event(
            "child_created",
            4,
            supervisor=self.supervisor,
            child=self.child,
        ))
        invalid_identity["child_identity"]["pid"] = "not-a-pid"
        with self.assertRaises(WslClientError):
            parse_supervisor_event(
                json.dumps(invalid_identity),
                request=self.request,
            )

    def test_status_parser_validates_fields_and_exit_types(self):
        status = self.status(
            4, "child_created", "child_created",
            child=self.child)
        parsed = parse_supervisor_status(
            status, request=self.request)
        self.assertEqual(parsed.lifecycle_state, "child_created")
        invalid = dict(status)
        invalid["exit_status"] = "0"
        with self.assertRaises(WslClientError):
            parse_supervisor_status(
                invalid, request=self.request)

    def test_observer_enforces_monotonic_generations_and_set_once_identity(self):
        client = PreparedDiagnosticWslClient(
            self.configuration)
        observer = client.create_observer(
            self.request, self.request.execution_spec_sha256)
        observer.mark_launch_requested()
        observer.accept_event(self.event(
            "supervisor_record_created",
            1,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "launch_acknowledged",
            2,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "child_starting",
            3,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "child_created",
            4,
            supervisor=self.supervisor,
            child=self.child,
        ))
        with self.assertRaises(WslClientError):
            observer.accept_event(self.event(
                "heartbeat",
                4,
                supervisor=self.supervisor,
                child=self.child,
            ))
        changed = dict(self.child)
        changed["pid"] = 1003
        changed["process_starttime"] = "different"
        with self.assertRaises(WslClientError):
            observer.accept_event(self.event(
                "heartbeat",
                5,
                supervisor=self.supervisor,
                child=changed,
            ))

    def test_event_then_status_conflict_rejected(self):
        client = PreparedDiagnosticWslClient(
            self.configuration)
        observer = client.create_observer(
            self.request, self.request.execution_spec_sha256)
        observer.mark_launch_requested()
        observer.accept_event(self.event(
            "supervisor_record_created",
            1,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "launch_acknowledged",
            2,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "child_starting",
            3,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "child_created",
            4,
            supervisor=self.supervisor,
            child=self.child,
        ))
        status = self.status(
            5,
            "child_created",
            "heartbeat",
            child={**self.child, "pid": 9999},
        )
        with self.assertRaises(WslClientError):
            observer.accept_status(status)

    def test_observer_handles_missing_ack_identity_and_interrupted_stream(self):
        client = PreparedDiagnosticWslClient(
            self.configuration)
        observer = client.create_observer(
            self.request, self.request.execution_spec_sha256)
        observer.mark_launch_requested()
        with self.assertRaises(WslClientError):
            observer.accept_event(self.event(
                "child_created",
                1,
                supervisor=self.supervisor,
                child=self.child,
            ))
        state = observer.accept_stream_end(
            windows_exit_code=0)
        self.assertEqual(state, "ambiguous")

    def test_windows_pid_is_separate_from_linux_observed_pids(self):
        windows = {
            "pid": 9000,
            "start_identity": "windows-start-1",
            "boot_identity": "windows-boot-1",
            "exit_code": None,
        }
        client = PreparedDiagnosticWslClient(
            self.configuration)
        observer = client.create_observer(
            self.request,
            self.request.execution_spec_sha256,
            windows_process_identity=windows,
        )
        observer.mark_launch_requested()
        observer.accept_event(self.event(
            "supervisor_record_created",
            1,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "launch_acknowledged",
            2,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "child_starting",
            3,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "child_created",
            4,
            supervisor=self.supervisor,
            child=self.child,
        ))
        evidence = observer.evidence()
        self.assertEqual(
            evidence.windows_process_identity["pid"], 9000)
        self.assertNotEqual(
            evidence.windows_process_identity["pid"],
            evidence.supervisor_identity["pid"],
        )
        self.assertNotEqual(
            evidence.windows_process_identity["pid"],
            evidence.child_identity["pid"],
        )

    def test_evidence_hash_changes_with_accepted_observation(self):
        client = PreparedDiagnosticWslClient(
            self.configuration)
        observer = client.create_observer(
            self.request, self.request.execution_spec_sha256)
        observer.mark_launch_requested()
        initial = observer.evidence()
        observer.accept_event(self.event(
            "supervisor_record_created",
            1,
            supervisor=self.supervisor,
        ))
        changed = observer.evidence()
        self.assertNotEqual(
            initial.integrity_sha256,
            changed.integrity_sha256,
        )
        self.assertEqual(
            changed.observation_state,
            "supervisor_identity_observed",
        )

    def test_construction_and_validation_never_invoke_process_factory(self):
        factory = Mock()
        client = PreparedDiagnosticWslClient(
            self.configuration,
            process_factory=factory,
        )
        client.build_launch(self.request)
        contract = client.process_contract(self.request)
        factory.assert_not_called()
        self.assertFalse(contract["factory_invoked"])

    def test_missing_acknowledgement_is_ambiguous_not_identity(self):
        client = PreparedDiagnosticWslClient(
            self.configuration)
        observer = client.create_observer(
            self.request, self.request.execution_spec_sha256)
        observer.mark_launch_requested()
        state = observer.accept_stream_end(windows_exit_code=0)
        self.assertEqual(state, "ambiguous")
        self.assertIsNone(observer.supervisor_identity)
        self.assertIsNone(observer.child_identity)

    def test_ack_without_subsequent_child_identity_is_ambiguous(self):
        client = PreparedDiagnosticWslClient(
            self.configuration)
        observer = client.create_observer(
            self.request, self.request.execution_spec_sha256)
        observer.mark_launch_requested()
        observer.accept_event(self.event(
            "supervisor_record_created",
            1,
            supervisor=self.supervisor,
        ))
        observer.accept_event(self.event(
            "launch_acknowledged",
            2,
            supervisor=self.supervisor,
        ))
        state = observer.accept_stream_end(windows_exit_code=0)
        self.assertEqual(state, "ambiguous")
        self.assertIsNotNone(observer.supervisor_identity)
        self.assertIsNone(observer.child_identity)

    def test_matching_status_for_accepted_event_is_not_a_regression(self):
        client = PreparedDiagnosticWslClient(
            self.configuration)
        observer = client.create_observer(
            self.request, self.request.execution_spec_sha256)
        observer.mark_launch_requested()
        observer.accept_event(self.event(
            "supervisor_record_created",
            1,
            supervisor=self.supervisor,
        ))
        status = self.status(
            1,
            "supervisor_record_created",
            "supervisor_record_created",
        )
        parsed = observer.accept_status(status)
        self.assertEqual(parsed.generation, 1)
        self.assertEqual(
            observer.state, "supervisor_identity_observed")

    def test_valid_status_without_event_history_is_structural_only(self):
        client = PreparedDiagnosticWslClient(
            self.configuration)
        observer = client.create_observer(
            self.request, self.request.execution_spec_sha256)
        observer.mark_launch_requested()
        status = self.status(
            8, "exited", "exited", child=self.child)
        observer.accept_status(status)
        self.assertEqual(observer.state, "exited")
        evidence = observer.evidence()
        self.assertIsNotNone(evidence.final_status)

    def test_request_hash_and_specification_validation(self):
        client = PreparedDiagnosticWslClient(
            self.configuration)
        with self.assertRaises(WslClientError):
            client.create_observer(
                self.request, "bad-hash")
        with self.assertRaises(WslClientError):
            client.create_observer(
                self.request, "d" * 64)


if __name__ == "__main__":
    unittest.main()
