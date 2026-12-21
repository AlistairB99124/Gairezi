import hashlib
import json
from pathlib import PurePosixPath
from types import SimpleNamespace
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch
import uuid

from Aster.prepared_diagnostic_wsl_client import (
    DEFAULT_SUPERVISOR_SCRIPT,
    DEFAULT_WSL_DISTRIBUTION,
    PreparedDiagnosticWslClient,
    WslCancellationUnsupported,
    WslClientError,
    WslPreparedDiagnosticProcess,
    WslSupervisorConfiguration,
    WslSupervisorRequest,
    build_wsl_launch_specification,
    parse_supervisor_event,
    parse_supervisor_status,
)
from Aster.prepared_diagnostic_worker import (
    validate_process_outcome,
)


class FakeRawProcess:
    def __init__(
        self,
        stdout,
        stderr="",
        *,
        exit_code=0,
        windows_identity=None,
        communication_error=None,
    ):
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code
        self.returncode = None
        self.windows_identity = windows_identity
        self.communication_error = communication_error
        self.communicate_calls = 0

    @property
    def pid(self):
        identity = self.windows_identity or {}
        return identity.get("pid", 9000)

    def communicate(self, *, timeout):
        self.communicate_calls += 1
        if self.communication_error is not None:
            raise self.communication_error
        self.returncode = self.exit_code
        return self.stdout, self.stderr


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
        self.windows_identity = {
            "pid": 9000,
            "start_identity": "windows-start-1",
            "boot_identity": "windows-boot-1",
            "executable": r"C:\Windows\System32\wsl.exe",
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

    def complete_events(self):
        specifications = (
            ("supervisor_record_created", self.supervisor, None),
            ("launch_acknowledged", self.supervisor, None),
            ("child_starting", self.supervisor, None),
            ("child_created", self.supervisor, self.child),
            ("heartbeat", self.supervisor, self.child),
            ("child_exited", self.supervisor, self.child),
            ("supervisor_exiting", self.supervisor, self.child),
            ("exited", self.supervisor, self.child),
        )
        return [
            self.event(
                name,
                generation,
                supervisor=supervisor,
                child=child,
            )
            for generation, (name, supervisor, child)
            in enumerate(specifications, start=1)
        ]

    def wrapped_process(
        self,
        *,
        events=None,
        status=None,
        exit_code=0,
        communication_error=None,
        status_reader=None,
    ):
        lines = (
            self.complete_events()
            if events is None
            else events
        )
        raw = FakeRawProcess(
            "\n".join(lines) + "\n",
            exit_code=exit_code,
            windows_identity=self.windows_identity,
            communication_error=communication_error,
        )
        final_status = (
            self.status(
                8, "exited", "exited", child=self.child)
            if status is None
            else status
        )
        reader = (
            status_reader
            if status_reader is not None
            else lambda path: final_status
        )
        factory = Mock(return_value=raw)
        client = PreparedDiagnosticWslClient(
            self.configuration,
            process_factory=factory,
            status_reader=reader,
        )
        process = client.launch(self.request)
        return process, raw, factory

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

    def test_wrapper_preserves_valid_windows_and_linux_identity(self):
        process, raw, factory = self.wrapped_process()
        self.assertIsInstance(
            process, WslPreparedDiagnosticProcess)
        outcome = process.wait()
        self.assertFalse(outcome.ambiguous)
        self.assertEqual(outcome.exit_code, 0)
        self.assertEqual(
            outcome.process_identity.windows,
            self.windows_identity,
        )
        self.assertEqual(
            outcome.process_identity.wsl[
                "supervisor_identity"]["pid"],
            self.supervisor["pid"],
        )
        self.assertEqual(
            outcome.process_identity.wsl[
                "child_identity"]["pid"],
            self.child["pid"],
        )
        self.assertNotEqual(
            outcome.process_identity.windows["pid"],
            outcome.process_identity.wsl[
                "supervisor_identity"]["pid"],
        )
        self.assertTrue(outcome.synthetic)
        self.assertEqual(raw.communicate_calls, 1)
        factory.assert_called_once()

    def test_wrapper_accepts_acknowledgement_through_child_completion(self):
        process, _, _ = self.wrapped_process()
        outcome = process.wait()
        self.assertFalse(outcome.ambiguous)
        self.assertEqual(
            process.observer.last_event, "exited")
        self.assertEqual(
            process.observer.last_generation, 8)

    def test_windows_zero_without_supervisor_status_is_ambiguous(self):
        process, _, _ = self.wrapped_process(
            status_reader=lambda path: None)
        outcome = process.wait()
        self.assertTrue(outcome.ambiguous)
        self.assertFalse(outcome.cancelled)
        self.assertEqual(outcome.exit_code, 0)

    def test_supervisor_exit_without_child_exit_is_ambiguous(self):
        events = self.complete_events()
        del events[5]
        process, _, _ = self.wrapped_process(events=events)
        outcome = process.wait()
        self.assertTrue(outcome.ambiguous)

    def test_missing_supervisor_identity_is_ambiguous(self):
        events = self.complete_events()
        missing = json.loads(events[0])
        missing["supervisor_identity"] = None
        events[0] = json.dumps(missing)
        process, _, _ = self.wrapped_process(events=events)
        self.assertTrue(process.wait().ambiguous)

    def test_missing_child_identity_is_ambiguous(self):
        events = self.complete_events()
        missing = json.loads(events[3])
        missing["child_identity"] = None
        events[3] = json.dumps(missing)
        process, _, _ = self.wrapped_process(events=events)
        self.assertTrue(process.wait().ambiguous)

    def test_wrapper_rejects_job_id_mismatch_as_ambiguous(self):
        events = self.complete_events()
        mismatch = json.loads(events[0])
        mismatch["job_id"] = "foreign-job"
        events[0] = json.dumps(mismatch)
        process, _, _ = self.wrapped_process(events=events)
        self.assertTrue(process.wait().ambiguous)

    def test_wrapper_rejects_launch_intent_mismatch_as_ambiguous(self):
        events = self.complete_events()
        mismatch = json.loads(events[0])
        mismatch["launch_intent_id"] = str(uuid.uuid4())
        events[0] = json.dumps(mismatch)
        process, _, _ = self.wrapped_process(events=events)
        self.assertTrue(process.wait().ambiguous)

    def test_wrapper_rejects_token_mismatch_as_ambiguous(self):
        events = self.complete_events()
        mismatch = json.loads(events[0])
        mismatch["ownership_token"] = "d" * 32
        events[0] = json.dumps(mismatch)
        process, _, _ = self.wrapped_process(events=events)
        self.assertTrue(process.wait().ambiguous)

    def test_wrapper_rejects_duplicate_generation_as_ambiguous(self):
        events = self.complete_events()
        duplicate = json.loads(events[4])
        duplicate["generation"] = 4
        events[4] = json.dumps(duplicate)
        process, _, _ = self.wrapped_process(events=events)
        self.assertTrue(process.wait().ambiguous)

    def test_wrapper_rejects_out_of_order_events_as_ambiguous(self):
        events = self.complete_events()
        heartbeat = json.loads(events[4])
        child_created = json.loads(events[3])
        events[3] = json.dumps(heartbeat)
        events[4] = json.dumps(child_created)
        process, _, _ = self.wrapped_process(events=events)
        self.assertTrue(process.wait().ambiguous)

    def test_wrapper_rejects_malformed_ndjson_as_ambiguous(self):
        events = self.complete_events()
        events[3] = "{not-json"
        process, _, _ = self.wrapped_process(events=events)
        self.assertTrue(process.wait().ambiguous)

    def test_wrapper_rejects_status_event_contradiction_as_ambiguous(self):
        status = self.status(
            8, "exited", "exited", child={
                **self.child,
                "pid": 9999,
                "process_starttime": "99999",
            })
        process, _, _ = self.wrapped_process(status=status)
        self.assertTrue(process.wait().ambiguous)

    def test_wrapper_reports_nonzero_windows_exit_without_success(self):
        process, _, _ = self.wrapped_process(exit_code=7)
        outcome = process.wait()
        self.assertTrue(outcome.ambiguous)
        self.assertEqual(outcome.exit_code, 7)

    def test_wrapper_reports_timeout_without_fabricating_exit(self):
        process, _, factory = self.wrapped_process(
            communication_error=TimeoutError("expired"))
        outcome = process.wait()
        self.assertTrue(outcome.ambiguous)
        self.assertTrue(outcome.timed_out)
        self.assertIsNone(outcome.exit_code)
        factory.assert_called_once()

    def test_wrapper_reports_observation_failure_as_ambiguous(self):
        def fail_status(path):
            raise OSError("status unavailable")

        process, _, _ = self.wrapped_process(
            status_reader=fail_status)
        outcome = process.wait()
        self.assertTrue(outcome.ambiguous)
        self.assertFalse(outcome.cancelled)

    def test_wrapper_cancel_is_unsupported_and_preserves_ambiguity(self):
        process, raw, _ = self.wrapped_process()
        with self.assertRaises(WslCancellationUnsupported):
            process.cancel()
        outcome = process.wait()
        self.assertTrue(outcome.ambiguous)
        self.assertFalse(outcome.cancelled)
        self.assertEqual(raw.communicate_calls, 1)

    def test_factory_exception_propagates_after_one_attempt(self):
        factory = Mock(side_effect=RuntimeError("factory failed"))
        client = PreparedDiagnosticWslClient(
            self.configuration,
            process_factory=factory,
            status_reader=lambda path: None,
        )
        with self.assertRaises(RuntimeError):
            client.launch(self.request)
        factory.assert_called_once()

    def test_wrapper_factory_invocation_is_exactly_one(self):
        process, raw, factory = self.wrapped_process()
        factory.assert_called_once()
        process.wait()
        process.wait()
        factory.assert_called_once()
        self.assertEqual(raw.communicate_calls, 1)

    def test_wrapper_validation_failure_invokes_factory_zero_times(self):
        factory = Mock()
        client = PreparedDiagnosticWslClient(
            self.configuration,
            process_factory=factory,
            status_reader=lambda path: None,
        )
        invalid = replace(
            self.request, operation="arbitrary")
        with self.assertRaises(WslClientError):
            client.launch(invalid)
        factory.assert_not_called()

    def test_wrapper_outcome_remains_synthetic_worker_compatible(self):
        process, _, _ = self.wrapped_process()
        outcome = process.wait()
        status, error = validate_process_outcome(
            SimpleNamespace(output_directory="/tmp"),
            outcome,
        )
        self.assertEqual(status, "succeeded")
        self.assertIsNone(error)
        self.assertTrue(outcome.synthetic)
        self.assertEqual(
            outcome.loader_evidence["kind"],
            "synthetic_unverified",
        )

    def test_wrapper_ambiguous_outcome_cannot_succeed_in_worker(self):
        process, _, _ = self.wrapped_process(
            status_reader=lambda path: None)
        outcome = process.wait()
        status, error = validate_process_outcome(
            SimpleNamespace(output_directory="/tmp"),
            outcome,
        )
        self.assertEqual(status, "interrupted")
        self.assertIn("ambiguous", error.lower())


if __name__ == "__main__":
    unittest.main()
