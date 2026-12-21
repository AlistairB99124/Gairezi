import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from Aster.prepared_diagnostic_launcher import (
    APPROVED_CAPTURE,
    APPROVED_DIAGNOSTIC_LIBRARY_SHA256,
    APPROVED_RUNTIME_MANIFEST_SHA256,
    APPROVED_RUNTIME_PROFILE,
    PreparedDiagnosticLauncherUnavailable,
    PreparedDiagnosticProductionLauncher,
    build_production_launch_plan,
)
from Aster.prepared_diagnostic_worker import (
    PreparedDiagnosticExecutionSpecification,
    PreparedDiagnosticProcessIdentity,
    PreparedDiagnosticWorkerError,
)


class FakeProcess:
    def __init__(self):
        self.identity = PreparedDiagnosticProcessIdentity(
            synthetic_id="factory-process-1",
            launcher="SyntheticFactory",
            synthetic=True,
        )

    def wait(self):
        raise AssertionError("process wait is outside this test boundary")

    def cancel(self):
        raise AssertionError("process cancel is outside this test boundary")


class PreparedDiagnosticLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name).resolve()
        self.execution_root = root / "prepared_execution"
        inputs = self.execution_root / "inputs"
        outputs = self.execution_root / "outputs"
        launch = self.execution_root / "launch"
        inputs.mkdir(parents=True)
        outputs.mkdir()
        launch.mkdir()
        contents = {
            "case.comm": b"DEBUT()\nFIN()\n",
            "mesh.med": b"MED\n",
            "case_inputs.json": json.dumps({
                "free_compressed": {
                    "execution_mode": "gravity_only",
                    "pre_mumps_capture": APPROVED_CAPTURE,
                },
            }).encode("utf-8"),
            "mesh_manifest.json": b"{}\n",
        }
        for name, data in contents.items():
            (inputs / name).write_bytes(data)
        self.specification = PreparedDiagnosticExecutionSpecification(
            schema_version=1,
            job_id="synthetic-job",
            case_file=str(inputs / "case.comm"),
            med_mesh=str(inputs / "mesh.med"),
            case_inputs=str(inputs / "case_inputs.json"),
            mesh_manifest=str(inputs / "mesh_manifest.json"),
            output_directory=str(outputs),
            runtime_root=(
                "/home/aster/lags_build/"
                "diagnostic-runtime-16.9-capture"),
            runtime_profile=APPROVED_RUNTIME_PROFILE,
            runtime_library_sha256=(
                APPROVED_DIAGNOSTIC_LIBRARY_SHA256),
            runtime_manifest_sha256=APPROVED_RUNTIME_MANIFEST_SHA256,
            execution_mode="gravity_only",
            time_limit_s=86400,
            memory_limit_mb=24000,
            mpi_rank_count=1,
            cpu_count=4,
            capture=dict(APPROVED_CAPTURE),
            capture_environment={
                "LAMB_PRE_MUMPS_PATH": str(
                    outputs / "pre_mumps_tangent_capture.bin"),
                "LAMB_CONTACT_STATE_CAPTURE": "1",
                "LAMB_CONTACT_STATE_TARGET_ITERATION": "24",
                "LAMB_CONTACT_STATE_TARGET_INSTANT": "0.2",
                "LAMB_CONTACT_STATE_TARGET_NODE": "N57776",
                "LAMB_CONTACT_STATE_TARGET_COMPONENT": "LAGS_F1",
            },
            input_hashes={
                name: hashlib.sha256(data).hexdigest()
                for name, data in contents.items()
            },
            launch_descriptor_sha256="a" * 64,
            input_receipt_sha256="b" * 64,
            expected_output_paths={
                "evidence_manifest": str(
                    outputs / "worker_evidence.json"),
                "capture_root": str(
                    outputs / "pre_mumps_tangent_capture.bin"),
            },
        )

    def test_constructor_is_disconnected_and_has_no_side_effect(self):
        with (
            patch("subprocess.Popen") as popen,
            patch("subprocess.run") as run,
        ):
            launcher = PreparedDiagnosticProductionLauncher()
        self.assertFalse(launcher.connected)
        popen.assert_not_called()
        run.assert_not_called()
        with self.assertRaises(
                PreparedDiagnosticLauncherUnavailable):
            launcher.launch(self.specification)

    def test_valid_specification_builds_inert_job_owned_plan(self):
        plan = build_production_launch_plan(self.specification)
        self.assertFalse(plan.executable)
        self.assertNotEqual(
            plan.runtime_library_sha256,
            plan.production_library_sha256,
        )
        self.assertEqual(plan.export_case_unit, 1)
        self.assertEqual(plan.export_mesh_unit, 20)
        self.assertEqual(plan.export_result_unit, 80)
        self.assertTrue(
            Path(plan.case_file).is_relative_to(
                self.execution_root / "inputs"))
        self.assertTrue(
            Path(plan.output_file).is_relative_to(
                self.execution_root / "outputs"))
        self.assertTrue(
            plan.export_path.endswith("launch\\free_compressed.export"))
        self.assertFalse(Path(plan.export_path).exists())
        self.assertNotIn(
            "diagnostic-preparations",
            json.dumps(plan.__dict__),
        )

    def test_factory_is_reached_once_only_after_all_validation(self):
        factory = Mock(return_value=FakeProcess())
        ownership_guard = Mock()
        launcher = PreparedDiagnosticProductionLauncher(
            factory, ownership_guard)
        process = launcher.launch(self.specification)
        factory.assert_called_once()
        ownership_guard.assert_called_once_with(
            self.specification)
        self.assertIsInstance(process, FakeProcess)
        specification, plan = factory.call_args.args
        self.assertEqual(specification, self.specification)
        self.assertFalse(plan.executable)

    def test_invalid_specification_prevents_factory_creation(self):
        invalid_specs = (
            replace(
                self.specification,
                runtime_library_sha256="0" * 64,
            ),
            replace(
                self.specification,
                runtime_manifest_sha256="0" * 64,
            ),
            replace(
                self.specification,
                runtime_profile="production",
            ),
            replace(
                self.specification,
                capture={
                    **APPROVED_CAPTURE,
                    "target_iteration": 25,
                },
            ),
            replace(
                self.specification,
                execution_mode="full",
            ),
            replace(
                self.specification,
                cpu_count=8,
            ),
        )
        for index, invalid in enumerate(invalid_specs):
            with self.subTest(index=index):
                factory = Mock(return_value=FakeProcess())
                ownership_guard = Mock()
                launcher = PreparedDiagnosticProductionLauncher(
                    factory, ownership_guard)
                with self.assertRaises(PreparedDiagnosticWorkerError):
                    launcher.launch(invalid)
                factory.assert_not_called()
                ownership_guard.assert_not_called()

    def test_missing_or_mutated_input_prevents_factory(self):
        for mutation in ("missing", "symlink", "relative"):
            with self.subTest(mutation=mutation):
                specification = self.specification
                path = Path(specification.med_mesh)
                original = path.read_bytes()
                try:
                    symlink_patch = None
                    if mutation == "missing":
                        path.unlink()
                    elif mutation == "symlink":
                        symlink_patch = patch.object(
                            Path,
                            "is_symlink",
                            autospec=True,
                            side_effect=lambda candidate: (
                                candidate == path
                            ),
                        )
                    elif mutation == "relative":
                        specification = replace(
                            specification,
                            case_file="inputs/case.comm",
                        )
                    factory = Mock(return_value=FakeProcess())
                    ownership_guard = Mock()
                    context = (
                        symlink_patch
                        if symlink_patch is not None
                        else patch.object(
                            Path, "is_symlink", return_value=False)
                    )
                    with context:
                        with self.assertRaises(
                                PreparedDiagnosticWorkerError):
                            PreparedDiagnosticProductionLauncher(
                                factory, ownership_guard
                            ).launch(specification)
                    factory.assert_not_called()
                    ownership_guard.assert_not_called()
                finally:
                    if not path.exists():
                        path.write_bytes(original)

    def test_output_or_input_path_escape_prevents_factory(self):
        escaped = replace(
            self.specification,
            med_mesh=str(
                self.execution_root.parent / "outside.med"),
        )
        factory = Mock(return_value=FakeProcess())
        ownership_guard = Mock()
        with self.assertRaises(PreparedDiagnosticWorkerError):
            PreparedDiagnosticProductionLauncher(
                factory, ownership_guard).launch(escaped)
        factory.assert_not_called()
        ownership_guard.assert_not_called()

    def test_launcher_does_not_call_ordinary_or_wsl_boundaries(self):
        launcher = PreparedDiagnosticProductionLauncher(
            Mock(return_value=FakeProcess()), Mock())
        with (
            patch("subprocess.Popen") as popen,
            patch("subprocess.run") as subprocess_run,
            patch(
                "Aster.run_case.run_wsl_solver"
            ) as run_wsl_solver,
        ):
            launcher.launch(self.specification)
        popen.assert_not_called()
        subprocess_run.assert_not_called()
        run_wsl_solver.assert_not_called()
        self.assertFalse(
            (self.execution_root / "launch" /
             "free_compressed.export").exists()
        )

    def test_factory_identity_is_not_fabricated_by_launcher(self):
        process = FakeProcess()
        factory = Mock(return_value=process)
        returned = PreparedDiagnosticProductionLauncher(
            factory, Mock()).launch(self.specification)
        self.assertIs(returned, process)
        self.assertTrue(returned.identity.synthetic)
        self.assertEqual(
            returned.identity.verification_status,
            "synthetic_unverified",
        )
        self.assertEqual(returned.identity.windows, {})
        self.assertEqual(returned.identity.wsl, {})

    def test_factory_failure_is_reported_without_fallback(self):
        factory = Mock(side_effect=RuntimeError("adapter unavailable"))
        with self.assertRaises(RuntimeError):
            PreparedDiagnosticProductionLauncher(
                factory, Mock()).launch(self.specification)
        factory.assert_called_once()

    def test_foreign_ownership_rejects_before_factory(self):
        factory = Mock(return_value=FakeProcess())
        ownership_guard = Mock(
            side_effect=PreparedDiagnosticWorkerError(
                "capacity claim belongs to another owner"))
        launcher = PreparedDiagnosticProductionLauncher(
            factory, ownership_guard)
        with self.assertRaises(PreparedDiagnosticWorkerError):
            launcher.launch(self.specification)
        ownership_guard.assert_called_once_with(
            self.specification)
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
