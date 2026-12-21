import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from Aster import free_compressed
from Aster import prepare_diagnostic_snapshot as snapshot


def valid_config() -> dict:
    return {
        "free_compressed": {
            "pre_mumps_capture": dict(snapshot.EXPECTED_CAPTURE),
        },
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def create_required_artifacts(root: Path) -> list[Path]:
    paths = []
    for relative in snapshot.REQUIRED_ARTIFACT_PATHS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            path.write_text('{"complete": true}\n', encoding="utf-8")
        else:
            path.write_bytes((relative + "\n").encode("utf-8"))
        paths.append(path)
    return paths


def completed_manifest(root: Path, **kwargs) -> dict:
    manifest = {
        "status": kwargs.pop("status", "complete"),
        "schema_version": snapshot.SNAPSHOT_SCHEMA_VERSION,
        "required_artifacts": list(snapshot.REQUIRED_ARTIFACT_PATHS),
        "snapshot_mode": "preparation_only",
        **kwargs,
    }
    manifest["artifacts"] = snapshot._artifact_records(root)
    return manifest


class DiagnosticSnapshotPreparationTests(unittest.TestCase):
    def test_exact_capture_configuration_is_required(self):
        self.assertEqual(
            snapshot.validate_diagnostic_config(valid_config()),
            snapshot.EXPECTED_CAPTURE,
        )
        invalid = valid_config()
        invalid["free_compressed"]["pre_mumps_capture"]["target_instant"] = 0.0
        with self.assertRaises(snapshot.SnapshotPreparationError):
            snapshot.validate_diagnostic_config(invalid)

    def test_runtime_identity_does_not_inspect_wsl_python_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "libbibfor.so"
            manifest = root / "MANIFEST.txt"
            library.write_bytes(b"diagnostic library")
            library_hash = hashlib.sha256(library.read_bytes()).hexdigest()
            manifest.write_text(
                f"Expected SHA256:\n  {library_hash}\n",
                encoding="utf-8",
            )
            inspected = []

            def wsl_file(_distribution, path):
                inspected.append(path)
                if path.endswith("/lib64/aster/libbibfor.so"):
                    return library
                if path.endswith("/MANIFEST.txt"):
                    return manifest
                raise AssertionError(f"Unexpected WSL filesystem probe: {path}")

            with patch.object(
                    snapshot, "_wsl_host_path", side_effect=wsl_file):
                identity = snapshot.runtime_identity(
                    snapshot.EXPECTED_CAPTURE["runtime_root"],
                    "Debian12",
                )
            self.assertEqual(
                identity["python_executable"],
                "/home/aster/lags_build/"
                "diagnostic-runtime-16.9-capture/bin/python3",
            )
            self.assertEqual(identity["library_sha256"], library_hash)
            self.assertEqual(
                identity["manifest_expected_library_sha256"],
                library_hash,
            )
            self.assertEqual(len(inspected), 2)
            self.assertFalse(any(path.endswith("/bin/python3") for path in inspected))

    def test_runtime_identity_rejects_missing_or_mismatched_regular_files(self):
        for failure in ("missing_library", "missing_manifest", "mismatch"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                library = root / "libbibfor.so"
                manifest = root / "MANIFEST.txt"
                if failure != "missing_library":
                    library.write_bytes(b"diagnostic library")
                library_hash = (
                    hashlib.sha256(library.read_bytes()).hexdigest()
                    if library.is_file() else "0" * 64
                )
                if failure != "missing_manifest":
                    expected = (
                        "0" * 64 if failure == "mismatch" else library_hash
                    )
                    manifest.write_text(
                        f"Expected SHA256:\n  {expected}\n",
                        encoding="utf-8",
                    )

                def wsl_file(_distribution, path):
                    if path.endswith("/lib64/aster/libbibfor.so"):
                        return library
                    if path.endswith("/MANIFEST.txt"):
                        return manifest
                    raise AssertionError(f"Unexpected WSL filesystem probe: {path}")

                with patch.object(
                        snapshot, "_wsl_host_path", side_effect=wsl_file):
                    with self.assertRaises(snapshot.SnapshotPreparationError):
                        snapshot.runtime_identity(
                            snapshot.EXPECTED_CAPTURE["runtime_root"],
                            "Debian12",
                        )

    def test_realistic_baseline_inputs_have_no_free_compressed_block(self):
        baseline = {"linear_solver": "MUMPS"}
        free_compressed_inputs = {
            "free_compressed": {
                "pre_mumps_capture": dict(snapshot.EXPECTED_CAPTURE),
            },
        }
        snapshot.validate_generated_case_inputs(
            baseline, free_compressed_inputs, snapshot.EXPECTED_CAPTURE)
        baseline_with_capture = {
            **baseline,
            "free_compressed": {
                "pre_mumps_capture": dict(snapshot.EXPECTED_CAPTURE),
            },
        }
        with self.assertRaises(snapshot.SnapshotPreparationError):
            snapshot.validate_generated_case_inputs(
                baseline_with_capture,
                free_compressed_inputs,
                snapshot.EXPECTED_CAPTURE,
            )

    def test_output_directory_is_unique_and_never_inside_jobs(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary) / "preparations"
            first = snapshot.allocate_snapshot_directory(
                parent, token="fixed", now=snapshot.datetime(2026, 1, 1))
            self.assertTrue(first.is_dir())
            with self.assertRaises(FileExistsError):
                snapshot.allocate_snapshot_directory(
                    parent, token="fixed", now=snapshot.datetime(2026, 1, 1))
            jobs = Path(temporary) / "jobs"
            with self.assertRaises(ValueError):
                snapshot.allocate_snapshot_directory(jobs / "nested")

    def test_manifest_verification_detects_modified_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts = create_required_artifacts(root)
            artifact = artifacts[0]
            manifest = {
                "status": "complete",
                "snapshot_mode": "preparation_only",
            }
            snapshot.write_and_verify_manifest(root, manifest)
            stored = snapshot.verify_snapshot_manifest(root)
            self.assertEqual(
                len(stored["artifacts"]),
                len(snapshot.REQUIRED_ARTIFACT_PATHS),
            )
            artifact.write_text("modified\n", encoding="utf-8")
            with self.assertRaises(snapshot.SnapshotPreparationError):
                snapshot.verify_snapshot_manifest(root)

    def test_manifest_is_not_published_when_verification_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            create_required_artifacts(root)
            with patch.object(
                    snapshot,
                    "_verify_manifest_document",
                    side_effect=snapshot.SnapshotPreparationError(
                        "manifest verification", "simulated failure")):
                with self.assertRaises(snapshot.SnapshotPreparationError):
                    snapshot.write_and_verify_manifest(
                        root, {"snapshot_mode": "preparation_only"})
            self.assertFalse((root / snapshot.MANIFEST_NAME).exists())
            self.assertFalse((root / snapshot.TEMP_MANIFEST_NAME).exists())

    def test_failure_after_manifest_publication_removes_complete_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts = create_required_artifacts(root)
            snapshot.write_and_verify_manifest(
                root, {"snapshot_mode": "preparation_only"})
            self.assertTrue((root / snapshot.MANIFEST_NAME).is_file())
            snapshot._write_preparation_failure(
                root, "post-publication cleanup", RuntimeError("simulated failure"))
            self.assertFalse((root / snapshot.MANIFEST_NAME).exists())
            self.assertFalse((root / snapshot.TEMP_MANIFEST_NAME).exists())
            self.assertTrue(
                (root / "preparation_failure.json").is_file())
            self.assertTrue(all(path.exists() for path in artifacts))

    def test_manifest_self_is_excluded_from_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            create_required_artifacts(root)
            snapshot.write_and_verify_manifest(
                root, {"snapshot_mode": "preparation_only"})
            stored = snapshot.verify_snapshot_manifest(root)
            paths = [record["path"] for record in stored["artifacts"]]
            self.assertNotIn(snapshot.MANIFEST_NAME, paths)
            self.assertNotIn(snapshot.TEMP_MANIFEST_NAME, paths)

    def test_manifest_rejects_empty_inventory_and_duplicate_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            create_required_artifacts(root)
            empty = completed_manifest(root)
            empty["artifacts"] = []
            snapshot._atomic_json(root / snapshot.MANIFEST_NAME, empty)
            with self.assertRaisesRegex(
                    snapshot.SnapshotPreparationError, "empty"):
                snapshot.verify_snapshot_manifest(root)

            duplicated = completed_manifest(root)
            duplicated["artifacts"].append(dict(duplicated["artifacts"][0]))
            snapshot._atomic_json(root / snapshot.MANIFEST_NAME, duplicated)
            with self.assertRaisesRegex(
                    snapshot.SnapshotPreparationError, "Duplicate"):
                snapshot.verify_snapshot_manifest(root)

    def test_manifest_rejects_absolute_and_traversal_paths(self):
        for invalid in ("/outside", "../outside", r"C:\outside"):
            with self.subTest(path=invalid), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                create_required_artifacts(root)
                manifest = completed_manifest(root)
                manifest["artifacts"][0]["path"] = invalid
                snapshot._atomic_json(
                    root / snapshot.MANIFEST_NAME, manifest)
                with self.assertRaises(snapshot.SnapshotPreparationError):
                    snapshot.verify_snapshot_manifest(root)

    def test_manifest_rejects_symlink_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts = create_required_artifacts(root)
            symlink_path = artifacts[-1].resolve()
            manifest = completed_manifest(root)
            snapshot._atomic_json(root / snapshot.MANIFEST_NAME, manifest)
            original_is_symlink = Path.is_symlink
            with patch.object(
                    Path,
                    "is_symlink",
                    autospec=True,
                    side_effect=lambda path: (
                        path.resolve() == symlink_path
                        or original_is_symlink(path)
                    )):
                with self.assertRaisesRegex(
                        snapshot.SnapshotPreparationError, "symlink"):
                    snapshot.verify_snapshot_manifest(root)

    def test_manifest_rejects_missing_modified_and_empty_artifacts(self):
        for mutation in ("missing", "modified", "empty", "size"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                artifacts = create_required_artifacts(root)
                manifest = completed_manifest(root)
                snapshot._atomic_json(
                    root / snapshot.MANIFEST_NAME, manifest)
                artifact = artifacts[0]
                if mutation == "missing":
                    artifact.unlink()
                elif mutation == "modified":
                    artifact.write_bytes(b"modified")
                elif mutation == "empty":
                    artifact.write_bytes(b"")
                else:
                    manifest["artifacts"][0]["size"] += 1
                    snapshot._atomic_json(
                        root / snapshot.MANIFEST_NAME, manifest)
                with self.assertRaises(snapshot.SnapshotPreparationError):
                    snapshot.verify_snapshot_manifest(root)

    def test_manifest_rejects_unlisted_files_and_missing_required_roles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts = create_required_artifacts(root)
            manifest = completed_manifest(root)
            snapshot._atomic_json(root / snapshot.MANIFEST_NAME, manifest)
            extra = root / "unexpected.txt"
            extra.write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(
                    snapshot.SnapshotPreparationError, "unlisted"):
                snapshot.verify_snapshot_manifest(root)
            extra.unlink()

            removed = artifacts[0]
            removed_path = removed.relative_to(root).as_posix()
            removed.unlink()
            manifest["artifacts"] = [
                record for record in manifest["artifacts"]
                if record["path"] != removed_path
            ]
            snapshot._atomic_json(root / snapshot.MANIFEST_NAME, manifest)
            with self.assertRaisesRegex(
                    snapshot.SnapshotPreparationError,
                    "required artifact roles"):
                snapshot.verify_snapshot_manifest(root)

    def test_failed_preparation_does_not_publish_complete_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.json"
            write_json(config_path, valid_config())
            with (
                patch.object(
                    snapshot,
                    "prepare_elmer_model",
                    side_effect=RuntimeError("blocked before solver")),
                patch.object(
                    snapshot,
                    "runtime_identity",
                    return_value={"root": snapshot.EXPECTED_CAPTURE["runtime_root"]},
                ),
            ):
                with self.assertRaises(snapshot.SnapshotPreparationError):
                    snapshot.prepare_snapshot(
                        config_path, output_parent=root / "preparations")
            directories = list((root / "preparations").iterdir())
            self.assertEqual(len(directories), 1)
            self.assertFalse(
                (directories[0] / snapshot.MANIFEST_NAME).exists())
            self.assertTrue(
                (directories[0] / "preparation_failure.json").is_file())

    def test_normal_accepted_baseline_gate_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            baseline = Path(temporary) / "baseline"
            baseline.mkdir()
            for name in (
                free_compressed.ARRAYS_NAME,
                free_compressed.MANIFEST_NAME,
                free_compressed.CASE_INPUTS_NAME,
            ):
                (baseline / name).write_text("placeholder", encoding="utf-8")
            with self.assertRaisesRegex(
                    free_compressed.FreeCompressedError,
                    "aster_baseline_report.json"):
                free_compressed.prepare(
                    baseline, Path(temporary) / "free_compressed")

    def test_export_generation_does_not_invoke_solve(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root / "case.comm"
            med = root / "mesh.med"
            case.write_text("FIN()\n", encoding="utf-8")
            med.write_bytes(b"med")
            with patch.object(
                    free_compressed,
                    "solve",
                    side_effect=AssertionError("solve must not run")) as solve:
                export = free_compressed.write_free_compressed_export(
                    root, case, med, "gravity_only", 60)
            solve.assert_not_called()
            self.assertTrue(export.is_file())
            text = export.read_text(encoding="utf-8")
            self.assertIn("P time_limit 60", text)
            self.assertIn("F comm ", text)
            self.assertIn("F libr ", text)
            self.assertIn("R base ", text)

    def test_converter_command_is_fixed_and_solver_free(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arrays = root / "arrays.npz"
            med = root / "mesh.med"
            arrays.write_bytes(b"npz")
            observed = {}

            def convert(command, **kwargs):
                observed["command"] = command
                med.write_bytes(b"med")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch.object(snapshot.subprocess, "run", side_effect=convert):
                snapshot.convert_to_med(
                    snapshot.EXPECTED_CAPTURE["runtime_root"],
                    "Debian12",
                    arrays,
                    med,
                )
            command = observed["command"]
            self.assertTrue(any(
                part.endswith("/bin/python3") for part in command))
            self.assertTrue(any(
                part.endswith("/Aster/convert_three_body_to_med.py")
                for part in command))
            self.assertFalse(any("run_aster" in part for part in command))
            self.assertFalse(any(part.endswith(".comm") for part in command))

    def test_orchestration_never_calls_solver_entry_points(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.json"
            write_json(config_path, valid_config())

            def prepare_model(_config_root, output, **_kwargs):
                output.mkdir(parents=True, exist_ok=True)
                (output / "config.json").write_text(
                    json.dumps(valid_config()), encoding="utf-8")
                for name in (
                    "three_body.msh",
                    "dam_model.sif",
                    "diagnostic.json",
                    "partition_input.msh",
                ):
                    (output / name).write_text(name, encoding="utf-8")

            def export_arrays(*, output_dir, source_mesh):
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "three_body_mesh_arrays.npz").write_bytes(
                    b"npz")
                write_json(
                    output_dir / "mesh_manifest.json",
                    {
                        "source_config": str(
                            root / "snapshot" / "elmer_model" / "config.json"),
                        "source_mesh": str(source_mesh),
                    },
                )
                return {}

            def generate_case(
                    _source_root, case_path, inputs_path,
                    _manifest_path, **_kwargs):
                case_path.write_text("FIN()\n", encoding="utf-8")
                write_json(inputs_path, {"linear_solver": "MUMPS"})

            def convert_med(
                    _runtime, _distribution, arrays, med, *_args, **_kwargs):
                self.assertTrue(arrays.is_file())
                med.write_bytes(b"med")
                return med

            def prepare_free(_baseline, output):
                output.mkdir(parents=True)
                (output / "three_body_mesh_arrays.npz").write_bytes(b"npz")
                write_json(output / "mesh_manifest.json", {})
                (output / "case.comm").write_text("FIN()\n", encoding="utf-8")
                write_json(
                    output / "case_inputs.json",
                    {
                        "free_compressed": {
                            "execution_mode": "gravity_only",
                            "pre_mumps_capture": dict(snapshot.EXPECTED_CAPTURE),
                            "contact_faces": 2231,
                            "contact_points": 6693,
                        },
                    },
                )
                return {"status": "prepared"}

            def write_export(output, case, med, execution_mode, time_limit):
                run = output / "run"
                run.mkdir(parents=True, exist_ok=True)
                path = run / "free_compressed.export"
                path.write_text(
                    f"{case}\n{med}\n{execution_mode}\n{time_limit}\n",
                    encoding="utf-8",
                )
                return path

            forbidden_elmer = Mock(
                side_effect=AssertionError(
                    "Elmer three-body run must not execute"))
            forbidden_pipeline = Mock(
                side_effect=AssertionError(
                    "Aster pipeline must not execute"))
            forbidden_run_case = Mock(
                side_effect=AssertionError(
                    "run_case must not execute"))
            elmer_module = ModuleType("Elmer.three_body_solver")
            elmer_module.run = forbidden_elmer
            pipeline_module = ModuleType("Aster.run_three_body_pipeline")
            pipeline_module.run_pipeline = forbidden_pipeline
            run_case_module = ModuleType("Aster.run_case")
            run_case_module.run_case = forbidden_run_case

            with patch.object(snapshot, "prepare_elmer_model",
                              side_effect=prepare_model), patch.object(
                    snapshot, "export_aster_arrays",
                    side_effect=export_arrays), patch.object(
                    snapshot, "generate_three_body_case",
                    side_effect=generate_case), patch.object(
                    snapshot, "convert_to_med",
                    side_effect=convert_med), patch.object(
                    snapshot, "prepare_free_compressed_inputs",
                    side_effect=prepare_free), patch.object(
                    snapshot, "write_free_compressed_export",
                    side_effect=write_export), patch.object(
                    snapshot, "runtime_identity",
                    return_value={
                        "root": snapshot.EXPECTED_CAPTURE["runtime_root"],
                    }), patch.dict(sys.modules, {
                        "Elmer.three_body_solver": elmer_module,
                        "Aster.run_three_body_pipeline": pipeline_module,
                        "Aster.run_case": run_case_module,
                    }), patch.object(
                    free_compressed, "solve",
                    side_effect=AssertionError(
                        "free_compressed solve must not execute")):
                result = snapshot.prepare_snapshot(
                    config_path,
                    output_parent=root / "preparations",
                )

            self.assertTrue((result / snapshot.MANIFEST_NAME).is_file())
            forbidden_elmer.assert_not_called()
            forbidden_pipeline.assert_not_called()
            forbidden_run_case.assert_not_called()
            stored = snapshot.verify_snapshot_manifest(result)
            self.assertEqual(stored["status"], "complete")
            self.assertFalse(stored["solver_started"])


if __name__ == "__main__":
    unittest.main()
