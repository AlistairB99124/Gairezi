import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from Aster import diagnostic_snapshot_tasks as tasks
from Aster.prepare_diagnostic_snapshot import (
    EXPECTED_CAPTURE,
    MANIFEST_NAME,
    REQUIRED_ARTIFACT_PATHS,
    write_and_verify_manifest,
)


REPOSITORY = Path(__file__).resolve().parents[2]


def create_snapshot(root: Path) -> dict:
    for relative in REQUIRED_ARTIFACT_PATHS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            path.write_text(json.dumps({"role": relative}), encoding="utf-8")
        else:
            path.write_text(relative + "\n", encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps({
            "free_compressed": {
                "pre_mumps_capture": dict(EXPECTED_CAPTURE),
            },
        }),
        encoding="utf-8",
    )
    manifest = {
        "snapshot_mode": "preparation_only",
        "solver_started": False,
        "runtime": {
            "root": EXPECTED_CAPTURE["runtime_root"],
            "distribution": "Debian12",
            "library_sha256": "library",
            "manifest_sha256": "manifest",
            "manifest_expected_library_sha256": "library",
            "python_executable": (
                EXPECTED_CAPTURE["runtime_root"] + "/bin/python3"),
        },
        "diagnostic_configuration": dict(EXPECTED_CAPTURE),
        "baseline_case_inputs": {"linear_solver": "MUMPS"},
        "free_compressed_case_inputs": {
            "free_compressed": {
                "pre_mumps_capture": dict(EXPECTED_CAPTURE),
            },
        },
    }
    write_and_verify_manifest(root, manifest)
    return json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))


class DiagnosticSnapshotTaskTests(unittest.TestCase):
    def test_tasks_are_numbered_independent_and_solver_free(self):
        tasks_path = REPOSITORY / ".vscode" / "tasks.json"
        definitions = json.loads(tasks_path.read_text(encoding="utf-8"))
        selected = [
            task for task in definitions["tasks"]
            if task["label"].startswith(("0 - ", "1 - ", "2 - ", "3 - "))
        ]
        self.assertEqual(
            [task["label"] for task in selected],
            [
                "0 - Verify diagnostic snapshot",
                "1 - Verify execution environment",
                "2 - Prepare isolated execution workspace",
                "3 - Verify prepared execution workspace",
            ],
        )
        for task in selected:
            self.assertNotIn("dependsOn", task)
            self.assertIn("Aster.diagnostic_snapshot_tasks", task["args"])
            self.assertEqual(
                task["options"]["cwd"], "${workspaceFolder}\\Gairezi")
            invocation = json.dumps({
                "command": task["command"],
                "args": task["args"],
            }).lower()
            self.assertNotIn("run_aster", invocation)
            self.assertNotIn("submit", invocation)
            self.assertNotIn("wpf", invocation)
            self.assertNotIn("elmersolver", invocation)

    def test_workspace_copy_is_unique_isolated_and_source_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source-snapshot"
            source.mkdir()
            manifest = create_snapshot(source)
            source_hashes = {
                item["path"]: tasks.file_hash(source / item["path"])
                for item in manifest["artifacts"]
            }
            parent = root / "execution-workspaces"
            first = tasks.prepare_execution_workspace(source, parent)
            second = tasks.prepare_execution_workspace(source, parent)
            self.assertNotEqual(first, second)
            self.assertNotIn("jobs", first.parts)
            self.assertEqual(
                source_hashes,
                {
                    item["path"]: tasks.file_hash(source / item["path"])
                    for item in manifest["artifacts"]
                },
            )
            tasks.verify_execution_workspace(first)
            tasks.verify_execution_workspace(second)

    def test_workspace_preparation_fails_closed_on_invalid_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source-snapshot"
            source.mkdir()
            create_snapshot(source)
            (source / "aster_baseline" / "mesh.med").write_bytes(b"changed")
            parent = root / "execution-workspaces"
            with self.assertRaises(Exception):
                tasks.prepare_execution_workspace(source, parent)
            self.assertFalse(parent.exists())

    def test_workspace_parent_cannot_be_a_jobs_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary) / "jobs" / "isolated"
            with self.assertRaises(tasks.DiagnosticTaskError):
                tasks._reject_jobs_parent(parent)

    def test_workspace_verification_rejects_solver_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source-snapshot"
            source.mkdir()
            create_snapshot(source)
            workspace = tasks.prepare_execution_workspace(
                source, Path(temporary) / "execution-workspaces")
            (workspace / "solver.log").write_text(
                "solver must not run\n", encoding="utf-8")
            with self.assertRaises(Exception):
                tasks.verify_execution_workspace(workspace)

    def test_environment_verification_compares_recorded_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = create_snapshot(root)
            with patch.object(
                    tasks,
                    "runtime_identity",
                    return_value=manifest["runtime"]):
                actual = tasks.verify_environment(root)
            self.assertEqual(
                actual["library_sha256"],
                manifest["runtime"]["library_sha256"],
            )

    def test_latest_workspace_verification_requires_created_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            (parent / "unrelated").mkdir()
            with self.assertRaises(tasks.DiagnosticTaskError):
                tasks.latest_execution_workspace(parent)


if __name__ == "__main__":
    unittest.main()
