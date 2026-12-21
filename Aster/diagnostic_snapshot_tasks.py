"""Safe VS Code task entry points for a verified diagnostic snapshot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Aster.prepare_diagnostic_snapshot import (  # noqa: E402
    MANIFEST_NAME,
    runtime_identity,
    verify_snapshot_manifest,
)


DEFAULT_SNAPSHOT = Path(
    r"C:\Users\alist\AppData\Local\Lamb\DamAnalysisWorkbench"
    r"\diagnostic-preparations"
    r"\contact-diagnostic-20261221T004340Z-c3e179b611c2"
)
DEFAULT_WORKSPACE_PARENT = (
    Path(os.environ["LOCALAPPDATA"])
    / "Lamb"
    / "DamAnalysisWorkbench"
    / "diagnostic-execution-workspaces"
)
WORKSPACE_PREFIX = "contact-diagnostic-execution-"
WORKSPACE_TEMP_PREFIX = ".contact-diagnostic-execution-"


class DiagnosticTaskError(RuntimeError):
    pass


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_file_hashes(snapshot_dir: Path, manifest: dict) -> dict[str, str]:
    hashes = {
        record["path"]: file_hash(snapshot_dir / record["path"])
        for record in manifest["artifacts"]
    }
    hashes[MANIFEST_NAME] = file_hash(snapshot_dir / MANIFEST_NAME)
    return hashes


def verify_snapshot(snapshot_dir: Path) -> dict:
    snapshot_dir = snapshot_dir.resolve()
    manifest = verify_snapshot_manifest(snapshot_dir)
    print(f"PASS: snapshot manifest verified: {snapshot_dir}")
    print(
        f"PASS: {len(manifest['artifacts'])} artifacts, "
        f"{sum(record['size'] for record in manifest['artifacts'])} bytes"
    )
    print(f"PASS: {len(manifest['required_artifacts'])} required roles present")
    print(f"PASS: snapshot mode={manifest['snapshot_mode']}, solver_started={manifest['solver_started']}")
    return manifest


def verify_environment(snapshot_dir: Path) -> dict:
    manifest = verify_snapshot(snapshot_dir)
    recorded = manifest.get("runtime") or {}
    distribution = recorded.get("distribution")
    if not isinstance(distribution, str) or not distribution:
        raise DiagnosticTaskError("Snapshot runtime distribution is missing")
    actual = runtime_identity(recorded["root"], distribution)
    for name in ("library_sha256", "manifest_sha256", "manifest_expected_library_sha256"):
        if recorded.get(name) != actual.get(name):
            raise DiagnosticTaskError(
                f"Runtime identity mismatch for {name}: "
                f"recorded={recorded.get(name)!r}, actual={actual.get(name)!r}"
            )
    if recorded.get("root") != actual.get("root"):
        raise DiagnosticTaskError("Runtime root changed from the snapshot")
    if recorded.get("python_executable") != actual.get("python_executable"):
        raise DiagnosticTaskError(
            "Runtime Python executable changed from the snapshot")
    print(
        f"PASS: diagnostic runtime {actual['root']} "
        f"matches library SHA-256 {actual['library_sha256']}"
    )
    print("PASS: no solver or submission process was launched")
    return actual


def _reject_jobs_parent(parent: Path) -> None:
    resolved = parent.resolve()
    if any(part.lower() == "jobs" for part in resolved.parts):
        raise DiagnosticTaskError(
            f"Execution workspace parent cannot be under jobs: {resolved}")


def prepare_execution_workspace(
    snapshot_dir: Path,
    workspace_parent: Path,
) -> Path:
    snapshot_dir = snapshot_dir.resolve()
    manifest = verify_snapshot(snapshot_dir)
    source_hashes = _source_file_hashes(snapshot_dir, manifest)
    workspace_parent = workspace_parent.resolve()
    _reject_jobs_parent(workspace_parent)
    if snapshot_dir == workspace_parent or snapshot_dir in workspace_parent.parents:
        raise DiagnosticTaskError(
            "Workspace parent cannot be the snapshot or inside it")
    workspace_parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    unique = uuid.uuid4().hex[:12]
    final = workspace_parent / f"{WORKSPACE_PREFIX}{stamp}-{unique}"
    temporary = workspace_parent / f"{WORKSPACE_TEMP_PREFIX}{stamp}-{unique}"
    if final.exists() or temporary.exists():
        raise DiagnosticTaskError("Unique execution workspace collision")
    temporary.mkdir(exist_ok=False)
    try:
        for record in manifest["artifacts"]:
            relative = Path(*record["path"].split("/"))
            source = snapshot_dir / relative
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        shutil.copy2(
            snapshot_dir / MANIFEST_NAME,
            temporary / MANIFEST_NAME,
        )
        verify_snapshot_manifest(temporary)
        if _source_file_hashes(snapshot_dir, manifest) != source_hashes:
            raise DiagnosticTaskError(
                "Source snapshot changed while the execution workspace was copied")
        temporary.replace(final)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    print(f"PASS: isolated execution workspace created: {final}")
    print("PASS: source snapshot remained unchanged")
    print("PASS: workspace is not registered as a JobManager job")
    return final


def latest_execution_workspace(workspace_parent: Path) -> Path:
    workspace_parent = workspace_parent.resolve()
    _reject_jobs_parent(workspace_parent)
    candidates = sorted(
        (
            path
            for path in workspace_parent.glob(f"{WORKSPACE_PREFIX}*")
            if path.is_dir()
            and not path.name.startswith(WORKSPACE_TEMP_PREFIX)
        ),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise DiagnosticTaskError(
            f"No isolated execution workspace exists under {workspace_parent}")
    return candidates[-1]


def verify_execution_workspace(workspace_dir: Path) -> dict:
    workspace_dir = workspace_dir.resolve()
    _reject_jobs_parent(workspace_dir)
    if not workspace_dir.name.startswith(WORKSPACE_PREFIX):
        raise DiagnosticTaskError(
            f"Not a diagnostic execution workspace: {workspace_dir}")
    manifest = verify_snapshot(workspace_dir)
    forbidden = []
    for path in workspace_dir.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(workspace_dir).as_posix()
        if path.name == "job.json" or "solver.log" in path.name or path.name == "result.med":
            forbidden.append(relative)
    if forbidden:
        raise DiagnosticTaskError(
            f"Execution workspace contains forbidden execution artifacts: {forbidden}")
    print("PASS: prepared execution workspace contains no solver/job artifacts")
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)

    for name in ("verify-snapshot", "verify-environment"):
        command = subparsers.add_parser(name)
        command.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)

    prepare = subparsers.add_parser("prepare-workspace")
    prepare.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    prepare.add_argument(
        "--workspace-parent",
        type=Path,
        default=DEFAULT_WORKSPACE_PARENT,
    )

    verify = subparsers.add_parser("verify-workspace")
    verify.add_argument("--workspace", type=Path)
    verify.add_argument(
        "--workspace-parent",
        type=Path,
        default=DEFAULT_WORKSPACE_PARENT,
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.action == "verify-snapshot":
        verify_snapshot(args.snapshot)
    elif args.action == "verify-environment":
        verify_environment(args.snapshot)
    elif args.action == "prepare-workspace":
        prepare_execution_workspace(
            args.snapshot, args.workspace_parent)
    elif args.action == "verify-workspace":
        workspace = (
            args.workspace
            if args.workspace is not None
            else latest_execution_workspace(args.workspace_parent)
        )
        verify_execution_workspace(workspace)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DiagnosticTaskError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1) from error
