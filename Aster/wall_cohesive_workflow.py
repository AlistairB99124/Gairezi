"""Run the wall-only discrete cohesive workflow after an accepted Aster baseline."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import math

from Aster import automatic_cohesive, automatic_preparation
from Aster import gravity_only_screening
from Aster import reservoir_elastic_screening
from Elmer.model_config import (
    cohesive_selected_target_range_pa,
    cracked_baseline_target_tensile_stress_pa,
    residual_target_tensile_stress_pa,
)

OUTPUT_ROOT = "aster_crack_submodel"
REPORT_NAME = "crack_report.json"


def preload_requested(config: dict) -> bool:
    controls = ((config.get("fracture_debug") or {}).get("aster") or {})
    if controls.get("loading_mode") == "reservoir_filling":
        return True
    return float(controls.get("load_factor_start", 0)) > 0.0


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(*, config: Path, model: Path, baseline: Path, output: Path, job_id: str,
        time_limit_s: int | None, relative_tolerance: float = 1e-3) -> dict:
    submitted = json.loads(config.read_text(encoding="utf-8"))
    cracked_target_pa = cracked_baseline_target_tensile_stress_pa(submitted)
    residual_target_pa = residual_target_tensile_stress_pa(submitted)
    cohesive_selection_range_pa = cohesive_selected_target_range_pa(submitted)
    started = time.monotonic()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output.resolve() / OUTPUT_ROOT / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "solver": "code_aster",
        "analysis_scope": "wall_cohesive",
        "engineering_validated": False,
        "source_job_id": job_id,
        "configuration_sha256": file_hash(config),
        "source_mesh_sha256": file_hash(model / "three_body.msh"),
        "started_at_utc": timestamp,
        "cohesive_controls": {
            "candidate_selection": {
                "lower_pa": (
                    cohesive_selection_range_pa[0]
                    if cohesive_selection_range_pa is not None
                    else None
                ),
                "upper_pa": (
                    cohesive_selection_range_pa[1]
                    if cohesive_selection_range_pa is not None
                    else None
                ),
                "inclusive": True,
                "purpose": (
                    "fixed cohesive-bank wall-cell eligibility from intact Aster "
                    "screening"
                ),
            },
            "cracked_baseline_target_tensile_stress_pa": cracked_target_pa,
            "cracked_baseline_target_role": (
                "intermediate cracked gravity/preload baseline"
            ),
            "residual_target_tensile_stress_pa": residual_target_pa,
            "residual_target_role": (
                "whole-wall completion at final full load"
            ),
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    try:
        screening_dir = run_dir / "screening"
        print("[1/4] Screening the accepted Code_Aster baseline for tensile wall facets ...", flush=True)
        screening = automatic_preparation.run(
            config, model, baseline, screening_dir, job_id=job_id,
            relative_tolerance=relative_tolerance, candidate_scope="all_overstressed")
        baseline_assessment = screening.get("residual_tension_assessment")
        if not isinstance(baseline_assessment, dict):
            raise ValueError("Accepted-baseline screening is missing residual tension assessment")
        baseline_maximum = baseline_assessment.get(
            "maximum_principal_tensile_stress_pa")
        if (
            isinstance(baseline_maximum, bool)
            or not isinstance(baseline_maximum, (int, float))
            or not math.isfinite(baseline_maximum)
        ):
            raise ValueError(
                "Accepted-baseline screening has no finite maximum principal tensile stress"
            )
        baseline_above_target = baseline_assessment.get("wall_cells_above_threshold")
        if (
            isinstance(baseline_above_target, bool)
            or not isinstance(baseline_above_target, int)
            or baseline_above_target < 0
        ):
            raise ValueError(
                "Accepted-baseline screening has no valid wall-cell threshold count"
            )
        if (
            not preload_requested(submitted)
            and
            baseline_maximum <= cracked_target_pa
            and baseline_maximum <= residual_target_pa
            and baseline_above_target == 0
        ):
            reason = (
                "The accepted design-load elastic baseline is already below the configured "
                f"{cracked_target_pa:g} Pa cracked-baseline tensile target; no wall crack "
                "screening, gravity-only solve, or cohesive solve is required."
            )
            skipped = {
                "status": "skipped",
                "reason": reason,
                "target_tensile_stress_pa": cracked_target_pa,
                "maximum_principal_tensile_stress_pa": float(baseline_maximum),
            }
            final_round_dir = run_dir / "solve_round_1"
            status_dir = final_round_dir / "run"
            status_dir.mkdir(parents=True, exist_ok=False)
            now = datetime.now(timezone.utc).isoformat()
            write_json(status_dir / "aster_cohesive_status.json", {
                "cracked_baseline": dict(
                    skipped, started_at=now, finished_at=now, load_scope="gravity_only"),
                "preload": {
                    "status": "skipped",
                    "reason": reason,
                    "started_at": now,
                    "finished_at": now,
                },
            })
            report = {
                "status": "completed",
                "solver": "Code_Aster accepted elastic baseline",
                "analysis_scope": "wall_cohesive",
                "engineering_validated": False,
                "accepted": True,
                "crack_not_required": True,
                "reached_load_factor": 1.0,
                "maximum_principal_tensile_stress_pa": float(baseline_maximum),
                "baseline_assessment": baseline_assessment,
                "cracked_baseline": dict(
                    skipped, load_scope="gravity_only"),
                "preload": {
                    "status": "skipped",
                    "reason": reason,
                },
                "opening_assessment": {
                    "peak_opening_m": 0.0,
                    "opened_faces": 0,
                    "separated_faces": 0,
                    "message": reason,
                },
                "paraview": None,
                "iterations": [],
                "adaptive_rounds_completed": 0,
                "candidate_faces": 0,
                "stop_reason": "baseline_already_below_target",
                "engineering_goal": {
                    "description": reason,
                    "criterion": (
                        "accepted converged solve at full load and whole-wall "
                        "maximum principal tensile stress <= residual target"
                    ),
                    "assessment_scope": "all wall cells at final full load",
                    "whole_wall_tension_tolerance_pa": residual_target_pa,
                    "residual_target_tensile_stress_pa": residual_target_pa,
                    "full_load": True,
                    "maximum_principal_tensile_stress_pa": float(baseline_maximum),
                    "residual_target_reached": True,
                    "passed": True,
                },
                "cohesive_controls": manifest["cohesive_controls"],
                "cohesive_selection": {
                    "range_pa": (
                        list(cohesive_selection_range_pa)
                        if cohesive_selection_range_pa is not None
                        else None
                    ),
                    "inclusive": True,
                    "purpose": "Fixed cohesive-bank wall-cell eligibility only",
                },
            }
            write_json(run_dir / REPORT_NAME, report)
            manifest.update(
                status="completed_not_engineering_validated",
                reached_load_factor=1.0,
                peak_opening_m=0.0,
                candidate_faces=0,
                remaining_growth_source_rows=0,
                adaptive_round=0,
                engineering_goal_passed=True,
                crack_not_required=True,
                stop_reason=report["stop_reason"],
                warning=reason,
            )
            print(f"[2/4] {reason}", flush=True)
            manifest["runtime_s"] = time.monotonic() - started
            write_json(run_dir / "manifest.json", manifest)
            return manifest
        gravity_baseline_dir = run_dir / "gravity_only_elastic_screening"
        print(
            f"[2/4] Building the gravity-only <= {cracked_target_pa:g} Pa "
            "candidate inventory ...",
            flush=True,
        )
        gravity_only_screening.run(
            baseline.resolve(), gravity_baseline_dir, time_limit_s=time_limit_s, runtime="wsl")
        gravity_screening_dir = run_dir / "screening_gravity_only"
        gravity_screening = automatic_preparation.run(
            config, model, gravity_baseline_dir, gravity_screening_dir, job_id=job_id,
            relative_tolerance=relative_tolerance, candidate_scope="all_overstressed",
            selection_threshold_pa=cracked_target_pa)
        gravity_assessment = (
            gravity_screening.get("residual_tension_assessment")
            if isinstance(gravity_screening, dict)
            else None
        )
        gravity_only_maximum_pa = (
            gravity_assessment.get("maximum_principal_tensile_stress_pa")
            if isinstance(gravity_assessment, dict)
            else None
        )
        if (
            isinstance(gravity_only_maximum_pa, bool)
            or not isinstance(gravity_only_maximum_pa, (int, float))
            or not math.isfinite(gravity_only_maximum_pa)
        ):
            raise ValueError(
                "Gravity-only screening has no finite maximum principal "
                "tensile stress"
            )
        skip_cracked_baseline = (
            float(gravity_only_maximum_pa) <= cracked_target_pa
        )
        manifest["gravity_only_screening"] = {
            "maximum_principal_tensile_stress_pa": float(
                gravity_only_maximum_pa
            ),
            "target_tensile_stress_pa": cracked_target_pa,
            "skip_cracked_baseline": skip_cracked_baseline,
            "reason": (
                "intact gravity-only stress is already at or below target; "
                "the cracked gravity baseline can be skipped"
                if skip_cracked_baseline
                else "intact gravity-only stress exceeds target; cracked "
                "gravity baseline is required"
            ),
        }
        write_json(run_dir / "manifest.json", manifest)
        print(
            "[2/4] "
            + (
                "Gravity-only stress is below target; skipping the cracked "
                "gravity baseline and going directly to reservoir preload ..."
                if skip_cracked_baseline
                else "Gravity-only stress exceeds target; preparing a cracked "
                "gravity baseline before preload ..."
            ),
            flush=True,
        )
        candidate_baseline = baseline
        candidate_screening_dir = screening_dir
        candidate_screening = screening
        controls = ((submitted.get("fracture_debug") or {}).get("aster") or {})
        if controls.get("loading_mode") == "reservoir_filling":
            reservoir_baseline_dir = run_dir / "reservoir_elastic_screening"
            print(
                "[2/4] Screening the intact wall at the final reservoir depth "
                "for the fixed cohesive bank ...",
                flush=True,
            )
            reservoir_elastic_screening.run(
                baseline.resolve(),
                reservoir_baseline_dir,
                submitted,
                time_limit_s=time_limit_s,
                runtime="wsl",
            )
            candidate_screening_dir = run_dir / "screening_reservoir_final"
            candidate_screening = automatic_preparation.run(
                config,
                model,
                reservoir_baseline_dir,
                candidate_screening_dir,
                job_id=job_id,
                relative_tolerance=relative_tolerance,
                candidate_scope="all_overstressed",
                selection_threshold_pa=cracked_target_pa,
            )
            candidate_baseline = reservoir_baseline_dir
        if cohesive_selection_range_pa is None:
            screening = automatic_preparation.merge_screenings(
                candidate_screening_dir, gravity_screening_dir, cracked_target_pa)
        else:
            screening = candidate_screening
        selection_evidence = (
            screening.get("cohesive_selection")
            if isinstance(screening, dict)
            else None
        )
        above_range_count = (
            int(selection_evidence.get("excluded_above_upper_cells", 0))
            if isinstance(selection_evidence, dict)
            else 0
        )
        if above_range_count:
            cell_text = (
                "wall cell exceeds"
                if above_range_count == 1
                else "wall cells exceed"
            )
            eligibility_text = (
                "is not eligible"
                if above_range_count == 1
                else "are not eligible"
            )
            selection_warning = (
                f"{above_range_count} {cell_text} the "
                f"{cohesive_selection_range_pa[1]:g} Pa cohesive selection "
                f"upper bound and {eligibility_text} for the fixed cohesive "
                "bank. "
                "The final whole-wall residual target still includes them."
            )
            manifest["candidate_selection_warning"] = selection_warning
            print(f"WARNING: {selection_warning}", flush=True)
        print("[3/4] Preparing a fixed bank of interior wall cohesive interfaces ...", flush=True)
        growth_warning = None
        print("[3/4] Preparing cohesive round 1 ...", flush=True)
        candidates_dir = run_dir / "prepared_candidates_1"
        preparation = automatic_preparation.run(
            config, model, candidate_baseline, candidates_dir, job_id=job_id,
            relative_tolerance=relative_tolerance, screening=candidate_screening_dir,
            candidate_scope="all_overstressed", continuation=True,
            skip_cracked_baseline=skip_cracked_baseline,
            gravity_only_maximum_pa=float(gravity_only_maximum_pa))
        final_round_dir = run_dir / "solve_round_1"
        manifest["candidate_faces"] = int(preparation["candidate_faces"])
        manifest["adaptive_round"] = 1
        write_json(run_dir / "manifest.json", manifest)
        print("[4/4] Solving cracked baseline, preload and history-preserving increments ...", flush=True)
        round_started = time.monotonic()
        report = automatic_cohesive.run(
            candidate_baseline.resolve(),
            candidates_dir.resolve(),
            final_round_dir.resolve(),
            time_limit_s,
        )
        cracked_baseline = report.get("cracked_baseline") or {}
        if (
            cracked_baseline.get("status") not in ("completed", "skipped")
            or not math.isfinite(
                cracked_baseline.get("maximum_principal_tensile_stress_pa")
            )
            or cracked_baseline["maximum_principal_tensile_stress_pa"]
            > cracked_target_pa
        ):
            solve_failure = (
                report.get("solve_message")
                or (cracked_baseline.get("message") or None)
            )
            if solve_failure:
                raise RuntimeError(
                    "Cohesive solve failed before a gravity-baseline "
                    f"assessment was available: {solve_failure}"
                )
            raise RuntimeError(
                f"Gravity cracked baseline did not reach the "
                f"{cracked_target_pa:g} Pa tensile target"
            )
        if cracked_baseline.get("status") == "skipped":
            print(
                "[4/4] Intact gravity-only stress already met the cracked-"
                "baseline target; preload started without a cracked-gravity "
                "solve.",
                flush=True,
            )
        growth_rows = report.get("growth_source_rows", [])
        full_load = math.isclose(report.get("reached_load_factor", 0.0), 1.0, rel_tol=0.0, abs_tol=1e-12)
        if report.get("loading_mode") == "reservoir_filling":
            full_load = (full_load and report.get("reached_water_depth_m")
                         == report["reservoir_loading"]["final_water_depth_m"])
        maximum_tension = report.get("maximum_principal_tensile_stress_pa")
        residual_target_reached = (
            isinstance(maximum_tension, (int, float))
            and math.isfinite(maximum_tension)
            and maximum_tension <= residual_target_pa
        )
        iterations = [{
            "iteration": 1,
            "candidate_faces": int(preparation["candidate_faces"]),
            "solver_status": report.get("status"),
            "accepted": report.get("accepted") is True,
            "reached_load_factor": report.get("reached_load_factor"),
            "maximum_principal_tensile_stress_pa": report.get("maximum_principal_tensile_stress_pa"),
            "maximum_displacement_m": report.get("maximum_wall_displacement_m"),
            "residual_tension_assessment": report.get("residual_tension_assessment"),
            "opening_assessment": report.get("opening_assessment"),
            "duration_s": time.monotonic() - round_started,
            "result_directory": str(final_round_dir),
        }]
        continuation_rounds = report.get("continuation_rounds")
        if continuation_rounds:
            iterations = continuation_rounds
            manifest["adaptive_round"] = len(iterations)
        if report.get("resource_failure") is not None:
            stop_reason = "resource_limit"
        elif (report.get("preload") or {}).get("status") == "failed":
            stop_reason = "preload_failure"
        elif report.get("process_failure") is not None:
            stop_reason = "process_killed"
        elif report.get("accepted") is not True or report.get("status") != "completed" or not full_load:
            stop_reason = "solver_failure_or_incomplete_load"
        elif continuation_rounds:
            stop_reason = report.get("continuation_stop_reason") or "assessment_complete"
        elif growth_rows and not residual_target_reached:
            stop_reason = "fracture_history_transfer_unavailable"
            growth_warning = (
                "Further overstressed wall cells require new cohesive facets, but this workflow "
                "cannot transfer the accepted fracture history to a rebuilt mesh. It stopped "
                "instead of restarting from an undamaged state. The accepted round is preserved.")
            print(growth_warning, flush=True)
        else:
            stop_reason = "assessment_complete"
        report["adaptive_rounds_completed"] = manifest["adaptive_round"]
        manifest["cracked_baseline"] = cracked_baseline
        report["iterations"] = iterations
        report["baseline_assessment"] = screening.get("residual_tension_assessment")
        report["stop_reason"] = stop_reason
        if growth_warning is not None:
            report["adaptive_growth_warning"] = growth_warning
        report["engineering_goal"] = {
            "description": (
                "Complete cracking only when the accepted full-load result has "
                "maximum principal tensile stress at or below the residual "
                "target for every wall cell."),
            "criterion": (
                "accepted converged solve at full load and whole-wall "
                "maximum principal tensile stress <= residual target"
            ),
            "assessment_scope": "all wall cells at final full load",
            "whole_wall_tension_tolerance_pa": residual_target_pa,
            "residual_target_tensile_stress_pa": residual_target_pa,
            "full_load": full_load,
            "no_unjointed_tensile_growth": not bool(report.get("growth_source_rows")),
            "maximum_principal_tensile_stress_pa":
                report.get("maximum_principal_tensile_stress_pa"),
        }
        report["near_base_crack_assessment"] = {
            "target_pa": 500000.0,
            "status": ("scenario_not_specified" if report["engineering_goal"]["full_load"]
                       else "incomplete"),
            "full_load": report["engineering_goal"]["full_load"],
            "message": ("A near-base crack's location, extent and face identities have not been "
                        "specified; all open candidate facets are reported separately and cannot "
                        "be treated as the requested near-base scenario."),
        }
        report["cohesive_selection"] = (
            screening.get("cohesive_selection")
            if isinstance(screening, dict)
            else None
        )
        report["cohesive_controls"] = manifest["cohesive_controls"]
        report["engineering_goal"]["residual_target_reached"] = (
            residual_target_reached
        )
        report["engineering_goal"]["passed"] = all((
            report.get("accepted") is True,
            report.get("status") == "completed",
            report["engineering_goal"]["full_load"],
            report["engineering_goal"]["residual_target_reached"],
        ))
        goal_passed = report["engineering_goal"]["passed"]
        if not goal_passed and stop_reason == "assessment_complete":
            report["stop_reason"] = "residual_tension_target_not_met"
        write_json(run_dir / REPORT_NAME, report)
        manifest["preload"] = report.get("preload")
        if (report.get("preload") or {}).get("status") == "failed":
            raise RuntimeError(
                "Cracked-state preload failed: "
                + report["preload"].get("message", "see solver log")
            )
        if report.get("resource_failure") is not None:
            manifest["resource_failure"] = report["resource_failure"]
            raise RuntimeError("Code_Aster resource limit: " + report["resource_failure"]["message"])
        if report.get("process_failure") is not None:
            manifest["process_failure"] = report["process_failure"]
            raise RuntimeError(report["process_failure"]["message"])
        if (report.get("accepted") is not True
                or not str(report.get("solver", "")).startswith("Code_Aster")
                or not report.get("paraview")
                or report.get("opening_assessment", {}).get("peak_opening_m") is None):
            raise RuntimeError(report.get("solve_message") or
                               "Discrete cohesive solve did not produce an accepted crack-opening result")
        manifest.update(
            status=(
                "completed_not_engineering_validated"
                if (
                    report.get("accepted") is True
                    and report.get("status") == "completed"
                    and full_load
                )
                else "partial_not_engineering_validated"
            ),
            reached_load_factor=float(report["reached_load_factor"]),
            peak_opening_m=float(report["opening_assessment"]["peak_opening_m"]),
            candidate_faces=int(preparation["candidate_faces"]),
            remaining_growth_source_rows=len(report.get("growth_source_rows", [])),
            adaptive_round=manifest["adaptive_round"],
            engineering_goal_passed=goal_passed,
            stop_reason=report["stop_reason"],
            warning=(None if goal_passed else " ".join(filter(None, (
                report.get("capacity_assessment", {}).get("message"),
                growth_warning,
            ))) or "The crack solve has not achieved the configured residual tensile-stress target."),
        )
        preload_warnings = (report.get("preload") or {}).get("warnings", [])
        preload_warnings = preload_warnings + report.get("activation_warnings", [])
        if preload_warnings:
            manifest["warning"] = " ".join(filter(None, (manifest.get("warning"), *preload_warnings)))
        if manifest.get("candidate_selection_warning"):
            manifest["warning"] = " ".join(filter(None, (
                manifest.get("warning"),
                manifest["candidate_selection_warning"],
            )))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, MemoryError) as error:
        detail = str(error) or type(error).__name__
        manifest.update(status="failed", error=detail,
                        stop_reason=("preload_failure" if (manifest.get("preload") or {}).get("status") == "failed"
                                     else "process_killed" if manifest.get("process_failure") is not None
                                     else "resource_limit" if isinstance(error, MemoryError)
                                     or "resource limit" in detail.lower() else "execution_failure"))
        print(f"Discrete cohesive wall cracking failed: {error}", flush=True)
    manifest["runtime_s"] = time.monotonic() - started
    write_json(run_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--time-limit-s", type=int,
                        help="Optional positive wall-clock limit in seconds; omitted means no wall-clock timeout.")
    parser.add_argument("--relative-tolerance", type=float, default=1e-3)
    args = parser.parse_args()
    if args.time_limit_s is not None and args.time_limit_s <= 0:
        parser.error("--time-limit-s must be positive; omit it for an unbounded user job")
    result = run(config=args.config, model=args.model, baseline=args.baseline,
                 output=args.output, job_id=args.job_id, time_limit_s=args.time_limit_s,
                 relative_tolerance=args.relative_tolerance)
    print(json.dumps(result, indent=2))
    if result["status"] != "completed_not_engineering_validated":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
