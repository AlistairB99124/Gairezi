"""Prepare every native wall/crest element interface as a cohesive 3D joint."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from Aster.automatic_cohesive import (
    CASE_NAME,
    MESH_MANIFEST_NAME,
    SPLIT_ARRAYS_NAME,
    STATUS_NAME,
    STEPS_NAME,
    joint_parameters,
    load_factors,
    render_cohesive_comm,
)


class AllJointCohesiveError(ValueError):
    """The baseline cannot be converted into the all-joint cohesive model."""


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _normal_and_centroid(
    nodes: np.ndarray, face: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = nodes[np.asarray(face, dtype=np.int64)]
    normal = np.cross(
        coordinates[1] - coordinates[0],
        coordinates[2] - coordinates[0],
    )
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-14:
        raise AllJointCohesiveError("Element-joint face is degenerate")
    return normal / norm, coordinates.mean(axis=0)


def prepare(baseline_dir: Path, output_dir: Path) -> dict:
    """Convert a baseline element-body mesh into an all-interface CZM mesh."""
    baseline_dir = Path(baseline_dir)
    output_dir = Path(output_dir)
    arrays_path = baseline_dir / SPLIT_ARRAYS_NAME
    manifest_path = baseline_dir / MESH_MANIFEST_NAME
    if not arrays_path.is_file() or not manifest_path.is_file():
        raise AllJointCohesiveError(
            "Missing baseline mesh arrays or manifest"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    element_report = manifest.get("wall_element_bodies")
    if not element_report or element_report.get("model") != "spring":
        raise AllJointCohesiveError(
            "All-joint cohesive cracking requires geometry.wall.element_joints"
        )
    with np.load(arrays_path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}

    required = (
        "wall_element_joint_hexa8",
        "wall_element_joint_penta6",
        "wall_element_joint_body_pairs",
        "wall_element_joint_first_tri3_row",
        "wall_element_joint_tri3_count",
    )
    missing = [name for name in required if name not in arrays]
    if missing:
        raise AllJointCohesiveError(
            f"Baseline lacks element-joint metadata: {missing}"
        )
    spring_names = np.asarray(
        arrays["interface_names"], dtype=str
    )
    external = spring_names != "wall_element_joint"
    if not external.all():
        for key in (
            "seg2_wall_foundation_springs",
            "wall_foundation_tributary_area_m2",
            "interface_stiffness_n_per_m",
            "interface_names",
        ):
            arrays[key] = np.asarray(arrays[key])[external]
    first_joint_face = int(arrays["wall_element_joint_first_tri3_row"])
    joint_triangles = int(arrays["wall_element_joint_tri3_count"])
    expected_external_faces = first_joint_face
    if (
        len(arrays["joint_slave_tri3"])
        != expected_external_faces + joint_triangles
        or len(arrays["joint_master_tri3"])
        != expected_external_faces + joint_triangles
    ):
        raise AllJointCohesiveError(
            "Element-joint triangular metadata does not match the baseline"
        )
    arrays["joint_slave_tri3"] = np.asarray(
        arrays["joint_slave_tri3"]
    )[:expected_external_faces].copy()
    arrays["joint_master_tri3"] = np.asarray(
        arrays["joint_master_tri3"]
    )[:expected_external_faces].copy()
    arrays["joint_coefficients_n_per_m3"] = np.asarray(
        arrays["joint_coefficients_n_per_m3"]
    )[:expected_external_faces].copy()

    quad_joints = np.asarray(
        arrays["wall_element_joint_hexa8"], dtype=np.int64
    ).reshape(-1, 8)
    tri_joints = np.asarray(
        arrays["wall_element_joint_penta6"], dtype=np.int64
    ).reshape(-1, 6)
    arrays["hexa8_joints"] = quad_joints
    arrays["quad8_joints"] = quad_joints
    arrays["penta6_joints"] = tri_joints
    joint_count = len(quad_joints) + len(tri_joints)
    body_pairs = np.asarray(
        arrays["wall_element_joint_body_pairs"], dtype=np.int64
    ).reshape(-1, 2)
    if joint_count != len(body_pairs):
        raise AllJointCohesiveError(
            "Element-joint body metadata does not match joint cells"
        )
    arrays["joint_parent_faces"] = np.arange(joint_count, dtype=np.int64)
    arrays["interpolation_nodes"] = np.empty(0, dtype=np.int64)
    arrays["interpolation_parents"] = np.empty((0, 0), dtype=np.int64)
    arrays["interpolation_weights"] = np.empty((0, 0), dtype=float)

    nodes = np.asarray(arrays["nodes"], dtype=float)
    faces = {
        "quad": quad_joints[:, :4].copy(),
        "tri": tri_joints[:, :3].copy(),
    }
    normals, centroids = [], []
    areas = []
    for face in (
        [row for row in faces["quad"]]
        + [row for row in faces["tri"]]
    ):
        normal, centroid = _normal_and_centroid(nodes, face)
        normals.append(normal)
        centroids.append(centroid)
        coordinates = nodes[np.asarray(face, dtype=np.int64)]
        if len(face) == 3:
            area = 0.5 * np.linalg.norm(np.cross(
                coordinates[1] - coordinates[0],
                coordinates[2] - coordinates[0],
            ))
        else:
            area = (
                0.5 * np.linalg.norm(np.cross(
                    coordinates[1] - coordinates[0],
                    coordinates[2] - coordinates[0],
                ))
                + 0.5 * np.linalg.norm(np.cross(
                    coordinates[2] - coordinates[0],
                    coordinates[3] - coordinates[0],
                ))
            )
        areas.append(area)
    arrays["all_joint_face_normals"] = np.asarray(normals, dtype=float)
    arrays["all_joint_face_centroids_m"] = np.asarray(
        centroids, dtype=float
    )
    arrays["all_joint_face_areas_m2"] = np.asarray(areas, dtype=float)
    arrays["all_joint_body_pairs"] = body_pairs.copy()

    kept = np.flatnonzero(external).tolist()
    source_springs = manifest.get("wall_foundation_springs", [])
    if len(source_springs) != len(spring_names):
        raise AllJointCohesiveError(
            "Manifest spring entries do not match baseline arrays"
        )
    retained_springs = []
    for new_row, old_row in enumerate(kept):
        entry = dict(source_springs[old_row])
        entry["group"] = f"SPR_IF_{new_row:05d}"
        retained_springs.append(entry)
    cohesive_manifest = json.loads(json.dumps(manifest))
    cohesive_manifest["wall_foundation_springs"] = retained_springs
    cohesive_manifest["wall_foundation_spring_pairs"] = len(
        retained_springs
    )
    cohesive_manifest["wall_foundation_spring_total_area_m2"] = float(
        sum(item["tributary_area_m2"] for item in retained_springs)
    )
    cohesive_manifest["joints"] = {
        "group": "JOINTS",
        "cells": int(joint_count),
        "candidate_faces": int(joint_count),
        "source": "all_wall_element_interfaces",
    }
    source_config_path = Path(manifest["source_config"])
    source_config = json.loads(
        source_config_path.read_text(encoding="utf-8")
    )
    crack_water_pressure = bool(
        (source_config.get("damage_selection") or {}).get(
            "crack_water_pressure", False
        )
    )
    if crack_water_pressure:
        from Aster.hydraulic_loads import CRACK_WATER_SETTINGS
        cohesive_manifest["hydraulic_loads"] = dict(CRACK_WATER_SETTINGS)

    output_dir.mkdir(parents=True, exist_ok=True)
    cohesive_manifest_path = output_dir / MESH_MANIFEST_NAME

    from Aster.generate_three_body_case import render_comm
    from Aster.automatic_cohesive import relieve_neighbourhoods

    relief_split = {
        "arrays": arrays,
        "mixed": True,
        "quad_joints": quad_joints,
        "tri_joints": tri_joints,
    }
    relief_copies = relieve_neighbourhoods(
        relief_split, threshold=200, allow_surface_relief=True
    )
    tie_pairs = int(len(
        np.asarray(arrays.get("tie_node_pairs", ()), dtype=np.int64)
        .reshape(-1, 2)
    ))
    np.savez_compressed(output_dir / SPLIT_ARRAYS_NAME, **arrays)
    cohesive_manifest_path.write_text(
        json.dumps(cohesive_manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    base_comm, base_inputs = render_comm(
        mesh_manifest_path=cohesive_manifest_path
    )
    concrete = source_config["material"]["concrete"]
    summary = {
        "tensile_strength_pa": float(concrete["tensile_strength_pa"]),
        "fracture_energy_j_m2": float(
            concrete["cohesive_fracture_energy_j_m2"]
        ),
    }
    material = base_inputs["material"]["concrete"]
    joint = joint_parameters(
        arrays,
        faces,
        summary,
        float(material["youngs_modulus_pa"]),
        float(material["poissons_ratio"]),
    )
    joint.update({
        "has_joints": True,
        "candidate_face_count": int(joint_count),
        "material_assignment": None,
        "solver_controls": (
            ((source_config.get("fracture_debug") or {}).get("aster"))
            or {}
        ),
        "crack_water_pressure": crack_water_pressure,
        "stop_overload_on_opening": False,
    })
    if "hydraulic_loads" in base_inputs:
        joint["hydraulic_loads"] = {
            **base_inputs["hydraulic_loads"],
            "upstream_z_m": base_inputs["upstream_water_surface_z_m"],
            "gradient_pa_per_m": base_inputs[
                "water_pressure_gradient_pa_per_m"
            ],
        }
    from Elmer.reservoir_loading import reservoir_loading
    loading = reservoir_loading(source_config, base_inputs)
    if loading is not None:
        controls = joint["solver_controls"]
        joint["reservoir_loading"] = {
            **loading.metadata(),
            "water_depth_targets_m": loading.targets(),
            "selection_enabled": False,
            "maximum_iterations": int(controls.get("maximum_iterations", 60)),
            "relative_residual_tolerance": float(
                controls.get("relative_residual_tolerance", 5e-6)
            ),
            "line_search_iterations": int(
                controls.get("line_search_iterations", 12)
            ),
        }
        if "hydraulic_loads" in joint:
            joint["reservoir_loading"]["hydraulic_settings"] = (
                joint["hydraulic_loads"]["settings"]
            )
    factor_summary = {
        "crack_water_pressure": crack_water_pressure,
        "maximum_overload_factor": float(
            (
                (source_config.get("damage_selection") or {}).get(
                    "maximum_overload_factor", 1.0
                )
            )
        ),
        "solver_controls": joint["solver_controls"],
        "reservoir_loading": joint.get("reservoir_loading"),
    }
    factors = load_factors(factor_summary)
    run_dir = output_dir / "run"
    run_dir.mkdir(exist_ok=True)
    comm = render_cohesive_comm(
        base_comm,
        joint,
        factors,
        (run_dir / STEPS_NAME).resolve(),
        (run_dir / STATUS_NAME).resolve(),
        tie_pairs=tie_pairs,
        interpolation=arrays,
    )
    (output_dir / CASE_NAME).write_text(
        comm, encoding="utf-8", newline="\n"
    )
    inputs = {
        "schema_version": 1,
        "baseline_arrays_sha256": _sha256(arrays_path),
        "baseline_manifest_sha256": _sha256(manifest_path),
        "case_sha256": _sha256(output_dir / CASE_NAME),
        "arrays_path": str((output_dir / SPLIT_ARRAYS_NAME).resolve()),
        "candidate_faces": int(joint_count),
        "neighbourhood_relief_copies": int(relief_copies),
        "tie_pairs": tie_pairs,
        "load_factors": factors,
        "joint": joint,
        "maximum_opening_contract": {
            "field": "positive normal jump (m)",
            "body_pair_rows": "all_joint_body_pairs",
            "centroid_rows": "all_joint_face_centroids_m",
            "normal_rows": "all_joint_face_normals",
        },
    }
    (output_dir / "all_joint_cohesive_inputs.json").write_text(
        json.dumps(inputs, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "arrays": str((output_dir / SPLIT_ARRAYS_NAME).resolve()),
        "manifest": str(cohesive_manifest_path.resolve()),
        "case": str((output_dir / CASE_NAME).resolve()),
        "candidate_faces": int(joint_count),
        "load_factors": factors,
        "crack_water_pressure": crack_water_pressure,
    }


def postprocess(output_dir: Path, status: dict | None = None) -> dict:
    """Summarize all-joint opening fields and identify the peak joint."""
    output_dir = Path(output_dir)
    inputs = json.loads(
        (output_dir / "all_joint_cohesive_inputs.json").read_text(
            encoding="utf-8"
        )
    )
    joint = inputs["joint"]
    run_dir = output_dir / "run"
    if status is None:
        status_path = run_dir / STATUS_NAME
        status = (
            json.loads(status_path.read_text(encoding="utf-8"))
            if status_path.is_file()
            else {"status": "missing"}
        )
    steps_path = run_dir / STEPS_NAME
    report = {
        "schema_version": 1,
        "analysis_kind": "all_element_cohesive_joints",
        "solver": "Code_Aster STAT_NON_LINE",
        "engineering_validated": False,
        "candidate_faces": int(inputs["candidate_faces"]),
        "requested_load_factors": inputs["load_factors"],
        "solve_status": status.get("status"),
        "crack_water_pressure": bool(joint.get("crack_water_pressure")),
        "joint": joint,
        "steps": [],
    }
    if not steps_path.is_file():
        report["status"] = "failed"
        return report
    with np.load(steps_path, allow_pickle=False) as steps:
        factors = np.asarray(steps["load_factor"], dtype=float)
        damage = np.asarray(
            steps["damage_state"], dtype=float
        ).reshape(len(factors), inputs["candidate_faces"])
        opening = np.asarray(
            steps["normal_jump_m"], dtype=float
        ).reshape(len(factors), inputs["candidate_faces"])
        traction = np.asarray(
            steps["normal_traction_pa"], dtype=float
        ).reshape(len(factors), inputs["candidate_faces"])
        water_depth = (
            np.asarray(steps["water_depth_m"], dtype=float)
            if "water_depth_m" in steps.files else None
        )
    if not len(factors):
        report["status"] = "failed"
        return report
    with np.load(
        output_dir / SPLIT_ARRAYS_NAME, allow_pickle=False
    ) as arrays:
        centroids = np.asarray(
            arrays["all_joint_face_centroids_m"], dtype=float
        )
        normals = np.asarray(
            arrays["all_joint_face_normals"], dtype=float
        )
        body_pairs = np.asarray(
            arrays["all_joint_body_pairs"], dtype=np.int64
        )
        areas = np.asarray(
            arrays["all_joint_face_areas_m2"], dtype=float
        )
    if (
        centroids.shape != (inputs["candidate_faces"], 3)
        or normals.shape != (inputs["candidate_faces"], 3)
        or body_pairs.shape != (inputs["candidate_faces"], 2)
        or areas.shape != (inputs["candidate_faces"],)
    ):
        raise AllJointCohesiveError(
            "Cohesive opening metadata does not match the joint bank"
        )
    opening = np.maximum(opening, 0.0)
    threshold = float(joint["elastic_limit_opening_m"])
    initiated = damage >= 1.0 - 1e-9
    opened = initiated & (opening > threshold * (1.0 + 1e-6))
    separated = damage >= 2.0 - 1e-9
    rows = []
    for index, factor in enumerate(factors):
        peak_face = int(np.argmax(opening[index]))
        row = {
            "load_factor": float(factor),
            "initiated_faces": int(initiated[index].sum()),
            "opened_faces": int(opened[index].sum()),
            "separated_faces": int(separated[index].sum()),
            "peak_opening_m": float(opening[index, peak_face]),
            "peak_face_id": peak_face,
            "peak_face_centroid_m": centroids[peak_face].tolist(),
            "peak_face_normal": normals[peak_face].tolist(),
            "peak_face_body_pair": body_pairs[peak_face].tolist(),
            "peak_normal_traction_pa": float(
                traction[index, peak_face]
            ),
        }
        if water_depth is not None:
            row["water_depth_m"] = float(water_depth[index])
        rows.append(row)
    final = rows[-1]
    report.update(
        status="completed" if status.get("status") == "completed"
        else "partial",
        reached_load_factor=float(factors[-1]),
        steps=rows,
        maximum_opening={
            "opening_m": final["peak_opening_m"],
            "opening_mm": final["peak_opening_m"] * 1e3,
            "face_id": final["peak_face_id"],
            "centroid_m": final["peak_face_centroid_m"],
            "normal": final["peak_face_normal"],
            "body_pair": final["peak_face_body_pair"],
            "area_m2": float(areas[final["peak_face_id"]]),
            "normal_traction_pa": final["peak_normal_traction_pa"],
            "load_factor": final["load_factor"],
            **(
                {"water_depth_m": final["water_depth_m"]}
                if "water_depth_m" in final else {}
            ),
        },
        opening_counts={
            "initiated_faces": final["initiated_faces"],
            "opened_faces": final["opened_faces"],
            "separated_faces": final["separated_faces"],
        },
        caveat=(
            "Experimental CZM all-joint model; opening is mesh- and "
            "law-dependent and is not an engineering safety conclusion."
        ),
    )
    if "hydraulic_loads" in joint:
        report["hydraulic_loads"] = joint["hydraulic_loads"]
        report["hydraulic_steps"] = status.get("hydraulic_steps", [])
    return report


def run(
    baseline_dir: Path,
    output_dir: Path,
    time_limit_s: int | None = None,
) -> dict:
    """Prepare, solve and report the native all-element cohesive stage."""
    from Aster.automatic_cohesive import solve

    prepared = prepare(baseline_dir, output_dir)
    status = solve(output_dir, time_limit_s)
    report = postprocess(output_dir, status)
    report["preparation"] = prepared
    (output_dir / "all_joint_cohesive_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--time-limit-s", type=int)
    arguments = parser.parse_args()
    print(json.dumps(
        run(
            arguments.baseline_dir,
            arguments.output_dir,
            arguments.time_limit_s,
        ),
        indent=2,
    ))
