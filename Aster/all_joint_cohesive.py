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


def _wall_face_owner_indices(
    arrays: dict, faces: np.ndarray
) -> np.ndarray:
    from itertools import combinations

    by_face: dict[tuple[int, ...], int] = {}
    offset = 0
    for key in ("hexa8_wall", "tetra4_wall"):
        cells = np.asarray(
            arrays.get(key, ()), dtype=np.int64
        ).reshape(-1, 8 if key == "hexa8_wall" else 4)
        for local, cell in enumerate(cells):
            for triangle in combinations(map(int, cell), 3):
                by_face.setdefault(
                    tuple(sorted(triangle)), offset + local
                )
        offset += len(cells)
    result = []
    for face in np.asarray(faces, dtype=np.int64):
        key = tuple(sorted(map(int, face)))
        if key not in by_face:
            raise AllJointCohesiveError(
                "Wall/foundation joint face has no adjacent wall cell"
            )
        result.append(by_face[key])
    return np.asarray(result, dtype=np.int64)


def _jointing_selection_enabled(config: dict) -> bool:
    selection = config.get("damage_selection")
    return (
        selection.get("enabled") is not False
        if isinstance(selection, dict)
        else True
    )


def _selected_candidate_mask(
    baseline_dir: Path,
    arrays: dict,
    maximum_candidates: int,
) -> np.ndarray:
    """Keep every valid selected face and record its baseline traction."""
    fields_path = baseline_dir / "run" / "aster_result_fields.npz"
    if not fields_path.is_file():
        fields_path = baseline_dir / "aster_result_fields.npz"
    with np.load(fields_path, allow_pickle=False) as fields:
        hexa_stress = np.asarray(fields["wall_cell_stress_pa"], dtype=float)
        tetra_stress = np.asarray(
            fields.get(
                "wall_tetra_cell_stress_pa",
                np.empty((0, 3, 3), dtype=float),
            ),
            dtype=float,
        )
    stress = np.concatenate((hexa_stress, tetra_stress), axis=0)
    owners_value = arrays.get("wall_element_joint_cell_pairs")
    if owners_value is None:
        raise AllJointCohesiveError(
            "The elastic baseline predates stress-ranked joint owner metadata; "
            "resubmit the configuration to rebuild the baseline before jointing"
        )
    owners = np.asarray(owners_value, dtype=np.int64).reshape(-1, 2)
    normals = np.asarray(
        arrays["all_joint_face_normals"], dtype=float
    )
    if len(owners) != len(normals):
        raise AllJointCohesiveError(
            "Joint owner cells do not match the selected face bank"
        )
    valid_owner = (
        (owners >= 0) & (owners < len(stress))
    )
    score = np.full(len(owners), -np.inf, dtype=float)
    for side in (0, 1):
        valid = valid_owner[:, side]
        if valid.any():
            traction_vector = np.einsum(
                "fij,fj->fi",
                stress[owners[valid, side]],
                normals[valid],
            )
            side_traction = np.einsum(
                "fi,fi->f",
                traction_vector,
                normals[valid],
            )
            score[valid] = np.maximum(
                score[valid], side_traction
            )
    wall_crest_count = sum(
        len(arrays.get(key, ()))
        for key in (
            "hexa8_wall",
            "tetra4_wall",
            "hexa8_crest",
            "tetra4_crest",
        )
    )
    mask = (
        (owners >= 0) & (owners < wall_crest_count)
    ).all(axis=1)
    foundation_mask = np.asarray(
        arrays.get("wall_foundation_joint_mask", ()),
        dtype=bool,
    )
    if len(foundation_mask):
        if len(foundation_mask) != len(mask):
            raise AllJointCohesiveError(
                "Wall/foundation joint mask does not match the joint bank"
            )
        mask |= foundation_mask
    if not mask.any():
        raise AllJointCohesiveError(
            "No selected wall/crest interface has two valid concrete owners"
        )
    arrays["wall_element_joint_baseline_traction_pa"] = score
    arrays["continuation_candidate_faces"] = mask
    arrays["continuation_face_ranking"] = np.argsort(
        -np.where(mask, score, -np.inf), kind="stable"
    )
    return mask


def prepare(
    baseline_dir: Path,
    output_dir: Path,
    jointing_selection_path: Path | None = None,
) -> dict:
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
    with np.load(arrays_path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    source_config = json.loads(
        Path(manifest["source_config"]).read_text(encoding="utf-8")
    )
    element_report = manifest.get("wall_element_bodies")
    if (
        "wall_element_joint_hexa8" not in arrays
        or element_report is None
    ):
        from Aster.mixed_topology import selected_wall_joint_region_faces
        from Aster.wall_element_bodies import split_wall_into_element_bodies
        from Elmer.model_config import wall_element_joint_support

        selection_path = (
            Path(jointing_selection_path)
            if jointing_selection_path is not None
            else output_dir / "jointing_selection.json"
        )
        if not selection_path.is_file():
            raise AllJointCohesiveError(
                "The intact baseline requires a saved Y-Z jointing selection"
            )
        selection_request = json.loads(
            selection_path.read_text(encoding="utf-8")
        )
        recorded_hash = selection_request.get("baseline_config_sha256")
        source_hash = (manifest.get("source_hashes") or {}).get(
            "config.json"
        )
        if (
            not isinstance(recorded_hash, str)
            or recorded_hash.lower() != str(source_hash).lower()
        ):
            raise AllJointCohesiveError(
                "The Jointing selection does not match the accepted "
                "baseline configuration"
            )
        element_support = wall_element_joint_support(
            source_config["geometry"]["wall"]
        )
        if element_support is None:
            raise AllJointCohesiveError(
                "geometry.wall.element_joints is required for "
                "post-baseline splitting"
            )
        selection = selected_wall_joint_region_faces(
            arrays,
            source_config["geometry"]["bedrock"]["contours"],
            center_y_m=float(selection_request["center_y_m"]),
            center_z_m=float(selection_request["center_z_m"]),
            radius_m=float(selection_request["radius_m"]),
            horizontal_courses_above_seat=int(
                element_support["horizontal_courses_above_seat"]
            ),
        )
        arrays, element_report = split_wall_into_element_bodies(
            arrays,
            element_support["spring_n_per_m3"],
            selection=selection,
        )
        arrays["jointing_base_cell_ids"] = np.asarray(
            selection["base_cell_ids"], dtype=np.int64
        )
        arrays["jointing_circle_cell_ids"] = np.asarray(
            selection["circle_cell_ids"], dtype=np.int64
        )
        element_report["selection"] = {
            "circle_faces": int(np.count_nonzero(np.concatenate((
                selection["quad_flags"][:, 0],
                selection["triangle_flags"][:, 0],
            )))),
            "base_course_faces": int(np.count_nonzero(np.concatenate((
                selection["quad_flags"][:, 2],
                selection["triangle_flags"][:, 2],
            )))),
            "selected_faces": int(
                len(selection["quads"]) + len(selection["triangles"])
            ),
            "selected_cells": int(len(selection["selected_cell_ids"])),
            "base_cells": int(len(selection["base_cell_ids"])),
            "circle_cells": int(len(selection["circle_cell_ids"])),
            "minimum_course_height_m": float(
                selection["minimum_course_height_m"]
            ),
            "maximum_base_course_height_m": float(
                selection["maximum_base_course_height_m"]
            ),
            "center_y_m": float(selection["center_y_m"]),
            "center_z_m": float(selection["center_z_m"]),
            "radius_m": float(selection["radius_m"]),
        }
        manifest["wall_element_bodies"] = element_report
        manifest["wall_joint_selection"] = element_report["selection"]
        from Aster.dam_joint_baseline import with_joints

        contact_rows = int(
            arrays["wall_element_joint_first_tri3_row"]
        )
        full_joint_slave = np.asarray(
            arrays["joint_slave_tri3"], dtype=np.int64
        ).copy()
        full_joint_master = np.asarray(
            arrays["joint_master_tri3"], dtype=np.int64
        ).copy()
        full_joint_coefficients = np.asarray(
            arrays["joint_coefficients_n_per_m3"], dtype=float
        ).copy()
        base_input = dict(arrays)
        base_input["joint_slave_tri3"] = full_joint_slave[:contact_rows]
        base_input["joint_master_tri3"] = full_joint_master[:contact_rows]
        base_input["joint_coefficients_n_per_m3"] = (
            full_joint_coefficients[:contact_rows]
        )
        base_result = {
            key: np.asarray(value)
            for key, value in with_joints(base_input).items()
        }
        arrays = base_result
        arrays["joint_slave_tri3"] = full_joint_slave
        arrays["joint_master_tri3"] = full_joint_master
        arrays["joint_coefficients_n_per_m3"] = (
            full_joint_coefficients
        )
        arrays["wall_foundation_joint_count"] = np.asarray(
            len(arrays["penta6_joints"]), dtype=np.int64
        )
    elif element_report.get("model") != "spring":
        raise AllJointCohesiveError(
            "All-joint cohesive cracking requires geometry.wall.element_joints"
        )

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
    internal_tri_joints = np.asarray(
        arrays["wall_element_joint_penta6"], dtype=np.int64
    ).reshape(-1, 6)
    foundation_joints = np.asarray(
        arrays.get("penta6_joints", ()), dtype=np.int64
    ).reshape(-1, 6)
    tri_joints = np.vstack((
        internal_tri_joints,
        foundation_joints,
    )).reshape(-1, 6) if len(foundation_joints) else internal_tri_joints
    arrays["hexa8_joints"] = quad_joints
    arrays["quad8_joints"] = quad_joints
    arrays["penta6_joints"] = tri_joints
    joint_count = len(quad_joints) + len(tri_joints)
    internal_body_pairs = np.asarray(
        arrays["wall_element_joint_body_pairs"], dtype=np.int64
    ).reshape(-1, 2)
    body_pairs = np.vstack((
        internal_body_pairs,
        np.tile(
            np.asarray([1, 3], dtype=np.int64),
            (len(foundation_joints), 1),
        ),
    )) if len(foundation_joints) else internal_body_pairs
    cell_pairs = np.vstack((
        np.asarray(
            arrays["wall_element_joint_cell_pairs"], dtype=np.int64
        ).reshape(-1, 2),
        np.column_stack((
            _wall_face_owner_indices(
                arrays, foundation_joints[:, 3:6]
            ),
            np.full(len(foundation_joints), -1, dtype=np.int64),
        )),
    ))
    arrays["wall_element_joint_cell_pairs"] = cell_pairs
    arrays["wall_foundation_joint_mask"] = np.concatenate((
        np.zeros(len(quad_joints) + len(internal_tri_joints), dtype=bool),
        np.ones(len(foundation_joints), dtype=bool),
    ))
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
    arrays["continuation_active_faces"] = np.zeros(
        joint_count, dtype=bool
    )

    kept = np.flatnonzero(external).tolist()
    source_springs = manifest.get("wall_foundation_springs", [])
    legacy_manifest = len(source_springs) == len(spring_names)
    if kept and not source_springs:
        raise AllJointCohesiveError(
            "Manifest spring entries do not match baseline arrays"
        )
    retained_springs = []
    for new_row, old_row in enumerate(kept):
        if legacy_manifest:
            entry = dict(source_springs[old_row])
        else:
            entry = {
                "interface": str(arrays["interface_names"][new_row]),
                "tributary_area_m2": float(
                    arrays["wall_foundation_tributary_area_m2"][new_row]
                ),
                "stiffness_n_per_m": np.asarray(
                    arrays["interface_stiffness_n_per_m"][new_row],
                    dtype=float,
                ).tolist(),
            }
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
    source_config_path = Path(manifest["source_config"])
    crack_water_pressure = bool(
        (source_config.get("damage_selection") or {}).get(
            "crack_water_pressure", False
        )
    )
    if crack_water_pressure:
        from Aster.hydraulic_loads import CRACK_WATER_SETTINGS
        cohesive_manifest["hydraulic_loads"] = dict(CRACK_WATER_SETTINGS)
    controls = (
        ((source_config.get("fracture_debug") or {}).get("aster"))
        or {}
    )
    candidate_limit = int(
        controls.get("jointing_maximum_candidate_joints", 100000)
    )
    active_limit = int(
        controls.get("jointing_maximum_active_joints", 100000)
    )
    activation_batch_size = int(
        controls.get("jointing_activation_batch_size", 1)
    )
    med_archive_interval = int(
        controls.get("jointing_med_archive_interval", 1)
    )
    if (
        candidate_limit < 1
        or active_limit < 1
        or activation_batch_size < 1
        or med_archive_interval < 1
    ):
        raise AllJointCohesiveError(
            "Jointing candidate, active, batch and archive limits "
            "must be positive"
        )
    candidate_limit = max(candidate_limit, int(joint_count))
    active_limit = max(active_limit, int(joint_count), candidate_limit)
    round_limit = int(
        controls.get(
            "jointing_maximum_rounds",
            max(
                int(controls.get("adaptive_rounds", 256)),
                int(np.ceil(joint_count / activation_batch_size)),
            ),
        )
    )
    if round_limit < 1:
        raise AllJointCohesiveError(
            "The adaptive activation round limit must be positive"
        )
    required_rounds = int(
        np.ceil(joint_count / activation_batch_size)
    )
    round_limit = max(round_limit, required_rounds)
    candidate_mask = _selected_candidate_mask(
        baseline_dir, arrays, candidate_limit
    )
    source_rows = np.asarray(arrays["source_cell_rows"], dtype=np.int64)
    owner_cells = np.unique(np.asarray(
        arrays["wall_element_joint_cell_pairs"], dtype=np.int64
    )[candidate_mask].ravel())
    damaged_owner_cells = np.unique(np.concatenate((
        owner_cells,
        np.asarray(
            arrays.get("jointing_base_cell_ids", ()),
            dtype=np.int64,
        ),
    )))
    damaged_owner_cells = damaged_owner_cells[
        (damaged_owner_cells >= 0)
        & (damaged_owner_cells < len(source_rows))
    ]
    wall_crest_count = sum(
        len(arrays.get(key, ()))
        for key in (
            "hexa8_wall",
            "tetra4_wall",
            "hexa8_crest",
            "tetra4_crest",
        )
    )
    if (
        np.any(damaged_owner_cells >= wall_crest_count)
    ):
        raise AllJointCohesiveError(
            "Selected joint owners do not map to wall/crest source cells"
        )
    damaged_cells = np.zeros(len(source_rows), dtype=bool)
    damaged_cells[damaged_owner_cells] = True
    arrays["damaged_cells"] = damaged_cells
    arrays["damaged_joint_faces"] = candidate_mask.copy()
    damaged_properties = (
        (source_config.get("damage_selection") or {}).get(
            "damaged_element_properties"
        )
    )
    if not isinstance(damaged_properties, dict):
        raise AllJointCohesiveError(
            "Adaptive Jointing requires "
            "damage_selection.damaged_element_properties"
        )
    assignment = {
        "name": "DAMAGED_CONCRETE",
        "properties": dict(damaged_properties),
        "selected_source_rows": source_rows[
            damaged_owner_cells
        ].astype(int).tolist(),
        "selected_cells": int(len(damaged_owner_cells)),
        "scope": (
            "first two wall courses above the foundation plus the "
            "selected Y-Z element circle"
        ),
    }
    cohesive_manifest["joints"] = {
        "group": "JOINTS",
        "cells": int(joint_count),
        "candidate_faces": int(joint_count),

        "jointing_candidate_faces": int(candidate_mask.sum()),
        "joint_selection": manifest.get("wall_joint_selection"),
        "wall_foundation_joint_count": int(
            arrays.get("wall_foundation_joint_count", 0)
        ),
        "source": "selected_wall_element_interfaces",
    }
    arrays["continuation_face_owners"] = np.asarray(
        arrays["wall_element_joint_cell_pairs"], dtype=np.int64
    ).reshape(-1, 2).copy()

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
        "tensile_strength_pa": float(
            damaged_properties["tensile_strength_pa"]
        ),
        "fracture_energy_j_m2": float(
            damaged_properties["cohesive_fracture_energy_j_m2"]
        ),
    }
    material = base_inputs["material"]["concrete"]
    joint = joint_parameters(
        arrays,
        faces,
        summary,
        float(damaged_properties["youngs_modulus"]),
        float(damaged_properties["poisson_ratio"]),
    )
    joint["intact_joint"] = joint_parameters(
        arrays,
        faces,
        {
            "tensile_strength_pa": float(
                concrete["tensile_strength_pa"]
            ),
            "fracture_energy_j_m2": float(
                concrete["cohesive_fracture_energy_j_m2"]
            ),
        },
        float(material["youngs_modulus_pa"]),
        float(material["poissons_ratio"]),
    )
    joint.update({
        "has_joints": True,
        "candidate_face_count": int(joint_count),
        "material_assignment": assignment,
        "damaged_joint_count": int(candidate_mask.sum()),
        "solver_controls": (
            ((source_config.get("fracture_debug") or {}).get("aster"))
            or {}
        ),
        "crack_water_pressure": crack_water_pressure,
        "stop_overload_on_opening": False,
    })
    target_pa = float(
        (source_config.get("residual_target_tensile_stress_pa"))
    )
    joint["continuation"] = {
        "arrays_path": str(
            (output_dir / SPLIT_ARRAYS_NAME).resolve()
        ),
        "maximum_rounds": int(round_limit),
        "maximum_active_joints": int(joint_count),
        "activation_batch_size": int(activation_batch_size),
        "maximum_candidate_joints": int(candidate_limit),
        "configured_maximum_candidate_joints": int(
            controls.get(
                "jointing_maximum_candidate_joints", 100000
            )
        ),
        "med_archive_interval": int(med_archive_interval),
        "candidate_joint_count": int(candidate_mask.sum()),
        "target_pa": target_pa,
        "cracked_baseline_target_pa": float(
            source_config.get(
                "cracked_baseline_target_tensile_stress_pa",
                target_pa,
            )
        ),
        "skip_cracked_baseline": True,
        "youngs_modulus_pa": float(
            damaged_properties["youngs_modulus"]
        ),
        "poissons_ratio": float(damaged_properties["poisson_ratio"]),
    }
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
            "selection_enabled": _jointing_selection_enabled(source_config),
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
        "wall_foundation_joint_count": int(
            arrays.get("wall_foundation_joint_count", 0)
        ),
        "joint_selection": manifest.get("wall_joint_selection"),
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
        "analysis_kind": "selected_element_cohesive_joints",
        "solver": "Code_Aster STAT_NON_LINE",
        "engineering_validated": False,
        "candidate_faces": int(inputs["candidate_faces"]),
        "jointing_candidate_faces": int(
            (inputs.get("joint", {}).get("continuation") or {}).get(
                "candidate_joint_count", inputs["candidate_faces"]
            )
        ),
        "wall_foundation_cohesive_faces": int(
            inputs.get("wall_foundation_joint_count", 0)
        ),
        "joint_selection": inputs.get("joint_selection"),
        "requested_load_factors": inputs["load_factors"],
        "solve_status": status.get("status"),
        "crack_water_pressure": bool(joint.get("crack_water_pressure")),
        "material_assignment": joint.get("material_assignment"),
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
    continuation = (joint.get("continuation") or {})
    continuation_rounds = status.get("continuation_rounds") or []
    final_round = continuation_rounds[-1] if continuation_rounds else {}
    stop_reason = status.get("continuation_stop_reason")
    stop_labels = {
        "residual_target_reached": "Residual stress target reached",
        "no_additional_eligible_facets":
            "No additional eligible joints",
        "iteration_limit": "Activation round limit reached",
        "active_joint_limit": "Active-joint limit reached",
        "solver_failure_or_incomplete_load":
            "Solver stopped before the requested load completed",
    }
    final_stress = final_round.get(
        "maximum_principal_tensile_stress_pa"
    )
    target_stress = continuation.get("target_pa")
    activation_complete = bool(
        status.get(
            "activation_history_complete",
            stop_reason in (
                "residual_target_reached",
                "no_additional_eligible_facets",
            ),
        )
    )
    outcome = {
        "solver_completed": status.get("status") == "completed",
        "full_reservoir_reached": bool(
            status.get("reached_water_depth_m") is not None
            and status.get("target_water_depth_m") is not None
            and status["reached_water_depth_m"]
            >= status["target_water_depth_m"]
        ),
        "activation_search_complete": activation_complete,
        "residual_target_reached": stop_reason
            == "residual_target_reached",
        "termination_reason": stop_reason,
        "termination_label": stop_labels.get(
            stop_reason,
            "Jointing solve terminated without a classified reason",
        ),
        "active_faces": int(final_round.get(
            "active_faces", continuation.get("maximum_active_joints", 0)
        )),
        "maximum_active_joints": int(
            continuation.get("maximum_active_joints", 0)
        ),
        "eligible_unresolved_faces": int(
            final_round.get("new_eligible_faces", 0)
        ),
        "final_principal_tensile_stress_pa": (
            float(final_stress) if final_stress is not None else None
        ),
        "residual_target_tensile_stress_pa": (
            float(target_stress) if target_stress is not None else None
        ),
        "warnings": list(status.get("activation_warnings", [])),
        "peak_cell_assessment": dict(
            final_round.get("residual_tension_assessment") or {}
        ),
    }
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
        jointing_outcome=outcome,
        active_candidate_faces=outcome["active_faces"],
        activation_history_complete=activation_complete,
        continuation_stop_reason=stop_reason,
        maximum_principal_tensile_stress_pa=(
            outcome["final_principal_tensile_stress_pa"]
        ),
        residual_target_tensile_stress_pa=(
            outcome["residual_target_tensile_stress_pa"]
        ),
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
    jointing_selection_path: Path | None = None,
) -> dict:
    """Prepare, solve and report the native all-element cohesive stage."""
    from Aster.automatic_cohesive import solve

    prepared = prepare(
        baseline_dir, output_dir, jointing_selection_path
    )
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
    parser.add_argument("--jointing-selection", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(
        run(
            arguments.baseline_dir,
            arguments.output_dir,
            arguments.time_limit_s,
            arguments.jointing_selection,
        ),
        indent=2,
    ))
