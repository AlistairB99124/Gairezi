"""Select and prepare wall facets from accepted Code_Aster elastic displacement.

No supporting solver is invoked and no nonlinear result is produced here.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from Aster.automatic_cohesive import file_hash
from Elmer.model_config import (
    cohesive_selected_target_range_pa,
    cracked_baseline_target_tensile_stress_pa,
    residual_target_tensile_stress_pa,
)
from FEniCSx.automatic_cracking import candidate_region, region_cell_stresses, region_candidate_faces
from FEniCSx.automatic_cracking import maximum_overload_factor
from FEniCSx.automatic_screening import (COMPLETED, config_digest, crack_base, crack_thickness,
                                         lift_joints, max_damage_count, screen_cells, selection_enabled)
from FEniCSx.fracture_topology import split_interior_wall_faces
from FEniCSx.lift_joints import lift_joint_settings

PREPARED = "prepared_aster_candidates"
BASELINE_FILES = ("mesh_manifest.json", "run_manifest.json", "three_body_mesh_arrays.npz",
                  "aster_full_displacement.npz")


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def apply_cohesive_selection_range(
    config: dict,
    result: dict,
    principal_stress_pa: np.ndarray,
    source_rows: np.ndarray,
    source_stage: dict | None = None,
) -> dict | None:
    bounds = cohesive_selected_target_range_pa(config)
    if bounds is None:
        return None
    lower_pa, upper_pa = bounds
    stress = np.asarray(principal_stress_pa, dtype=float)
    rows = np.asarray(source_rows, dtype=np.int64)
    if stress.shape != rows.shape or not np.isfinite(stress).all():
        raise ValueError(
            "Cohesive selected-stress range requires one finite principal stress "
            "per wall source row"
        )
    selected = (stress >= lower_pa) & (stress <= upper_pa)
    selected_rows = rows[selected]
    peak_index = int(np.argmax(stress))
    selection = dict(result.get("selection") or {})
    selection.update(
        rule=(
            "fixed cohesive-bank eligibility: wall-cell maximum principal "
            "tensile stress in the inclusive configured selection range"
        ),
        selected_source_rows=selected_rows.tolist(),
        selected_cells=int(selected.sum()),
        threshold_range_pa=[lower_pa, upper_pa],
    )
    result["selection"] = selection
    result["cohesive_selection"] = {
        "lower_pa": lower_pa,
        "upper_pa": upper_pa,
        "inclusive": True,
        "wall_only": True,
        "purpose": (
            "Fixed cohesive-bank eligibility: select wall cells in range; "
            "selection does not force crack opening"
        ),
        "stress_metric": "maximum principal wall-cell tensile stress (Pa)",
        "source_stage": source_stage or {
            "name": "accepted_intact_aster_screen",
        },
        "selected_cells": int(selected.sum()),
        "excluded_below_lower_cells": int(np.count_nonzero(stress < lower_pa)),
        "excluded_above_upper_cells": int(np.count_nonzero(stress > upper_pa)),
        "selected_source_rows": selected_rows.tolist(),
        "maximum_principal_tensile_stress_pa": float(stress.max()),
        "peak_source_row": int(rows[peak_index]),
    }
    return result["cohesive_selection"]


def cohesive_screening_stage(baseline: Path) -> dict:
    manifest_path = baseline / "mesh_manifest.json"
    if not manifest_path.is_file():
        return {"name": "accepted_intact_aster_screen"}
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    reservoir = manifest.get("reservoir_elastic_screening")
    if isinstance(reservoir, dict):
        return {
            "name": "final_reservoir_depth_intact_aster_screen",
            **reservoir,
        }
    if manifest.get("apply_hydraulic") is False:
        return {"name": "gravity_only_intact_aster_screen"}
    return {"name": "accepted_intact_aster_screen"}


def merge_screenings(
    design: Path, gravity: Path, cracked_baseline_target_pa: float = 500000.0
) -> dict:
    design_path = design / "screening.json"
    gravity_path = gravity / "screening.json"
    design_result = json.loads(design_path.read_text(encoding="utf-8"))
    gravity_result = json.loads(gravity_path.read_text(encoding="utf-8"))
    design_rows = np.asarray(
        design_result.get("selection", {}).get("selected_source_rows", ()),
        dtype=np.int64,
    )
    gravity_rows = np.asarray(
        gravity_result.get("selection", {}).get("selected_source_rows", ()),
        dtype=np.int64,
    )
    selected = np.union1d(design_rows, gravity_rows)
    critical_quads = {
        tuple(sorted(map(int, face)))
        for face in (
            design_result.get("selection", {}).get("critical_quads", ())
            + gravity_result.get("selection", {}).get("critical_quads", ())
        )
    }
    critical_triangles = {
        tuple(sorted(map(int, face)))
        for face in (
            design_result.get("selection", {}).get("critical_triangles", ())
            + gravity_result.get("selection", {}).get("critical_triangles", ())
        )
    }
    design_result["selection"] = {
        **design_result.get("selection", {}),
        "rule": (
            "union of configured design-load wall candidates and gravity-only "
            f"cells above {cracked_baseline_target_pa:g} Pa principal tensile stress"
        ),
        "selected_source_rows": selected.tolist(),
        "selected_cells": int(len(selected)),
        "design_load_selected_cells": int(len(design_rows)),
        "gravity_only_selected_cells": int(len(gravity_rows)),
        "critical_quads": [list(face) for face in sorted(critical_quads)],
        "critical_triangles": [
            list(face) for face in sorted(critical_triangles)
        ],
    }
    design_result["gravity_only_screening"] = {
        "threshold_pa": cracked_baseline_target_pa,
        "selected_source_rows": gravity_rows.tolist(),
        "selected_cells": int(len(gravity_rows)),
        "maximum_principal_tensile_stress_pa":
            gravity_result["maximum_principal_tensile_stress_pa"],
        "peak_location_m": gravity_result["peak_location_m"],
    }
    write_json(design_path, design_result)
    manifest_path = design / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["screening_sha256"] = file_hash(design_path)
    manifest["gravity_screening_manifest"] = str((gravity / "manifest.json").resolve())
    manifest["gravity_screening_sha256"] = file_hash(gravity_path)
    write_json(manifest_path, manifest)
    return design_result


def baseline_inventory(baseline: Path, configuration: Path, model: Path):
    config = json.loads(configuration.read_text(encoding="utf-8"))
    manifest = json.loads((baseline / "mesh_manifest.json").read_text(encoding="utf-8"))
    run = json.loads((baseline / "run_manifest.json").read_text(encoding="utf-8"))
    if run.get("status") != "completed":
        raise ValueError("Authoritative Aster baseline is not completed")
    source_mesh = Path(manifest["source_mesh"])
    if os.name != "nt":
        from Aster.whole_model_crack import wsl_path
        source_mesh = Path(wsl_path(source_mesh))
    if source_mesh.resolve() != (model / "three_body.msh").resolve():
        raise ValueError("Aster baseline belongs to another source mesh")
    for name, digest in manifest["source_hashes"].items():
        if file_hash(model / name) != digest:
            raise ValueError(f"Aster baseline source changed: {name}")
    if config_digest(config) != config_digest(json.loads((model / "config.json").read_text(encoding="utf-8"))):
        raise ValueError("Aster baseline configuration differs from the submitted configuration")
    with np.load(baseline / "three_body_mesh_arrays.npz", allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    with np.load(baseline / "aster_full_displacement.npz", allow_pickle=False) as fields:
        if (not np.array_equal(fields["source_node_ids"], arrays["source_node_ids"])
                or not np.allclose(fields["coordinates_m"], arrays["nodes"], rtol=0., atol=1e-9)):
            raise ValueError("Full Aster displacement node identities differ from the baseline mesh")
        displacement = fields["displacement_m"].copy()
    if displacement.shape != arrays["nodes"].shape or not np.isfinite(displacement).all():
        raise ValueError("Full Aster baseline displacement must be finite at every mesh node")
    native_wall = "hexa8_wall" in arrays
    if native_wall:
        cells = np.asarray(arrays["hexa8_wall"], dtype=np.int64)
        regions = np.full(len(cells), 1, dtype=np.int64)
    else:
        cells = np.vstack((arrays["tetra4_concrete"], arrays["tetra4_bedrock"]))
        regions = np.concatenate((arrays["concrete_body_ids"], np.full(len(arrays["tetra4_bedrock"]), 2)))
    rows = arrays["source_cell_rows"]
    if native_wall:
        rows = rows[:len(cells)]
    if rows.shape != (len(cells),) or len(np.unique(rows)) != len(rows) or (not native_wall
            and not np.array_equal(np.sort(rows), np.arange(len(cells)))):
        raise ValueError("Aster baseline source-cell identities are incomplete or duplicated")
    physical = np.arange(len(arrays["nodes"]), dtype=np.int64) if native_wall else np.unique(cells)
    inverse = np.full(len(arrays["nodes"]), -1, dtype=np.int64)
    inverse[physical] = np.arange(len(physical))
    hashes = {name: file_hash(baseline / name) for name in BASELINE_FILES}
    return config, arrays["nodes"][physical], inverse[cells], regions, displacement[physical], physical, rows, hashes


def run(configuration: Path, model: Path, baseline: Path, output: Path, *,
        job_id: str, relative_tolerance: float, screening: Path | None = None,
        candidate_scope: str = "configured", continuation: bool = False,
        selection_threshold_pa: float | None = None,
        skip_cracked_baseline: bool = False,
        gravity_only_maximum_pa: float | None = None) -> dict:
    if (
        selection_threshold_pa is not None
        and (not np.isfinite(selection_threshold_pa) or selection_threshold_pa < 0)
    ):
        raise ValueError("Selection threshold must be finite and nonnegative")
    if not job_id.strip():
        raise ValueError("An explicit source job ID is required")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running_aster_preparation", "source_job_id": job_id,
                "config_digest": config_digest(json.loads(configuration.read_text(encoding="utf-8"))),
                "solver": "code_aster", "engineering_validated": False, "phase": "preparation"}
    write_json(output / "manifest.json", manifest)
    try:
        config, coordinates, cells, regions, displacement, physical, rows, hashes = baseline_inventory(
            baseline, configuration, model)
        with np.load(baseline / "three_body_mesh_arrays.npz",
                     allow_pickle=False) as stored:
            mixed_concrete = any(
                len(stored.get(key, ())) > 0
                for key in ("tetra4_wall",)
            )
        if mixed_concrete:
            return _run_mixed_native(
                configuration, baseline, output, manifest, config, job_id,
                relative_tolerance, candidate_scope, continuation, hashes,
                screening, selection_threshold_pa, skip_cracked_baseline,
                gravity_only_maximum_pa,
            )
        concrete = config["material"]["concrete"]
        target = (
            float(selection_threshold_pa)
            if selection_threshold_pa is not None
            else residual_target_tensile_stress_pa(config)
        )
        native_wall = cells.ndim == 2 and cells.shape[1] == 8
        native_stress = None
        if native_wall:
            stress_path = baseline / "aster_result_fields.npz"
            if not stress_path.is_file() and (baseline / "run" / "aster_result_fields.npz").is_file():
                stress_path = baseline / "run" / "aster_result_fields.npz"
            if not stress_path.is_file():
                raise ValueError(
                    "Native HEXA8 preparation requires native Code_Aster cell stress "
                    "(aster_result_fields.npz); P1 tetrahedral stress is not a substitute")
            with np.load(stress_path, allow_pickle=False) as fields:
                key = "wall_cell_stress_pa"
                if key not in fields.files or fields[key].shape != (len(cells), 3, 3):
                    raise ValueError("Native HEXA8 cell stress archive does not match the wall topology")
                native_stress = fields[key].copy()
            hashes = dict(hashes, **{
                str(stress_path.relative_to(baseline)): file_hash(stress_path)
            })
        if screening is None:
            if native_wall:
                from Aster.mixed_topology import native_screening
                screen = native_screening(
                    {"nodes": coordinates, "hexa8_wall": cells}, native_stress, rows,
                    target if candidate_scope == "all_overstressed"
                    else float(concrete["tensile_strength_pa"]),
                    relative_tolerance=relative_tolerance,
                    max_damage_count=(max_damage_count(config)
                                      if candidate_scope == "configured" else None))
                result = {key: value for key, value in screen.items() if not key.startswith("_")}
                stress = native_stress
            else:
                stress = region_cell_stresses(coordinates, cells, regions, displacement, config["material"])
                result = screen_cells(stress, regions, rows, coordinates, cells,
                                  float(concrete["tensile_strength_pa"]),
                                  relative_tolerance=relative_tolerance,
                                  max_damage_count=(max_damage_count(config)
                                                    if candidate_scope == "configured" else None),
                                  crack_base=(crack_base(config) if candidate_scope == "configured" else False),
                                  selection_enabled=selection_enabled(config),
                                  crack_thickness=(crack_thickness(config)
                                                   if candidate_scope == "configured" else None),
                                  lift_joints=(lift_joints(config)
                                               if candidate_scope == "configured" else None))
            result.update(source_job_id=job_id, config_digest=manifest["config_digest"],
                          solver="code_aster", stress_association="raw P1 cell stress from accepted Aster displacement",
                          verified_baseline_source_sha256=hashes,
                          cohesive_fracture_energy_j_m2=concrete.get("cohesive_fracture_energy_j_m2"),
                          cohesive_fracture_energy_provenance="user-supplied; not independently verified",
                          configuration_sha256=file_hash(configuration))
            wall = regions == 1
            wall_principal = np.linalg.eigvalsh(stress[wall])[:, -1]
            residual_rows = rows[wall][wall_principal > target]
            wall_nodes = np.unique(cells[wall])
            result["residual_tension_assessment"] = {
                "threshold_pa": target,
                "maximum_principal_tensile_stress_pa": float(wall_principal.max()),
                "peak_centroid_xyz_m": result["peak_location_m"],
                "wall_cells_above_threshold": int(np.count_nonzero(wall_principal > target)),
                "source_rows_above_threshold": residual_rows.tolist(),
                "maximum_wall_displacement_m": float(np.linalg.norm(displacement[wall_nodes], axis=1).max()),
                "scope": "all wall P1 cells; accepted elastic baseline at design load",
            }
            if (
                candidate_scope == "all_overstressed"
                and not native_wall
                and "residual_target_tensile_stress_pa" in config
            ):
                selected_rows = residual_rows if selection_enabled(config) else np.empty(0, dtype=np.int64)
                result["selection"] = {
                    "rule": "wall-cell maximum principal tensile stress strictly exceeds the residual target",
                    "enabled": selection_enabled(config),
                    "selected_source_rows": selected_rows.tolist(),
                    "selected_cells": len(selected_rows),
                    "threshold_pa": target,
                }
            if candidate_scope == "all_overstressed":
                apply_cohesive_selection_range(
                    config,
                    result,
                    wall_principal,
                    rows[wall],
                    cohesive_screening_stage(baseline),
                )
            if lift_joints(config) is not None and result["selection"].get("lift_joints") is not None:
                # Fail here, before any solve is spent, if the lift-joint law cannot be given a
                # joint at least as stiff as the elements beside it (same measure as native.prepare).
                from Aster.automatic_cohesive import JOINT_PENALTY_FACTOR, CorroborationError, lift_joint_parameters
                recorded = result["selection"]["lift_joints"]
                neighbour = float(concrete["youngs_modulus"]) / float(recorded["mean_facet_edge_m"])
                try:
                    lift_joint_parameters(recorded, JOINT_PENALTY_FACTOR * neighbour, neighbour)
                except CorroborationError as error:
                    raise ValueError(str(error)) from error
            properties = ((config.get("damage_selection") or {}).get("damaged_element_properties")
                          if candidate_scope == "configured" else None)
            joints = lift_joints(config) if candidate_scope == "configured" else None
            if properties is not None or joints is not None:
                assignment = {"selected_source_rows": result["selection"]["selected_source_rows"]}
                scope = []
                if properties is not None:
                    assignment["properties"] = properties
                    scope.append("degraded material on the exact selected wall/foundation volume cells "
                                 "(baseline and unselected cells unchanged)")
                if joints is not None:
                    assignment["joint_properties"] = result["selection"]["lift_joints"]
                    scope.append("weak construction-joint law on the selected band's near-horizontal facets")
                if properties is None:
                    scope.append("every element keeps the intact concrete")
                assignment["scope"] = "; ".join(scope)
                result["material_assignment"] = assignment
            write_json(output / "screening.json", result)
            manifest.update(status=COMPLETED, screening_sha256=file_hash(output / "screening.json"))
        else:
            accepted = json.loads((screening / "manifest.json").read_text(encoding="utf-8"))
            result = json.loads((screening / "screening.json").read_text(encoding="utf-8"))
            if (accepted.get("status") != COMPLETED or accepted.get("source_job_id") != job_id
                    or accepted.get("screening_sha256") != file_hash(screening / "screening.json")
                    or result.get("config_digest") != manifest["config_digest"]
                    or result.get("solver") != "code_aster"
                    or result.get("verified_baseline_source_sha256") != hashes):
                raise ValueError("Candidate preparation requires this exact current Aster screening")
            if candidate_scope not in ("all_overstressed", "configured"):
                raise ValueError(f"Unsupported Aster candidate scope: {candidate_scope}")
            disabled = result["selection"].get("enabled") is False
            if disabled:
                selected_rows = np.empty(0, dtype=np.int64)
            elif candidate_scope == "all_overstressed":
                selected_rows = np.asarray(
                    result["selection"]["selected_source_rows"]
                    if native_wall else
                    result["residual_tension_assessment"]["source_rows_above_threshold"]
                    if "residual_target_tensile_stress_pa" in config
                    else result["overstressed_source_rows"],
                    dtype=np.int64,
                )
            elif candidate_scope == "configured":
                selected_rows = np.asarray(result["selection"]["selected_source_rows"], dtype=np.int64)
            overload_factor = maximum_overload_factor(config)
            # A disabled selection is an intentional control run: no candidates regardless
            # of facet stress, so neither overload screening nor empty-selection errors apply.
            if (not native_wall and candidate_scope == "configured" and not len(selected_rows) and not disabled
                    and result["facet_check"]["critical_facets"] == 0 and overload_factor > 1):
                stress = region_cell_stresses(coordinates, cells, regions, displacement, config["material"])
                overload = screen_cells(stress * overload_factor, regions, rows, coordinates, cells,
                                        float(concrete["tensile_strength_pa"]), relative_tolerance=relative_tolerance,
                                        max_damage_count=max_damage_count(config), crack_base=crack_base(config),
                                        crack_thickness=crack_thickness(config))
                selected_rows = np.asarray(overload["selection"]["selected_source_rows"], dtype=np.int64)
                if not len(selected_rows) and overload["facet_check"]["critical_facets"] > 0:
                    raise ValueError(overload["selection"].get("message") or "Overload candidate selection is empty")
            if (candidate_scope == "configured" and not len(selected_rows) and not disabled
                    and result["facet_check"]["critical_facets"] > 0):
                raise ValueError(result["selection"].get("message") or "Aster candidate selection is empty")
            if np.any(selected_rows < 0):
                raise ValueError("Aster screening selected no valid wall cells")
            lookup = {int(row): index for index, row in enumerate(rows)}
            if any(int(row) not in lookup for row in selected_rows):
                raise ValueError("Aster screening selected source rows absent from the wall")
            selected = np.asarray([lookup[int(row)] for row in selected_rows], dtype=np.int64)
            eligible_regions = (1,) if candidate_scope == "all_overstressed" else (1, 3)
            if not np.all(np.isin(regions[selected], eligible_regions)):
                raise ValueError("Aster screening selected cells outside the wall and foundation")
            # Continuation needs dormant faces around the initial critical set. Otherwise
            # stress redistributed after the first crack has no mesh on which to grow.
            configured_range = result.get("cohesive_selection") is not None
            requested_rings = 2 if continuation and not configured_range else 0
            rings = requested_rings
            if native_wall:
                from Aster.mixed_topology import candidate_faces as native_candidate_faces
                from Aster.mixed_topology import candidate_region as native_candidate_region
                initial_membership = native_candidate_region(cells, selected, 0)
                selected_faces = native_candidate_faces(
                    cells, initial_membership
                )
                initial_faces = selected_faces
                critical_quads = result["selection"].get("critical_quads")
                if candidate_scope == "all_overstressed" and critical_quads:
                    initial_faces = np.asarray(
                        critical_quads, dtype=np.int64
                    ).reshape(-1, 4)
                faces = (
                    initial_faces
                    if rings == 0 and not configured_range
                    else native_candidate_faces(
                        cells,
                        initial_membership
                        if rings == 0
                        else native_candidate_region(
                            cells, selected, rings
                        ),
                    )
                )
            else:
                initial_membership = candidate_region(cells, regions, selected, 0)
                selected_faces = region_candidate_faces(
                    cells, regions, initial_membership
                )
                initial_faces = selected_faces
                faces = (
                    initial_faces
                    if rings == 0 and not configured_range
                    else region_candidate_faces(
                        cells,
                        regions,
                        initial_membership
                        if rings == 0
                        else candidate_region(
                            cells, regions, selected, rings
                        ),
                    )
                )
            if continuation:
                if candidate_scope != "all_overstressed":
                    raise ValueError("Fixed-mesh continuation requires wall-only production selection")
            while len(faces) > 20000 and rings > 0:
                rings -= 1
                membership = (native_candidate_region(cells, selected, rings) if native_wall
                             else candidate_region(cells, regions, selected, rings))
                faces = (native_candidate_faces(cells, membership) if native_wall
                         else region_candidate_faces(cells, regions, membership))
            maximum_faces = int(((config.get("fracture_debug") or {}).get("aster") or {}).get(
                "maximum_candidate_facets", 20000))
            if len(faces) > maximum_faces:
                raise ValueError(
                    f"Cohesive candidate resource limit: {len(faces)} wall facets would generate "
                    f"{(1 if native_wall else 3) * len(faces)} joint patches, exceeding the configured limit of "
                    f"{maximum_faces} facets. No candidates were truncated; review the material "
                    "strength and mesh or increase the limit only with sufficient resources."
                )
            if not len(faces) and len(selected):
                raise ValueError("Selected wall cells have no interior candidate facets")
            if native_wall:
                from Aster.mixed_topology import split_wall_faces
                split = split_wall_faces(coordinates, cells, faces) if len(faces) else None
            else:
                split = (split_interior_wall_faces(coordinates, cells, regions, faces, drop_fully_tied=True)
                         if len(faces) else None)
            continuation_arrays = {}
            if continuation:
                initial_keys = {tuple(sorted(face)) for face in initial_faces.tolist()}
                continuation_arrays = {
                    "continuation_active_faces": np.asarray(
                        (
                            [tuple(sorted(face)) in initial_keys
                             for face in split.source_faces.tolist()]
                            if split is not None else []
                        ),
                        dtype=bool,
                    ),
                    "continuation_face_owners": (
                        split.adjacent_cells
                        if split is not None
                        else np.empty((0, 2), dtype=np.int64)
                    ),
                }
            energy = concrete.get("cohesive_fracture_energy_j_m2")
            properties = ((config.get("damage_selection") or {}).get("damaged_element_properties")
                          if candidate_scope == "configured" else None)
            joints = lift_joints(config) if candidate_scope == "configured" else None
            if properties is not None:
                energy = properties["cohesive_fracture_energy_j_m2"]
            if (isinstance(energy, bool) or not isinstance(energy, (int, float))
                    or not np.isfinite(energy) or energy <= 0):
                raise ValueError("A positive supplied cohesive fracture energy is required")
            lift_faces = None
            if joints is not None:
                # The screening recorded the lift planes as sorted source-node triples; the
                # candidate faces are the same sorted triples, so membership is exact.
                recorded = result["selection"].get("lift_joints")
                if not isinstance(recorded, dict) or not recorded.get("source_faces"):
                    raise ValueError("The Aster screening has no lift-joint facets although lift_joints are configured")
                lift_settings = lift_joint_settings(joints)
                planes = {tuple(face) for face in recorded["source_faces"]}
                source_faces = (np.sort(np.asarray(split.source_faces, dtype=np.int64), axis=1)
                                if split is not None else np.empty((0, 3), dtype=np.int64))
                lift_faces = np.array([tuple(face) in planes for face in source_faces.tolist()], dtype=bool)
                if int(lift_faces.sum()) != len(planes):
                    raise ValueError(
                        f"{int(lift_faces.sum())} candidate facets match the screening's {len(planes)} lift planes; "
                        "the prepared candidates must contain every lift-joint facet")
            if split is None:
                minus = plus = np.empty((0, 4 if native_wall else 3), dtype=np.int64)
                areas = np.empty(0)
            elif native_wall:
                minus = plus = split.source_faces
                xyz = coordinates[minus]
                areas = .5 * (
                    np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1)
                    + np.linalg.norm(np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 0]), axis=1))
            else:
                minus, plus, areas = split.faces.minus, split.faces.plus, split.faces.areas
            cohesive_selection = result.get("cohesive_selection")
            np.savez_compressed(output / "cohesive_state.npz",
                                coordinates_m=split.coordinates_m if split is not None else coordinates,
                                parent_node_ids=physical[split.parent_node_ids] if split is not None else physical,
                                minus=minus,
                                plus=plus,
                                areas_m2=areas,
                                **continuation_arrays,
                                **({"lift_joint_faces": lift_faces} if lift_faces is not None else {}))
            result = {"status": PREPARED, "outcome": "candidates_prepared", "accepted": False,
                      "solver": "code_aster", "source_job_id": job_id,
                      "config_digest": manifest["config_digest"], "engineering_validated": False,
                      "screening_sha256": file_hash(screening / "screening.json"),
                      "peak_location_m": result.get("peak_location_m"),
                      "baseline_sha256": hashes, "load_factor": 1.,
                      "maximum_overload_factor": overload_factor,
                      "tensile_strength_pa": float(concrete["tensile_strength_pa"]),
                      "fracture_energy_j_m2": float(energy), "candidate_faces": len(split.source_faces) if split is not None else 0,
                      "candidate_basis": ((
                          "wall cells in the configured inclusive cohesive stress "
                          "selection range; eligibility does not force opening"
                          if cohesive_selection is not None else
                          "wall cells whose maximum principal tensile stress exceeds "
                          "the residual_target_tensile_stress_pa completion threshold; "
                          "material strength is unchanged"
                          if "residual_target_tensile_stress_pa" in config else
                          "all wall cells exceeding the configured concrete tensile strength"
                      )
                                          if candidate_scope == "all_overstressed" else
                                          ("design-load screening, with neighbour rings where uncapped"
                                          if len(result["selection"]["selected_source_rows"]) else
                                          ("damage selection disabled: control preparation with no candidates"
                                           if result["selection"].get("enabled") is False else
                                           "proportional maximum-overload screening; no eligible facets means native elastic steps"))),
                      "outcome_basis": "Preparation only; native Aster nonlinear equilibrium is still required"}
            if cohesive_selection is not None:
                result["cohesive_selection"] = cohesive_selection
            if "residual_target_tensile_stress_pa" in config:
                result["residual_target_tensile_stress_pa"] = target
            if continuation:
                result["continuation"] = {
                    "maximum_rounds": int(((config.get("fracture_debug") or {}).get("aster") or {}).get(
                        "adaptive_rounds", 1)),
                    "target_pa": residual_target_tensile_stress_pa(config),
                    "cracked_baseline_target_pa":
                        cracked_baseline_target_tensile_stress_pa(config),
                    "skip_cracked_baseline": bool(skip_cracked_baseline),
                    "gravity_only_maximum_principal_tensile_stress_pa": (
                        None
                        if gravity_only_maximum_pa is None
                        else float(gravity_only_maximum_pa)
                    ),
                    "initial_active_faces": int(
                        continuation_arrays["continuation_active_faces"].sum()
                    ),
                    "fixed_bank_cell_rings": rings,
                    "scope": (
                        "fixed bank around currently overstressed wall cells; "
                        "initially critical facets are active"
                    ),
                }
            result["solver_controls"] = {
                key: value for key, value in ((config.get("fracture_debug") or {}).get("aster") or {}).items()
                if key in {
                    "loading_mode", "water_depth_start_m", "water_depth_increment_m",
                    "load_factor_start", "load_increment", "maximum_iterations", "relative_residual_tolerance",
                    "line_search_iterations", "subdivision_levels", "adaptive_rounds",
                    "whole_wall_tension_tolerance_pa"}
            }
            from Elmer.reservoir_loading import reservoir_loading
            loading = reservoir_loading(config)
            if loading is not None:
                result["reservoir_loading"] = dict(
                    loading.metadata(), water_depth_targets_m=loading.targets(),
                    selection_enabled=selection_enabled(config))
            if properties is not None or joints is not None:
                assignment = {"selected_source_rows": selected_rows.tolist()}
                scope = []
                if properties is not None:
                    assignment["properties"] = properties
                    scope.append("degraded material on the exact selected wall/foundation volume cells")
                    result["tensile_strength_pa"] = properties["tensile_strength_pa"]
                if joints is not None:
                    assignment["joint_properties"] = {
                        **recorded, "source_faces": None,
                        **{key: lift_settings[key] for key in ("alpha", "pena_contact", "law")}}
                    scope.append("weak construction-joint law on the selected band's near-horizontal facets")
                    result["lift_joint_faces"] = int(lift_faces.sum())
                if properties is None:
                    scope.append("every element keeps the intact concrete")
                assignment["scope"] = "; ".join(scope)
                result["material_assignment"] = assignment
            friction = (config.get("damage_selection") or {}).get("damaged_joint_friction")
            result["crack_water_pressure"] = (config.get("damage_selection") or {}).get("crack_water_pressure", False)
            if friction is not None:
                if properties is None:
                    raise ValueError("damaged_joint_friction requires damaged_element_properties")
                result["damaged_joint_friction"] = friction
            degradation = (config.get("damage_selection") or {}).get("support_degradation")
            if degradation is not None and selection_enabled(config):
                # Applied only in the cracked solve (automatic_cohesive.prepare); the
                # control run (enabled false) keeps the intact supports.
                result["support_degradation"] = degradation
            write_json(output / "summary.json", result)
            manifest.update(status=PREPARED, summary_sha256=file_hash(output / "summary.json"),
                            candidate_state_sha256=file_hash(output / "cohesive_state.npz"))
        manifest["phase"] = None
        write_json(output / "manifest.json", manifest)
        return result
    except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        manifest.update(status="failed_aster_preparation", error=f"{type(error).__name__}: {error}")
        write_json(output / "manifest.json", manifest)
        raise


def _run_mixed_native(
    configuration: Path, baseline: Path, output: Path, manifest: dict,
    config: dict, job_id: str, relative_tolerance: float,
    candidate_scope: str, continuation: bool, hashes: dict,
    screening: Path | None, selection_threshold_pa: float | None,
    skip_cracked_baseline: bool = False,
    gravity_only_maximum_pa: float | None = None,
) -> dict:
    from Aster.mixed_topology import (
        MixedNativeSplit,
        mixed_interior_faces,
        mixed_native_screening,
        split_mixed_wall_faces,
    )

    with np.load(baseline / "three_body_mesh_arrays.npz",
                 allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    with np.load(baseline / "aster_full_displacement.npz",
                 allow_pickle=False) as fields:
        coordinates = np.asarray(fields["coordinates_m"], dtype=float)
        displacement = np.asarray(fields["displacement_m"], dtype=float)
    stress_path = baseline / "aster_result_fields.npz"
    if not stress_path.is_file() and (baseline / "run" / "aster_result_fields.npz").is_file():
        stress_path = baseline / "run" / "aster_result_fields.npz"
    if not stress_path.is_file():
        raise ValueError("Mixed wall preparation requires native Code_Aster cell stress")
    with np.load(stress_path, allow_pickle=False) as fields:
        if "crackable_cell_stress_pa" not in fields.files:
            raise ValueError("Mixed wall cell stress archive is missing")
        stress = np.asarray(fields["crackable_cell_stress_pa"], dtype=float)
    blocks = [
        np.asarray(arrays.get(key, ()), dtype=np.int64)
        for key in ("hexa8_wall", "tetra4_wall")
        if len(arrays.get(key, ()))
    ]
    cell_count = sum(len(block) for block in blocks)
    rows = np.asarray(arrays["source_cell_rows"], dtype=np.int64)[:cell_count]
    if (stress.shape != (cell_count, 3, 3)
            or rows.shape != (cell_count,)
            or coordinates.shape != arrays["nodes"].shape
            or displacement.shape != coordinates.shape):
        raise ValueError("Mixed wall stress, rows and displacement do not match")
    concrete = config["material"]["concrete"]
    target = (
        float(selection_threshold_pa)
        if selection_threshold_pa is not None
        else residual_target_tensile_stress_pa(config)
    )
    result = mixed_native_screening(
        arrays,
        stress,
        rows,
        (
            target
            if candidate_scope == "all_overstressed"
            else float(concrete["tensile_strength_pa"])
        ),
        relative_tolerance=relative_tolerance,
        max_damage_count=(
            max_damage_count(config) if candidate_scope == "configured" else None
        ),
    )
    result = {key: value for key, value in result.items()
              if not key.startswith("_")}
    principal = np.linalg.eigvalsh(
        0.5 * (stress + stress.transpose(0, 2, 1))
    )[:, -1]
    residual_rows = rows[principal > target]
    wall_nodes = np.unique(np.concatenate([
        block.reshape(-1) for block in blocks
    ]))
    result["residual_tension_assessment"] = {
        "threshold_pa": target,
        "maximum_principal_tensile_stress_pa": float(principal.max()),
        "peak_centroid_xyz_m": result["peak_location_m"],
        "wall_cells_above_threshold": int(np.count_nonzero(principal > target)),
        "source_rows_above_threshold": residual_rows.tolist(),
        "maximum_wall_displacement_m": float(
            np.linalg.norm(displacement[wall_nodes], axis=1).max()
        ),
        "scope": "all native HEXA8/TETRA4 wall cells; accepted elastic baseline at design load",
    }
    if candidate_scope == "all_overstressed":
        apply_cohesive_selection_range(
            config,
            result,
            principal,
            rows,
            cohesive_screening_stage(baseline),
        )
    result["selection"]["threshold_pa"] = (
        target
        if candidate_scope == "all_overstressed"
        else float(concrete["tensile_strength_pa"])
    )
    screening_dir = None
    if screening is None:
        screening_dir = output
        result.update(
            source_job_id=job_id,
            config_digest=manifest["config_digest"],
            solver="code_aster",
            stress_association="native Aster HEXA8 and TETRA4 wall cell stress",
            verified_baseline_source_sha256=hashes,
            cohesive_fracture_energy_j_m2=concrete.get("cohesive_fracture_energy_j_m2"),
            cohesive_fracture_energy_provenance=(
                "user-supplied; not independently verified"
            ),
            configuration_sha256=file_hash(configuration),
        )
        write_json(output / "screening.json", result)
        manifest.update(
            status=COMPLETED,
            screening_sha256=file_hash(output / "screening.json"),
        )
        manifest["phase"] = None
        write_json(output / "manifest.json", manifest)
        return result
    else:
        screening_dir = screening
        accepted = json.loads((screening / "manifest.json").read_text(encoding="utf-8"))
        saved = json.loads((screening / "screening.json").read_text(encoding="utf-8"))
        if (accepted.get("status") != COMPLETED
                or accepted.get("screening_sha256")
                != file_hash(screening / "screening.json")
                or saved.get("config_digest") != manifest["config_digest"]):
            raise ValueError("Mixed candidate preparation requires the exact accepted screening")
        result = saved

    if candidate_scope not in ("all_overstressed", "configured"):
        raise ValueError(f"Unsupported Aster candidate scope: {candidate_scope}")
    selected_rows = np.asarray(
        result["selection"].get("selected_source_rows", ()), dtype=np.int64
    )
    lookup = {int(row): index for index, row in enumerate(rows)}
    if any(int(row) not in lookup for row in selected_rows):
        raise ValueError("Mixed screening selected a source row absent from wall")
    selected = np.asarray([lookup[int(row)] for row in selected_rows], dtype=np.int64)
    critical_quads = result["selection"].get("critical_quads", ())
    critical_triangles = result["selection"].get("critical_triangles", ())
    configured_range = result.get("cohesive_selection") is not None
    requested_rings = 2 if continuation and not configured_range else 0
    initial = split_mixed_wall_faces(arrays, selected, 0)
    if candidate_scope == "all_overstressed" and (
        critical_quads or critical_triangles
    ):
        quads = np.asarray(critical_quads, dtype=np.int64).reshape(-1, 4)
        triangles = np.asarray(critical_triangles, dtype=np.int64).reshape(-1, 3)
        all_quads, all_quad_owners, all_triangles, all_triangle_owners, _ = (
            mixed_interior_faces(arrays)
        )
        quad_lookup = {
            tuple(sorted(face)): owner
            for face, owner in zip(all_quads, all_quad_owners)
        }
        triangle_lookup = {
            tuple(sorted(face)): owner
            for face, owner in zip(all_triangles, all_triangle_owners)
        }
        initial = MixedNativeSplit(
            coordinates_m=np.asarray(arrays["nodes"], dtype=float),
            parent_node_ids=np.arange(len(arrays["nodes"]), dtype=np.int64),
            quad_faces=quads,
            quad_owners=np.asarray(
                [quad_lookup[tuple(sorted(face))] for face in quads],
                dtype=np.int64,
            ).reshape(-1, 2),
            tri_faces=triangles,
            tri_owners=np.asarray(
                [triangle_lookup[tuple(sorted(face))] for face in triangles],
                dtype=np.int64,
            ).reshape(-1, 2),
        )
    rings = requested_rings
    maximum_faces = int(((config.get("fracture_debug") or {}).get("aster") or {}).get(
        "maximum_candidate_facets", 20000))
    while True:
        split = split_mixed_wall_faces(arrays, selected, rings)
        if split.candidate_count <= maximum_faces:
            break
        if rings == 0:
            break
        rings -= 1
    if requested_rings == 0 and not configured_range:
        split = initial
    if split.candidate_count > maximum_faces:
        raise ValueError(
            f"Cohesive candidate resource limit: {split.candidate_count} mixed "
            f"mixed wall facets exceed {maximum_faces}"
        )
    initial_quad = {tuple(sorted(face)) for face in initial.quad_faces.tolist()}
    initial_tri = {tuple(sorted(face)) for face in initial.tri_faces.tolist()}
    active_faces = np.asarray([
        tuple(sorted(face)) in initial_quad for face in split.quad_faces.tolist()
    ] + [
        tuple(sorted(face)) in initial_tri for face in split.tri_faces.tolist()
    ], dtype=bool)
    face_owners = np.vstack((split.quad_owners, split.tri_owners))
    quad_points = coordinates[split.quad_faces]
    quad_areas = .5 * (
        np.linalg.norm(np.cross(
            quad_points[:, 1] - quad_points[:, 0],
            quad_points[:, 2] - quad_points[:, 0],
        ), axis=1)
        + np.linalg.norm(np.cross(
            quad_points[:, 2] - quad_points[:, 0],
            quad_points[:, 3] - quad_points[:, 0],
        ), axis=1)
    ) if len(quad_points) else np.empty(0)
    tri_points = coordinates[split.tri_faces]
    tri_areas = .5 * np.linalg.norm(np.cross(
        tri_points[:, 1] - tri_points[:, 0],
        tri_points[:, 2] - tri_points[:, 0],
    ), axis=1) if len(tri_points) else np.empty(0)
    np.savez_compressed(
        output / "cohesive_state.npz",
        coordinates_m=coordinates,
        parent_node_ids=np.arange(len(coordinates), dtype=np.int64),
        quad_minus=split.quad_faces,
        quad_plus=split.quad_faces,
        tri_minus=split.tri_faces,
        tri_plus=split.tri_faces,
        areas_m2=np.concatenate((quad_areas, tri_areas)),
        continuation_active_faces=active_faces,
        continuation_face_owners=face_owners,
    )
    result = {
        "status": PREPARED,
        "outcome": "candidates_prepared",
        "accepted": False,
        "solver": "code_aster",
        "source_job_id": job_id,
        "config_digest": manifest["config_digest"],
        "engineering_validated": False,
        "screening_sha256": file_hash(screening_dir / "screening.json"),
        "peak_location_m": result.get("peak_location_m"),
        "baseline_sha256": hashes,
        "load_factor": 1.0,
        "maximum_overload_factor": maximum_overload_factor(config),
        "tensile_strength_pa": float(concrete["tensile_strength_pa"]),
        "fracture_energy_j_m2": float(concrete["cohesive_fracture_energy_j_m2"]),
        "candidate_faces": split.candidate_count,
        "candidate_quads": len(split.quad_faces),
        "candidate_tris": len(split.tri_faces),
        "candidate_basis": (
            "wall cells in the configured inclusive cohesive stress "
            "selection range; eligibility does not force opening"
            if result.get("cohesive_selection") is not None
            else "all wall cells above residual_target_tensile_stress_pa"
        ),
        "outcome_basis": (
            "Mixed wall preparation; native nonlinear equilibrium still required"
        ),
        "residual_target_tensile_stress_pa": target,
        "continuation": {
            "maximum_rounds": int(((config.get("fracture_debug") or {}).get("aster") or {}).get(
                "adaptive_rounds", 1)),
            "target_pa": target,
            "cracked_baseline_target_pa":
                cracked_baseline_target_tensile_stress_pa(config),
            "skip_cracked_baseline": bool(skip_cracked_baseline),
            "gravity_only_maximum_principal_tensile_stress_pa": (
                None
                if gravity_only_maximum_pa is None
                else float(gravity_only_maximum_pa)
            ),
            "initial_active_faces": int(active_faces.sum()),
            "fixed_bank_cell_rings": rings,
            "scope": (
                "fixed bank around selected mixed-wall stress cells; "
                "initially critical facets are active"
            ),
        },
        "solver_controls": {
            key: value
            for key, value in ((config.get("fracture_debug") or {}).get("aster") or {}).items()
            if key in {
                "loading_mode", "water_depth_start_m", "water_depth_increment_m",
                "load_factor_start", "load_increment", "maximum_iterations",
                "relative_residual_tolerance", "line_search_iterations",
                "subdivision_levels", "adaptive_rounds",
                "whole_wall_tension_tolerance_pa",
            }
        },
    }
    if "cohesive_selection" in saved:
        result["cohesive_selection"] = saved["cohesive_selection"]
    from Elmer.reservoir_loading import reservoir_loading
    loading = reservoir_loading(config)
    if loading is not None:
        result["reservoir_loading"] = dict(
            loading.metadata(), water_depth_targets_m=loading.targets(),
            selection_enabled=selection_enabled(config),
        )
    result["crack_water_pressure"] = (config.get("damage_selection") or {}).get(
        "crack_water_pressure", False
    )
    write_json(output / "summary.json", result)
    manifest.update(
        status=PREPARED,
        summary_sha256=file_hash(output / "summary.json"),
        screening_sha256=file_hash(screening_dir / "screening.json"),
        candidate_state_sha256=file_hash(output / "cohesive_state.npz"),
    )
    manifest["phase"] = None
    write_json(output / "manifest.json", manifest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "model", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--screening", type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--relative-tolerance", type=float, required=True)
    parser.add_argument("--candidate-scope", choices=("configured", "all_overstressed"),
                        default="configured")
    args = parser.parse_args()
    run(args.config, args.model, args.baseline, args.output, job_id=args.job_id,
        relative_tolerance=args.relative_tolerance, screening=args.screening,
        candidate_scope=args.candidate_scope)


if __name__ == "__main__":
    main()
