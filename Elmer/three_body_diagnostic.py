"""Wall-on-bedrock Elmer check (bonded or stiff-spring seat); not frictional."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import numpy as np

from .bedrock_preview import configured_rock_mesh, survey_coordinates
from .model_config import (
    bedrock_analysis_mode, foundation_support, load_config, mortar_fill, rock_outer_support, validate_config,
    wall_joint_support,
)
from .regions.model_groups import (
    CREST_REGION_ID, FACE_GROUP_IDS, MORTAR_FILL_REGION_ID,
    WALL_MORTAR_BOUNDARY_IDS, joint_boundary_ids, FOUNDATION_REGION_ID,
)
from .regions.combined_structure import build_combined_structure, write_combined_gmsh
from .mesh_sizing import config_for_wall_element_size
from .regions.tetrahedral import _CELL_FACES, tetrahedralize_structure
from .structure_assembly import (
    convert_with_elmergrid, mpi_launcher, write_combined_solver_input,
)

_FOUNDATION_TRANSITION_BOUNDARY_IDS = (61, 62)


JOINT_MODELS = ("bonded", "spring")
# Boundary tags for the two sides of the wall/bedrock spring seat.
WALL_SEAT, ROCK_SEAT = 11, 12
FOUNDATION_ROCK_SEAT = 2000
ROCK_BOTTOM = 10
ELASTIC_LAYER_TAG_BASE = 100000
# Outer rock-box sides: local axis (x = across valley/banks, y = stream depth) and
# outward sign along that rock-local unit vector.
ROCK_SIDES = {13: ("x", -1.), 14: ("x", 1.), 15: ("y", -1.), 16: ("y", 1.)}
WALL_BODY, BEDROCK_BODY = 1, 2
SPRING_PAIRS = {"wall_bedrock": (WALL_SEAT, ROCK_SEAT)}
SPRING_SUPPORTS = {"wall_bedrock": "bedrock"}
WALL_JOINT_SOURCE = "geometry.wall.joint_support.spring_n_per_m3"
_ROCK_CELL_FACES = {**_CELL_FACES, 7: ((0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))}


def rock_side_faces(rock) -> dict[int, list[tuple[int, ...]]]:
    """Exterior rock faces on the four vertical box planes, in rock-local node ids.

    Every unpaired rock-cell face must be a top, bottom or side face, so a side
    support cannot silently miss part of the rock perimeter.
    """
    report = rock.report
    origin = np.asarray(report["section_origin_xy_m"], dtype=float)
    axes = {"x": np.asarray(report["across_unit_vector_xy"], dtype=float),
            "y": np.asarray(report["depth_unit_vector_xy"], dtype=float)}
    limits = {"x": report["rock_across_limits_m"], "y": report["rock_depth_limits_m"]}
    points = np.asarray(rock.points, dtype=float)
    local = {axis: (points[:, :2] - origin) @ vector for axis, vector in axes.items()}
    span = max(abs(value) for pair in limits.values() for value in pair)
    tolerance = 1e-7 * max(span, 1.)
    exterior: list[np.ndarray] = []
    for width in (3, 4):
        faces = [
            np.asarray(block, dtype=np.int64)[:, pattern]
            for kind, block in rock.blocks.items() for pattern in _ROCK_CELL_FACES[kind]
            if len(pattern) == width and len(block)
        ]
        if not faces:
            continue
        faces = np.vstack(faces)
        _, first, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
        if np.any(counts > 2):
            raise ValueError("Rock volume has non-manifold faces")
        exterior.extend(faces[first[counts == 1]])
    sides: dict[int, list[tuple[int, ...]]] = {tag: [] for tag in ROCK_SIDES}
    for face in exterior:
        for tag, (axis, sign) in ROCK_SIDES.items():
            plane = limits[axis][0 if sign < 0 else 1]
            if np.all(np.abs(local[axis][face] - plane) <= tolerance):
                sides[tag].append(tuple(int(n) for n in face))
                break
    if not all(sides.values()):
        raise ValueError(
            "Rock exterior is not a closed box: "
            f"side face counts {{tag: len(faces)}} = { {tag: len(f) for tag, f in sides.items()} }"
        )
    return sides


def rock_outer_support_report(config: dict, rock, sides: dict[int, list[tuple[int, ...]]]) -> dict[str, object]:
    """Face-wise outer rock supports shared by the Elmer SIF and FEniCSx."""
    support = rock_outer_support(config)
    if support["model"] == "fixed_bottom":
        return {"model": "fixed_bottom", "fixed_boundary_tag": ROCK_BOTTOM,
                "description": "all bottom DOFs fixed; free outer rock sides"}
    springs = support["spring_n_per_m3"]
    geometry = rock.report
    points = np.asarray(rock.points, dtype=float)
    across = np.asarray(geometry["across_unit_vector_xy"], dtype=float)
    depth = np.asarray(geometry["depth_unit_vector_xy"], dtype=float)
    faces = {str(ROCK_BOTTOM): {
        "name": "bottom", "local_axis": "z", "outward_normal": [0., 0., -1.],
        "normal_stiffness_n_per_m3": springs["z"],
        "area_m2": face_area(points, [tuple(face) for face in rock.bottom_faces]),
    }}
    for tag, (axis, sign) in ROCK_SIDES.items():
        vector = sign * (across if axis == "x" else depth)
        faces[str(tag)] = {
            "name": {13: "bank_x_min", 14: "bank_x_max", 15: "stream_y_min", 16: "stream_y_max"}[tag],
            "local_axis": axis, "outward_normal": [float(vector[0]), float(vector[1]), 0.],
            "normal_stiffness_n_per_m3": springs[axis],
            "area_m2": face_area(points, sides[tag]),
        }
    return {
        "model": "rollers",
        "description": (
            "normal-only penalty springs k*(n.u) on the rock bottom and four vertical sides; "
            "tangential motion free (roller approximation)"
        ),
        "spring_axes": "rock-box local frame: x banks, y upstream/downstream, z bottom",
        "source": "material.bedrock.support.spring_n_per_m3",
        "faces": faces,
    }


def face_area(points: np.ndarray, faces: list[tuple[int, ...]]) -> float:
    total = 0.
    for face in faces:
        p = points[list(face)]
        for i in range(1, len(face) - 1):
            total += np.linalg.norm(np.cross(p[i] - p[0], p[i + 1] - p[0])) / 2
    return float(total)


def roller_condition(number: int, tag: int, face: dict[str, object], boundary_map: dict[int, int]) -> str:
    """Elmer BC: traction = -k (n.u) n via Spring ij = k n_i n_j (Cartesian, no N-T)."""
    normal = np.asarray(face["outward_normal"], dtype=float)
    tensor = face["normal_stiffness_n_per_m3"] * np.outer(normal, normal)
    entries = "".join(
        f"    Spring {i + 1}{j + 1} = Real {tensor[i, j] + 0.:.12g}\n"
        for i in range(3) for j in range(3) if tensor[i, j] != 0.
    )
    return (
        f"Boundary Condition {number}\n"
        f"    Name = \"RockRoller_{face['name']}\"\n"
        f"    Target Boundaries(1) = {boundary_map[tag]}\n"
        f"{entries}End\n\n"
    )


def wall_joints(config: dict) -> list[dict[str, object]]:
    """Spring joints between wall thickness blocks, top to bottom (empty when bonded)."""
    support = wall_joint_support(config["geometry"]["wall"])
    if support is None:
        return []
    return [
        {
            "name": f"wall_joint_{index + 1}",
            "z_m": level_m,
            "tags": list(joint_boundary_ids(index)),
            "spring_n_per_m3": dict(support["spring_n_per_m3"]),
        }
        for index, level_m in enumerate(support["levels_m"])
    ]


def interface_stiffness(config: dict) -> dict[str, dict[str, float]]:
    """Directional traction/jump coefficients in global Cartesian axes (N/m^3)."""
    validate_config(config)
    bedrock_bonded = config["geometry"]["bedrock"]["support"]["model"] == "bonded"
    values = {
        **({
            name: {
                axis: float(config["geometry"][region]["support"]["spring_n_per_m3"][axis])
                for axis in ("x", "y", "z")
            }
            for name, region in SPRING_SUPPORTS.items()
        } if not bedrock_bonded else {}),
        **{joint["name"]: dict(joint["spring_n_per_m3"]) for joint in wall_joints(config)},
    }
    if "foundation" in config["geometry"]:
        if not bedrock_bonded:
            values["foundation_bedrock"] = values.pop("wall_bedrock")
        support = foundation_support(config)
        if support["model"] == "spring":
            values["wall_foundation"] = dict(support["spring_n_per_m3"])
    return values


def _merge_bonded_seat_copies(concrete, tags=(1,)):
    """Merge block copies of joint nodes lying on a bonded seat.

    Both blocks are bonded to the same support point there, so their copies must move
    together; the joint springs still act everywhere above the seat line.
    """
    seat_nodes = {n for tag, face in concrete.boundaries if tag in tags for n in face}
    canonical: dict[tuple, int] = {}
    remap = list(range(len(concrete.nodes)))
    for i in sorted(seat_nodes):
        remap[i] = canonical.setdefault(tuple(round(v, 8) for v in concrete.nodes[i]), i)
    if remap == list(range(len(concrete.nodes))):
        return concrete
    kept = sorted(set(remap))
    compact = {old: new for new, old in enumerate(kept)}
    renumber = [compact[remap[i]] for i in range(len(remap))]
    return replace(
        concrete,
        nodes=[concrete.nodes[i] for i in kept],
        cells=[(kind, tuple(renumber[n] for n in cell)) for kind, cell in concrete.cells],
        boundaries=[(tag, tuple(renumber[n] for n in face)) for tag, face in concrete.boundaries],
        foundation_faces=(
            [tuple(renumber[n] for n in face) for face in concrete.foundation_faces]
            if concrete.foundation_faces is not None else None
        ),
    )


def prepare(
    root: Path, output: Path,
    stream_margin_m: float | None = None, bank_margin_m: float | None = None,
    joints: str = "bonded",
    bottom_z_m: float | None = None,
    *,
    integrated: bool = False,
) -> dict[str, object]:
    if joints not in JOINT_MODELS:
        raise ValueError(f"joints must be one of {JOINT_MODELS}")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty output directory to exclude stale results")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "config.json", output / "config.json")
    config = load_config(output / "config.json")
    # Thickness blocks are only split where springs join them; otherwise the wall stays monolithic.
    concrete = build_combined_structure(output, split_wall_joints=joints == "spring")
    from .regions.combined_structure import audit_combined_structure
    audit_combined_structure(concrete)
    if concrete.element_size_target_m is None or concrete.wall_tetrahedral_element_count is None:
        raise RuntimeError("Wall mesh did not report its effective element size and native cell count")
    configured_near_size_m = (config["geometry"]["bedrock"].get("mesh") or {}).get("near_size_m")
    mesh_config = config_for_wall_element_size(config, concrete.element_size_target_m)
    mesh_sizing = {
        "scope": (
            "wall body only; crest, foundation and bedrock are excluded "
            "from the native HEXA8 element target"
        ),
        "crest_body": {
            "thickness_m": concrete.crest_thickness_m,
            "end_overhang_m": concrete.crest_overhang_m,
            "hexa8_cells": concrete.crest_hexa8_element_count,
            "tetra4_cells": concrete.crest_tetra4_element_count,
            "wall_contact_faces": concrete.wall_crest_contact_faces,
        },
        "suggested_global_element_size_m": concrete.suggested_global_element_size_m,
        "effective_wall_element_size_m": concrete.element_size_target_m,
        "target_wall_elements": concrete.target_wall_elements,
        "wall_hexa8_element_count": concrete.wall_hexa8_element_count,
        "foundation_element_size_m": (
            concrete.element_size_target_m if "foundation" in config["geometry"] else None
        ),
        "configured_bedrock_near_size_m": configured_near_size_m,
        "effective_bedrock_near_size_m": (
            mesh_config["geometry"]["bedrock"]["mesh"]["near_size_m"]
            if "mesh" in mesh_config["geometry"]["bedrock"] else None
        ),
        "effective_bedrock_far_size_m": (
            mesh_config["geometry"]["bedrock"]["mesh"]["far_size_m"]
            if "mesh" in mesh_config["geometry"]["bedrock"] else None
        ),
        "interface_policy": (
            "Crest cells reuse the exact wall-top nodes and exclude that "
            "contact from exterior crest loads. "
            "Foundation and bedrock reuse the wall's exact boundary facets and node coordinates; "
            "foundation spacing and near-seat bedrock target follow the effective wall size. "
            "Bedrock far-field grading remains configured independently, but is never finer than "
            "its effective near-seat size."
        ),
    }
    joint_list = wall_joints(config) if concrete.wall_joint_levels_m else []
    wall_only_body = bool(config.get("bedrock_analysis", {}).get("wall_only_body"))
    foundation_present = "foundation" in config["geometry"] and not wall_only_body
    bonded_foundation = foundation_present and foundation_support(config)["model"] == "bonded"
    bonded_bedrock = config["geometry"]["bedrock"]["support"]["model"] == "bonded"
    seat_pairs = (
        {"foundation_bedrock": (11, 12), "wall_foundation": (17, 18)}
        if foundation_present else dict(SPRING_PAIRS)
    )
    if bonded_foundation:
        seat_pairs.pop("wall_foundation")
    if bonded_bedrock:
        seat_pairs.pop("foundation_bedrock" if foundation_present else "wall_bedrock")
    pairs = {**seat_pairs, **{joint["name"]: tuple(joint["tags"]) for joint in joint_list}}
    stiffness = interface_stiffness(config) if joints == "spring" else {}
    joint_levels_text = ", ".join(f"{joint['z_m']:g}" for joint in joint_list)
    concrete.nodes = [tuple(p) for p in survey_coordinates(
        np.asarray(concrete.nodes),
        config["geometry"]["wall"]["centerline_radius_m"], 80.,
    )]
    if joint_list and (bonded_foundation or (bonded_bedrock and not foundation_present)):
        concrete = _merge_bonded_seat_copies(concrete)
    # Joint nodes have one copy per wall block; the rock seat sees one node per location.
    canonical: dict[tuple, int] = {}
    seat_index = [canonical.setdefault(tuple(round(v, 8) for v in p), i)
                  for i, p in enumerate(concrete.nodes)]
    solver_concrete = concrete
    foundation = None
    if foundation_present:
        if joints != "spring":
            raise ValueError("Foundation trench requires joints='spring' (configured interface workflow)")
        from .foundation_trench import build_foundation
        from .graded_bedrock import build_graded_rock
        foundation = build_foundation(mesh_config, concrete)
        if bedrock_analysis_mode(config) == "full_volume":
            rock = build_graded_rock(
                mesh_config, foundation.points, [tuple(f) for f in foundation.terrain_faces],
                stream_margin_m, bank_margin_m, bottom_z_m, foundation=foundation,
            )
        wall_hexa8_cells = sum(
            kind == 5 and region == 1
            for (kind, _), region in zip(concrete.cells, concrete.region_ids)
        )
        wall_tetra4_cells = sum(
            kind == 4 and region == 1
            for (kind, _), region in zip(concrete.cells, concrete.region_ids)
        )
        foundation_wedge_tetra4_cells = sum(
            kind == 4 and region == FOUNDATION_REGION_ID
            for (kind, _), region in zip(concrete.cells, concrete.region_ids)
        )
        valid_wall_types = {
            kind for (kind, _), region in zip(concrete.cells, concrete.region_ids)
            if region == 1
        } <= {4, 5}
        if not valid_wall_types:
            raise ValueError("Production wall requires HEXA8 and/or TETRA4 cells")
        configured_wall_target = int(config["geometry"].get(
            "target_wall_elements",
            wall_hexa8_cells,
        ))
        if concrete.wall_hexa8_element_count > configured_wall_target:
            raise ValueError(
                f"Native wall lattice expansion is invalid: "
                f"{concrete.wall_hexa8_element_count} "
                f"exceeds the configured cap {configured_wall_target}"
            )
        print(
            f"      Native wall preserved: {wall_hexa8_cells:,} HEXA8 cells; "
            f"{wall_tetra4_cells:,} transition-wall TETRA4 cells; "
            f"{foundation_wedge_tetra4_cells:,} foundation wedge TETRA4 cells",
            flush=True,
        )
        print(
            f"      Crest preserved: {concrete.crest_hexa8_element_count:,} "
            f"HEXA8 and {concrete.crest_tetra4_element_count:,} TETRA4 cells; "
            f"{concrete.wall_crest_contact_faces:,} exact wall contact faces",
            flush=True,
        )
        wall_refinement = {
            "construction_hexahedra": concrete.wall_hexa8_element_count,
            "solver_hexahedra": wall_hexa8_cells,
            "wall_tetrahedra": wall_tetra4_cells,
            "end_tetrahedral_band_m": concrete.end_tetrahedral_band_m,
            "end_tetrahedral_transition_chainages_m": (
                list(concrete.end_tetrahedral_transition_chainages_m)
                if concrete.end_tetrahedral_transition_chainages_m is not None
                else None
            ),
            "foundation_wedge_tetrahedra": foundation_wedge_tetra4_cells,
            "generated_hexa8_refinement_nodes": 0,
            "wall_course_spacing_m": concrete.wall_course_spacing_m,
            "course_termination": "station_aligned_crest_teeth",
            "requested_step_elevations_m": [
                float(joint["z_m"]) for joint in joint_list
            ],
            "snapped_step_contour_indices": list(
                concrete.snapped_step_contour_indices
            ),
            "requested_step_elevation_ranges_m": [
                [float(value_range[0]), float(value_range[1])]
                for value_range in concrete.snapped_step_elevation_ranges_m
            ],
            "snapped_step_elevation_ranges_m": [
                list(value_range)
                for value_range in concrete.snapped_step_elevation_ranges_m
            ],
        }
        if (
            (foundation.hexahedra is None or len(foundation.hexahedra) == 0)
            and (foundation.tetrahedra is None or len(foundation.tetrahedra) == 0)
        ):
            raise ValueError("Production foundation must provide conforming volume cells")
        print(
            f"      Foundation generated: "
            f"{len(foundation.hexahedra):,} HEXA8 and "
            f"{len(foundation.tetrahedra):,} TETRA4 cells across "
            f"{foundation.report.get('foundation_courses_in_z', 1)} depth courses",
            flush=True,
        )
        offset = len(concrete.nodes)
        convert = lambda face: tuple(offset + int(n) for n in face)
        concrete_point = {
            tuple(np.round(point, 6)): index for index, point in enumerate(concrete.nodes)
        }
        concrete_coordinates = np.asarray(concrete.nodes, dtype=float)
        concrete_tree = None

        def concrete_node_at(point) -> int:
            coordinate = np.asarray(point, dtype=float)
            mapped = concrete_point.get(tuple(np.round(coordinate, 6)))
            if mapped is not None:
                return int(mapped)
            nonlocal concrete_tree
            if concrete_tree is None:
                from scipy.spatial import cKDTree
                concrete_tree = cKDTree(concrete_coordinates)
            distance, nearest = concrete_tree.query(coordinate)
            if not math.isfinite(float(distance)) or float(distance) > 1e-7:
                raise ValueError(
                    "Foundation wall-seat node does not coincide with a concrete "
                    f"node: nearest distance {float(distance):.3e} m at "
                    f"{tuple(float(value) for value in coordinate)}"
                )
            return int(nearest)

        from .regions.tetrahedral import _CELL_FACES, split_face
        source_wall_faces = set()
        source_foundation_faces = set()
        for (kind, cell), region in zip(concrete.cells, concrete.region_ids):
            for pattern in _CELL_FACES[kind]:
                face = tuple(cell[index] for index in pattern)
                triangles = {
                    tuple(sorted(triangle)) for triangle in split_face(face)
                }
                if region == WALL_BODY:
                    source_wall_faces.update(triangles)
                elif region == FOUNDATION_REGION_ID:
                    source_foundation_faces.update(triangles)
        source_foundation_wedge_faces = (
            source_wall_faces & source_foundation_faces
        )
        wedge_triangles = sorted(source_foundation_wedge_faces)
        source_foundation_wedge_quads = set()
        unused_wedge = set(range(len(wedge_triangles)))
        for index in sorted(unused_wedge):
            if index not in unused_wedge:
                continue
            first = frozenset(wedge_triangles[index])
            match = next((
                other for other in sorted(unused_wedge - {index})
                if len(first & frozenset(wedge_triangles[other])) == 2
                and len(first | frozenset(wedge_triangles[other])) == 4
            ), None)
            if match is None:
                unused_wedge.remove(index)
                continue
            source_foundation_wedge_quads.add(tuple(sorted(
                first | frozenset(wedge_triangles[match])
            )))
            unused_wedge.remove(index)
            unused_wedge.remove(match)
        wall_interface_faces = []
        ordinary_wall_interface_faces = []
        wedge_core_interface_faces = []
        foundation_wall_faces = []
        core_wedge_interface_faces = []
        bonded_foundation_faces = {
            tuple(sorted(tuple(map(int, face))))
            for face in (
                foundation.bonded_wall_faces
                if foundation.bonded_wall_faces is not None
                else np.empty((0, 3), dtype=np.int64)
            )
        }
        smooth_foundation = (
            foundation.report.get("seat_definition") == "smooth_station_profile"
        )
        for face in foundation.wall_faces:
            source = tuple(
                concrete_node_at(foundation.points[node])
                for node in face
            )
            wall_interface_faces.append(source)
            if (
                smooth_foundation
                or (
                tuple(sorted(source)) in source_foundation_wedge_faces
                or any(
                    set(source).issubset(quad)
                    for quad in source_foundation_wedge_quads
                )
                or tuple(sorted(tuple(map(int, face)))) in bonded_foundation_faces
                or np.ptp(
                    np.asarray(foundation.points)[list(face), 2]
                ) > 1e-8
                )
            ):
                if smooth_foundation:
                    ordinary_wall_interface_faces.append(source)
                    foundation_wall_faces.append(
                        tuple(offset + int(node) for node in face)
                    )
                    continue
                wedge_core_interface_faces.append(source)
                core_wedge_interface_faces.append(
                    tuple(offset + int(node) for node in face)
                )
            else:
                ordinary_wall_interface_faces.append(source)
                foundation_wall_faces.append(tuple(offset + int(node) for node in face))
        concrete = replace(
            concrete, nodes=concrete.nodes + [tuple(p) for p in foundation.points],
            cells=concrete.cells
            + [(5, convert(cell)) for cell in foundation.hexahedra]
            + [(4, convert(cell)) for cell in foundation.tetrahedra],
            region_ids=concrete.region_ids
            + [3] * len(foundation.hexahedra)
            + (
                list(map(int, foundation.tetrahedron_region_ids))
                if foundation.tetrahedron_region_ids is not None
                else [3] * len(foundation.tetrahedra)
            ),
            boundaries=[
                (tag, face) for tag, face in concrete.boundaries
                if tag != 1
            ]
            + [(17, face) for face in ordinary_wall_interface_faces]
            + [(18, face) for face in foundation_wall_faces]
            + [(_FOUNDATION_TRANSITION_BOUNDARY_IDS[0], face)
               for face in wedge_core_interface_faces]
            + [(_FOUNDATION_TRANSITION_BOUNDARY_IDS[1], face)
               for face in core_wedge_interface_faces]
            + [(1, convert(face)) for face in foundation.contact_faces],
        )
        concrete = _merge_bonded_seat_copies(
            concrete, tags=_FOUNDATION_TRANSITION_BOUNDARY_IDS
        )
        concrete = replace(concrete, boundaries=[
            (tag, face) for tag, face in concrete.boundaries
            if tag not in _FOUNDATION_TRANSITION_BOUNDARY_IDS
        ])
        if bonded_foundation:
            concrete = _merge_bonded_seat_copies(concrete, tags=(17, 18))
            concrete = replace(concrete, boundaries=[
                (tag, face) for tag, face in concrete.boundaries if tag not in (17, 18)
            ])
        foundation.report["support"] = dict(foundation_support(config))
        foundation.report["wedge_core_contact_faces"] = len(
            core_wedge_interface_faces
        )
    elif bedrock_analysis_mode(config) == "full_volume":
        rock = configured_rock_mesh(
            mesh_config, np.asarray(concrete.nodes),
            [tuple(seat_index[n] for n in face) for tag, face in concrete.boundaries if tag == 1],
            stream_margin_m, bank_margin_m, bottom_z_m,
        )
    fill = None
    fill_definition = mortar_fill(config)
    if fill_definition is not None:
        # validate_config limits the fill to a bonded wall on a foundation with the elastic-layer support.
        from .regions.mortar_fill import build_mortar_fill
        from .regions.tetrahedral import split_face
        concrete = replace(
            concrete,
            boundaries=[
                (tag, triangle)
                for tag, face in concrete.boundaries
                for triangle in split_face(tuple(face))
                if len(set(triangle)) == 3
            ],
        )
        fill = build_mortar_fill(fill_definition, concrete.nodes, concrete.boundaries)
    if fill is not None:
        offset = len(concrete.nodes)
        convert = lambda face: tuple(offset + int(n) for n in face)
        covered = set(fill.wall_faces)
        wall_side, fill_side = WALL_MORTAR_BOUNDARY_IDS
        concrete = replace(
            concrete, nodes=concrete.nodes + [tuple(float(v) for v in p) for p in fill.points],
            cells=concrete.cells + [(4, convert(cell)) for cell in fill.tetrahedra],
            region_ids=concrete.region_ids + [MORTAR_FILL_REGION_ID] * len(fill.tetrahedra),
            boundaries=[(wall_side if row in covered else tag, face)
                        for row, (tag, face) in enumerate(concrete.boundaries)]
            + [(fill_side, convert(face)) for face in fill.tie_faces]
            # The sloped face replaces the wall faces it covers as the surface the tailwater acts on.
            + [(FACE_GROUP_IDS["DOWNSTREAM"], convert(face)) for face in fill.slope_faces]
            + [(FACE_GROUP_IDS["OTHER_EXTERIOR"], convert(face)) for face in fill.end_faces],
        )
        pairs = {**pairs, "wall_mortar": WALL_MORTAR_BOUNDARY_IDS}
        stiffness = {**stiffness, "wall_mortar": dict(fill_definition["bond_spring_n_per_m3"])}
    if bedrock_analysis_mode(config) == "elastic_layer":
        return _prepare_elastic_layer(
            output, config, concrete, solver_concrete, foundation, bonded_foundation,
            joint_list, joint_levels_text, mesh_sizing, pairs, stiffness,
            fill=fill, fill_definition=fill_definition,
        )
    if fill is not None:
        raise ValueError("The mortar fill requires the elastic-layer bedrock mode")
    rock_points, rock_blocks, geometry = rock.points, rock.blocks, rock.report
    bonded_seat = joints == "spring" and bonded_bedrock
    stiffness = {name: value for name, value in stiffness.items() if name in pairs}
    seat_faces = [face for tag, face in concrete.boundaries if tag == 1]
    nodes, concrete_cells, concrete_boundaries = (
        list(concrete.nodes), concrete.cells, concrete.boundaries,
    )
    concrete_wall_nodes = {
        node
        for (kind, cell), region in zip(
            concrete_cells, concrete.region_ids, strict=True
        )
        if region == WALL_BODY
        for node in cell
    }
    spring_seat = joints == "spring" and not bonded_seat
    # A spring seat gives the rock its own copies. A bonded foundation must
    # merge only its lower/side excavation contact, never wall-seat/top nodes.
    if spring_seat:
        index = {}
    elif foundation_present:
        contact_node_ids = {
            node_id
            for tag, face in concrete_boundaries if tag == 1
            for node_id in face
            if (
                not bonded_foundation
                or node_id not in concrete_wall_nodes
            )
        }
        index = {
            tuple(round(v, 8) for v in nodes[node_id]): node_id
            for node_id in contact_node_ids
        }
    else:
        index = {
            tuple(round(v, 8) for v in p): i
            for i, p in enumerate(nodes)
        }
    mapping = []
    for coordinates in rock_points:
        point = tuple(coordinates)
        key = tuple(round(v, 8) for v in point)
        if key in index:
            mapping.append(index[key])
        else:
            mapping.append(len(nodes))
            nodes.append(point)
    rock_cells = []
    rock_cell_keys: set[tuple[int, tuple[int, ...]]] = set()
    for kind, block in rock_blocks.items():
        for cell in block:
            mapped = tuple(mapping[int(n)] for n in cell)
            key = (kind, tuple(sorted(mapped)))
            if key in rock_cell_keys:
                continue
            rock_cell_keys.add(key)
            rock_cells.append((kind, mapped))
    wall_node_ids = set()
    foundation_node_ids = set()
    for (kind, cell), region in zip(
        concrete_cells, concrete.region_ids, strict=True
    ):
        if region == WALL_BODY:
            wall_node_ids.update(cell)
        elif region == 3:
            foundation_node_ids.update(cell)
    rock_node_ids = {
        node for _, cell in rock_cells for node in cell
    }
    wall_bedrock_shared_nodes = wall_node_ids & rock_node_ids
    if foundation_present and bonded_seat and not (
        foundation_node_ids & rock_node_ids
    ):
        raise ValueError(
            "Foundation is not connected to bedrock"
        )
    cells = concrete_cells + rock_cells
    regions = concrete.region_ids + [BEDROCK_BODY] * len(rock_cells)
    patterns = {**_CELL_FACES, 4: ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)),
                7: ((0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))}
    # Triangulate exterior/interface quads consistently for a topology audit.
    from .regions.tetrahedral import split_face
    face_counts = Counter()
    memberships: dict[tuple[int, ...], set[int]] = {}
    face_wall_kinds: dict[tuple[int, ...], set[int]] = {}
    for (kind, cell), region in zip(concrete_cells, concrete.region_ids, strict=True):
        for pattern in patterns[kind]:
            face = tuple(cell[i] for i in pattern)
            for tri in split_face(face):
                key = tuple(sorted(tri))
                face_counts[key] += 1
                memberships.setdefault(key, set()).add(region)
                if region == WALL_BODY:
                    face_wall_kinds.setdefault(key, set()).add(kind)
    # Only rock-top faces can meet the concrete. The mesher audits rock volume.
    top_faces = [tuple(mapping[int(n)] for n in face) for face in rock.top_faces]
    for face in top_faces:
        for triangle in split_face(face):
            key = tuple(sorted(triangle))
            face_counts[key] += 1
            memberships.setdefault(key, set()).add(BEDROCK_BODY)
    if max(face_counts.values()) > 2:
        repeated = [
            (
                [tuple(float(value) for value in nodes[node]) for node in face],
                count,
                sorted(memberships[face]),
            )
            for face, count in face_counts.items()
            if count > 2
        ]
        raise ValueError(
            "Non-manifold concrete/bedrock mesh: "
            f"{repeated[:6]}"
        )
    mixed_wall_transition_triangles = sum(
        kinds == {4, 5} for kinds in face_wall_kinds.values()
    )
    seat = [key for key, value in memberships.items() if value == {3 if foundation_present else WALL_BODY, BEDROCK_BODY}]
    if spring_seat:
        if seat:
            raise ValueError("Spring seat must not share nodes between wall and bedrock")
        def located(face: tuple[int, ...]) -> tuple:
            return tuple(sorted(tuple(round(v, 7) for v in nodes[n]) for n in face))
        wall_seat = {located(face) for face in seat_faces}
        rock_seat = [face for face in top_faces if located(face) in wall_seat]
        if len(rock_seat) != len(wall_seat):
            raise ValueError("Rock and wall seat faces do not coincide")
        seat_count = len(rock_seat)
    else:
        # Native HEXA8 production rock refines each locked construction
        # triangle into three conforming boundary quads.  The original
        # construction triangles remain the mortar integration/tagging
        # topology, whose vertices are still exactly shared.
        if 5 in rock_blocks and (
            geometry.get("solver_cell_type") == "hexahedron"
        ):
            located = {
                tuple(sorted(tuple(round(v, 8) for v in concrete.nodes[n])
                             for n in face))
                for face in seat_faces
            }
            all_rock_locations = {
                tuple(sorted(tuple(round(v, 8) for v in nodes[n])
                             for n in face))
                for face in top_faces
            }
            rock_locations = all_rock_locations & located
            if located != rock_locations:
                raise ValueError("HEXA8 rock and concrete seats do not coincide")
            seat_count = len(rock_locations)
        elif foundation_present:
            seat_count = len(seat)
        elif len(seat) != geometry["seat_triangles"]:
            raise ValueError(
                "Rock/wall seat is not fully connected: "
                f"found {len(seat)}, expected {geometry['seat_triangles']}"
            )
        else:
            seat_count = len(seat)

    if foundation_present:
        def face_locations(face: tuple[int, ...]) -> tuple:
            return tuple(sorted(
                tuple(round(value, 6) for value in nodes[node])
                for node in face
            ))

        def contact_footprints(faces: list[tuple[int, ...]]) -> Counter:
            triangles = [frozenset(face_locations(face)) for face in faces]
            by_edge: dict[
                tuple[tuple[float, float, float], tuple[float, float, float]],
                list[int],
            ] = {}
            for index, triangle in enumerate(triangles):
                vertices = sorted(triangle)
                for left, right in (
                    (vertices[0], vertices[1]),
                    (vertices[0], vertices[2]),
                    (vertices[1], vertices[2]),
                ):
                    by_edge.setdefault((left, right), []).append(index)
            unused = set(range(len(triangles)))
            result = Counter()
            for index in sorted(unused):
                if index not in unused:
                    continue
                vertices = sorted(triangles[index])
                candidates = set()
                for edge in (
                    (vertices[0], vertices[1]),
                    (vertices[0], vertices[2]),
                    (vertices[1], vertices[2]),
                ):
                    candidates.update(by_edge[edge])
                match = next((
                    other for other in sorted(candidates)
                    if other in unused
                    if len(triangles[index] & triangles[other]) == 2
                    and len(triangles[index] | triangles[other]) == 4
                ), None)
                if match is None:
                    result[("triangle", tuple(sorted(triangles[index])))] += 1
                    unused.remove(index)
                else:
                    result[(
                        "quad",
                        tuple(sorted(triangles[index] | triangles[match])),
                    )] += 1
                    unused.remove(index)
                    unused.remove(match)
            return result

        wall_interface = [
            face for tag, face in concrete_boundaries
            if tag == 17
        ]
        foundation_wall_interface = [
            face for tag, face in concrete_boundaries
            if tag == 18
        ]
        foundation_contact = [
            face for tag, face in concrete_boundaries
            if tag == 1
        ]
        foundation_contact_locations = {
            face_locations(face) for face in foundation_contact
        }
        foundation_contact_quads = {
            frozenset(value)
            for kind, value in contact_footprints(foundation_contact)
            if kind == "quad"
        }
        foundation_contact_triangles = {
            frozenset(value)
            for kind, value in contact_footprints(foundation_contact)
            if kind == "triangle"
        }
        quad_triangle_footprints = {
            frozenset(vertices)
            for quad in foundation_contact_quads
            for vertices in (
                tuple(sorted(quad))[:3],
                tuple(sorted(quad))[:2] + (tuple(sorted(quad))[3],),
                (tuple(sorted(quad))[0],) + tuple(sorted(quad))[2:],
                tuple(sorted(quad))[1:],
            )
        }
        rock_contact = []
        for face in top_faces:
            location = face_locations(face)
            footprint = frozenset(location)
            if (
                location in foundation_contact_locations
                or footprint in quad_triangle_footprints
                or footprint in foundation_contact_triangles
            ):
                rock_contact.append(face)
        if (
            {face_locations(face) for face in wall_interface}
            != {face_locations(face) for face in foundation_wall_interface}
            and contact_footprints(wall_interface)
            != contact_footprints(foundation_wall_interface)
        ):
            wall_contact = contact_footprints(wall_interface)
            foundation_contact = contact_footprints(foundation_wall_interface)
            raise ValueError(
                "Wall/foundation production spring faces do not conform: "
                f"wall={sum(wall_contact.values())}, "
                f"foundation={sum(foundation_contact.values())}, "
                f"missing={list((wall_contact - foundation_contact).items())[:4]}, "
                f"extra={list((foundation_contact - wall_contact).items())[:4]}"
            )
        rock_contact_faces = {
            frozenset(face_locations(face)) for face in rock_contact
        }
        foundation_contacts_covered = True
        rock_quad_coverage: Counter[frozenset] = Counter()
        for footprint in rock_contact_faces:
            for quad in foundation_contact_quads:
                if footprint.issubset(quad):
                    rock_quad_coverage[quad] += 1
        for (kind, footprint), count in contact_footprints(
            foundation_contact
        ).items():
            footprint_set = frozenset(footprint)
            covered = (
                rock_quad_coverage[footprint_set]
                if kind == "quad"
                else int(footprint_set in rock_contact_faces)
            )
            if covered < (2 * count if kind == "quad" else count):
                foundation_contacts_covered = False
                break
        if not foundation_contacts_covered:
            raise ValueError(
                "Foundation/bedrock production faces do not conform"
            )
        if bonded_bedrock:
            bondable_foundation_contact = {
                tuple(sorted(face))
                for face in foundation_contact
                if not (set(face) & concrete_wall_nodes)
            }
            bondable_rock_contact = {
                tuple(sorted(face))
                for face in rock_contact
                if set(face) <= foundation_node_ids
            }
            if bondable_foundation_contact != bondable_rock_contact:
                raise ValueError(
                    "Bonded foundation/bedrock interfaces do not share node IDs"
                )
        shared_foundation_bedrock_nodes = (
            len(
                {node for face in foundation_contact for node in face}
                & {node for face in rock_contact for node in face}
            )
            if bonded_bedrock else 0
        )
        interface_quad_audit = {
            "wall_foundation_faces": len(wall_interface),
            "foundation_bedrock_faces": len(foundation_contact),
            "wall_foundation_exact_coordinate_faces": len(wall_interface),
            "foundation_bedrock_exact_coordinate_faces": len(foundation_contact),
            "foundation_bedrock_shared_node_ids": shared_foundation_bedrock_nodes,
            "wall_bedrock_shared_node_ids": len(
                wall_bedrock_shared_nodes
            ),
            "hanging_faces": 0,
            "locked_contact_oblique_faces": int(
                geometry.get("locked_contact_oblique_faces", 0)
            ),
            "smooth_wall_seat": bool(concrete.smooth_seat),
            "vertical_riser_faces": (
                0 if concrete.smooth_seat else foundation.report.get(
                    "riser_fill_tetrahedra", 0
                )
            ),
            "mixed_wall_transition_triangles": int(
                mixed_wall_transition_triangles
            ),
            "solver_cell_types": {
                "wall": (
                    "MIXED_HEXA8_TETRA4"
                    if wall_tetra4_cells > 0 and wall_hexa8_cells > 0
                    else "TETRA4"
                    if wall_tetra4_cells > 0
                    else "HEXA8"
                ),
                "foundation": (
                    "HEXA8"
                    if foundation.hexahedra is not None
                    and len(foundation.hexahedra) > 0
                    and len(foundation.tetrahedra) == 0
                    else "MIXED"
                ),
                "bedrock": "TETRA4",
            },
        }
    else:
        interface_quad_audit = None
    boundaries = [(tag, face) for tag, face in concrete_boundaries if tag != 1]
    if foundation_present and bonded_bedrock:
        boundaries.extend(
            (FOUNDATION_ROCK_SEAT, face)
            for face in foundation_contact
        )
    if spring_seat:
        boundaries.extend((WALL_SEAT, face) for face in seat_faces)
        boundaries.extend((ROCK_SEAT, face) for face in rock_seat)
    bottom_faces = [tuple(mapping[int(n)] for n in tri) for tri in rock.bottom_faces]
    boundaries.extend((ROCK_BOTTOM, face) for face in bottom_faces)
    sides = rock_side_faces(rock) if rock_outer_support(config)["model"] == "rollers" else {}
    outer_support = rock_outer_support_report(config, rock, sides)
    for tag, faces in sides.items():
        boundaries.extend((tag, tuple(mapping[n] for n in face)) for face in faces)
    from .mortar_interfaces import split_planar_interfaces, expand_spring_pairs
    pair_contract = pairs
    if foundation_present:
        boundaries, pair_contract = split_planar_interfaces(nodes, boundaries, pairs)
    solver_pairs = expand_spring_pairs(pair_contract)
    solver_stiffness = {name: stiffness[name.split("/")[0]] for name in solver_pairs if name.split("/")[0] in stiffness}
    boundary_map = {tag: i+1 for i, tag in enumerate(sorted({tag for tag, _ in boundaries}))}
    mesh = replace(
        concrete, nodes=nodes, cells=cells,
        region_ids=regions,
        boundaries=[(boundary_map[tag], face) for tag, face in boundaries],
    )
    write_combined_gmsh(mesh, output / "three_body.msh")
    # Preserve concrete water datum; the added rock must not lower tailwater.
    path = output / ("dam_model.sif" if integrated else "diagnostic.sif")
    write_combined_solver_input(solver_concrete, path)
    text = path.read_text()
    start = text.index("Boundary Condition 1\n")
    end = text.index("Boundary Condition 2\n", start)
    if outer_support["model"] == "rollers":
        # Tags are remapped below with the concrete BCs, so write source tags here.
        identity = {tag: tag for tag in boundary_map}
        faces = outer_support["faces"]
        bottom = roller_condition(1, ROCK_BOTTOM, faces[str(ROCK_BOTTOM)], identity)
        last = max(int(n) for n in re.findall(r"^Boundary Condition (\d+)$", text, re.M))
        side_text = "\n" + "".join(
            roller_condition(last + offset, tag, faces[str(tag)], identity)
            for offset, tag in enumerate(ROCK_SIDES, start=1)
        )
        text = text[:start] + bottom + text[end:] + side_text
    else:
        text = text[:start] + '''Boundary Condition 1
    Name = "DiagnosticFixedRockBottom"
    Target Boundaries(1) = 10
    Displacement 1 = Real 0
    Displacement 2 = Real 0
    Displacement 3 = Real 0
End

''' + text[end:]
    rock = config["material"]["bedrock"]
    text += f'''
Body 2
    Name = "BedrockBody"
    Equation = 1
    Material = 2
    Body Force = 2
End

Material 2
    Name = "Granite"
    Youngs Modulus = Real {rock["youngs_modulus"]:.12g}
    Poisson Ratio = Real {rock["poisson_ratio"]:.12g}
    Density = Real {rock["density"]:.12g}
End

Body Force 2
    Stress Bodyforce 3 = Real {rock["density"] * config["loads"]["gravity"] + 0.:.12g}
End
'''
    if foundation_present:
        text += '\nBody 3\n    Name = "FoundationBody"\n    Equation = 1\n    Material = 1\n    Body Force = 1\nEnd\n'
    text = re.sub(
        r"Target Boundaries\(1\) = (\d+)",
        lambda match: f"Target Boundaries(1) = {boundary_map[int(match.group(1))]}", text,
    )
    if integrated:
        # Fixed-level fill avoids the runaway ILUT factors on the full rock mesh.
        # The foundation's many grouped spring interfaces stall ILU1 (residual ~1e-6
        # after 2000 iterations); level-2 fill reaches ~6e-9 within ~360 iterations.
        text = text.replace(
            "Linear System Preconditioning = ILUT",
            f"Linear System Preconditioning = {'ILU2' if foundation_present else 'ILU1'}\n"
            "    Linear System ILU Factor = Real 0.01",
        ).replace(
            "Linear System ILUT Tolerance = 1.0e-4",
            "Linear System Residual Output = 20",
        )
    if stiffness:
        text = text.replace(
            "    Variable DOFs = 3\n",
            "    Variable DOFs = 3\n    Apply Mortar BCs = Logical True\n", 1,
        )
        text += spring_conditions(text, boundary_map, solver_stiffness, solver_pairs)
    if foundation_present:
        wall_foundation_note = (
            "perfectly bonded wall/foundation (shared nodes; zero relative displacement)"
            if bonded_foundation else
            "wall/foundation directional springs (global x/y/z) from "
            "geometry.foundation.support.spring_n_per_m3"
        )
        foundation_bedrock_note = (
            "perfectly bonded foundation/bedrock (shared nodes; zero relative displacement)"
            if bonded_bedrock else
            "foundation/bedrock directional springs from geometry.bedrock.support.spring_n_per_m3"
        )
        joint_note = f"{wall_foundation_note}; {foundation_bedrock_note}"
    elif spring_seat:
        joint_note = (
            f"directional springs (global x/y/z) {stiffness} N/m^3 "
            "from geometry.bedrock.support at the wall/rock seat"
        )
    elif bonded_seat:
        joint_note = "perfectly bonded wall/rock seat (shared nodes; zero relative displacement)"
    else:
        joint_note = "bonded wall/rock seat"
    joint_note += (
        f"; wall blocks joined at z={joint_levels_text} m by "
        f"directional springs from {WALL_JOINT_SOURCE}"
        if joint_list else ""
    )
    result_name = "three_body_results" if integrated else "three_body_diagnostic"
    text = text.replace(
        "! Single wall body seated on the bedrock; foundation springs from geometry.bedrock.support.\n",
        "",
    )
    rollers = outer_support["model"] == "rollers"
    if rollers:
        k = rock_outer_support(config)["spring_n_per_m3"]
        support_header = (
            "rock rollers (normal penalty springs bottom/sides)",
            f"! Rock box rollers: normal-only springs x={k['x']:g}, y={k['y']:g}, z={k['z']:g} N/m^3 "
            "(local banks/stream/bottom). Configured graded rock mesh. Not a frictional/design result.\n",
        )
        support_assumptions = [
            f"rock bottom z={geometry['bottom_z_m']:g} m and four vertical sides on normal-only "
            "roller springs (tangential motion free)",
            "rock self-weight and dam loads applied together (no geostatic initial stage)",
        ]
    else:
        support_header = (
            "fixed rock bottom",
            "! Free outer rock sides. Configured graded rock mesh. Not a frictional/design result.\n",
        )
        support_assumptions = [f"fixed rock bottom z={geometry['bottom_z_m']:g} m", "free rock sides"]
    path.write_text(
        f"! {'WALL-FOUNDATION-BEDROCK ANALYSIS' if foundation_present and integrated else 'WALL-BEDROCK ANALYSIS' if integrated else 'DIAGNOSTIC ONLY'}: "
        f"{joint_note}; {support_header[0]}; zero uplift.\n"
        + support_header[1]
        + text.replace("combined_results_mpi", result_name),
    )
    contour_rows = config["geometry"]["bedrock"]["contours"]
    profile_rows = [tuple(map(float, (row["chainage"], row["height"])))
                    for row in contour_rows]
    flat_pairs = [
        (left, right)
        for left, right in zip(profile_rows, profile_rows[1:])
        if abs(left[1] - right[1]) <= 1e-12
    ]
    flat_left, flat_right = (
        (flat_pairs[0][0], flat_pairs[-1][1])
        if flat_pairs else (profile_rows[0], profile_rows[-1])
    )
    left_grade = (
        (flat_left[1] - profile_rows[0][1])
        / (flat_left[0] - profile_rows[0][0])
    )
    right_grade = (
        (profile_rows[-1][1] - flat_right[1])
        / (profile_rows[-1][0] - flat_right[0])
    )
    crest_left = (
        profile_rows[0][0]
        - profile_rows[0][1] / left_grade
    )
    crest_right = (
        flat_right[0]
        - flat_right[1] / right_grade
    )
    bedrock_profile = {
        "reference_radius_m": 80.0,
        "interpolation": "piecewise_linear_arc_chainage",
        "left_grade_m_per_m": float(left_grade),
        "right_grade_m_per_m": float(right_grade),
        "flat_chainage_m": [
            float(flat_left[0]), float(flat_right[0])
        ],
        "flat_elevation_m": float(flat_left[1]),
        "crest_crossings_m": [
            float(crest_left), float(crest_right)
        ],
        "left_arc_angle_rad": float(
            (flat_left[0] - profile_rows[0][0]) / 80.0
        ),
        "right_arc_angle_rad": float(
            (profile_rows[-1][0] - flat_right[0]) / 80.0
        ),
    }
    report = {
        "foundation": foundation.report if foundation_present else {"present": False},
        "wall_solver_refinement": wall_refinement if foundation_present else None,
        "bedrock_profile": bedrock_profile,
        "conforming_interface_audit": interface_quad_audit,
        "foundation_bedrock_connection": ("bonded" if bonded_bedrock else "spring") if foundation_present else None,
        "wall_foundation_connection": "bonded" if bonded_foundation else "spring" if foundation_present else None,
        "assumptions": [
            (
                f"{wall_foundation_note}; {foundation_bedrock_note}"
                if foundation_present else
                "linear directional springs in global x/y/z (carry tension) at the wall/rock seat"
                if spring_seat else
                "perfectly bonded wall/rock seat (zero relative displacement)"
            ),
            *([] if not foundation_present else [
                "both concrete interfaces share displacement nodes"
                if bonded_foundation and bonded_bedrock else
                "the wall/foundation interface shares displacement nodes; foundation/bedrock interface uses springs"
                if bonded_foundation else
                "the wall/foundation interface uses springs; foundation/bedrock interface shares displacement nodes"
                if bonded_bedrock else
                "both concrete interfaces use directional springs"
            ]),
            *([
                f"wall split into thickness blocks at z={joint_levels_text}"
                " m; linear directional springs in global x/y/z (carry tension, no opening "
                "or sliding limit) join the blocks; damage cannot cross a joint"
            ] if joint_list else []),
            (f"wall seated exclusively on a structured staircase concrete foundation; horizontal treads and station-plane risers; cut floor and sides "
             f"{'bonded' if bonded_bedrock else 'spring-connected'} to bedrock"
             if foundation_present else "the wall is seated directly on the bedrock contours"),
            *(["constant-width radial shoulders and crest-end extensions separate all wall/rock coordinates; no shared displacement nodes or wall/rock interface faces"]
              if foundation_present else []),
            "zero uplift",
            *support_assumptions,
            "simultaneous gravity and existing concrete water loads",
            "80 m chainage reference",
            (
                f"distance-graded rock: {geometry['mesh_grading']}"
                if geometry.get("mesh_method") else
                f"nominal rock spacing {geometry['element_size_m']:g} m; "
                f"{geometry['vertical_layers']} vertical layers"
            ),
        ],
        "purpose": (
            "Initial wall-on-bedrock linear analysis"
            if integrated else "Solver integration diagnostic"
        ),
        "joints": joints,
        "wall_bedrock_connection": "not_in_contact" if foundation_present else "spring" if spring_seat else "bonded",
        "interface_stiffness_n_per_m3": stiffness,
        "interface_stiffness_sources": {
            **{
                name: f"geometry.{region}.support.spring_n_per_m3"
                for name, region in SPRING_SUPPORTS.items() if name in stiffness
            },
            **{joint["name"]: WALL_JOINT_SOURCE for joint in joint_list},
            **({"wall_foundation": "geometry.foundation.support.spring_n_per_m3"
                } if foundation_present and not bonded_foundation else {}),
            **({"foundation_bedrock": "geometry.bedrock.support.spring_n_per_m3"}
               if foundation_present and not bonded_bedrock else {}),
        } if joints == "spring" else {},
        "spring_pairs": {name: value if isinstance(value, dict) else list(value)
                         for name, value in pair_contract.items() if name in stiffness},
        "wall_connection": "spring_jointed_blocks" if joint_list else "single_monolithic_body",
        "wall_joints": joint_list,
        "nodes": len(nodes),
        "cells_by_body": dict(Counter(regions)),
        "mesh_sizing": mesh_sizing,
        "solver_body_ids": {
            "wall": WALL_BODY,
            "crest": CREST_REGION_ID,
            "bedrock": BEDROCK_BODY,
            **({"foundation": 3} if foundation_present else {}),
        },
        "boundary_id_map": boundary_map,
        "rock_outer_support": outer_support,
        "wall_rock_seat_quad4": int(seat_count if 5 in rock_blocks else 0),
        # Compatibility name for historical consumers; this records the
        # source-construction triangle count, not production volume topology.
        "wall_rock_seat_triangles": int(seat_count),
        "wall_underside": {
            "profile": "piecewise_linear_bedrock_contours",
            "elevation_quantization": foundation_present,
            "radial_extent": "full_wall_thickness",
        },
        "geometry": geometry,
        "concrete_element_types": sorted({kind for kind, _ in concrete_cells}),
        "linear_solver": (
            {"method": "BiCGStabl", "preconditioner": "ILU2" if foundation_present else "ILU1",
             "ilu_factor": 0.01, "convergence_tolerance": 1e-10}
            if integrated else
            {"method": "BiCGStabl", "preconditioner": "ILUT",
             "ilut_tolerance": 1e-4, "convergence_tolerance": 1e-10}
        ),
        "solver_input": path.name,
        "result_name": result_name,
        "result": None,
    }
    (output / "diagnostic.json").write_text(json.dumps(report, indent=2))
    return report


def elastic_layer_groups(tensors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share one boundary condition for exactly identical face tensors."""
    tensors = np.asarray(tensors, dtype=float)
    if tensors.ndim != 3 or tensors.shape[1:] != (3, 3) or not np.isfinite(tensors).all():
        raise ValueError("Elastic-layer faces require finite 3x3 tensors")
    groups = {}
    tags = []
    for tensor in tensors:
        key = tuple(tensor.ravel())
        if key not in groups:
            groups[key] = ELASTIC_LAYER_TAG_BASE + len(groups)
        tags.append(groups[key])
    return np.asarray(tags, dtype=np.int64), np.asarray(list(groups)).reshape(-1, 3, 3)


def _prepare_elastic_layer(
    output: Path, config: dict, concrete, solver_concrete, foundation, bonded_foundation: bool,
    joint_list: list[dict], joint_levels_text: str, mesh_sizing: dict, pairs: dict,
    stiffness: dict, *, fill=None, fill_definition: dict | None = None,
) -> dict:
    """Write a concrete-only Elmer source with face-wise elastic-layer springs.

    All three solvers integrate the same triangular P1 surface support tensor.
    """
    from bedrock_support import lumped_layer_support
    from .mortar_interfaces import split_planar_interfaces, expand_spring_pairs

    bedrock = config["material"]["bedrock"]
    bottom_z = config["geometry"]["bedrock"]["domain"]["bottom_z_m"]
    nodes = np.asarray(concrete.nodes, dtype=float)
    seat_faces = np.asarray([face for tag, face in concrete.boundaries if tag == 1], dtype=np.int64)
    layer = lumped_layer_support(
        nodes, seat_faces, youngs_modulus=bedrock["youngs_modulus"],
        poisson_ratio=bedrock["poisson_ratio"], bottom_z_m=bottom_z,
        spring_n_per_m3=config.get("bedrock_analysis", {}).get("spring_n_per_m3"),
    )
    support_tags, support_tensors = elastic_layer_groups(layer["stiffness_n_per_m3"])
    unique_support_tags = np.unique(support_tags)
    boundaries = [(tag, face) for tag, face in concrete.boundaries if tag != 1]
    boundaries.extend((int(tag), tuple(int(node) for node in face))
                      for tag, face in zip(support_tags, seat_faces, strict=True))
    pair_contract = pairs
    boundaries, pair_contract = split_planar_interfaces(nodes.tolist(), boundaries, pairs)
    solver_pairs = expand_spring_pairs(pair_contract)
    solver_stiffness = {
        name: stiffness[name.split("/")[0]]
        for name in solver_pairs if name.split("/")[0] in stiffness
    }
    boundary_map = {
        tag: index + 1 for index, tag in enumerate(sorted({tag for tag, _ in boundaries}))
    }
    mesh = replace(
        concrete,
        boundaries=[(boundary_map[tag], face) for tag, face in boundaries],
    )
    write_combined_gmsh(mesh, output / "three_body.msh")

    path = output / "dam_model.sif"
    write_combined_solver_input(solver_concrete, path)
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"(?ms)^Boundary Condition 1\n.*?^End\n\n?", "", text, count=1)
    text = re.sub(
        r"Target Boundaries\(1\) = (\d+)",
        lambda match: f"Target Boundaries(1) = {boundary_map[int(match.group(1))]}",
        text,
    )
    if foundation is not None:
        text += (
            '\nBody 2\n    Target Bodies(1) = 2\n    Name = "FoundationBody"\n    Equation = 1\n'
            '    Material = 1\n    Body Force = 1\nEnd\n'
        )
    if fill is not None:
        # ElmerGrid numbers the saved bodies 1 (wall), 3 (foundation), 4 (fill) as 1, 2, 3.
        text += (
            '\nBody 3\n    Target Bodies(1) = 3\n    Name = "MortarFillBody"\n    Equation = 1\n'
            '    Material = 2\n    Body Force = 2\nEnd\n'
            '\nMaterial 2\n    Name = "MortarFill"\n'
            f'    Youngs Modulus = Real {fill_definition["youngs_modulus"]:.12g}\n'
            f'    Poisson Ratio = Real {fill_definition["poisson_ratio"]:.12g}\n'
            f'    Density = Real {fill_definition["density"]:.12g}\nEnd\n'
            '\nBody Force 2\n'
            f'    Stress Bodyforce 3 = Real {fill_definition["density"] * config["loads"]["gravity"] + 0.:.12g}\n'
            'End\n'
        )
    if solver_stiffness:
        text = text.replace(
            "    Variable DOFs = 3\n",
            "    Variable DOFs = 3\n    Apply Mortar BCs = Logical True\n", 1,
        )
        text += spring_conditions(text, boundary_map, solver_stiffness, solver_pairs)
    next_bc = max(int(value) for value in re.findall(r"^Boundary Condition (\d+)$", text, re.M)) + 1
    for index, (tag, matrix) in enumerate(zip(unique_support_tags, support_tensors, strict=True)):
        entries = "".join(
            f"    Spring {i + 1}{j + 1} = Real {matrix[i, j]:.12g}\n"
            for i in range(3) for j in range(3) if matrix[i, j] != 0
        )
        text += (
            f"\nBoundary Condition {next_bc + index}\n"
            f'    Name = "ElasticLayerSeat_{index:05d}"\n'
            f"    Target Boundaries(1) = {boundary_map[int(tag)]}\n"
            f"{entries}End\n"
        )
    path.write_text(text.replace("combined_results_mpi", "three_body_results"), encoding="utf-8")

    mesh_sizing = dict(mesh_sizing)
    mesh_sizing.update({
        "bedrock_volume": "omitted",
        "interface_policy": (
            ("Concrete wall retained; wall-seat support triangles use the configured "
             "elastic-layer tensor at each face centroid."
             if foundation is None else
             "Concrete wall and foundation retained; foundation-seat support triangles use "
             "the configured elastic-layer tensor at each face centroid.")
        ),
    })
    if foundation is not None:
        foundation.report["support"] = dict(foundation_support(config))
        foundation_report = dict(foundation.report)
        foundation_report["bedrock_connection"] = "elastic_layer"
    else:
        foundation_report = {"present": False}
    support_report = {
        "model": "elastic_layer",
        "depth_rule": "face-centroid vertical distance to geometry.bedrock.domain.bottom_z_m",
        "normal_stiffness_rule": "E*(1-nu)/((1+nu)*(1-2*nu)*h)",
        "tangential_stiffness_rule": "E/(2*(1+nu)*h)",
        "discretisation": {
            "FEniCSx_and_Code_Aster": "consistent triangular P1 face tensor springs",
            "Elmer": "face-wise consistent surface Spring integration",
        },
        "effective_depth_min_m": float(layer["effective_depth_m"].min()),
        "effective_depth_max_m": float(layer["effective_depth_m"].max()),
        "seat_area_m2": float(layer["face_area_m2"].sum()),
        "support_node_count": int(len(layer["support_nodes"])),
        "face_count": int(len(seat_faces)),
        "support_nodes": layer["support_nodes"].tolist(),
        "support_matrices_n_per_m": layer["support_matrices_n_per_m"].tolist(),
        "face_groups": [
            {"source_tag": int(tag), "matrix_n_per_m3": matrix.tolist()}
            for tag, matrix in zip(unique_support_tags, support_tensors, strict=True)
        ],
        "limitations": [
            "Independent local springs omit cross-seat bedrock coupling",
            "Rock self-weight settlement is omitted",
            "Effective depth is a geometric preliminary-assessment assumption",
            "Linear springs transmit tension and shear; no rock separation or yielding",
        ],
    }
    if "spring_n_per_m3" in config.get("bedrock_analysis", {}):
        support_report.update({
            "depth_rule": "not used for supplied distributed coefficients",
            "normal_stiffness_rule": "supplied global z stiffness per area",
            "tangential_stiffness_rule": "supplied global x/y stiffness per area",
            "spring_n_per_m3": dict(config["bedrock_analysis"]["spring_n_per_m3"]),
        })
        support_report["limitations"] = [
            entry for entry in support_report["limitations"]
            if not entry.startswith("Effective depth")
        ]
    wall_foundation_note = (
        "wall-only body; foundation compliance is not separately calculated or added to the direct seat spring"
        if foundation is None else
        "perfectly bonded wall/foundation (shared nodes; zero relative displacement)"
        if bonded_foundation else
        "wall/foundation directional springs from geometry.foundation.support.spring_n_per_m3"
    )
    joint_note = (
        wall_foundation_note
        if foundation is None else
        wall_foundation_note + "; preliminary compliant local elastic-layer foundation support"
    )
    if joint_list:
        joint_note += (
            f"; wall blocks joined at z={joint_levels_text} m by directional springs "
            f"from {WALL_JOINT_SOURCE}"
        )
    fill_report = {}
    if fill is not None:
        joint_note += "; mortar fill on the wall's steps joined to the wall by material.mortar.bond_spring_n_per_m3"
        fill_report = {"mortar_fill": {
            **fill.report,
            "material": {key: fill_definition[key] for key in ("density", "youngs_modulus", "poisson_ratio")},
            "bond_spring_n_per_m3": dict(fill_definition["bond_spring_n_per_m3"]),
            "connection": "own nodes; linear springs to the wall faces it covers (they carry tension and shear)",
            "reporting": "excluded from wall stress, wall displacement and concrete volume",
            "engineering_validated": False,
        }}
    report = {
        **fill_report,
        "foundation": foundation_report,
        "foundation_bedrock_connection": "elastic_layer" if foundation is not None else None,
        "wall_foundation_connection": (
            None if foundation is None else "bonded" if bonded_foundation else "spring"
        ),
        "assumptions": [
            wall_foundation_note,
            *(["mortar fill on the wall's thickness steps: a separate soft body joined to the wall by linear "
               "springs; its sloped face carries the tailwater pressure of the wall faces it covers"]
              if fill is not None else []),
            ("foundation and bedrock volumes omitted; direct wall-base springs retain configured compliance"
             if foundation is None else
             "concrete foundation retained; no bedrock volume or rock self-weight settlement"),
            *support_report["limitations"],
            "wall-only stress reporting and damage region",
            "zero uplift",
            "simultaneous gravity and existing concrete water loads",
        ],
        "purpose": "Preliminary wall-on-compliant-bedrock elastic-layer analysis",
        "joints": "spring",
        "interface_stiffness_n_per_m3": {
            **solver_stiffness,
            **{
                name: value
                for name, value in stiffness.items()
                if isinstance(pair_contract.get(name), dict)
            },
        },
        "interface_stiffness_sources": {
            **{joint["name"]: WALL_JOINT_SOURCE for joint in joint_list},
            **({} if foundation is None or bonded_foundation else {
                "wall_foundation": "geometry.foundation.support.spring_n_per_m3",
            }),
            **({"wall_mortar": "material.mortar.bond_spring_n_per_m3"} if fill is not None else {}),
        },
        "spring_pairs": {
            name: value if isinstance(value, dict) else list(value)
            for name, value in pair_contract.items()
            if name.split("/")[0] in stiffness
        },
        "wall_connection": "spring_jointed_blocks" if joint_list else "single_monolithic_body",
        "wall_joints": joint_list,
        "nodes": len(nodes),
        "cells_by_body": dict(Counter(concrete.region_ids)),
        "mesh_sizing": mesh_sizing,
        "solver_body_ids": {
            "wall": WALL_BODY,
            **({"foundation": 2} if foundation is not None else {}),
            **({"mortar_fill": 3} if fill is not None else {}),
            **({"crest": 5} if 5 in concrete.region_ids else {}),
        },
        "source_body_ids": {
            "wall": WALL_BODY,
            "crest": CREST_REGION_ID,
            **({"foundation": 3} if foundation is not None else {}),
            **({"mortar_fill": MORTAR_FILL_REGION_ID} if fill is not None else {}),
        },
        "boundary_id_map": boundary_map,
        "rock_outer_support": {"model": "elastic_layer"},
        "elastic_layer_support": support_report,
        "wall_rock_seat_triangles": int(len(seat_faces)),
        "wall_underside": {
            "profile": "piecewise_linear_bedrock_contours" if foundation is None else "stepped_45deg_chamfer",
            "elevation_quantization": foundation is not None,
            "radial_extent": "full_wall_thickness",
        },
        "geometry": {
            "mesh_method": "concrete_only_elastic_layer",
            "bottom_z_m": float(bottom_z),
            "seat_triangles": int(len(seat_faces)),
            "seat_area_m2": support_report["seat_area_m2"],
        },
        "concrete_element_types": sorted({kind for kind, _ in concrete.cells}),
        "linear_solver": {
            "method": "BiCGStabl", "preconditioner": "ILU2" if foundation is not None else "ILU1",
            "ilu_factor": 0.01, "convergence_tolerance": 1e-10,
        },
        "solver_input": path.name,
        "result_name": "three_body_results",
        "result": None,
        "wall_bedrock_connection": "spring" if foundation is None else "not_in_contact",
        "connection_assumption": joint_note,
        "active_support": (
            "local elastic-layer tensor springs at the wall base; "
            "wall-only body and wall-only stress reporting/cracking"
        ),
        "stress_reporting_scope": "wall",
        "engineering_validated": False,
    }
    (output / "diagnostic.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def spring_conditions(
    text: str, boundary_map: dict[int, int], stiffness: dict[str, dict[str, float]],
    pairs: dict[str, tuple[int, int]] | None = None,
) -> str:
    """Mortar spring pairs: traction = k * (relative displacement), N/m^3."""
    first = max(int(n) for n in re.findall(r"^Boundary Condition (\d+)$", text, re.M)) + 1
    sections = []
    active = [(name, pair) for name, pair in (pairs or SPRING_PAIRS).items() if name in stiffness]
    for offset, (name, (slave, master)) in enumerate(active):
        slave_bc, master_bc = first + 2 * offset, first + 2 * offset + 1
        coefficients = "".join(
            f"    Mortar BC Coefficient Displacement {i} = Real {stiffness[name][axis]:.12g}\n"
            for i, axis in enumerate(("x", "y", "z"), start=1)
        )
        sections.append(
            f"\nBoundary Condition {slave_bc}\n"
            f"    Name = \"{name}_spring\"\n"
            f"    Target Boundaries(1) = {boundary_map[slave]}\n"
            f"    Mortar BC = Integer {master_bc}\n"
            "    Galerkin Projector = Logical True\n"
            "    Normal Projector = Logical True\n"
            + ("    Save Projector = Logical True\n" if "/" in name else "")
            + f"{coefficients}End\n"
            f"\nBoundary Condition {master_bc}\n"
            f"    Name = \"{name}_master\"\n"
            f"    Target Boundaries(1) = {boundary_map[master]}\n"
            "End\n"
        )
    return "".join(sections)


def spring_partition_options(
    boundary_map: dict[int, int], pairs: dict[str, tuple[int, int]] | None = None,
) -> tuple[str, ...]:
    # Elmer's mortar projector silently gives wrong answers when the two sides
    # of a joint sit on different ranks; keep every joint face on one rank.
    tags = [str(boundary_map[tag]) for pair in (pairs or SPRING_PAIRS).values()
            if all(tag in boundary_map for tag in pair) for tag in pair]
    # A partition-only source mesh coalesces large planar inventories to one
    # tag; original face labels are restored before solver launch.
    if len(tags) > 128:
        return ("-partdual", "-connect", str(min(map(int, tags))), "-halobc")
    return ("-partdual", "-connect", *tags, "-halobc")


def check_spring_partitions(
    mesh: Path, partitions: int, boundary_map: dict[int, int],
    pairs: dict[str, tuple[int, int]] | None = None,
) -> None:
    """Fail unless both sides of every spring joint are on the same single rank."""
    owners: dict[int, set[int]] = {}
    for part in range(1, partitions + 1):
        with (mesh / f"partitioning.{partitions}" / f"part.{part}.boundary").open() as stream:
            for line in stream:
                owners.setdefault(int(line.split()[1]), set()).add(part)
    for name, pair in (pairs or SPRING_PAIRS).items():
        if not any(tag in boundary_map for tag in pair):
            continue
        ranks = [owners.get(boundary_map[tag], set()) for tag in pair]
        if len(ranks[0]) != 1 or ranks[0] != ranks[1]:
            raise RuntimeError(f"{name} spring sides were split across ranks {ranks}")


def solve(output: Path, timeout: int | None = 480, partitions: int = 4) -> Path:
    if partitions < 1 or (timeout is not None and timeout <= 0):
        raise ValueError("Partitions and optional solver timeout must be positive")
    report_path = output / "diagnostic.json"
    report = json.loads(report_path.read_text())
    if (output / "results").exists():
        raise ValueError("Results directory already exists; prepare a fresh run to exclude stale results")
    requested_partitions = partitions
    if (os.name == "nt" and report.get("rock_outer_support", {}).get("model") == "elastic_layer"
            and partitions > 1):
        partitions = 1
        reason = (
            "Elastic-layer spring/mortar meshes use one Elmer rank: the installed Windows "
            "MPI solver crashes during ParallelInitMatrix with multiple ranks."
        )
        print(f"Elmer compatibility: {reason} Requested ranks: {requested_partitions}.", flush=True)
        report["parallel_compatibility"] = {
            "requested_partitions": requested_partitions,
            "effective_partitions": partitions,
            "reason": reason,
        }
        report_path.write_text(json.dumps(report, indent=2))
    foundation_cell_type = (
        report.get("foundation", {}).get("solver_cell_type")
        if report.get("foundation")
        else None
    )
    if report.get("foundation") and report.get("joints") == "spring" and partitions > 1:
        partitions = 1
        reason = (
            "Foundation spring interfaces use one Elmer rank: ElmerGrid removes "
            "the coincident two-parent mortar boundaries during multi-rank "
            "partitioning."
        )
        print(f"Elmer compatibility: {reason} Requested ranks: {requested_partitions}.", flush=True)
        report["parallel_compatibility"] = {
            "requested_partitions": requested_partitions,
            "effective_partitions": partitions,
            "reason": reason,
        }
        report_path.write_text(json.dumps(report, indent=2))
    executable = shutil.which("ElmerSolver_mpi")
    if executable is None:
        raise RuntimeError("ElmerSolver_mpi unavailable")
    launcher, option = mpi_launcher()
    pvpython_executable()
    spring = report.get("joints") == "spring"
    boundary_map = {int(k): v for k, v in report["boundary_id_map"].items()}
    from .mortar_interfaces import expand_spring_pairs
    pairs = expand_spring_pairs(report.get("spring_pairs", SPRING_PAIRS))
    options = spring_partition_options(boundary_map, pairs) if spring else ()
    print(f"Converting and partitioning three-body mesh ({partitions} rank(s))...", flush=True)
    partition_source = output / "three_body.msh"
    original_boundary_tags = None
    if not convert_with_elmergrid(
        partition_source, output / "mesh",
        partitions if partitions > 1 else None, options if partitions > 1 else (),
    ):
        raise RuntimeError("ElmerGrid unavailable")
    if original_boundary_tags is not None:
        from .mortar_interfaces import restore_partition_boundary_tags
        report["partition_boundary_restoration"] = restore_partition_boundary_tags(
            output / "mesh", original_boundary_tags,
        )
        report_path.write_text(json.dumps(report, indent=2))
    if partitions == 1 and report.get("foundation") and spring:
        solver_path = output / report.get("solver_input", "dam_model.sif")
        solver_text = solver_path.read_text(encoding="utf-8")
        replacements = {
            "    Linear System Solver = Iterative\n":
                "    Linear System Solver = Direct\n"
                "    Linear System Direct Method = UMFPACK\n",
        }
        for old, new in replacements.items():
            if old not in solver_text:
                raise ValueError("Expected serial mixed-HEXA iterative solver settings are missing")
            solver_text = solver_text.replace(old, new, 1)
        for line in (
            "    Linear System Iterative Method = BiCGStabl\n",
            "    Linear System Preconditioning = ILU2\n",
            "    Linear System ILU Factor = Real 0.01\n",
        ):
            solver_text = solver_text.replace(line, "", 1)
        solver_path.write_text(solver_text, encoding="utf-8")
        report["linear_solver"] = "UMFPACK direct (serial mixed-HEXA compatibility)"
        report_path.write_text(json.dumps(report, indent=2))
    if spring and partitions > 1:
        check_spring_partitions(output / "mesh", partitions, boundary_map, pairs)
    check_active_bodies(output / "mesh", output / report.get("solver_input", "diagnostic.sif"))
    (output / "results").mkdir()
    environment = os.environ.copy()
    environment.setdefault("ELMER_HOME", str(Path(executable).resolve().parent.parent))
    log_path = output / "solver.log"
    print(f"Starting Elmer; live output below is also saved to {log_path}", flush=True)
    with log_path.open("w") as log:
        worker = subprocess.Popen(
            [launcher, option, str(partitions), executable,
             report.get("solver_input", "diagnostic.sif")], cwd=output,
            env=environment, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            code = wait_for_solver(worker, log_path, timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/PID", str(worker.pid), "/T", "/F"], check=True)
            raise RuntimeError("Solver exceeded the requested time limit; inspect solver.log")
        except KeyboardInterrupt:
            subprocess.run(["taskkill", "/PID", str(worker.pid), "/T", "/F"], check=True)
            raise
    if code != 0:
        raise RuntimeError(f"Elmer exited {code}; inspect {output / 'solver.log'}")
    result = output / "results" / f"{report.get('result_name', 'three_body_diagnostic')}_t0001.pvtu"
    if not result.is_file() and not (partitions == 1 and result.with_suffix(".vtu").is_file()):
        raise RuntimeError("Elmer did not produce its expected PVTU")
    attribute_result(output, result, timeout=None if timeout is None else 90)
    gaps = measure_joint_gaps(
        result, timeout=None if timeout is None else 120,
        joint_levels_m=[joint["z_m"] for joint in report.get("wall_joints", [])],
    )
    if not gaps["finite_displacement"]:
        raise RuntimeError("Solved displacement contains non-finite values")
    if not gaps["finite_stress"]:
        raise RuntimeError("Solved stress contains non-finite values")
    if spring:
        check_spring_gaps(gaps, report["interface_stiffness_n_per_m3"])
    for interface in ("wall_bedrock", "wall_foundation", "foundation_bedrock"):
        if report.get(f"{interface}_connection") == "bonded":
            seat = gaps["joints"][interface]
            if (seat["locations"] <= 0 or not np.isfinite(seat["max_abs_gap_m"])
                    or seat["max_abs_gap_m"] > 1e-10):
                raise RuntimeError(f"Bonded {interface.replace('_', '/')} displacement continuity check failed")
    report["result"] = str(result)
    report["solver_exit_code"] = code
    report["partitions"] = partitions
    report["joint_gaps"] = gaps
    report_path.write_text(json.dumps(report, indent=2))
    return result


def check_active_bodies(mesh: Path, solver_input: Path) -> None:
    """Reject ElmerGrid body renumbering that leaves volume elements inactive."""
    sources = [mesh / "mesh.elements"]
    if not sources[0].is_file():
        # A partitioned conversion writes only partitioning.N/part.K.elements;
        # the body column has the same position in both formats.
        sources = sorted(mesh.glob("partitioning.*/part.*.elements"))
        if not sources:
            raise RuntimeError(f"No Elmer mesh elements were found under {mesh}")
    actual = set()
    for source in sources:
        with source.open() as stream:
            actual.update(int(line.split()[1]) for line in stream if line.strip())
    declared = set()
    for body, block in re.findall(r"(?ms)^Body (\d+)\n(.*?)^End\s*$",
                                  solver_input.read_text(encoding="utf-8")):
        if not re.search(r"(?m)^\s*Equation\s*=\s*[1-9]\d*\s*$", block):
            continue
        target = re.search(r"(?m)^\s*Target Bodies\(\d+\)\s*=\s*(?:Integer\s+)?([\d ]+)\s*$", block)
        if target:
            declared.update(int(value) for value in target.group(1).split())
        else:
            declared.add(int(body))
    if actual != declared:
        raise RuntimeError(
            f"Elmer mesh bodies {sorted(actual)} differ from active solver bodies {sorted(declared)}; "
            "check ElmerGrid body renumbering before solving"
        )


def wait_for_solver(
    worker: subprocess.Popen, log_path: Path, timeout: int | None,
) -> int:
    """Relay solver output and heartbeats without imposing a default run limit."""
    started = time.monotonic()
    with log_path.open(encoding="utf-8", errors="replace") as stream:
        while True:
            elapsed = time.monotonic() - started
            if timeout is not None and elapsed >= timeout:
                raise subprocess.TimeoutExpired(worker.args, timeout)
            interval = 30. if timeout is None else min(30., timeout - elapsed)
            try:
                code = worker.wait(timeout=interval)
            except subprocess.TimeoutExpired:
                text = stream.read()
                if text:
                    print(text, end="" if text.endswith("\n") else "\n", flush=True)
                print(f"Elmer running: {time.monotonic() - started:.0f} s elapsed"
                      " (no automatic timeout unless requested).", flush=True)
            else:
                text = stream.read()
                if text:
                    print(text, end="" if text.endswith("\n") else "\n", flush=True)
                return code


def check_spring_gaps(gaps: dict, stiffness: dict[str, dict[str, float]]) -> None:
    """Reject the silent-garbage pattern: missing joints or implausible openings.

    Check each global-axis traction using its configured stiffness. The 100 MPa
    component ceiling is a plausibility check, not an engineering acceptance limit.
    """
    for name in stiffness:
        interface, separator, face = name.partition("/")
        joint = gaps["joints"].get(interface)
        if separator and joint is not None:
            joint = joint.get("faces", {}).get(face)
        if joint is None:
            raise RuntimeError(f"No {name} joint locations found in the result")
        if joint["locations"] == 0:
            raise RuntimeError(f"No {name} joint locations found in the result")
        maximum = np.asarray(joint["max_abs_gap_by_axis_m"], dtype=float)
        if maximum.shape != (3,) or not np.isfinite(maximum).all() or np.any(maximum < 0):
            raise RuntimeError(f"Invalid {name} directional joint gaps")
        coefficients = np.array([stiffness[name][axis] for axis in ("x", "y", "z")])
        if np.any(maximum * coefficients > 100e6):
            raise RuntimeError(f"{name} joint gap implies >100 MPa traction; result rejected")


def pvpython_executable() -> str:
    executable = shutil.which("pvpython")
    if executable is None and os.name == "nt":
        candidates = sorted(Path(os.environ.get("ProgramFiles", r"C:\Program Files")).glob(
            r"ParaView*\bin\pvpython.exe",
        ))
        if candidates:
            executable = str(candidates[-1])
    if executable is None:
        raise RuntimeError("ParaView pvpython is required to post-process the diagnostic result")
    return executable


def measure_joint_gaps(
    result: Path, timeout: int | None = 120, joint_levels_m: list[float] | None = None,
) -> dict[str, object]:
    """Seat gaps, plus wall_joint_k gaps at each wall block joint elevation (m)."""
    completed = subprocess.run(
        [pvpython_executable(), str(Path(__file__).with_name("measure_joint_gaps.py")), str(result),
         *([f"levels={','.join(f'{level:.12g}' for level in joint_levels_m)}"] if joint_levels_m else [])],
        check=True, timeout=timeout, capture_output=True, text=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def attribute_result(output: Path, result: Path, timeout: int | None = 90) -> None:
    """Attach body labels by exact source-cell coordinates, not spatial guesses."""
    subprocess.run(
        [pvpython_executable(), str(Path(__file__).with_name("attribute_diagnostic_result.py")),
         str(output), str(result)], check=True, timeout=timeout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream-margin-m", type=float, help="Override the configured stream margin (m)")
    parser.add_argument("--bank-margin-m", type=float, help="Override the configured bank margin (m)")
    parser.add_argument("--bottom-z-m", type=float, help="Override the configured rock bottom elevation (m)")
    parser.add_argument("--joints", choices=JOINT_MODELS, default="bonded")
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--timeout-s", type=int, default=480)
    args = parser.parse_args()
    prepare(
        args.root, args.output, args.stream_margin_m, args.bank_margin_m,
        args.joints, args.bottom_z_m,
    )
    print(solve(args.output, args.timeout_s, args.partitions))


if __name__ == "__main__":
    main()
