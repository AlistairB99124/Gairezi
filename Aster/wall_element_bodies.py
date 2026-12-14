"""Split selected native wall faces into independently joined components."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite

import numpy as np


def _face_area(points: np.ndarray, face: np.ndarray) -> float:
    coordinates = points[np.asarray(face, dtype=np.int64)]
    if len(coordinates) == 3:
        triangles = (coordinates,)
    else:
        triangles = (
            coordinates[[0, 1, 2]],
            coordinates[[0, 2, 3]],
        )
    return float(sum(
        0.5 * np.linalg.norm(np.cross(
            triangle[1] - triangle[0],
            triangle[2] - triangle[0],
        ))
        for triangle in triangles
    ))


def _body_block_keys(arrays: dict) -> list[str]:
    keys = []
    for key in (
        "hexa8_wall",
        "tetra4_wall",
        "hexa8_crest",
        "tetra4_crest",
    ):
        if len(arrays.get(key, ())):
            keys.append(key)
    return keys


def split_wall_into_element_bodies(
    arrays: dict,
    spring_n_per_m3: dict[str, float],
    *,
    selection: dict | None = None,
) -> tuple[dict, dict]:
    """Disconnect selected native wall/crest faces and add nodal joints."""
    from Aster.automatic_cohesive import split_for_joints
    from Aster.mixed_topology import mixed_interior_faces

    if any(key in arrays for key in ("hexa20_wall", "hexa20_crest")):
        raise ValueError(
            "Element-body joints require concrete_hexahedral_order=8"
        )
    coefficients = np.asarray(
        [spring_n_per_m3[axis] for axis in ("x", "y", "z")],
        dtype=float,
    )
    if not np.isfinite(coefficients).all() or np.any(coefficients <= 0.0):
        raise ValueError("Element-body joint stiffness must be positive and finite")

    source = dict(arrays)
    source["wall_region_include_foundation"] = np.asarray(False)
    block_keys = _body_block_keys(source)
    old_blocks = [
        np.asarray(source[key], dtype=np.int64).copy() for key in block_keys
    ]
    if not old_blocks:
        raise ValueError("Element-body joints require native wall cells")
    old_points = np.asarray(source["nodes"], dtype=float)
    (
        all_quad_faces,
        all_quad_owners,
        all_tri_faces,
        all_tri_owners,
        _,
    ) = mixed_interior_faces(source)
    if selection is None:
        quad_faces = all_quad_faces
        quad_owners = all_quad_owners
        tri_faces = all_tri_faces
        tri_owners = all_tri_owners
        quad_flags = np.ones((len(quad_faces), 3), dtype=bool)
        tri_flags = np.ones((len(tri_faces), 3), dtype=bool)
    else:
        quad_faces = np.asarray(selection["quads"], dtype=np.int64).reshape(-1, 4)
        quad_owners = np.asarray(
            selection["quad_owners"], dtype=np.int64
        ).reshape(-1, 2)
        tri_faces = np.asarray(
            selection["triangles"], dtype=np.int64
        ).reshape(-1, 3)
        tri_owners = np.asarray(
            selection["triangle_owners"], dtype=np.int64
        ).reshape(-1, 2)
        quad_flags = np.asarray(
            selection["quad_flags"], dtype=bool
        ).reshape(-1, 3)
        tri_flags = np.asarray(
            selection["triangle_flags"], dtype=bool
        ).reshape(-1, 3)
    if not len(quad_faces) and not len(tri_faces):
        raise ValueError("Wall element-body joints found no shared wall faces")

    split = split_for_joints(source, {
        "quad": quad_faces,
        "tri": tri_faces,
    })
    result = split["arrays"]
    points = np.asarray(result["nodes"], dtype=float)
    new_blocks = [
        np.asarray(result[key], dtype=np.int64) for key in block_keys
    ]

    incident: dict[int, list[int]] = defaultdict(list)
    cell_old: list[np.ndarray] = []
    cell_new: list[np.ndarray] = []
    for old_block, new_block in zip(old_blocks, new_blocks):
        for old_cell, new_cell in zip(old_block, new_block):
            owner = len(cell_old)
            cell_old.append(old_cell)
            cell_new.append(new_cell)
            for node in old_cell:
                incident[int(node)].append(owner)

    def owner_of(face: np.ndarray) -> int | None:
        values = [int(node) for node in face]
        candidates = set(incident.get(values[0], ()))
        for node in values[1:]:
            candidates.intersection_update(incident.get(node, ()))
        candidates = sorted(
            owner for owner in candidates
            if set(values).issubset(set(map(int, cell_old[owner])))
        )
        if not candidates:
            return None
        if len(candidates) > 1:
            raise ValueError(
                f"Face {tuple(values)} has multiple wall-element owners"
            )
        return candidates[0]

    def remap(face: np.ndarray) -> np.ndarray:
        owner = owner_of(face)
        if owner is None:
            return np.asarray(face, dtype=np.int64).copy()
        old_cell = cell_old[owner]
        new_cell = cell_new[owner]
        return np.asarray([
            new_cell[int(np.flatnonzero(old_cell == int(node))[0])]
            for node in face
        ], dtype=np.int64)

    old_slave = np.asarray(
        source.get("joint_slave_tri3", np.empty((0, 3), dtype=np.int64)),
        dtype=np.int64,
    ).reshape(-1, 3)
    old_master = np.asarray(
        source.get("joint_master_tri3", np.empty((0, 3), dtype=np.int64)),
        dtype=np.int64,
    ).reshape(-1, 3)
    old_pairs = np.asarray(
        source.get(
            "seg2_wall_foundation_springs",
            np.empty((0, 2), dtype=np.int64),
        ),
        dtype=np.int64,
    ).reshape(-1, 2)
    old_areas = np.asarray(
        source.get(
            "wall_foundation_tributary_area_m2",
            np.empty(0, dtype=float),
        ),
        dtype=float,
    )
    old_stiffness = np.asarray(
        source.get(
            "interface_stiffness_n_per_m",
            np.empty((0, 3), dtype=float),
        ),
        dtype=float,
    ).reshape(-1, 3)
    old_names = np.asarray(
        source.get("interface_names", np.empty(0, dtype=object)),
        dtype=object,
    )
    if not (
        len(old_pairs)
        == len(old_areas)
        == len(old_stiffness)
        == len(old_names)
    ):
        raise ValueError("Existing interface spring arrays are inconsistent")

    new_pairs: list[tuple[int, int]] = []
    new_areas: list[float] = []
    new_stiffness: list[np.ndarray] = []
    new_names: list[str] = []
    for row, (pair, area, stiffness) in enumerate(zip(
        old_pairs, old_areas, old_stiffness
    )):
        matching = np.flatnonzero(
            (np.any(old_slave == int(pair[0]), axis=1))
            & (np.any(old_master == int(pair[1]), axis=1))
        )
        contributions: dict[tuple[int, int], float] = defaultdict(float)
        for face_row in matching:
            slave = old_slave[face_row]
            master = old_master[face_row]
            slave_position = np.flatnonzero(slave == int(pair[0]))
            master_position = np.flatnonzero(master == int(pair[1]))
            if len(slave_position) != 1 or len(master_position) != 1:
                raise ValueError(
                    f"Interface spring {row} does not map uniquely to its face"
                )
            first = remap(slave)
            second = remap(master)
            mapped = (
                int(first[int(slave_position[0])]),
                int(second[int(master_position[0])]),
            )
            contributions[mapped] += _face_area(old_points, slave) / 3.0
        if not contributions:
            raise ValueError(
                f"Interface spring {row} has no matching wall interface face"
            )
        total = float(sum(contributions.values()))
        density = np.asarray(stiffness, dtype=float) / float(area)
        for mapped, weight in sorted(contributions.items()):
            share = float(weight) / total
            mapped_area = float(area) * share
            new_pairs.append(mapped)
            new_areas.append(mapped_area)
            new_stiffness.append(mapped_area * density)
            new_names.append(str(old_names[row]))

    mapped_slave = np.asarray([remap(face) for face in old_slave]).reshape(-1, 3)
    mapped_master = np.asarray([remap(face) for face in old_master]).reshape(-1, 3)
    coefficient_rows = list(np.asarray(
        source.get(
            "joint_coefficients_n_per_m3",
            np.empty((0, 3), dtype=float),
        ),
        dtype=float,
    ).reshape(-1, 3))

    internal_face_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for joints in (
        np.asarray(split.get("quad_joints", ()), dtype=np.int64).reshape(-1, 8),
        np.asarray(split.get("tri_joints", ()), dtype=np.int64).reshape(-1, 6),
    ):
        if not len(joints):
            continue
        width = joints.shape[1] // 2
        for joint in joints:
            internal_face_pairs.append((
                joint[:width].copy(),
                joint[width:].copy(),
            ))
    cell_count = sum(len(block) for block in old_blocks)
    parent = np.arange(cell_count, dtype=np.int64)

    def root(cell: int) -> int:
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = int(parent[cell])
        return cell

    selected_quad = {
        tuple(sorted(map(int, face))) for face in quad_faces
    }
    selected_tri = {
        tuple(sorted(map(int, face))) for face in tri_faces
    }
    for face, pair in zip(all_quad_faces, all_quad_owners):
        if tuple(sorted(map(int, face))) not in selected_quad:
            left, right = map(int, pair)
            a, b = root(left), root(right)
            if a != b:
                parent[max(a, b)] = min(a, b)
    for face, pair in zip(all_tri_faces, all_tri_owners):
        if tuple(sorted(map(int, face))) not in selected_tri:
            left, right = map(int, pair)
            a, b = root(left), root(right)
            if a != b:
                parent[max(a, b)] = min(a, b)
    roots = [root(cell) for cell in range(cell_count)]
    root_ids = {
        value: index + 1
        for index, value in enumerate(sorted(set(roots)))
    }
    cell_body_ids = np.asarray(
        [root_ids[value] for value in roots], dtype=np.int64
    )

    body_pairs = np.vstack([
        np.asarray(quad_owners, dtype=np.int64).reshape(-1, 2),
        np.asarray(tri_owners, dtype=np.int64).reshape(-1, 2),
    ])
    body_pairs = cell_body_ids[body_pairs]
    quad_joints = np.asarray(
        split.get("quad_joints", ()), dtype=np.int64
    ).reshape(-1, 8)
    tri_joints = np.asarray(
        split.get("tri_joints", ()), dtype=np.int64
    ).reshape(-1, 6)
    if len(body_pairs) != len(internal_face_pairs):
        raise ValueError(
            "Element-joint owner metadata does not match the split face bank"
        )

    joint_pair_areas: dict[tuple[int, int], float] = defaultdict(float)
    for first, second in internal_face_pairs:
        width = len(first)
        contribution = _face_area(points, first) / width
        for left, right in zip(first, second):
            joint_pair_areas[(int(left), int(right))] += contribution
    element_spring_start = len(new_pairs)
    for pair, area in sorted(joint_pair_areas.items()):
        new_pairs.append(pair)
        new_areas.append(float(area))
        new_stiffness.append(coefficients * float(area))
        new_names.append("wall_element_joint")

    raw_stiffness = np.asarray(new_stiffness, dtype=float).reshape(-1, 3)
    compact_stiffness = np.asarray([
        float(format(float(value), ".5g"))
        for value in raw_stiffness.ravel()
    ], dtype=float).reshape(-1, 3)
    maximum_relative_rounding = float(np.max(
        np.abs(compact_stiffness - raw_stiffness) / raw_stiffness
    ))

    element_slave: list[np.ndarray] = []
    element_master: list[np.ndarray] = []
    for first, second in internal_face_pairs:
        triangles = (
            ((0, 1, 2), (0, 2, 3))
            if len(first) == 4
            else ((0, 1, 2),)
        )
        for indices in triangles:
            element_slave.append(first[list(indices)])
            element_master.append(second[list(indices)])
            coefficient_rows.append(coefficients.copy())

    result["seg2_wall_foundation_springs"] = np.asarray(
        new_pairs, dtype=np.int64
    ).reshape(-1, 2)
    result["wall_foundation_tributary_area_m2"] = np.asarray(
        new_areas, dtype=float
    )
    result["interface_stiffness_n_per_m"] = np.asarray(
        compact_stiffness, dtype=float
    ).reshape(-1, 3)
    result["interface_names"] = np.asarray(new_names, dtype=str)
    result["joint_slave_tri3"] = np.vstack([
        mapped_slave,
        np.asarray(element_slave, dtype=np.int64).reshape(-1, 3),
    ])
    result["joint_master_tri3"] = np.vstack([
        mapped_master,
        np.asarray(element_master, dtype=np.int64).reshape(-1, 3),
    ])
    result["joint_coefficients_n_per_m3"] = np.asarray(
        coefficient_rows, dtype=float
    ).reshape(-1, 3)
    result["wall_element_joint_first_tri3_row"] = np.asarray(
        len(mapped_slave), dtype=np.int64
    )
    result["wall_element_joint_tri3_count"] = np.asarray(
        len(element_slave), dtype=np.int64
    )
    if len(source.get("tri3_wall_foundation_contact", ())):
        result["tri3_wall_foundation_contact"] = np.asarray([
            remap(face)
            for face in source["tri3_wall_foundation_contact"]
        ], dtype=np.int64).reshape(-1, 3)

    body_id = 0
    for key in block_keys:
        rows = len(result[key])
        result[f"element_body_id_{key}"] = cell_body_ids[
            body_id:body_id + rows
        ].copy()
        body_id += rows
    result["wall_element_body_count"] = np.asarray(
        len(root_ids), dtype=np.int64
    )
    result["wall_element_joint_face_count"] = np.asarray(
        len(internal_face_pairs), dtype=np.int64
    )
    result["wall_element_joint_spring_count"] = np.asarray(
        len(new_pairs) - element_spring_start, dtype=np.int64
    )
    result["wall_element_joint_hexa8"] = quad_joints
    result["wall_element_joint_penta6"] = tri_joints
    result["wall_element_joint_body_pairs"] = body_pairs
    result["wall_element_joint_cell_pairs"] = np.vstack([
        np.asarray(quad_owners, dtype=np.int64).reshape(-1, 2),
        np.asarray(tri_owners, dtype=np.int64).reshape(-1, 2),
    ])
    result["wall_element_joint_face_widths"] = np.asarray(
        [4] * len(quad_joints) + [3] * len(tri_joints),
        dtype=np.int64,
    )
    result["wall_element_joint_radial_section"] = np.concatenate((
        quad_flags[:, 0], tri_flags[:, 0],
    ))
    result["wall_element_joint_base_course"] = np.concatenate((
        quad_flags[:, 2], tri_flags[:, 2],
    ))
    result["compact_interface_spring_groups"] = np.asarray(True)

    report = {
        "model": "spring",
        "body_count": len(root_ids),
        "joint_face_count": len(internal_face_pairs),
        "joint_spring_count": len(new_pairs) - element_spring_start,
        "added_nodes": len(points) - len(old_points),
        "node_count": len(points),
        "spring_n_per_m3": {
            axis: float(value)
            for axis, value in zip(("x", "y", "z"), coefficients)
        },
        "stiffness_group_precision_significant_digits": 5,
        "maximum_relative_stiffness_rounding": maximum_relative_rounding,
        "scope": "native wall and crest HEXA8/TETRA4 cells",
    }
    return result, report
