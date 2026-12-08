"""Six chainage regions separated by five native vertical wall joints."""
from __future__ import annotations

import numpy as np

REGION_COUNT = 6
REFERENCE_CHAINAGE_M = 97.0
CHAINAGE_REFERENCE_RADIUS_M = 80.0
PLANE_TOLERANCE_M = 1.0e-6


def _block_keys(arrays: dict) -> tuple[str, ...]:
    return tuple(
        key for key in (
            "hexa8_wall",
            "tetra4_wall",
            "hexa8_crest",
            "tetra4_crest",
            "hexa8_foundation",
            "tetra4_foundation",
        )
        if key in arrays and len(arrays[key])
    )


def _face_key(face: np.ndarray) -> tuple[int, ...]:
    return tuple(sorted(map(int, np.asarray(face, dtype=np.int64))))


def _wall_chainages(arrays: dict, nodes: np.ndarray) -> np.ndarray:
    keys = _block_keys(arrays)
    if not keys:
        raise ValueError("Wall region partition requires wall or crest cells")
    node_ids = np.unique(np.concatenate([
        np.asarray(arrays[key], dtype=np.int64).ravel()
        for key in keys
    ]))
    return CHAINAGE_REFERENCE_RADIUS_M * np.arctan2(
        nodes[node_ids, 0],
        nodes[node_ids, 1],
    )


def _native_vertical_planes(
    arrays: dict,
    nodes: np.ndarray,
) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    from Aster.mixed_topology import mixed_interior_faces

    quads, quad_owners, triangles, triangle_owners, unused = (
        mixed_interior_faces(arrays)
    )
    del unused
    rows: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    for kind, faces, owners in (
        (4, quads, quad_owners),
        (3, triangles, triangle_owners),
    ):
        if not len(faces):
            continue
        station = CHAINAGE_REFERENCE_RADIUS_M * np.arctan2(
            nodes[faces, 0],
            nodes[faces, 1],
        )
        planar = np.flatnonzero(
            np.ptp(station, axis=1) <= PLANE_TOLERANCE_M
        )
        for row in planar:
            rows.append((
                float(station[row].mean()),
                kind,
                np.asarray(faces[row], dtype=np.int64),
                np.asarray(owners[row], dtype=np.int64),
            ))
    if not rows:
        raise ValueError("Wall has no exact radial interior face planes")

    chainages = np.unique(
        np.round(
            np.asarray([row[0] for row in rows], dtype=float),
            6,
        )
    )
    planes = []
    for chainage in chainages:
        plane_quads = []
        plane_quad_owners = []
        plane_triangles = []
        plane_triangle_owners = []
        for station, kind, face, owners in rows:
            if abs(station - chainage) > PLANE_TOLERANCE_M:
                continue
            if kind == 4:
                plane_quads.append(face)
                plane_quad_owners.append(owners)
            else:
                plane_triangles.append(face)
                plane_triangle_owners.append(owners)
        planes.append((
            float(chainage),
            np.asarray(plane_quads, dtype=np.int64).reshape(-1, 4),
            np.asarray(plane_quad_owners, dtype=np.int64).reshape(-1, 2),
            np.asarray(plane_triangles, dtype=np.int64).reshape(-1, 3),
            np.asarray(plane_triangle_owners, dtype=np.int64).reshape(-1, 2),
        ))
    return planes


def _configured_joint_chainages(
    config: dict | None,
) -> list[int | None] | None:
    if config is None:
        return None
    values = (config.get("damage_selection") or {}).get(
        "damaged_downstream_joints_m"
    )
    if values is None:
        return None
    return [
        values.get(f"joint_{index}") if isinstance(values, dict) else None
        for index in range(1, REGION_COUNT)
    ]


def vertical_wall_region_layout(
    arrays: dict,
    joint_chainages: list[int | None] | tuple[int | None, ...] | None = None,
) -> dict:
    """Return configured joints and their nearest native radial planes."""
    nodes = np.asarray(arrays["nodes"], dtype=float)
    chainages = _wall_chainages(arrays, nodes)
    minimum = float(chainages.min())
    maximum = float(chainages.max())
    if joint_chainages is None:
        if not minimum < REFERENCE_CHAINAGE_M < maximum:
            raise ValueError(
                "Vertical wall-region centre must lie inside the wall chainage"
            )
        spacing = min(
            REFERENCE_CHAINAGE_M - minimum,
            maximum - REFERENCE_CHAINAGE_M,
        ) / 3.0
        configured = (
            REFERENCE_CHAINAGE_M
            + np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0]) * spacing
        )
    else:
        if len(joint_chainages) != REGION_COUNT - 1:
            raise ValueError("Damaged downstream joints require five values")
        spacing = np.nan
        configured = np.asarray([
            np.nan if value is None else float(value)
            for value in joint_chainages
        ], dtype=float)
    active = np.flatnonzero(np.isfinite(configured))
    requested = configured.copy()
    for joint_id in active:
        if (
            requested[joint_id] <= minimum + PLANE_TOLERANCE_M
            or requested[joint_id] >= maximum - PLANE_TOLERANCE_M
        ):
            raise ValueError(
                f"Joint {joint_id + 1} chainage must be inside the wall extent"
            )
    planes = _native_vertical_planes(arrays, nodes)
    available = np.asarray([plane[0] for plane in planes], dtype=float)
    interior = available[
        (available > minimum + PLANE_TOLERANCE_M)
        & (available < maximum - PLANE_TOLERANCE_M)
    ]
    active_actual = interior[
        np.asarray([
            int(np.argmin(np.abs(interior - requested_chainage)))
            for requested_chainage in requested[active]
        ], dtype=np.int64)
    ]
    if len(np.unique(np.round(active_actual, 6))) != len(active):
        raise ValueError(
            "Vertical wall-region requests snap to duplicate element planes"
        )
    actual = np.full(REGION_COUNT - 1, np.nan, dtype=float)
    actual[active] = active_actual
    if not len(active):
        return {
            "minimum_chainage_m": minimum,
            "maximum_chainage_m": maximum,
            "requested_chainages_m": requested,
            "actual_chainages_m": np.full(REGION_COUNT - 1, np.nan),
            "chainage_snap_errors_m": np.full(REGION_COUNT - 1, np.nan),
            "active_joint_ids": np.empty(0, dtype=np.int64),
            "active_chainages_m": np.empty(0, dtype=float),
            "spacing_m": float(spacing),
            "planes": [],
        }
    selected_planes = []
    for joint_id, value in zip(active, active_actual):
        selected_planes.append((
            int(joint_id + 1),
            next(plane for plane in planes if abs(plane[0] - value) <= 1.0e-6),
        ))
    return {
        "minimum_chainage_m": minimum,
        "maximum_chainage_m": maximum,
        "requested_chainages_m": requested,
        "actual_chainages_m": actual,
        "chainage_snap_errors_m": actual - requested,
        "active_joint_ids": active + 1,
        "active_chainages_m": np.sort(active_actual),
        "spacing_m": float(spacing),
        "planes": selected_planes,
    }


def add_bonded_wall_regions(
    arrays: dict,
    config: dict | None = None,
) -> dict:
    """Assign wall/crest cells to configured full-height chainage regions."""
    nodes = np.asarray(arrays["nodes"], dtype=float)
    foundation_arrays = dict(arrays)
    foundation_arrays["wall_region_include_foundation"] = np.asarray(True)
    layout = vertical_wall_region_layout(
        foundation_arrays,
        _configured_joint_chainages(config),
    )
    from Aster.mixed_topology import crackable_cell_inventory

    blocks, unused_bodies, unused_widths = crackable_cell_inventory(
        foundation_arrays
    )
    del unused_bodies, unused_widths
    cell_coordinates = np.concatenate([
        nodes[np.asarray(block, dtype=np.int64)].mean(axis=1)
        for block in blocks
    ])
    cell_chainages = CHAINAGE_REFERENCE_RADIUS_M * np.arctan2(
        cell_coordinates[:, 0],
        cell_coordinates[:, 1],
    )
    cell_regions = (
        np.searchsorted(
            layout["active_chainages_m"],
            cell_chainages,
            side="left",
        )
        + 1
    ).astype(np.int64)

    result = {
        key: np.asarray(value)
        for key, value in foundation_arrays.items()
    }
    offset = 0
    for key, block in zip(_block_keys(arrays), blocks):
        result[f"wall_region_id_{key}"] = cell_regions[
            offset:offset + len(block)
        ]
        offset += len(block)

    boundary_quads: list[np.ndarray] = []
    boundary_quad_owners: list[np.ndarray] = []
    boundary_quad_ids: list[int] = []
    boundary_triangles: list[np.ndarray] = []
    boundary_triangle_owners: list[np.ndarray] = []
    boundary_triangle_ids: list[int] = []
    selected_by_key: dict[tuple[int, ...], int] = {}
    actual_minimum_z = np.full(REGION_COUNT - 1, np.nan, dtype=float)
    actual_maximum_z = np.full(REGION_COUNT - 1, np.nan, dtype=float)
    actual_mean_z = np.full(REGION_COUNT - 1, np.nan, dtype=float)
    for joint_id, plane in layout["planes"]:
        (
            unused_chainage,
            quads,
            quad_owners,
            triangles,
            triangle_owners,
        ) = plane
        del unused_chainage
        plane_faces = []
        for face, owners in zip(quads, quad_owners):
            key = _face_key(face)
            if key in selected_by_key:
                continue
            selected_by_key[key] = joint_id
            boundary_quads.append(face)
            boundary_quad_owners.append(owners)
            boundary_quad_ids.append(joint_id)
            plane_faces.append(face)
        for face, owners in zip(triangles, triangle_owners):
            key = _face_key(face)
            if key in selected_by_key:
                continue
            selected_by_key[key] = joint_id
            boundary_triangles.append(face)
            boundary_triangle_owners.append(owners)
            boundary_triangle_ids.append(joint_id)
            plane_faces.append(face)
        if not plane_faces:
            raise ValueError(
                f"Wall-region joint {joint_id} snapped to an empty plane"
            )
        plane_z = np.concatenate([
            nodes[np.asarray(face, dtype=np.int64), 2]
            for face in plane_faces
        ])
        actual_minimum_z[joint_id - 1] = float(plane_z.min())
        actual_maximum_z[joint_id - 1] = float(plane_z.max())
        actual_mean_z[joint_id - 1] = float(plane_z.mean())

    result["wall_region_count"] = np.asarray(REGION_COUNT, dtype=np.int64)
    result["wall_region_active_joint_ids"] = np.asarray(
        layout["active_joint_ids"], dtype=np.int64
    )
    result["wall_region_minimum_chainage_m"] = np.asarray(
        layout["minimum_chainage_m"]
    )
    result["wall_region_maximum_chainage_m"] = np.asarray(
        layout["maximum_chainage_m"]
    )
    result["wall_region_reference_chainage_m"] = np.asarray(
        REFERENCE_CHAINAGE_M
    )
    result["wall_region_requested_chainage_m"] = layout[
        "requested_chainages_m"
    ]
    result["wall_region_actual_chainage_m"] = layout["actual_chainages_m"]
    result["wall_region_chainage_snap_error_m"] = layout[
        "chainage_snap_errors_m"
    ]
    result["wall_region_spacing_m"] = np.asarray(layout["spacing_m"])
    result["wall_region_actual_minimum_z_m"] = np.asarray(
        actual_minimum_z, dtype=float
    )
    result["wall_region_actual_maximum_z_m"] = np.asarray(
        actual_maximum_z, dtype=float
    )
    result["wall_region_actual_mean_z_m"] = np.asarray(
        actual_mean_z, dtype=float
    )
    result["dormant_wall_region_quad_faces"] = np.asarray(
        boundary_quads, dtype=np.int64
    ).reshape(-1, 4)
    result["dormant_wall_region_quad_owners"] = np.asarray(
        boundary_quad_owners, dtype=np.int64
    ).reshape(-1, 2)
    result["dormant_wall_region_quad_boundary_ids"] = np.asarray(
        boundary_quad_ids, dtype=np.int64
    )
    result["dormant_wall_region_tri_faces"] = np.asarray(
        boundary_triangles, dtype=np.int64
    ).reshape(-1, 3)
    result["dormant_wall_region_tri_owners"] = np.asarray(
        boundary_triangle_owners, dtype=np.int64
    ).reshape(-1, 2)
    result["dormant_wall_region_tri_boundary_ids"] = np.asarray(
        boundary_triangle_ids, dtype=np.int64
    )
    return result


def downstream_wall_region_joint_faces(
    arrays: dict,
    joint_ids: list[int] | tuple[int, ...],
    radial_depth_m: float,
) -> dict:
    """Select checked vertical joints within downstream radial depth."""
    selected_ids = np.asarray(sorted(set(map(int, joint_ids))), dtype=np.int64)
    if not len(selected_ids):
        raise ValueError("At least one wall-region joint must be selected")
    if np.any((selected_ids < 1) | (selected_ids > REGION_COUNT - 1)):
        raise ValueError("Wall-region joint IDs must be between 1 and 5")
    depth = float(radial_depth_m)
    if not np.isfinite(depth) or depth <= 0.0:
        raise ValueError("Wall-region joint crack depth must be positive")

    nodes = np.asarray(arrays["nodes"], dtype=float)
    downstream = np.unique(np.concatenate([
        np.asarray(arrays[key], dtype=np.int64).ravel()
        for key in ("tri3_downstream", "quad4_downstream", "quad8_downstream")
        if key in arrays
    ]))
    downstream_radius = float(np.median(
        np.linalg.norm(nodes[downstream, :2], axis=1)
    ))
    from Aster.mixed_topology import mixed_facet_normals

    selections = []
    for joint_id in range(1, REGION_COUNT):
        faces = []
        owners = []
        kinds = []
        ids = []
        for kind, face_key, owner_key, id_key in (
            (
                4,
                "dormant_wall_region_quad_faces",
                "dormant_wall_region_quad_owners",
                "dormant_wall_region_quad_boundary_ids",
            ),
            (
                3,
                "dormant_wall_region_tri_faces",
                "dormant_wall_region_tri_owners",
                "dormant_wall_region_tri_boundary_ids",
            ),
        ):
            rows = np.asarray(arrays[face_key], dtype=np.int64).reshape(-1, kind)
            row_owners = np.asarray(
                arrays[owner_key], dtype=np.int64
            ).reshape(-1, 2)
            row_ids = np.asarray(arrays[id_key])
            mask = row_ids == joint_id
            radial = np.linalg.norm(nodes[rows[mask], :2], axis=2)
            within = radial.min(axis=1) - downstream_radius <= depth + 1.0e-7
            faces.extend(rows[mask][within])
            owners.extend(row_owners[mask][within])
            kinds.extend([kind] * int(within.sum()))
            ids.extend([joint_id] * int(within.sum()))
        selections.append((joint_id, faces, owners, kinds, ids))

    quad = np.asarray([
        face
        for joint_id, faces, owners, kinds, ids in selections
        if joint_id in selected_ids
        for face, kind in zip(faces, kinds)
        if kind == 4
    ], dtype=np.int64).reshape(-1, 4)
    quad_owners = np.asarray([
        owner
        for joint_id, faces, owners, kinds, ids in selections
        if joint_id in selected_ids
        for owner, kind in zip(owners, kinds)
        if kind == 4
    ], dtype=np.int64).reshape(-1, 2)
    triangle = np.asarray([
        face
        for joint_id, faces, owners, kinds, ids in selections
        if joint_id in selected_ids
        for face, kind in zip(faces, kinds)
        if kind == 3
    ], dtype=np.int64).reshape(-1, 3)
    triangle_owners = np.asarray([
        owner
        for joint_id, faces, owners, kinds, ids in selections
        if joint_id in selected_ids
        for owner, kind in zip(owners, kinds)
        if kind == 3
    ], dtype=np.int64).reshape(-1, 2)
    quad_ids = np.asarray([
        joint_id
        for joint_id, faces, owners, kinds, ids in selections
        if joint_id in selected_ids
        for kind in kinds
        if kind == 4
    ], dtype=np.int64)
    triangle_ids = np.asarray([
        joint_id
        for joint_id, faces, owners, kinds, ids in selections
        if joint_id in selected_ids
        for kind in kinds
        if kind == 3
    ], dtype=np.int64)
    if not len(quad) and not len(triangle):
        raise ValueError(
            "Selected wall-region joints do not reach the configured radial depth"
        )
    normals = np.vstack([
        mixed_facet_normals(nodes, quad)
        if len(quad)
        else np.empty((0, 3), dtype=float),
        mixed_facet_normals(nodes, triangle)
        if len(triangle)
        else np.empty((0, 3), dtype=float),
    ])
    all_faces = list(quad) + list(triangle)
    requested = np.asarray(
        arrays["wall_region_requested_chainage_m"], dtype=float
    )
    actual = np.asarray(arrays["wall_region_actual_chainage_m"], dtype=float)
    return {
        "quads": quad,
        "quad_owners": quad_owners,
        "triangles": triangle,
        "triangle_owners": triangle_owners,
        "normals": normals,
        "quad_line_indices": quad_ids - 1,
        "triangle_line_indices": triangle_ids - 1,
        "line_orientations": np.asarray(
            ["wall_region_joint"] * 5, dtype=object
        ),
        "line_indices_within_orientation": np.arange(5, dtype=np.int64),
        "requested_chainages_m": requested,
        "actual_chainages_m": actual,
        "requested_chainage_m": REFERENCE_CHAINAGE_M,
        "actual_chainage_m": REFERENCE_CHAINAGE_M,
        "chainage_snaps_m": actual - requested,
        "chainage_snap_m": 0.0,
        "requested_elevations_m": np.empty(0, dtype=float),
        "minimum_actual_elevations_m": np.asarray(
            arrays["wall_region_actual_minimum_z_m"], dtype=float
        ),
        "maximum_actual_elevations_m": np.asarray(
            arrays["wall_region_actual_maximum_z_m"], dtype=float
        ),
        "mean_actual_elevations_m": np.asarray(
            arrays["wall_region_actual_mean_z_m"], dtype=float
        ),
        "native_face_counts": np.asarray([
            int(np.count_nonzero(quad_ids == joint_id))
            + int(np.count_nonzero(triangle_ids == joint_id))
            for joint_id in range(1, REGION_COUNT)
        ], dtype=np.int64),
        "spacing_m": float(arrays["wall_region_spacing_m"]),
        "additional_count": 0,
        "depth_m": depth,
        "maximum_contact_depth_m": float(max(
            np.linalg.norm(nodes[face, :2], axis=1).max()
            - downstream_radius
            for face in all_faces
        )),
        "minimum_z_m": float(min(
            nodes[face, 2].min() for face in all_faces
        )),
        "maximum_z_m": float(max(
            nodes[face, 2].max() for face in all_faces
        )),
        "wall_region_joints": True,
        "selected_joint_ids": selected_ids.copy(),
    }
