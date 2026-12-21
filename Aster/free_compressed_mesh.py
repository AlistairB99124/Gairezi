"""Prepare independent wall tetrahedra and paired contact faces from an accepted mesh."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CONTACT_MAIT = "BLOCK_CONTACT_MAIT"
CONTACT_ESCL = "BLOCK_CONTACT_ESCL"
SEAT_WALL = "SEAT_WALL"
SEAT_FOUNDATION = "SEAT_FOUNDATION"
LEGACY_MACROBLOCK_PROFILE = "legacy_macroblocks"
MESH_ALIGNED_REGION_PROFILE = "mesh_aligned_regions"
_TET_FACES = np.asarray(((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)), dtype=np.int64)


class FreeCompressedMeshError(ValueError):
    """The accepted mesh cannot be converted into a complete free-block topology."""


def _source_arrays(source) -> dict:
    if isinstance(source, dict):
        return {name: np.asarray(value).copy() for name, value in source.items()}
    with np.load(source, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def _face_map(tetrahedra: np.ndarray, node_count: int) -> dict[tuple[int, int, int], list[int]]:
    faces: dict[tuple[int, int, int], list[int]] = {}
    base = node_count + 1
    for cell, tet in enumerate(tetrahedra):
        for local in _TET_FACES:
            ordered = sorted(int(tet[index]) for index in local)
            key = (ordered[0], ordered[1], ordered[2])
            code = (key[0] * base + key[1]) * base + key[2]
            faces.setdefault((ordered[0], ordered[1], ordered[2], code), []).append(cell)
    return {(key[0], key[1], key[2]): owners for key, owners in faces.items()}


def _coordinate_face(nodes: np.ndarray, tri: np.ndarray) -> tuple[tuple[int, int, int], ...]:
    points = np.round(np.asarray(nodes)[tri], 10)
    return tuple(sorted(tuple(int(value) for value in np.rint(point / 1.0e-10)) for point in points))


def _remap_triangle(triangle, wall_cell: int, source_tetrahedra: np.ndarray,
                    private_tetrahedra: np.ndarray) -> list[int]:
    source = source_tetrahedra[wall_cell]
    positions = {int(node): index for index, node in enumerate(source)}
    try:
        return [int(private_tetrahedra[wall_cell, positions[int(node)]]) for node in triangle]
    except KeyError as error:
        raise FreeCompressedMeshError(
            f"Face {list(map(int, triangle))} is not a face of wall tetrahedron {wall_cell}"
        ) from error


def _fine_grid_ids(nodes: np.ndarray, tetrahedra: np.ndarray,
                   chainage_spacing_m: float, lift_height_m: float
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centres = np.asarray(nodes)[tetrahedra].mean(axis=1)
    angles = np.unwrap(np.arctan2(centres[:, 1], centres[:, 0]))
    radii = np.hypot(centres[:, 0], centres[:, 1])
    chainage = (angles - angles.min()) * radii.mean()
    chainage_bin = np.floor((chainage + 1.0e-9) / chainage_spacing_m).astype(np.int64)
    height_bin = np.floor((centres[:, 2] - centres[:, 2].min() + 1.0e-9)
                          / lift_height_m).astype(np.int64)
    keys = np.column_stack((chainage_bin, height_bin))
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    return inverse.astype(np.int64), chainage_bin, height_bin


def _macroblock_ids(nodes: np.ndarray, tetrahedra: np.ndarray,
                    chainage_spacing_m: float, lift_height_m: float) -> np.ndarray:
    return _fine_grid_ids(nodes, tetrahedra, chainage_spacing_m, lift_height_m)[0]


def _mesh_aligned_region_ids(
        nodes: np.ndarray, tetrahedra: np.ndarray,
        chainage_spacing_m: float, lift_height_m: float,
        chainage_regions: int, lift_regions: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    fine_ids, chainage_bins, lift_bins = _fine_grid_ids(
        nodes, tetrahedra, chainage_spacing_m, lift_height_m)
    available_chainage = np.unique(chainage_bins)
    available_lift = np.unique(lift_bins)
    if not 1 <= chainage_regions <= len(available_chainage):
        raise FreeCompressedMeshError(
            "chainage_regions exceeds the available mesh-aligned chainage divisions")
    if not 1 <= lift_regions <= len(available_lift):
        raise FreeCompressedMeshError(
            "lift_regions exceeds the available mesh-aligned lift divisions")

    chainage_rank = np.searchsorted(available_chainage, chainage_bins)
    lift_rank = np.searchsorted(available_lift, lift_bins)
    coarse_chainage = (
        chainage_rank * chainage_regions // len(available_chainage)).astype(np.int64)
    coarse_lift = (
        lift_rank * lift_regions // len(available_lift)).astype(np.int64)
    coarse_keys = np.column_stack((coarse_chainage, coarse_lift))
    _, region_ids = np.unique(coarse_keys, axis=0, return_inverse=True)
    partition = {
        "strategy": "contiguous_existing_fine_divisions",
        "fine_division": {
            "chainage_spacing_m": float(chainage_spacing_m),
            "lift_height_m": float(lift_height_m),
            "available_chainage_divisions": int(len(available_chainage)),
            "available_lift_divisions": int(len(available_lift)),
            "elements_per_chainage_division": [
                int(np.count_nonzero(chainage_bins == value))
                for value in available_chainage
            ],
            "elements_per_lift_division": [
                int(np.count_nonzero(lift_bins == value))
                for value in available_lift
            ],
        },
        "requested": {
            "chainage_regions": int(chainage_regions),
            "lift_regions": int(lift_regions),
            "physical_interfaces": "all_region_boundaries",
        },
        "rationale": (
            "Adjacent existing chainage/lift divisions are grouped by rank; "
            "all selected boundaries remain complete source element faces."
        ),
    }
    return region_ids.astype(np.int64), fine_ids, partition


def _validate_connected_regions(tetrahedra: np.ndarray,
                                region_ids: np.ndarray) -> None:
    parent = np.arange(len(tetrahedra), dtype=np.int64)

    def find(value: int) -> int:
        while int(parent[value]) != value:
            parent[value] = parent[parent[value]]
            value = int(parent[value])
        return value

    node_owner = {}
    for cell, row in enumerate(tetrahedra):
        region = int(region_ids[cell])
        for node in map(int, row):
            key = (region, node)
            if key in node_owner:
                first = find(cell)
                second = find(node_owner[key])
                if first != second:
                    parent[second] = first
            else:
                node_owner[key] = cell
    roots = {}
    for cell, region in enumerate(region_ids):
        roots.setdefault(int(region), set()).add(find(cell))
    disconnected = [
        region for region, components in roots.items() if len(components) != 1]
    if disconnected:
        raise FreeCompressedMeshError(
            f"Mesh-aligned regions are disconnected: {disconnected}")


def prepare_free_compressed(source, settings: dict | None = None) -> tuple[dict, dict]:
    """Return split arrays for legacy macroblocks or mesh-aligned region groups."""
    arrays = _source_arrays(source)
    required = {
        "nodes", "tetra4_concrete", "tetra4_bedrock", "concrete_body_ids",
        "seg2_wall_foundation_springs",
    }
    missing = sorted(required.difference(arrays))
    if missing:
        raise FreeCompressedMeshError(f"Missing mesh arrays: {', '.join(missing)}")

    nodes = np.asarray(arrays["nodes"], dtype=float)
    concrete = np.asarray(arrays["tetra4_concrete"], dtype=np.int64)
    bedrock = np.asarray(arrays["tetra4_bedrock"], dtype=np.int64)
    body_ids = np.asarray(arrays["concrete_body_ids"], dtype=np.int64)
    if concrete.ndim != 2 or concrete.shape[1] != 4 or len(body_ids) != len(concrete):
        raise FreeCompressedMeshError("Concrete tetrahedra/body IDs are inconsistent")

    wall_rows = np.flatnonzero(body_ids == 1)
    foundation_rows = np.flatnonzero(body_ids == 3)
    removed_spring_count = len(arrays["seg2_wall_foundation_springs"])
    if not len(wall_rows) or not len(foundation_rows):
        raise FreeCompressedMeshError("The free-compressed model requires wall and foundation tetrahedra")

    node_count = len(nodes)
    source_wall = concrete[wall_rows]
    settings = settings or {}
    macroblocks = settings.get("mode", "tetrahedra") == "macroblocks"
    profile = settings.get("profile", LEGACY_MACROBLOCK_PROFILE)
    if profile not in (LEGACY_MACROBLOCK_PROFILE, MESH_ALIGNED_REGION_PROFILE):
        raise FreeCompressedMeshError(f"Unsupported free-compressed profile: {profile}")
    if profile == MESH_ALIGNED_REGION_PROFILE and not macroblocks:
        raise FreeCompressedMeshError(
            "mesh_aligned_regions requires the macroblocks mode")
    region_partition = None
    fine_cell_block_ids = None
    if macroblocks:
        chainage_spacing = float(settings.get("chainage_spacing_m", 5.0))
        lift_height = float(settings.get("lift_height_m", 3.0))
        if chainage_spacing <= 0.0 or lift_height <= 0.0:
            raise FreeCompressedMeshError("Macroblock dimensions must be positive")
        if profile == MESH_ALIGNED_REGION_PROFILE:
            partition = settings.get("partition")
            if not isinstance(partition, dict):
                raise FreeCompressedMeshError(
                    "mesh_aligned_regions requires partition settings")
            if partition.get("physical_interfaces") != "all_region_boundaries":
                raise FreeCompressedMeshError(
                    "mesh_aligned_regions only supports all_region_boundaries")
            chainage_regions = partition.get("chainage_regions")
            lift_regions = partition.get("lift_regions")
            if (isinstance(chainage_regions, bool)
                    or not isinstance(chainage_regions, int)
                    or isinstance(lift_regions, bool)
                    or not isinstance(lift_regions, int)):
                raise FreeCompressedMeshError("Region counts must be integers")
            cell_block_ids, fine_cell_block_ids, region_partition = (
                _mesh_aligned_region_ids(
                    nodes, source_wall, chainage_spacing, lift_height,
                    chainage_regions, lift_regions,
                )
            )
            _validate_connected_regions(source_wall, cell_block_ids)
            grouped_region_count = int(cell_block_ids.max()) + 1
            fine_block_count = int(fine_cell_block_ids.max()) + 1
            if grouped_region_count < 2 or grouped_region_count >= fine_block_count:
                raise FreeCompressedMeshError(
                    "mesh_aligned_regions must produce fewer than the fine "
                    "macroblock count and at least two physical regions")
        else:
            cell_block_ids = _macroblock_ids(
                nodes, source_wall, chainage_spacing, lift_height)
    else:
        cell_block_ids = np.arange(len(wall_rows), dtype=np.int64)
    block_count = int(cell_block_ids.max()) + 1
    node_copies: dict[tuple[int, int], int] = {}
    private_nodes = []
    next_id = node_count
    private_wall = np.empty_like(source_wall)
    for local_cell, (tetrahedron, block_id) in enumerate(zip(source_wall, cell_block_ids)):
        for local_node, source_node in enumerate(tetrahedron):
            key = (int(block_id), int(source_node))
            if key not in node_copies:
                node_copies[key] = next_id
                private_nodes.append(nodes[int(source_node)])
                next_id += 1
            private_wall[local_cell, local_node] = node_copies[key]
    private_nodes = np.asarray(private_nodes, dtype=float).reshape(-1, 3)
    arrays["nodes"] = np.vstack((nodes, private_nodes))
    new_concrete = concrete.copy()
    new_concrete[wall_rows] = private_wall
    arrays["tetra4_concrete"] = new_concrete

    source_node_ids = np.asarray(
        arrays.get("source_node_ids", np.arange(node_count)), dtype=np.int64
    )
    private_source_nodes = np.asarray([key[1] for key, _ in sorted(
        node_copies.items(), key=lambda item: item[1])], dtype=np.int64)
    arrays["source_node_ids"] = np.concatenate((
        source_node_ids, source_node_ids[private_source_nodes]))
    arrays["block_source_cell"] = wall_rows.copy() if not macroblocks else np.asarray([
        int(wall_rows[cell_block_ids == block][0]) for block in range(block_count)
    ])
    arrays["block_id"] = np.arange(block_count, dtype=np.int64)
    arrays["tetrahedron_block_id"] = cell_block_ids.copy()
    arrays["tetrahedron_region_id"] = cell_block_ids.copy()
    arrays["wall_block_tetrahedra"] = wall_rows.copy()
    if fine_cell_block_ids is not None:
        arrays["tetrahedron_fine_block_id"] = fine_cell_block_ids.copy()
        arrays["fine_block_count"] = np.asarray(
            int(fine_cell_block_ids.max()) + 1)

    wall_faces = _face_map(source_wall, node_count)
    contact_pairs = []
    contact_mait = []
    contact_escl = []
    continuous_internal_faces = []
    continuous_internal_pairs = []
    for source_face, local_owners in sorted(wall_faces.items()):
        if len(local_owners) != 2:
            continue
        left, right = sorted(map(int, local_owners))
        if cell_block_ids[left] == cell_block_ids[right]:
            if (fine_cell_block_ids is not None
                    and fine_cell_block_ids[left] != fine_cell_block_ids[right]):
                continuous_internal_faces.append(source_face)
                continuous_internal_pairs.append(
                    tuple(sorted((
                        int(fine_cell_block_ids[left]),
                        int(fine_cell_block_ids[right]),
                    )))
                )
            continue
        mait = _remap_triangle(source_face, left, source_wall, private_wall)
        escl = _remap_triangle(source_face, right, source_wall, private_wall)
        contact_mait.append(mait)
        contact_escl.append(list(reversed(escl)))
        contact_pairs.append((int(wall_rows[left]), int(wall_rows[right]), *source_face))

    arrays["tri3_block_contact_mait"] = np.asarray(contact_mait, dtype=np.int64).reshape(-1, 3)
    arrays["tri3_block_contact_escl"] = np.asarray(contact_escl, dtype=np.int64).reshape(-1, 3)
    arrays["block_contact_pairs"] = np.asarray(contact_pairs, dtype=np.int64).reshape(-1, 5)
    if fine_cell_block_ids is not None:
        arrays["tri3_continuous_internal"] = np.asarray(
            continuous_internal_faces, dtype=np.int64).reshape(-1, 3)
    contact_cells = np.asarray([row[:2] for row in contact_pairs], dtype=np.int64)
    source_to_local = {int(cell): local for local, cell in enumerate(wall_rows)}
    contact_blocks = np.asarray([
        [cell_block_ids[source_to_local[int(first)]],
         cell_block_ids[source_to_local[int(second)]]]
        for first, second in contact_cells
    ], dtype=np.int64).reshape(-1, 2)
    local_adjacency: dict[int, list[int]] = {}
    for first, second in contact_blocks:
        local_adjacency.setdefault(int(first), []).append(int(second))
        local_adjacency.setdefault(int(second), []).append(int(first))
    colours: dict[int, int] = {}
    for cell in sorted(local_adjacency, key=lambda value: (-len(local_adjacency[value]), value)):
        occupied = {colours[neighbour] for neighbour in local_adjacency[cell] if neighbour in colours}
        colour = 0
        while colour in occupied:
            colour += 1
        colours[cell] = colour
    zone_ids = np.asarray(
        [max(colours[int(first)], colours[int(second)]) for first, second in contact_blocks],
        dtype=np.int64,
    )
    active_zone_ids = np.unique(zone_ids)
    contact_mait = np.asarray(contact_mait, dtype=np.int64).reshape(-1, 3)
    contact_escl = np.asarray(contact_escl, dtype=np.int64).reshape(-1, 3)
    for output_zone, slave_colour in enumerate(active_zone_ids):
        selected = zone_ids == slave_colour
        master_rows = contact_blocks[selected, 0]
        slave_rows = contact_blocks[selected, 1]
        keep_original = np.asarray([
            colours[int(master)] < colours[int(slave)]
            for master, slave in zip(master_rows, slave_rows)
        ])
        mait = contact_mait[selected].copy()
        escl = contact_escl[selected].copy()
        mait[~keep_original], escl[~keep_original] = (
            escl[~keep_original], mait[~keep_original])
        arrays[f"tri3_block_contact_mait_{output_zone:02d}"] = mait
        arrays[f"tri3_block_contact_escl_{output_zone:02d}"] = escl
    zone_ids = np.searchsorted(active_zone_ids, zone_ids)
    arrays["block_contact_zone_ids"] = zone_ids
    arrays["block_contact_zone_count"] = np.asarray(len(active_zone_ids))

    wall_boundary = {
        face: owners[0] for face, owners in wall_faces.items() if len(owners) == 1
    }
    foundation = concrete[foundation_rows]
    foundation_faces = _face_map(foundation, node_count)
    foundation_boundary = {
        _coordinate_face(nodes, np.asarray(face)): owners[0]
        for face, owners in foundation_faces.items()
        if len(owners) == 1
    }
    seat_wall = []
    seat_foundation = []
    seat_pairs = []
    for source_face, wall_owner in wall_boundary.items():
        coordinate = _coordinate_face(nodes, np.asarray(source_face))
        foundation_owner = foundation_boundary.get(coordinate)
        if foundation_owner is None:
            continue
        seat_wall.append(_remap_triangle(source_face, wall_owner, source_wall, private_wall))
        foundation_face = next(
            face for face, owners in foundation_faces.items()
            if len(owners) == 1 and owners[0] == foundation_owner
            and _coordinate_face(nodes, np.asarray(face)) == coordinate
        )
        seat_foundation.append(list(reversed(foundation_face)))
        seat_pairs.append((int(wall_rows[wall_owner]), int(foundation_rows[foundation_owner]), *source_face))

    source_springs = np.asarray(
        arrays["seg2_wall_foundation_springs"], dtype=np.int64)
    source_interface_stiffness = np.asarray(
        arrays["interface_stiffness_n_per_m"], dtype=float)
    seat_blocks_by_node: dict[int, set[int]] = {}
    for face, local_owner in wall_boundary.items():
        for node in face:
            seat_blocks_by_node.setdefault(int(node), set()).add(int(cell_block_ids[local_owner]))
    retained_springs = []
    retained_stiffness = []
    retained_parent_rows = []
    retained_fractions = []
    for row, (wall_node, foundation_node) in enumerate(source_springs):
        blocks = sorted(seat_blocks_by_node.get(int(wall_node), ()))
        for block in blocks:
            copied = node_copies.get((block, int(wall_node)))
            if copied is None:
                continue
            retained_springs.append((copied, int(foundation_node)))
            retained_stiffness.append(source_interface_stiffness[row] / len(blocks))
            retained_parent_rows.append(row)
            retained_fractions.append(1.0 / len(blocks))

    if len(seat_pairs) == 0:
        raise FreeCompressedMeshError("No paired wall/foundation seat faces were found")
    arrays["tri3_seat_wall"] = np.asarray(seat_wall, dtype=np.int64).reshape(-1, 3)
    arrays["tri3_seat_foundation"] = np.asarray(seat_foundation, dtype=np.int64).reshape(-1, 3)
    arrays["seat_contact_pairs"] = np.asarray(seat_pairs, dtype=np.int64).reshape(-1, 5)
    if profile == LEGACY_MACROBLOCK_PROFILE:
        tie_pairs = set()
        source_points = np.asarray(arrays["nodes"], dtype=float)
        for master, slave in (
            (arrays["tri3_block_contact_mait"], arrays["tri3_block_contact_escl"]),
            (arrays["tri3_seat_wall"], arrays["tri3_seat_foundation"]),
        ):
            for mait_face, escl_face in zip(master, slave):
                for mait_node in mait_face:
                    matches = np.flatnonzero(
                        np.linalg.norm(
                            source_points[escl_face] - source_points[int(mait_node)],
                            axis=1,
                        ) <= 1.0e-9
                    )
                    if len(matches) != 1:
                        raise FreeCompressedMeshError(
                            "A contact face has no unique coincident predictor node")
                    pair = tuple(sorted(
                        (int(mait_node), int(escl_face[matches[0]]))))
                    if pair[0] != pair[1]:
                        tie_pairs.add(pair)
        parent = {}

        def find(node: int) -> int:
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        forest_pairs = set()
        for first, second in sorted(tie_pairs):
            first_root, second_root = find(first), find(second)
            if first_root != second_root:
                parent[max(first_root, second_root)] = min(first_root, second_root)
                forest_pairs.add((first, second))
        arrays["predictor_tie_pairs"] = np.asarray(
            sorted(forest_pairs), dtype=np.int64).reshape(-1, 2)
        predictor_tie_count = int(len(forest_pairs))
    else:
        arrays["predictor_tie_pairs"] = np.empty((0, 2), dtype=np.int64)
        predictor_tie_count = 0

    wall_owner_by_face = {
        face: owners[0] for face, owners in wall_faces.items() if len(owners) == 1
    }
    for group in ("tri3_upstream", "tri3_downstream", "tri3_crest"):
        if group not in arrays:
            continue
        remapped = []
        for row in np.asarray(arrays[group], dtype=np.int64):
            key = tuple(sorted(map(int, row)))
            owner = wall_owner_by_face.get(key)
            if owner is None:
                remapped.append(list(map(int, row)))
            else:
                remapped.append(_remap_triangle(key, owner, source_wall, private_wall))
        arrays[group] = np.asarray(remapped, dtype=np.int64).reshape(-1, 3)

    tied_seat = settings.get("seat", "unilateral") == "tied"
    if tied_seat:
        arrays["seg2_wall_foundation_springs"] = np.asarray(
            retained_springs, dtype=np.int64).reshape(-1, 2)
        arrays["interface_stiffness_n_per_m"] = np.asarray(
            retained_stiffness, dtype=float).reshape(-1, 3)
        arrays["free_wall_foundation_parent_rows"] = np.asarray(
            retained_parent_rows, dtype=np.int64)
        arrays["free_wall_foundation_fractions"] = np.asarray(
            retained_fractions, dtype=float)
    else:
        arrays["seg2_wall_foundation_springs"] = np.empty((0, 2), dtype=np.int64)
        arrays["interface_stiffness_n_per_m"] = np.empty((0, 3), dtype=float)
    arrays["free_compressed_contact"] = np.asarray(True)

    expected_private_nodes = len(private_nodes)
    if len(arrays["block_source_cell"]) != block_count:
        raise FreeCompressedMeshError("Private-node allocation did not preserve every wall block")
    if len(contact_mait) != len(contact_escl) or len(seat_wall) != len(seat_foundation):
        raise FreeCompressedMeshError("Contact side counts do not match")

    source_cells_by_region = {
        int(region): list(map(int, wall_rows[cell_block_ids == region]))
        for region in range(block_count)
    }
    region_assignment = np.asarray(cell_block_ids, dtype=np.int64)
    physical_interfaces = []
    region_pairs = sorted({
        tuple(sorted(map(int, pair))) for pair in contact_blocks
    })
    for first_region, second_region in region_pairs:
        selected = (
            (contact_blocks[:, 0] == first_region)
            & (contact_blocks[:, 1] == second_region)
        ) | (
            (contact_blocks[:, 0] == second_region)
            & (contact_blocks[:, 1] == first_region)
        )
        selected_count = int(np.count_nonzero(selected))
        physical_interfaces.append({
            "first_region": int(first_region),
            "second_region": int(second_region),
            "face_count": selected_count,
            "contact_point_count": int(3 * selected_count),
            "master_node_count": int(len(np.unique(contact_mait[selected]))),
            "slave_node_count": int(len(np.unique(contact_escl[selected]))),
        })
    interface_nodes = (
        np.unique(np.concatenate((contact_mait.ravel(), contact_escl.ravel())))
        if len(contact_mait) else np.empty(0, dtype=np.int64)
    )
    continuous_counts = {}
    for pair in continuous_internal_pairs:
        continuous_counts[pair] = continuous_counts.get(pair, 0) + 1
    fine_to_region = {}
    if fine_cell_block_ids is not None:
        for fine_block in np.unique(fine_cell_block_ids):
            fine_to_region[int(fine_block)] = int(cell_block_ids[
                np.flatnonzero(fine_cell_block_ids == fine_block)[0]])
    continuous_boundaries = [
        {
            "first_fine_block": int(pair[0]),
            "second_fine_block": int(pair[1]),
            "region": fine_to_region[int(pair[0])],
            "face_count": int(face_count),
        }
        for pair, face_count in sorted(continuous_counts.items())
    ]

    contract = {
        "schema_version": 1,
        "profile": profile,
        "wall_blocks": block_count,
        "region_count": block_count,
        "added_wall_nodes": int(expected_private_nodes),
        "internal_contact_faces": int(len(contact_mait)),
        "contact_point_count": int(3 * len(contact_mait)),
        "duplicated_interface_nodes": int(len(interface_nodes)),
        "seat_contact_faces": int(len(seat_wall)),
        "foundation_tetrahedra": int(len(foundation_rows)),
        "mode": "macroblocks" if macroblocks else "tetrahedra",
        "chainage_spacing_m": chainage_spacing if macroblocks else None,
        "lift_height_m": lift_height if macroblocks else None,
        "contact_groups": {
            "block_mait": CONTACT_MAIT,
            "block_escl": CONTACT_ESCL,
            "zones": int(arrays["block_contact_zone_count"]),
            "seat_wall": SEAT_WALL,
            "seat_foundation": SEAT_FOUNDATION,
        },
        "water_group": "UPSTREAM",
        "friction": "none",
        "spring_elements_removed": 0 if tied_seat else int(removed_spring_count),
        "spring_elements_retained": len(retained_springs) if tied_seat else 0,
        "seat": "tied" if tied_seat else "unilateral",
        "predictor_tie_pairs": predictor_tie_count,
        "concrete_element_count": int(len(concrete)),
        "wall_element_count": int(len(wall_rows)),
        "region_assignment_sha256": hashlib.sha256(
            region_assignment.tobytes()).hexdigest(),
        "regions": [
            {
                "region_id": region,
                "element_count": len(source_cells_by_region[region]),
                "source_cell_rows": source_cells_by_region[region],
            }
            for region in range(block_count)
        ],
        "physical_interfaces": physical_interfaces,
        "continuous_internal_boundary_faces": int(
            len(continuous_internal_faces)),
        "continuous_internal_boundaries": continuous_boundaries,
    }
    if region_partition is not None:
        contract["partition"] = region_partition
        contract["fine_block_count"] = int(arrays["fine_block_count"])
    return arrays, contract


def write_free_compressed(source: Path, output_arrays: Path, output_manifest: Path) -> dict:
    with np.load(source, allow_pickle=False) as data:
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    arrays, contract = prepare_free_compressed(source)
    output_arrays.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_arrays, **arrays)
    manifest = {
        **contract,
        "source_arrays": source.name,
        "source_arrays_sha256": source_hash,
        "output_arrays": output_arrays.name,
    }
    output_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-arrays", type=Path, required=True)
    parser.add_argument("--output-arrays", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    arguments = parser.parse_args()
    manifest = write_free_compressed(
        arguments.source_arrays.resolve(),
        arguments.output_arrays.resolve(),
        arguments.manifest.resolve(),
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
