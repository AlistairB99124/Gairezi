"""Flat one-element concrete cap filling the wall's crest teeth."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .model_groups import FACE_GROUP_IDS
from .tetrahedral import split_cell
from .uniform_wall import UniformWallMesh


_CELL_FACES = {
    4: ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)),
    5: (
        (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    ),
}


@dataclass
class CrestMesh:
    nodes: list[tuple[float, float, float]]
    cells: list[tuple[int, tuple[int, ...]]]
    boundaries: list[tuple[int, tuple[int, ...]]]
    contact_faces: list[tuple[int, ...]]
    thickness_m: float
    overhang_m: float
    hexahedral_cells: int
    tetrahedral_cells: int


def build_crest(
    wall: UniformWallMesh,
    *,
    centerline_radius_m: float,
    upstream_radius_m: float,
    downstream_radius_m: float,
) -> CrestMesh:
    radius_tolerance = 1.0e-6
    if wall.element_size_m <= 0.0:
        raise ValueError("Crest requires a completed positive-size wall lattice")
    thickness_m = float(wall.element_size_m)
    wall_nodes = np.asarray(wall.nodes, dtype=float)
    station_index = {
        round(float(chainage), 9): index
        for index, chainage in enumerate(wall.chainages_m)
    }

    def locate(node_id: int) -> tuple[int, float]:
        point = wall_nodes[node_id - 1]
        chainage = centerline_radius_m * math.atan2(point[0], point[1])
        station = min(
            wall.chainages_m, key=lambda value: abs(value - chainage)
        )
        if abs(station - chainage) > radius_tolerance:
            raise ValueError("Wall crest node does not lie on a station")
        radius = float(math.hypot(point[0], point[1]))
        return station_index[round(station, 9)], radius

    contact_faces = [
        tuple(face)
        for boundary_id, face in wall.boundaries
        if boundary_id == FACE_GROUP_IDS["CREST"]
    ]
    if not contact_faces:
        raise ValueError("Wall has no upward-facing exterior faces for the crest")

    nodes = list(wall.nodes)
    coordinate_nodes = {
        tuple(np.round(point, 12)): index + 1
        for index, point in enumerate(nodes)
    }

    def node_at(point: np.ndarray) -> int:
        key = tuple(np.round(np.asarray(point, dtype=float), 12))
        existing = coordinate_nodes.get(key)
        if existing is not None:
            return int(existing)
        nodes.append(tuple(float(value) for value in point))
        node_id = len(nodes)
        coordinate_nodes[key] = node_id
        return node_id

    located_contacts = {}
    for face in contact_faces:
        located_contacts[face] = [locate(node_id) for node_id in face]

    radii_m = sorted({
        round(radius, 9)
        for locations in located_contacts.values()
        for _, radius in locations
    })
    radius_index = {
        radius: index for index, radius in enumerate(radii_m)
    }
    occupied_intervals = set()
    for locations in located_contacts.values():
        stations = sorted({station for station, _ in locations})
        radial_indices = sorted({
            radius_index[round(radius, 9)]
            for _, radius in locations
        })
        if len(stations) == 2 and len(radial_indices) == 2:
            occupied_intervals.add((
                stations[0], stations[1],
                radial_indices[0], radial_indices[1],
            ))

    wall_nodes_by_grid: dict[tuple[int, float], list[int]] = {}
    for node_id in range(1, len(wall.nodes) + 1):
        station, radius = locate(node_id)
        nearest_radius = min(
            radii_m, key=lambda value: abs(value - radius)
        )
        if abs(nearest_radius - radius) <= radius_tolerance:
            wall_nodes_by_grid.setdefault(
                (station, nearest_radius), []
            ).append(node_id)

    def crest_node(station: int, radius: float) -> int:
        candidates = wall_nodes_by_grid.get((station, radius), [])
        if not candidates:
            raise ValueError(
                f"Crest footprint lacks wall node at station {station}, "
                f"radius {radius:g}"
            )
        node_id = max(
            candidates, key=lambda value: wall_nodes[value - 1, 2]
        )
        if abs(wall_nodes[node_id - 1, 2]) > 1.0e-8:
            raise ValueError("Wall crest footprint is not at z = 0")
        return node_id

    def append_split(element_type: int, cell: tuple[int, ...]) -> None:
        tetrahedra = split_cell(
            nodes, element_type, tuple(node_id - 1 for node_id in cell)
        )
        cells.extend(
            (4, tuple(node_id + 1 for node_id in tetrahedron))
            for tetrahedron in tetrahedra
        )

    cells: list[tuple[int, tuple[int, ...]]] = []
    contact_quad_keys: set[tuple[int, ...]] = set()
    missing_intervals = 0
    for station in range(len(wall.chainages_m) - 1):
        for radial in range(len(radii_m) - 1):
            left_inner = crest_node(station, radii_m[radial])
            right_inner = crest_node(station + 1, radii_m[radial])
            right_outer = crest_node(station + 1, radii_m[radial + 1])
            left_outer = crest_node(station, radii_m[radial + 1])
            slab_lower = (
                left_inner, right_inner, right_outer, left_outer,
            )
            slab_lower_points = np.asarray([
                nodes[node_id - 1] for node_id in slab_lower
            ])
            slab_top = tuple(
                node_at((point[0], point[1], thickness_m))
                for point in slab_lower_points
            )
            slab = tuple((*slab_lower, *slab_top))
            occupied = (
                station, station + 1, radial, radial + 1
            ) in occupied_intervals
            if occupied:
                cells.append((5, slab))
                contact_quad_keys.add(tuple(sorted(slab_lower)))
            else:
                append_split(5, slab)
                missing_intervals += 1

    if missing_intervals == 0:
        raise ValueError("Crest found no wall tooth intervals to fill")

    face_counts: dict[tuple[int, ...], int] = {}
    oriented_faces: dict[tuple[int, ...], tuple[int, ...]] = {}
    for element_type, cell in cells:
        for pattern in _CELL_FACES[element_type]:
            face = tuple(cell[index] for index in pattern)
            key = tuple(sorted(face))
            face_counts[key] = face_counts.get(key, 0) + 1
            oriented_faces[key] = face
    contact_keys = {tuple(sorted(face)) for face in contact_faces}
    boundaries = []
    for key, count in face_counts.items():
        if (
            count != 1
            or key in contact_keys
            or key in contact_quad_keys
        ):
            continue
        face = oriented_faces[key]
        points = np.asarray([nodes[node_id - 1] for node_id in face])
        radii = np.linalg.norm(points[:, :2], axis=1)
        tolerance = 1e-7
        if np.all(np.abs(points[:, 2] - thickness_m) <= tolerance):
            boundary_id = FACE_GROUP_IDS["CREST"]
        elif np.all(
            np.abs(radii - upstream_radius_m) <= tolerance
        ):
            boundary_id = FACE_GROUP_IDS["UPSTREAM"]
        elif np.all(
            np.abs(radii - downstream_radius_m) <= tolerance
        ):
            boundary_id = FACE_GROUP_IDS["DOWNSTREAM"]
        else:
            boundary_id = FACE_GROUP_IDS["OTHER_EXTERIOR"]
        boundaries.append((boundary_id, face))

    used_nodes = sorted({
        node_id for _, cell in cells for node_id in cell
    })
    compact = {old: new for new, old in enumerate(used_nodes, start=1)}
    compacted_nodes = [nodes[old - 1] for old in used_nodes]
    compacted_cells = [
        (kind, tuple(compact[node_id] for node_id in cell))
        for kind, cell in cells
    ]
    compacted_boundaries = [
        (tag, tuple(compact[node_id] for node_id in face))
        for tag, face in boundaries
    ]
    return CrestMesh(
        nodes=compacted_nodes,
        cells=compacted_cells,
        boundaries=compacted_boundaries,
        contact_faces=contact_faces,
        thickness_m=thickness_m,
        overhang_m=0.0,
        hexahedral_cells=sum(kind == 5 for kind, _ in compacted_cells),
        tetrahedral_cells=sum(kind == 4 for kind, _ in compacted_cells),
    )
