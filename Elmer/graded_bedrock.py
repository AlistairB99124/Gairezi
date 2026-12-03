"""Conforming distance-graded HEXA8 rock with a locked concrete seat."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import warnings

import gmsh
import numpy as np

from .bedrock_preview import (
    BANK_MARGIN_M, STREAM_MARGIN_M, seated_bedrock_geometry,
)
from .regions.bedrock_contours import bedrock_elevation

HXT_CONSTRAINED_NODE_MINIMUM = 10_000
HXT_CONSTRAINED_NODE_LIMIT = 24_000


@dataclass
class RockMesh:
    points: np.ndarray
    blocks: dict[int, np.ndarray]
    top_faces: np.ndarray
    bottom_faces: np.ndarray
    report: dict


def audit_lego_contact_lattice(foundation) -> dict:
    lattice = getattr(foundation, "lego_lattice", None)
    if not isinstance(lattice, dict):
        raise ValueError("LEGO foundation is missing its canonical interface lattice")
    stations = np.asarray(lattice["station_angles"], dtype=float)
    radii = np.asarray(lattice["radial_radii_m"], dtype=float)
    tops = np.asarray(lattice["interval_tops_m"], dtype=float)
    bottoms = np.asarray(lattice["interval_bottoms_m"], dtype=float)
    if (
        len(bottoms) != len(tops)
        or len(radii) < 2
    ):
        raise ValueError("LEGO foundation lattice has inconsistent dimensions")
    contact_nodes = np.unique(np.asarray(foundation.contact_faces))
    contact = np.asarray(foundation.points)[contact_nodes]
    contact_angles = np.arctan2(contact[:, 0], contact[:, 1])
    contact_radii = np.hypot(contact[:, 0], contact[:, 1])
    angle_error = np.min(
        np.abs(contact_angles[:, None] - stations[None, :]), axis=1
    )
    radial_error = np.min(
        np.abs(contact_radii[:, None] - radii[None, :]), axis=1
    )
    allowed_levels = np.asarray(
        lattice.get(
            "contact_levels_m",
            np.concatenate((tops, bottoms)),
        ),
        dtype=float,
    )
    level_error = np.min(
        np.abs(contact[:, 2, None] - allowed_levels[None, :]), axis=1
    )
    if (
        float(np.max(angle_error)) > 1e-8
        or float(np.max(radial_error)) > 1e-7
        or float(np.max(level_error)) > 1e-8
    ):
        raise ValueError(
            "Foundation contact is not on the canonical LEGO station/radius/level lattice"
        )
    return {
        "station_rows": int(len(stations)),
        "radial_rows": int(len(radii)),
        "course_intervals": int(len(tops)),
        "contact_nodes": int(len(contact_nodes)),
        "maximum_station_error_rad": float(np.max(angle_error)),
        "maximum_radial_error_m": float(np.max(radial_error)),
        "maximum_level_error_m": float(np.max(level_error)),
    }


def tetrahedra_to_hexa8(
    points: np.ndarray, tetrahedra: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Split every conforming TETRA4 into four face-conforming HEXA8 cells.

    The tetrahedral mesh is only a compact construction topology. Each edge
    and face is refined once, and the four corner-associated bricks share that
    refinement with neighbouring tetrahedra. The production mesh has no tets.
    """
    original = np.asarray(points, dtype=float)
    cells = np.asarray(tetrahedra, dtype=np.int64)
    if not len(cells):
        raise ValueError("Cannot convert an empty tetrahedral construction mesh")
    print(
        f"      Refining {len(cells):,} construction tetrahedra "
        f"into {4 * len(cells):,} HEXA8 bedrock cells ...",
        flush=True,
    )
    edge_patterns = np.asarray(
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    )

    face_patterns = np.asarray(
        ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    )
    edge_rows = np.sort(np.concatenate([
        cells[:, pattern] for pattern in edge_patterns
    ]), axis=1)
    face_rows = np.sort(np.concatenate([
        cells[:, pattern] for pattern in face_patterns
    ]), axis=1)
    edges, edge_inverse = np.unique(edge_rows, axis=0, return_inverse=True)
    faces, face_inverse = np.unique(face_rows, axis=0, return_inverse=True)
    rows = np.arange(len(cells))
    edge_ids = len(original) + edge_inverse.reshape(len(edge_patterns), -1).T
    face_ids = len(original) + len(edges) + face_inverse.reshape(
        len(face_patterns), -1
    ).T
    centre_ids = len(original) + len(edges) + len(faces) + rows
    edge_lookup = np.full((4, 4), -1, dtype=np.int64)
    for index, (left, right) in enumerate(edge_patterns):
        edge_lookup[left, right] = edge_lookup[right, left] = index
    face_lookup = np.full((4, 4, 4), -1, dtype=np.int64)
    for index, (a, b, c) in enumerate(face_patterns):
        for first, second, third in (
            (a, b, c), (a, c, b), (b, a, c),
            (b, c, a), (c, a, b), (c, b, a),
        ):
            face_lookup[first, second, third] = index
    xyz = original[cells]
    other_local = np.asarray([
        [node for node in range(4) if node != vertex]
        for vertex in range(4)
    ])
    hexahedra = np.empty((len(cells) * 4, 8), dtype=np.int64)
    for vertex in range(4):
        local_rows = np.tile(other_local[vertex], (len(cells), 1))
        other_nodes = cells[np.arange(len(cells))[:, None], local_rows]
        vectors = original[other_nodes] - original[cells[:, vertex, None]]
        negative = np.einsum(
            "ij,ij->i",
            np.cross(vectors[:, 0], vectors[:, 1]),
            vectors[:, 2],
        ) < 0.
        local_rows[negative, 1], local_rows[negative, 2] = (
            local_rows[negative, 2].copy(),
            local_rows[negative, 1].copy(),
        )
        first, second, third = local_rows.T
        output_rows = np.arange(vertex, len(cells) * 4, 4)
        hexahedra[output_rows, 0] = cells[:, vertex]
        hexahedra[output_rows, 1] = edge_ids[rows, edge_lookup[vertex, first]]
        hexahedra[output_rows, 2] = face_ids[
            rows, face_lookup[vertex, first, second]
        ]
        hexahedra[output_rows, 3] = edge_ids[rows, edge_lookup[vertex, second]]
        hexahedra[output_rows, 4] = edge_ids[rows, edge_lookup[vertex, third]]
        hexahedra[output_rows, 5] = face_ids[
            rows, face_lookup[vertex, first, third]
        ]
        hexahedra[output_rows, 6] = centre_ids
        hexahedra[output_rows, 7] = face_ids[
            rows, face_lookup[vertex, second, third]
        ]
    result_points = np.vstack((
        original,
        original[edges].mean(axis=1),
        original[faces].mean(axis=1),
        xyz.mean(axis=1),
    ))
    print(
        f"      Refined bedrock: {len(result_points):,} nodes, "
        f"{len(hexahedra):,} HEXA8 cells",
        flush=True,
    )
    return result_points, hexahedra, len(edges) + len(faces) + len(cells)


def refine_triangular_faces(
    points: np.ndarray, triangles: np.ndarray,
) -> np.ndarray:
    """Return the three conforming QUAD4 children of each refined triangle."""
    source = np.asarray(points, dtype=float)
    rows = np.asarray(triangles, dtype=np.int64)
    lookup = {
        tuple(np.round(point, 8)): index
        for index, point in enumerate(source)
    }

    def node(point: np.ndarray) -> int:
        key = tuple(np.round(point, 8))
        if lego_foundation or key not in lookup:
            raise ValueError(
                f"Refined boundary midpoint/centroid is absent at {key}"
            )
        return lookup[key]

    quads = []
    for triangle in rows:
        a, b, c = map(int, triangle)
        ab = node((source[a] + source[b]) / 2.)
        bc = node((source[b] + source[c]) / 2.)
        ca = node((source[c] + source[a]) / 2.)
        centre = node(source[[a, b, c]].mean(axis=0))
        quads.extend((
            (a, ab, centre, ca),
            (b, bc, centre, ab),
            (c, ca, centre, bc),
        ))
    return np.asarray(quads, dtype=np.int64)


def hexa8_scaled_jacobians(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Return the minimum corner scaled Jacobian for each VTK HEXA8 cell."""
    values = []
    p = np.asarray(points)[np.asarray(cells)]
    patterns = (
        ((0, 1), (0, 3), (0, 4)),
        ((0, 1), (1, 2), (1, 5)),
        ((3, 2), (1, 2), (2, 6)),
        ((3, 2), (0, 3), (3, 7)),
        ((4, 5), (4, 7), (0, 4)),
        ((4, 5), (5, 6), (1, 5)),
        ((7, 6), (5, 6), (2, 6)),
        ((4, 7), (6, 7), (3, 7)),
    )
    for (a, b), (c, d), (e, f) in patterns:
        first, second, third = p[:, b] - p[:, a], p[:, d] - p[:, c], p[:, f] - p[:, e]
        denominators = (
            np.linalg.norm(first, axis=1)
            * np.linalg.norm(second, axis=1)
            * np.linalg.norm(third, axis=1)
        )
        values.append(
            np.einsum("ij,ij->i", np.cross(first, second), third)
            / np.maximum(denominators, 1e-30)
        )
    return np.min(np.asarray(values), axis=0)


def audit_hexahedral_boundary(cells: np.ndarray) -> int:
    """Validate paired HEXA8 faces and return the exterior quad count."""
    patterns = (
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0),
    )
    ordered = np.concatenate([
        np.asarray(cells)[:, pattern] for pattern in patterns
    ])
    faces = np.sort(ordered, axis=1)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Native HEXA8 rock has non-manifold faces")
    exterior = unique[counts == 1]
    oriented = {
        tuple(sorted(face)): face
        for face in ordered
    }
    exterior_faces = np.asarray([oriented[tuple(face)] for face in exterior])
    edge_patterns = ((0, 1), (1, 2), (2, 3), (3, 0))
    edges = np.concatenate([
        np.sort(exterior_faces[:, pair], axis=1) for pair in edge_patterns
    ])
    _, edge_counts = np.unique(edges, axis=0, return_counts=True)
    if not len(edge_counts) or np.any(edge_counts != 2):
        raise ValueError("Native HEXA8 rock exterior is not closed")
    return len(exterior)


def boundary_loop(
    faces: np.ndarray, description: str, *,
    allow_even_overlaps: bool = False,
    select_largest: bool = False,
) -> list[int]:
    edge_counts = Counter(
        tuple(sorted((int(face[index]), int(face[(index + 1) % 3]))))
        for face in faces for index in range(3)
    )
    if (
        not allow_even_overlaps
        and any(count > 2 for count in edge_counts.values())
    ):
        raise ValueError(f"{description} is non-manifold")
    neighbours: dict[int, list[int]] = {}
    for (a, b), count in edge_counts.items():
        if count % 2 == 0 if allow_even_overlaps else count != 1:
            continue
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    if not neighbours or any(len(nodes) != 2 for nodes in neighbours.values()):
        raise ValueError(f"{description} does not have one closed boundary")
    loops = []
    unseen = set(neighbours)
    while unseen:
        loop = [min(unseen)]
        previous, current = -1, loop[0]
        while True:
            following = next(
                node for node in neighbours[current] if node != previous
            )
            if following == loop[0]:
                break
            if following in loop:
                raise ValueError(f"{description} has an invalid boundary cycle")
            loop.append(following)
            previous, current = current, following
        unseen -= set(loop)
        loops.append(loop)
    if len(loops) > 1 and not select_largest:
        raise ValueError(f"{description} has multiple boundary loops")
    return loops[0] if len(loops) == 1 else max(loops, key=len)


def cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def separate_coincident_shell_edges(
    points: np.ndarray,
    faces: list[tuple[int, ...]],
    inner_face_count: int,
    lift_m: float = 1e-2,
) -> tuple[np.ndarray, list[tuple[int, ...]], int]:
    edge_owners: dict[tuple[int, int], list[int]] = {}
    for face_id, face in enumerate(faces):
        for a, b in zip(face, (*face[1:], face[0])):
            edge_owners.setdefault(
                tuple(sorted((int(a), int(b)))), []
            ).append(face_id)
    bad_edges = [edge for edge, owners in edge_owners.items() if len(owners) == 4]
    if not bad_edges:
        return points, faces, 0
    if not bad_edges or any(
        len(owners) != 2
        for edge, owners in edge_owners.items()
        if edge not in bad_edges
    ):
        return points, faces, 0
    if any(
        len([owner for owner in edge_owners[edge] if owner < inner_face_count]) != 2
        or len([owner for owner in edge_owners[edge] if owner >= inner_face_count]) != 2
        for edge in bad_edges
    ):
        return points, faces, 0

    inner_coordinates = {
        tuple(np.round(points[node_id], 8))
        for face in faces[:inner_face_count]
        for node_id in face
    }
    outer_nodes = {
        int(node_id)
        for face in faces[inner_face_count:]
        for node_id in face
    }
    outer_copies: dict[int, int] = {}
    separated_points = np.asarray(points).copy()
    for node_id in sorted(outer_nodes):
        if tuple(np.round(points[node_id], 8)) not in inner_coordinates:
            continue
        outer_copies[node_id] = len(separated_points)
        regularized = separated_points[node_id].copy()
        regularized[2] += lift_m
        separated_points = np.vstack((separated_points, regularized))
    separated_faces = [
        tuple(outer_copies.get(node_id, node_id) for node_id in face)
        if face_id >= inner_face_count else face
        for face_id, face in enumerate(faces)
    ]
    return separated_points, separated_faces, len(outer_copies)


def separate_crossed_cavity_edges(
    points: np.ndarray,
    faces: list[tuple[int, ...]],
    inner_face_count: int,
    locked_face_count: int = 0,
    lift_m: float = 1e-2,
) -> tuple[np.ndarray, list[tuple[int, ...]], list[tuple[int, int]]]:
    """Duplicate coincident endpoint charts at exact four-face LEGO pinches.

    The source foundation cells are unchanged.  Its exterior is legitimately
    non-regular where a local-depth slab starts or ends after exactly one
    course: four triangular boundary sheets meet at the same geometric edge.
    A cavity must be represented as a two-manifold, so each endpoint is split
    into independent local vertex charts while retaining the exact coordinate
    of every source face.
    """
    rows = np.asarray(points, dtype=float)
    owners: dict[tuple[int, int], list[int]] = {}
    incident_edges: dict[int, list[tuple[int, int]]] = {}
    for face_id, face in enumerate(faces[:inner_face_count]):
        for a, b in zip(face, (*face[1:], face[0])):
            edge = tuple(sorted((int(a), int(b))))
            owners.setdefault(edge, []).append(face_id)
    for edge, face_ids in owners.items():
        if len(face_ids) not in (2, 4):
            raise ValueError(
                f"LEGO foundation cavity edge has {len(face_ids)} owners"
            )
        for node_id in edge:
            incident_edges.setdefault(node_id, []).append(edge)
    crossed = [(edge, ids) for edge, ids in owners.items() if len(ids) == 4]
    if not crossed:
        return rows, faces, []

    incident_faces: dict[int, set[int]] = {
        node_id: {
            face_id for edge in edges for face_id in owners[edge]
        }
        for node_id, edges in incident_edges.items()
    }
    edge_pairing: dict[tuple[int, int], tuple[tuple[int, int], tuple[int, int]]] = {}
    for edge, face_ids in crossed:
        a, b = edge
        axis = rows[b] - rows[a]
        norm = np.linalg.norm(axis)
        if norm <= 1e-12:
            raise ValueError("Crossed LEGO cavity edge is geometrically degenerate")
        axis /= norm
        ordered = []
        for face_id in face_ids:
            third = next(int(node) for node in faces[face_id] if node not in edge)
            radial = rows[third] - rows[a]
            radial -= axis * np.dot(radial, axis)
            ordered.append((face_id, radial))
        reference = ordered[0][1] / max(np.linalg.norm(ordered[0][1]), 1e-30)
        perpendicular = np.cross(axis, reference)
        ordered.sort(key=lambda item: math.atan2(
            np.dot(item[1], perpendicular),
            np.dot(item[1], reference),
        ))
        edge_pairing[edge] = (
            (ordered[0][0], ordered[1][0]),
            (ordered[2][0], ordered[3][0]),
        )

    assigned: dict[tuple[int, int], int] = {}
    copies: list[tuple[int, int]] = []
    for node_id, face_ids in incident_faces.items():
        parent = {face_id: face_id for face_id in face_ids}

        def root(face_id: int) -> int:
            while parent[face_id] != face_id:
                parent[face_id] = parent[parent[face_id]]
                face_id = parent[face_id]
            return face_id

        def union(first: int, second: int) -> None:
            first_root, second_root = root(first), root(second)
            if first_root != second_root:
                parent[second_root] = first_root

        for edge in incident_edges[node_id]:
            face_ids_for_edge = owners[edge]
            if len(face_ids_for_edge) == 2:
                union(*face_ids_for_edge)
            else:
                for pair in edge_pairing[edge]:
                    union(*pair)
        groups: dict[int, list[int]] = {}
        for face_id in face_ids:
            groups.setdefault(root(face_id), []).append(face_id)
        locked_groups = {
            root(face_id)
            for face_id in face_ids
            if face_id < locked_face_count
        }
        source_group = min(locked_groups or groups)
        replacements = {source_group: node_id}
        for group in groups:
            if group == source_group:
                continue
            replacements[group] = len(rows)
            coordinate = rows[node_id].copy()
            normal = np.zeros(3)
            for face_id in groups[group]:
                a, b, c = rows[list(faces[face_id])]
                normal += np.cross(b - a, c - a)
            magnitude = np.linalg.norm(normal)
            if magnitude <= 1e-12:
                raise ValueError(
                    "Cannot determine regularized LEGO cavity collar normal"
                )
            coordinate[2] -= lift_m
            rows = np.vstack((rows, coordinate))
            copies.append((replacements[group], node_id))
        for face_id in face_ids:
            assigned[node_id, face_id] = replacements[root(face_id)]

    updated = list(faces)
    for face_id, face in enumerate(faces[:inner_face_count]):
        updated[face_id] = tuple(
            assigned.get((int(node_id), face_id), int(node_id))
            for node_id in face
        )
    return rows, updated, copies


def deduplicate_exterior_shell_nodes(
    points: np.ndarray,
    faces: list[tuple[int, ...]],
    inner_face_count: int,
) -> list[tuple[int, ...]]:
    """Collapse only duplicate outer-domain coordinates, never cavity bonds."""
    lookup: dict[tuple[float, ...], int] = {}
    replacement: dict[int, int] = {}
    for face in faces[inner_face_count:]:
        for raw_node_id in face:
            node_id = int(raw_node_id)
            key = tuple(np.round(points[node_id], 10))
            previous = lookup.setdefault(key, node_id)
            replacement[node_id] = previous
    return [
        *faces[:inner_face_count],
        *[
            tuple(replacement.get(int(node_id), int(node_id)) for node_id in face)
            for face in faces[inner_face_count:]
        ],
    ]


def positive_tetrahedron_orientation(
    points: np.ndarray,
    tetrahedra: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray]:
    oriented = np.asarray(tetrahedra).copy()
    p = np.asarray(points)[oriented]
    signed = np.einsum(
        "ij,ij->i",
        np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
        p[:, 3] - p[:, 0],
    ) / 6.
    valid = np.abs(signed) > 1e-12
    negative = signed[valid] < 0.
    oriented = oriented[valid]
    oriented[negative, 1], oriented[negative, 2] = (
        oriented[negative, 2].copy(),
        oriented[negative, 1].copy(),
    )
    return oriented, int(negative.sum()), valid


def remove_branching_tetrahedron_faces(
    points: np.ndarray, tetrahedra: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.asarray(tetrahedra).copy()
    kept = np.arange(len(rows), dtype=np.int64)
    for _ in range(8):
        faces = np.sort(np.concatenate([
            rows[:, indices]
            for indices in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
        ]), axis=1)
        unique, counts = np.unique(faces, axis=0, return_counts=True)
        branching = np.flatnonzero(counts > 2)
        if not len(branching):
            return rows, kept
        cell_faces = np.stack([
            np.sort(rows[:, indices], axis=1)
            for indices in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
        ], axis=1)
        face = unique[branching[0]]
        owners = np.flatnonzero(np.any(
            np.all(cell_faces == face, axis=2), axis=1
        ))
        p0, p1, p2 = np.asarray(points)[face]
        normal = np.cross(p1 - p0, p2 - p0)
        sides = {}
        for owner in owners:
            fourth = next(node for node in rows[owner] if node not in face)
            side = int(np.sign(np.dot(points[fourth] - p0, normal)))
            if side == 0:
                continue
            sides.setdefault(side, []).append(int(owner))
        if set(sides) != {-1, 1}:
            return rows, kept
        def distance(cell):
            fourth = next(node for node in rows[cell] if node not in face)
            return abs(np.dot(points[fourth] - p0, normal))
        keep = {
            max(sides[-1], key=distance),
            max(sides[1], key=distance),
        }
        discard = [int(owner) for owner in owners if int(owner) not in keep]
        if not discard:
            return rows, kept
        rows = np.delete(rows, discard, axis=0)
        kept = np.delete(kept, discard, axis=0)
    return rows, kept


def projected_boundary_loop(
    points: np.ndarray, faces: np.ndarray, description: str,
) -> list[int]:
    xy_nodes: dict[tuple[float, float], int] = {}
    for face in faces:
        for raw_node_id in face:
            node_id = int(raw_node_id)
            key = (
                round(float(points[node_id, 0]), 8),
                round(float(points[node_id, 1]), 8),
            )
            previous = xy_nodes.get(key)
            if previous is None or points[node_id, 2] > points[previous, 2]:
                xy_nodes[key] = node_id

    projected_faces = []
    for face in faces:
        projected = [
            xy_nodes[(
                round(float(points[int(node_id), 0]), 8),
                round(float(points[int(node_id), 1]), 8),
            )]
            for node_id in face
        ]
        if len(set(projected)) < 3:
            continue
        coordinates = points[projected, :2]
        if abs(cross2(
            coordinates[1] - coordinates[0],
            coordinates[2] - coordinates[0],
        )) <= 1e-12:
            continue
        projected_faces.append(projected)
    if not projected_faces:
        raise ValueError(f"{description} has no projected area")
    projected_faces = np.unique(
        np.sort(np.asarray(projected_faces, dtype=np.int64), axis=1),
        axis=0,
    )
    projected_edge_counts = Counter(
        tuple(sorted((int(face[index]), int(face[(index + 1) % 3]))))
        for face in projected_faces for index in range(3)
    )
    if any(count > 2 for count in projected_edge_counts.values()):
        rows: dict[float, list[int]] = {}
        for node_id in np.unique(projected_faces):
            rows.setdefault(
                round(float(np.arctan2(
                    points[int(node_id), 0],
                    points[int(node_id), 1],
                )), 7),
                [],
            ).append(int(node_id))
        outline = []
        inner = []
        for angle in sorted(rows):
            ordered = sorted(
                rows[angle],
                key=lambda node_id: float(np.hypot(
                    points[node_id, 0], points[node_id, 1]
                )),
            )
            if len(ordered) < 2:
                raise ValueError(
                    f"{description} cannot recover a polar inner/outer outline"
                )
            inner.append(ordered[0])
            outline.append(ordered[-1])
        outline.extend(reversed(inner))
        outline = [
            node_id
            for index, node_id in enumerate(outline)
            if index == 0 or node_id != outline[index - 1]
        ]
        if len(set(outline)) != len(outline) or len(outline) < 4:
            raise ValueError(
                f"{description} polar outline is not a closed simple loop"
            )
        return outline
    return boundary_loop(
        projected_faces,
        description,
        allow_even_overlaps=True,
        select_largest=True,
    )


def triangulate_polygon(
    points: np.ndarray, polygon: list[int], *, remove_collinear: bool = False,
) -> list[tuple[int, int, int]]:
    polygon = list(polygon)
    if remove_collinear:
        changed = True
        while changed and len(polygon) > 3:
            changed = False
            for index, current in enumerate(polygon):
                previous, following = polygon[index - 1], polygon[(index + 1) % len(polygon)]
                a, b, c = points[[previous, current, following], :2]
                if abs(cross2(b - a, c - b)) <= 1e-12:
                    del polygon[index]
                    changed = True
                    break
    result: list[tuple[int, int, int]] = []
    clockwise = sum(
        cross2(points[node, :2], points[following, :2])
        for node, following in zip(polygon, polygon[1:] + polygon[:1])
    ) < 0
    while len(polygon) > 3:
        clipped = False
        for index, current in enumerate(polygon):
            previous = polygon[index - 1]
            following = polygon[(index + 1) % len(polygon)]
            a, b, c = points[[previous, current, following], :2]
            turn = cross2(b - a, c - b)
            if not (turn < -1e-10 if clockwise else turn > 1e-10):
                continue
            pa, pb, pc = (a, b, c)

            def contains(point: np.ndarray) -> bool:
                signs = (
                    cross2(pb - pa, point - pa),
                    cross2(pc - pb, point - pb),
                    cross2(pa - pc, point - pc),
                )
                return (
                    all(value >= -1e-10 for value in signs)
                    if not clockwise else
                    all(value <= 1e-10 for value in signs)
                )

            triangle = (previous, current, following)
            if any(contains(points[node, :2]) for node in polygon if node not in triangle):
                continue
            result.append(triangle)
            del polygon[index]
            clipped = True
            break
        if not clipped:
            raise ValueError("Foundation footprint cannot be triangulated")
    result.append(tuple(polygon))
    return result


def triangulate_sampled_bottom(
    points: np.ndarray, polygon: list[int],
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Triangulate a polygon without dropping sampled collinear rim nodes."""
    original = list(polygon)
    simplified = list(original)
    changed = True
    while changed and len(simplified) > 3:
        changed = False
        for index, current in enumerate(simplified):
            previous, following = (
                simplified[index - 1],
                simplified[(index + 1) % len(simplified)],
            )
            a, b, c = points[[previous, current, following], :2]
            if abs(cross2(b - a, c - b)) <= 1e-12:
                del simplified[index]
                changed = True
                break
    base = triangulate_polygon(points, simplified)
    position = {node_id: index for index, node_id in enumerate(original)}
    simplified_position = {
        node_id: index for index, node_id in enumerate(simplified)
    }
    result: list[tuple[int, int, int]] = []
    rows = np.asarray(points, dtype=float)
    for triangle in base:
        boundary: list[int] = []
        for left, right in zip(triangle, triangle[1:] + triangle[:1]):
            left_index, right_index = position[left], position[right]
            left_simple = simplified_position[left]
            right_simple = simplified_position[right]
            if right_simple == (left_simple + 1) % len(simplified):
                if right_index > left_index:
                    between = original[left_index:right_index + 1]
                else:
                    between = original[left_index:] + original[:right_index + 1]
            elif left_simple == (right_simple + 1) % len(simplified):
                if left_index > right_index:
                    between = list(reversed(original[right_index:left_index + 1]))
                else:
                    between = list(reversed(
                        original[right_index:] + original[:left_index + 1]
                    ))
            else:
                between = [left, right]
            boundary.extend(between[:-1])
        centre = len(rows)
        rows = np.vstack((rows, rows[list(triangle)].mean(axis=0)))
        result.extend(
            (int(a), int(b), centre)
            for a, b in zip(boundary, boundary[1:] + boundary[:1])
        )
    return rows, result


def sample_closed_polygon(
    points: np.ndarray, polygon: list[int], samples: int,
    contact_loop: list[int],
) -> tuple[np.ndarray, list[int]]:
    polygon = list(polygon)
    vertices = points[polygon, :2]
    lengths = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
    cumulative = np.concatenate(([0.], np.cumsum(lengths)))
    perimeter = cumulative[-1]
    polygon_area = sum(
        cross2(vertex, following)
        for vertex, following in zip(vertices, np.roll(vertices, -1, axis=0))
    )
    contact_xy = points[contact_loop, :2]
    contact_area = sum(
        cross2(vertex, following)
        for vertex, following in zip(contact_xy, np.roll(contact_xy, -1, axis=0))
    )
    direction = -1. if polygon_area * contact_area < 0 else 1.
    sampled = []
    for point in contact_xy:
        candidates = []
        for index, (start, end) in enumerate(zip(
            vertices, np.roll(vertices, -1, axis=0)
        )):
            segment = end - start
            fraction = float(np.clip(
                np.dot(point - start, segment) / np.dot(segment, segment),
                0., 1.,
            ))
            projected = start + fraction * segment
            candidates.append((
                np.linalg.norm(projected - point),
                (cumulative[index] + fraction * lengths[index]) % perimeter,
                segment,
            ))
        _, parameter, segment = min(candidates, key=lambda candidate: candidate[0])
        index = int(np.searchsorted(cumulative, parameter, side="right") - 1)
        point_on_ring = (
            vertices[index]
            + (parameter - cumulative[index]) / lengths[index] * segment
        )
        normal = np.asarray([segment[1], -segment[0]], dtype=float)
        normal /= max(np.linalg.norm(normal), 1e-30)
        if polygon_area < 0:
            normal *= -1
        sampled.append(point_on_ring + 1e-2 * normal)
    return np.asarray(sampled), list(range(samples))


def conforming_collar(
    contact: list[int], terrain: list[int], points: np.ndarray,
    blocked: list[tuple[int, int, int]] | None = None,
) -> list[tuple[int, int, int]]:
    result: list[tuple[int, int, int]] = []
    if len(contact) != len(terrain):
        raise ValueError("Foundation contact collar rings have different lengths")
    for index, (a, b) in enumerate(zip(contact, contact[1:] + contact[:1])):
        c, d = terrain[index], terrain[(index + 1) % len(terrain)]
        if (
            np.linalg.norm(points[a] - points[c]) <= 1e-8
            and np.linalg.norm(points[b] - points[d]) <= 1e-8
        ):
            continue

        def area(face: tuple[int, int, int]) -> float:
            p, q, r = points[list(face)]
            return float(np.linalg.norm(np.cross(q - p, r - p)) / 2)

        first = ((a, b, d), (a, d, c))
        second = ((a, b, c), (b, d, c))
        options = (first, second)
        valid = [
            faces for faces in options
            if all(area(face) > 1e-12 for face in faces)
        ]
        if valid:
            def overlap_count(faces):
                score = 0
                for face in faces:
                    set_face = set(face)
                    a, b, c = points[list(face)]
                    normal = np.cross(b - a, c - a)
                    for other in blocked or ():
                        shared = set_face & set(other)
                        if len(shared) != 2 or np.linalg.norm(normal) <= 1e-15:
                            continue
                        edge = tuple(shared)
                        third_face = next(node for node in face if node not in shared)
                        third_other = next(node for node in other if node not in shared)
                        p, q = points[list(edge)]
                        direction = q - p
                        v1 = points[third_face] - p
                        v2 = points[third_other] - p
                        v1 -= direction * np.dot(v1, direction) / np.dot(direction, direction)
                        v2 -= direction * np.dot(v2, direction) / np.dot(direction, direction)
                        normal_other = np.cross(
                            points[other[1]] - points[other[0]],
                            points[other[2]] - points[other[0]])
                        if (np.linalg.norm(normal_other) > 1e-15
                                and abs(np.dot(normal, normal_other)) /
                                (np.linalg.norm(normal) * np.linalg.norm(normal_other)) > 1 - 1e-7
                                and np.dot(v1, v2) > 1e-10):
                            score += 1
                return score
            result.extend(min(valid, key=lambda faces: (
                overlap_count(faces), -sum(area(face) for face in faces))))
        elif a == c and b == d:
            continue
        else:
            candidates = [
                face for faces in options for face in faces if area(face) > 1e-12
            ]
            if candidates:
                result.append(max(candidates, key=area))
            else:
                continue
    return result


def build_graded_rock(
    config: dict, concrete: np.ndarray, foundation_faces: list[tuple[int, ...]],
    stream_margin_m: float | None = None, bank_margin_m: float | None = None,
    bottom_z_m: float | None = None,
    *, foundation=None,
) -> RockMesh:
    rock = config["geometry"]["bedrock"]
    domain = rock.get("domain", {})
    settings = rock["mesh"]
    resolved_bottom_z_m = (
        bottom_z_m if bottom_z_m is not None else domain.get("bottom_z_m", -31.)
    )
    # The constrained stepped cavity is the direct TETRA4 production volume.
    # Keep its minimum/far target coarser than the concrete LEGO boundary:
    # otherwise the 100k wall case creates millions of rock cells without
    # improving the concrete-domain comparison.
    lego_foundation = (
        foundation is not None
        and foundation.report.get("seat_definition") in {
            "lego_interval_course", "smooth_station_profile"
        }
    )
    construction_settings = {
        **settings,
        "near_size_m": (
            3. if lego_foundation else 2.
        ) * float(settings["near_size_m"]),
        "far_size_m": 2. * float(settings["far_size_m"]),
    }
    seed_concrete = concrete
    seed_faces = foundation_faces
    contact_terrain_map: dict[int, int] = {}
    exposed: list[tuple[int, ...]] = []
    if lego_foundation:
        foundation_contact_lattice = (
            audit_lego_contact_lattice(foundation)
            if foundation.report.get("seat_definition") == "lego_interval_course"
            else {
                "station_rows": int(len(foundation.lego_lattice["station_angles"])),
                "radial_rows": int(len(foundation.lego_lattice["radial_radii_m"])),
                "contact_nodes": int(len(np.unique(foundation.contact_faces))),
                "seat_definition": "smooth_station_profile",
            }
        )
        foundation_points = np.asarray(foundation.points)
        polygon = projected_boundary_loop(
            foundation_points,
            np.asarray(foundation.terrain_faces),
            "LEGO foundation projected footprint",
        )
        terrain_xy = foundation_points[polygon, :2]
        terrain_points = np.column_stack((
            terrain_xy,
            [
                bedrock_elevation(
                    rock["contours"], 80. * math.atan2(x, y)
                )
                for x, y in terrain_xy
            ],
        ))
        stepped_surface_points = foundation_points[polygon].copy()
        terrain_ids = list(range(
            len(foundation.points),
            len(foundation.points) + len(terrain_points),
        ))
        seed_concrete = np.vstack((foundation.points, terrain_points))
        from scipy.spatial import Delaunay
        triangulation = Delaunay(seed_concrete[terrain_ids, :2])
        seed_faces = [
            tuple(terrain_ids[index] for index in simplex)
            for simplex in triangulation.simplices
        ]
    columns, wedges, report = seated_bedrock_geometry(
        rock["contours"], seed_concrete, seed_faces,
        stream_margin_m if stream_margin_m is not None else domain.get("stream_margin_m", STREAM_MARGIN_M),
        bank_margin_m if bank_margin_m is not None else domain.get("bank_margin_m", BANK_MARGIN_M),
        bottom_z_m=resolved_bottom_z_m,
        element_size_m=settings["near_size_m"], resample_surface=False,
        preserve_seat_edges=False,
        stepped_surface_points=(
            stepped_surface_points if lego_foundation else None
        ),
        stepped_surface_distance_m=10. if lego_foundation else 0.,
    )
    if lego_foundation:
        report["foundation_contact_lattice"] = foundation_contact_lattice
    count = len(columns) // 2
    triangles = wedges[:, :3]
    seat_count = report["seat_triangles"]
    edge_counts = Counter(
        tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))
        for tri in triangles for i in range(3)
    )
    perimeter = [edge for edge, total in edge_counts.items() if total == 1]
    if any(total not in (1, 2) for total in edge_counts.values()):
        raise ValueError("Non-manifold rock top")
    if lego_foundation:
        neighbours: dict[int, set[int]] = {}
        for a, b in perimeter:
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)
        components: list[set[int]] = []
        unseen = set(neighbours)
        while unseen:
            stack = [next(iter(unseen))]
            component = set()
            while stack:
                node_id = stack.pop()
                if node_id in component:
                    continue
                component.add(node_id)
                stack.extend(neighbours[node_id] - component)
            unseen -= component
            components.append(component)
        def extent(component):
            xy = np.asarray(columns[list(component), :2])
            return (xy[:, 0].max() - xy[:, 0].min()) * (
                xy[:, 1].max() - xy[:, 1].min())
        outer = max(components, key=extent)
        perimeter = [edge for edge in perimeter if edge[0] in outer and edge[1] in outer]
    # The exterior terrain cap is retained for Gmsh cavity recovery. The
    # authoritative Aster bedrock cells are excavated in the array export.
    facets = [tuple(int(n) + count for n in tri) for tri in triangles]
    top_count = len(facets)
    if foundation is not None:
        shell_points_list = columns.tolist()
        foundation_lookup: dict[tuple[float, float, float], int] = {}
        mapping = []
        for p in foundation.points:
            key = tuple(np.round(p, 8))
            if key not in foundation_lookup:
                foundation_lookup[key] = len(shell_points_list)
                shell_points_list.append(p.tolist())
            mapping.append(foundation_lookup[key])
        cavity_contact_faces = (
            foundation.lego_lattice.get("cavity_contact_faces", foundation.contact_faces)
            if lego_foundation else foundation.contact_faces
        )
        cut = [
            tuple(mapping[int(n)] for n in tri)
            for tri in cavity_contact_faces
        ]
        exposed = [
            tuple(mapping[int(n)] for n in tri)
            for tri in foundation.exposed_rock_faces
        ]
        if lego_foundation:
            component_groups = []
            inner_facets = []
            for component in foundation.lego_lattice["shell_components"]:
                mapped_component = [
                    tuple(mapping[int(n)] for n in tri)
                    for tri in component
                ]
                component_groups.append(range(
                    len(inner_facets),
                    len(inner_facets) + len(mapped_component),
                ))
                inner_facets.extend(mapped_component)
            facets = inner_facets + facets
            seat_count = len(inner_facets)
            contact_keys = {
                tuple(sorted(face)) for face in cut
            }
            first_contact_face = {}
            for index, face in enumerate(inner_facets):
                key = tuple(sorted(face))
                if key in contact_keys and key not in first_contact_face:
                    first_contact_face[key] = index
            contact_face_indices = list(first_contact_face.values())
            if len(contact_face_indices) != len(cut):
                raise ValueError(
                    "Foundation component shells do not cover the complete "
                    "bedrock contact"
                )
        else:
            facets = cut + exposed + facets[seat_count:]
            seat_count = len(cut)
        top_count = len(facets)
        report["seat_triangles"] = len(cut) if lego_foundation else seat_count
        report["rock_volume_m3"] -= (
            foundation.report["volume_m3"]
            + foundation.report.get("open_excavation_volume_m3", 0.)
        )
        report["foundation"] = foundation.report
        columns = np.asarray(shell_points_list)
    # Mesh the planar bottom without artificial radial seams.
    neighbours: dict[int, list[int]] = {}
    for a, b in perimeter:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    if not neighbours or any(len(nodes) != 2 for nodes in neighbours.values()):
        raise ValueError("Rock perimeter must be a single closed loop")
    bottom_loop = [min(neighbours)]
    previous = -1
    current = bottom_loop[0]
    while True:
        following = next(n for n in neighbours[current] if n != previous)
        if following == bottom_loop[0]:
            break
        if following in bottom_loop:
            raise ValueError("Invalid rock perimeter cycle")
        bottom_loop.append(following)
        previous, current = current, following
    if len(bottom_loop) != len(neighbours):
        raise ValueError("Multiple rock perimeter loops are not supported")
    shell_points = columns
    bottom_start = len(facets)
    bottom_points = np.asarray(shell_points, dtype=float)[bottom_loop]
    bottom_centre = np.mean(bottom_points, axis=0)
    bottom_centre_index = len(shell_points)
    shell_points = np.vstack((np.asarray(shell_points), bottom_centre))
    facets.extend(
        (int(a), int(b), bottom_centre_index)
        for a, b in zip(bottom_loop, (*bottom_loop[1:], bottom_loop[0]))
    )
    bottom_end = len(facets)
    for a, b in perimeter:
        facets.extend(((a, b, b + count), (a, b + count, a + count)))
    def orient_shell(faces: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
        rows = [tuple(int(node) for node in face) for face in faces]
        edges: dict[tuple[int, int], list[tuple[int, bool]]] = {}
        for face_id, face in enumerate(rows):
            for a, b in zip(face, (*face[1:], face[0])):
                key = tuple(sorted((a, b)))
                edges.setdefault(key, []).append((face_id, a < b))
        flip: list[bool | None] = [None] * len(rows)
        for root in range(len(rows)):
            if flip[root] is not None:
                continue
            flip[root] = False
            queue = [root]
            for face_id in queue:
                face = rows[face_id]
                for a, b in zip(face, (*face[1:], face[0])):
                    for other, other_direction in edges[tuple(sorted((a, b)))]:
                        if other == face_id:
                            continue
                        desired = ((a < b) == other_direction) != flip[face_id]
                        if flip[other] is None:
                            flip[other] = desired
                            queue.append(other)
                        elif flip[other] != desired:
                            raise ValueError("LEGO rock shell is non-orientable")
        return [tuple(reversed(face)) if flip[index] else face
                for index, face in enumerate(rows)]

    if lego_foundation:
        shell_points = np.asarray(shell_points)
    else:
        shell_points = np.asarray(shell_points)
    shell_edges: Counter[tuple[int, int]] = Counter()
    for face in facets:
        for a, b in zip(face, (*face[1:], face[0])):
            shell_edges[tuple(sorted((int(a), int(b))))] += 1
    if foundation is not None and not lego_foundation and contact_terrain_map:
        patched = []
        for (a, b), count in list(shell_edges.items()):
            if count != 1 or a not in contact_terrain_map or b not in contact_terrain_map:
                continue
            c, d = contact_terrain_map[a], contact_terrain_map[b]
            for face in ((a, b, d), (a, d, c)):
                if len(set(face)) == 3:
                    p, q, r = np.asarray(shell_points)[list(face)]
                    if np.linalg.norm(np.cross(q - p, r - p)) > 1e-12:
                        patched.append(face)
        facets.extend(patched)
        shell_edges = Counter()
        for face in facets:
            for a, b in zip(face, (*face[1:], face[0])):
                shell_edges[tuple(sorted((int(a), int(b))))] += 1
    missing = [edge for edge, count in shell_edges.items() if count == 1]
    adjacency: dict[int, set[int]] = {}
    for a, b in missing:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    closed = set()
    for a in sorted(adjacency):
        for b in sorted(adjacency[a]):
            for c in sorted(adjacency[a] & adjacency[b]):
                if len({a, b, c}) != 3:
                    continue
                triangle = tuple(sorted((a, b, c)))
                if triangle not in closed:
                    closed.add(triangle)
    if closed and not lego_foundation:
        closures = [tuple(triangle) for triangle in sorted(closed)]
        facets = facets[:top_count] + closures + facets[top_count:]
        top_count += len(closures)
        bottom_start += len(closures)
        bottom_end += len(closures)
        shell_edges = Counter()
        for face in facets:
            for a, b in zip(face, (*face[1:], face[0])):
                shell_edges[tuple(sorted((int(a), int(b))))] += 1
    if lego_foundation:
        shell_groups = [
            list(indices) for indices in component_groups
        ] + [list(range(seat_count, len(facets)))]
        invalid_group_edges = []
        for group_id, group in enumerate(shell_groups):
            group_edges = Counter(
                tuple(sorted((int(a), int(b))))
                for face_id in group
                for a, b in zip(
                    facets[face_id],
                    (*facets[face_id][1:], facets[face_id][0]),
                )
            )
            invalid_group_edges.extend(
                (group_id, edge, count)
                for edge, count in group_edges.items() if count != 2
            )
        if invalid_group_edges:
            examples = [
                (
                    group,
                    edge,
                    count,
                    [shell_points[int(node_id)].tolist() for node_id in edge],
                )
                for group, edge, count in invalid_group_edges[:8]
            ]
            raise ValueError(
                "Excavation shell component is not a closed two-manifold: "
                f"{examples}"
            )
    elif shell_edges and any(count != 2 for count in shell_edges.values()):
        bad = [
            (edge, count) for edge, count in shell_edges.items()
            if count != 2
        ]
        if foundation is not None:
            geometric_bad = Counter(
                tuple(sorted(tuple(np.round(shell_points[node], 8)) for node in edge))
                for edge, _ in bad
            )
            cut_edges = {
                tuple(sorted((int(face[i]), int(face[(i + 1) % len(face)]))))
                for face in cut for i in range(len(face))
            }
            exterior_edges = {
                tuple(sorted((int(face[i]), int(face[(i + 1) % len(face)]))))
                for face in facets[len(cut) + len(exposed):top_count]
                for i in range(len(face))
            }
            raise ValueError(
                f"LEGO rock shell has {len(bad)} open/nonmanifold edges "
                f"(duplicate geometric boundaries={sum(n > 1 for n in geometric_bad.values())}; "
                f"cut/exterior/top={len(cut_edges)}/{len(exterior_edges)}/{top_count}; "
                f"interface edges={len(cut_edges & exterior_edges)}; "
                f"examples {[(edge, count, np.asarray(shell_points)[list(edge)].tolist()) for edge, count in bad[:6]]})")
        raise ValueError("Graded rock shell has open or non-manifold edges")
    for face in facets:
        a, b, c = np.asarray(shell_points)[list(face)]
        if len(face) != 3 or np.linalg.norm(np.cross(b - a, c - a)) > 1e-12:
            continue
        pairs = list(zip((face[0], face[1], face[2]),
                         (face[1], face[2], face[0])))
        longest = max(pairs, key=lambda pair:
                      np.linalg.norm(shell_points[pair[0]] - shell_points[pair[1]]))
        middle = next(node for node in face if node not in longest)
        direction = shell_points[longest[1], :2] - shell_points[longest[0], :2]
        normal = np.asarray([-direction[1], direction[0]], dtype=float)
        normal /= max(np.linalg.norm(normal), 1e-30)
        shell_points[middle, :2] += normal * 1e-6
    if lego_foundation:
        oriented_facets = list(facets)
        for group in shell_groups:
            local = orient_shell([facets[index] for index in group])
            for index, face in zip(group, local):
                oriented_facets[index] = face
        facets = oriented_facets
    else:
        facets = orient_shell(list(facets))
    if foundation is not None:
        def signed_shell_volume(rows):
            points = np.asarray(shell_points)[list(rows)]
            return float(np.sum(np.einsum(
                "ij,ij->i", points[:, 0], np.cross(points[:, 1], points[:, 2])
            )) / 6.0)
        outer_sign = signed_shell_volume(facets[seat_count:])
        for group in shell_groups[:-1]:
            if signed_shell_volume([facets[index] for index in group]) * outer_sign >= 0:
                for index in group:
                    facets[index] = tuple(reversed(facets[index]))
    shell_adjacency: dict[tuple[int, int], list[int]] = {}
    for index, face in enumerate(facets):
        for a, b in zip(face, (*face[1:], face[0])):
            shell_adjacency.setdefault(tuple(sorted((int(a), int(b)))), []).append(index)
    overlaps = []
    for edge, owners in shell_adjacency.items():
        if len(owners) != 2:
            continue
        first, second = owners
        other = [
            next(node for node in facets[index] if node not in edge)
            for index in (first, second)
        ]
        a, b = np.asarray(shell_points)[list(edge)]
        direction = b - a
        projections = []
        normals = []
        for node in other:
            vector = np.asarray(shell_points)[node] - a
            projections.append(vector - direction * np.dot(vector, direction) / np.dot(direction, direction))
        for face_index in (first, second):
            p, q, r = np.asarray(shell_points)[list(facets[face_index])]
            normal = np.cross(q - p, r - p)
            normals.append(normal / np.linalg.norm(normal))
        if (abs(float(np.dot(normals[0], normals[1]))) > 1.0 - 1e-7
                and np.dot(projections[0], projections[1]) > 1e-10):
            overlaps.append((edge, first, second, other))
    if overlaps and report.get("foundation_cavity_roof_offset_m") is None:
        edge, first, second, other = overlaps[0]
        raise ValueError(
            f"LEGO rock shell has overlapping coplanar facets at edge {edge}: "
            f"{first}:{facets[first]} and {second}:{facets[second]}, "
            f"coordinates={np.asarray(shell_points)[list(facets[first])+list(facets[second])].tolist()}")
    for face_index, face in enumerate(facets):
        if len(face) != 3:
            raise ValueError(f"LEGO rock shell face {face_index} is not triangular")
        a, b, c = np.asarray(shell_points)[list(face)]
        if np.linalg.norm(np.cross(b - a, c - a)) <= 1e-12:
            raise ValueError(
                f"LEGO rock shell face {face_index} is geometrically degenerate: "
                f"{face} at {[a.tolist(), b.tolist(), c.tolist()]}")
    shifted_restore: dict[tuple[float, ...], np.ndarray] = {}
    if lego_foundation and len(component_groups) > 1:
        original_chart_nodes = len(shell_points)
        rows = np.asarray(shell_points).copy()
        duplicated = list(facets)
        occupied: set[int] = set()
        for component_id, group in enumerate(component_groups):
            replacements = {}
            group_nodes = {
                int(node_id)
                for face_id in group
                for node_id in duplicated[face_id]
            }
            shared = sorted(group_nodes & occupied)
            for node_id in shared:
                replacements[node_id] = len(rows)
                rows = np.vstack((rows, rows[node_id]))
            for face_id in group:
                duplicated[face_id] = tuple(
                    replacements.get(int(node_id), int(node_id))
                    for node_id in duplicated[face_id]
                )
            occupied.update(group_nodes)
        shell_points = rows
        facets = duplicated
        report["duplicated_component_chart_nodes"] = (
            len(rows) - original_chart_nodes
        )
        report["foundation_cavity_components"] = len(component_groups)
        footprint_xy = np.asarray(foundation.points)[polygon, :2]

        def in_footprint(point: np.ndarray) -> bool:
            crossings = False
            previous = footprint_xy[-1]
            for current in footprint_xy:
                if (
                    abs(cross2(current - previous, point - previous)) <= 1e-8
                    and np.dot(point - previous, point - current) <= 0.
                ):
                    return True
                if (
                    (current[1] > point[1])
                    != (previous[1] > point[1])
                ):
                    crossing_x = (
                        (previous[0] - current[0])
                        * (point[1] - current[1])
                        / (previous[1] - current[1])
                        + current[0]
                    )
                    if point[0] < crossing_x:
                        crossings = not crossings
                previous = current
            return crossings

        terrain_nodes = sorted({
            int(node_id)
            for face_id in range(seat_count, top_count)
            for node_id in facets[face_id]
        })
        cap_rows = np.asarray(shell_points).copy()
        cap_replacements = {}
        cap_lift_m = 5e-1
        for node_id in terrain_nodes:
            if not in_footprint(cap_rows[node_id, :2]):
                continue
            cap_replacements[node_id] = len(cap_rows)
            cap_rows = np.vstack((
                cap_rows,
                cap_rows[node_id] + np.asarray([0., 0., cap_lift_m]),
            ))
        facets = [
            tuple(cap_replacements.get(int(node_id), int(node_id))
                  for node_id in face)
            if seat_count <= face_id < top_count else face
            for face_id, face in enumerate(facets)
        ]
        shell_points = cap_rows
        report["terrain_cap_trench_nodes_lifted"] = len(cap_replacements)
        report["terrain_cap_trench_lift_m"] = cap_lift_m
    if lego_foundation:
        cavity_nodes = {
            int(node_id)
            for face_id in range(seat_count)
            for node_id in facets[face_id]
        }
        smooth_cavity = (
            foundation.report.get("seat_definition") == "smooth_station_profile"
        )
        foundation_offset_m = max(
            1e-1, 2. * float(foundation.report["depth_m"])
        )
        phantom_clearance_m = max(
            2e-1, 0.2 * float(foundation.report["depth_m"])
        )
        exterior_cap_triangles = np.asarray(
            shell_points, dtype=float
        )[
            np.asarray(facets[seat_count:top_count], dtype=np.int64)
        ]
        exterior_cap_xy = exterior_cap_triangles[:, :, :2]
        exterior_cap_min = exterior_cap_xy.min(axis=1)
        exterior_cap_max = exterior_cap_xy.max(axis=1)

        def exterior_cap_floor(x_m: float, y_m: float) -> float:
            query = np.asarray([x_m, y_m], dtype=float)
            candidates = np.flatnonzero(np.all(
                exterior_cap_min - 1e-9 <= query, axis=1
            ) & np.all(
                exterior_cap_max + 1e-9 >= query, axis=1
            ))
            elevations = []
            for index in candidates:
                a, b, c = exterior_cap_triangles[index]
                ab = b[:2] - a[:2]
                ac = c[:2] - a[:2]
                aq = query - a[:2]
                determinant = float(ab[0] * ac[1] - ab[1] * ac[0])
                if abs(determinant) <= 1e-18:
                    continue
                weight_b = (
                    aq[0] * ac[1] - aq[1] * ac[0]
                ) / determinant
                weight_c = (
                    ab[0] * aq[1] - ab[1] * aq[0]
                ) / determinant
                weight_a = 1.0 - weight_b - weight_c
                if (
                    weight_a >= -1e-8
                    and weight_b >= -1e-8
                    and weight_c >= -1e-8
                ):
                    elevations.append(float(
                        weight_a * a[2]
                        + weight_b * b[2]
                        + weight_c * c[2]
                    ))
            if not elevations:
                raise ValueError(
                    "Foundation cavity node is outside the exterior terrain cap"
                )
            return min(elevations)

        if smooth_cavity:
            required_offsets = [
                float(shell_points[node_id, 2])
                - exterior_cap_floor(
                    float(shell_points[node_id, 0]),
                    float(shell_points[node_id, 1]),
                )
                + phantom_clearance_m
                for node_id in cavity_nodes
            ]
            foundation_offset_m = max(0.0, *required_offsets)
        if foundation_offset_m > 0.0:
            for node_id in cavity_nodes:
                original = shell_points[node_id].copy()
                shifted = original.copy()
                shifted[2] -= foundation_offset_m
                shell_points[node_id] = shifted
                shifted_restore[tuple(np.round(shifted, 9))] = original
        report["foundation_cavity_mesh_offset_m"] = (
            foundation_offset_m
        )
        report["foundation_cavity_mesh_projection"] = (
            "terrain_clearance_rigid" if smooth_cavity else "constant_vertical"
        )
    if gmsh.isInitialized():
        raise RuntimeError("Rock mesher requires its own Gmsh session")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("graded_bedrock")
        used = sorted({n for face in facets for n in face})
        vertices = {n: gmsh.model.geo.addPoint(*shell_points[n]) for n in used}
        curves = {}
        seat_edges = {
            tuple(sorted((face[i], face[(i + 1) % 3])))
            for face in facets[:seat_count] for i in range(3)
        }
        surfaces = []
        for face in facets:
            loop = []
            for a, b in zip(face, (*face[1:], face[0])):
                key = tuple(sorted((a, b)))
                if key not in curves:
                    curves[key] = gmsh.model.geo.addLine(vertices[key[0]], vertices[key[1]])
                loop.append(curves[key] if a < b else -curves[key])
            wire = gmsh.model.geo.addCurveLoop(loop)
            surfaces.append(gmsh.model.geo.addPlaneSurface([wire]))
        gmsh.model.geo.synchronize()
        for edge in seat_edges:
            gmsh.model.mesh.setTransfiniteCurve(curves[edge], 2)
        for face, surface in zip(facets[:seat_count], surfaces[:seat_count]):
            gmsh.model.mesh.setTransfiniteSurface(surface, cornerTags=[vertices[n] for n in face])
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance, "SurfacesList", surfaces[:seat_count])
        gmsh.model.mesh.field.setNumber(distance, "Sampling", 2)
        threshold = gmsh.model.mesh.field.add("Threshold")
        for key, value in {
            "InField": distance, "SizeMin": construction_settings["near_size_m"],
            "SizeMax": construction_settings["far_size_m"],
            "DistMin": construction_settings["near_distance_m"],
            "DistMax": construction_settings["far_distance_m"],
        }.items():
            gmsh.model.mesh.field.setNumber(threshold, key, value)
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        for key, value in {
            "Mesh.MeshSizeFromPoints": 0, "Mesh.MeshSizeFromCurvature": 0,
            "Mesh.MeshSizeExtendFromBoundary": 0,
            "Mesh.MeshSizeMin": construction_settings["near_size_m"],
            "Mesh.MeshSizeMax": construction_settings["far_size_m"],
            "Mesh.Algorithm3D": (
                4
                if lego_foundation and not (
                    HXT_CONSTRAINED_NODE_MINIMUM
                    <= len(used)
                    <= HXT_CONSTRAINED_NODE_LIMIT
                )
                else 10
            ),
            "Mesh.ElementOrder": 1,
            "Mesh.OptimizeNetgen": 0,
            "Mesh.Optimize": 0,
            "Mesh.RandomSeed": 3,
            "Mesh.MeshOnlyEmpty": 1,
        }.items():
            gmsh.option.setNumber(key, value)
        gmsh.model.mesh.generate(2)
        if not lego_foundation:
            closed_shell = gmsh.model.addDiscreteEntity(2)
            shell_nodes = np.concatenate([
                gmsh.model.mesh.getElements(2, tag)[2][0] for tag in surfaces
            ])
            gmsh.model.mesh.addElementsByType(closed_shell, 2, [], shell_nodes)
            loops = [gmsh.model.geo.addSurfaceLoop([closed_shell])]
        else:
            outer_shell = gmsh.model.addDiscreteEntity(2)
            outer_nodes = np.concatenate([
                gmsh.model.mesh.getElements(2, tag)[2][0]
                for tag in surfaces[seat_count:]
            ])
            gmsh.model.mesh.addElementsByType(outer_shell, 2, [], outer_nodes)
            inner_loops = []
            for component in component_groups:
                inner_shell = gmsh.model.addDiscreteEntity(2)
                inner_nodes = np.concatenate([
                    gmsh.model.mesh.getElements(2, surfaces[face_id])[2][0]
                    for face_id in sorted(component)
                ])
                gmsh.model.mesh.addElementsByType(
                    inner_shell, 2, [], inner_nodes
                )
                inner_loops.append(
                    -gmsh.model.geo.addSurfaceLoop([inner_shell])
                )
            loops = [
                gmsh.model.geo.addSurfaceLoop([outer_shell]),
                *inner_loops,
            ]
        volume = gmsh.model.geo.addVolume(loops)
        gmsh.model.geo.synchronize()
        report["shared_lego_contact_nodes"] = (
            len(np.unique(np.asarray(foundation.contact_faces)))
            if lego_foundation else 0
        )
        volume_algorithms = (
            ((4, "Frontal"),)
            if lego_foundation and not (
                HXT_CONSTRAINED_NODE_MINIMUM
                <= len(used)
                <= HXT_CONSTRAINED_NODE_LIMIT
            )
            else ((10, "HXT"),)
        )
        volume_mesh_errors = []
        for attempt, (algorithm, algorithm_name) in enumerate(volume_algorithms):
            if attempt:
                gmsh.model.mesh.clear([(3, volume)])
            gmsh.option.setNumber("Mesh.Algorithm3D", algorithm)
            try:
                print(
                    f"      Generating bedrock volume with {algorithm_name} ...",
                    flush=True,
                )
                gmsh.model.mesh.generate(3)
            except Exception as error:
                detail = f"{algorithm_name}: {error}"
                volume_mesh_errors.append(detail)
                print(
                    f"      {algorithm_name} bedrock volume meshing failed: {error}; "
                    f"{'trying fallback' if attempt + 1 < len(volume_algorithms) else 'no fallbacks remain'}",
                    flush=True,
                )
                continue
            report["volume_mesh_algorithm"] = algorithm_name
            break
        else:
            raise RuntimeError(
                "Bedrock volume meshing failed with all configured algorithms: "
                + "; ".join(volume_mesh_errors)
            )
        gmsh.model.mesh.optimize(
            "Relocate3D",
            force=True,
            niter=10,
            dimTags=[(3, volume)],
        )
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(node_tags)
        sorted_tags = node_tags[order]
        points = np.asarray(coordinates).reshape(-1, 3)[order]
        def connectivity(dim, tags, kind, width):
            parts = []
            for tag in tags:
                types, _, nodes = gmsh.model.mesh.getElements(dim, tag)
                for element_type, members in zip(types, nodes):
                    if element_type != kind:
                        raise ValueError(f"Unexpected Gmsh element type {element_type}")
                    parts.append(
                        np.searchsorted(sorted_tags, members).reshape(-1, width)
                    )
            return np.vstack(parts)

        tetrahedra = connectivity(3, [volume], 4, 4)
        surface_faces = connectivity(2, surfaces[:top_count], 2, 3)
        bottom_faces = connectivity(2, surfaces[bottom_start:bottom_end], 2, 3)
        outer_surfaces = surfaces[seat_count:] if lego_foundation else surfaces
        shell_faces = connectivity(2, outer_surfaces, 2, 3)
        expected_indices = contact_face_indices if lego_foundation else list(
            range(seat_count)
        )
        actual_seat = connectivity(
            2, [surfaces[index] for index in expected_indices], 2, 3
        )
        locked_contact = connectivity(
            2,
            [surfaces[index] for index in contact_face_indices]
            if lego_foundation else surfaces[:seat_count],
            2,
            3,
        )
        locked_contact_points = points[locked_contact]
        locked_normals = np.cross(
            locked_contact_points[:, 1] - locked_contact_points[:, 0],
            locked_contact_points[:, 2] - locked_contact_points[:, 0],
        )
        locked_lengths = np.linalg.norm(locked_normals, axis=1)
        if np.any(locked_lengths <= 1e-12):
            raise ValueError(
                "Recovered foundation/bedrock contact contains a degenerate face"
            )
        locked_horizontal = np.abs(locked_normals[:, 2]) / locked_lengths
        oblique = (
            (locked_horizontal > 1e-7)
            & (locked_horizontal < 1. - 1e-7)
        )
        report["locked_contact_oblique_faces"] = int(oblique.sum())
        report["locked_contact_slope_angles_deg"] = (
            float(np.degrees(np.arccos(locked_horizontal[oblique])).min(initial=0)),
            float(np.degrees(np.arccos(locked_horizontal[oblique])).max(initial=0)),
        )
        expected = {
            tuple(sorted(tuple(np.round(shell_points[n], 9)) for n in face))
            for face in (facets[index] for index in expected_indices)
        }
        actual = {
            tuple(sorted(tuple(np.round(points[n], 9)) for n in face))
            for face in actual_seat
        }
        if actual != expected or len(actual_seat) != len(expected_indices):
            raise ValueError(
                f"Gmsh changed the locked wall/rock interface: expected {len(expected_indices)}, "
                f"got {len(actual_seat)}; missing {list(expected - actual)[:1]}"
            )
        expected_points = {
            tuple(np.round(shell_points[n], 9)): shell_points[n]
            for index in expected_indices for n in facets[index]
        }
        coordinate_error = max(
            np.linalg.norm(points[n] - expected_points[tuple(np.round(points[n], 9))])
            for n in np.unique(actual_seat)
        )
        if lego_foundation and shifted_restore:
            from scipy.sparse import coo_matrix
            from scipy.sparse.linalg import spsolve

            point_lookup = {
                tuple(np.round(point, 9)): node_id
                for node_id, point in enumerate(points)
            }
            shifted_nodes = {
                point_lookup[key]
                for key in shifted_restore
                if key in point_lookup
            }
            shifted_originals = {
                point_lookup[key]: original
                for key, original in shifted_restore.items()
                if key in point_lookup
            }
            if len(shifted_nodes) != len(shifted_restore):
                raise ValueError(
                    "Gmsh changed a foundation cavity node before restoration"
                )
            outer_nodes = {
                point_lookup[tuple(np.round(shell_points[node_id], 9))]
                for face in facets[seat_count:]
                for node_id in face
                if tuple(np.round(shell_points[node_id], 9)) in point_lookup
            }
            fixed = sorted(shifted_nodes | outer_nodes)
            fixed_displacement = {
                node_id: (
                    float(shifted_originals[node_id][2] - points[node_id, 2])
                    if node_id in shifted_nodes
                    else 0.
                )
                for node_id in fixed
            }
            free = sorted(set(range(len(points))) - set(fixed))
            free_index = {node_id: index for index, node_id in enumerate(free)}
            edge_set = {
                tuple(sorted((int(a), int(b))))
                for cell in tetrahedra
                for a, b in (
                    (cell[0], cell[1]), (cell[0], cell[2]),
                    (cell[0], cell[3]), (cell[1], cell[2]),
                    (cell[1], cell[3]), (cell[2], cell[3]),
                )
            }
            rows, cols, values = [], [], []
            rhs = np.zeros(len(free), dtype=float)
            degree = np.zeros(len(free), dtype=float)
            for a, b in edge_set:
                for node_id, other in ((a, b), (b, a)):
                    if node_id in free_index:
                        row = free_index[node_id]
                        degree[row] += 1.
                        if other in free_index:
                            rows.append(row)
                            cols.append(free_index[other])
                            values.append(-1.)
                        else:
                            rhs[row] += fixed_displacement[other]
            rows.extend(range(len(free)))
            cols.extend(range(len(free)))
            values.extend(degree)
            matrix = coo_matrix(
                (values, (rows, cols)),
                shape=(len(free), len(free)),
            ).tocsr()
            solution = spsolve(matrix, rhs) if free else np.empty(0)
            displacement = np.zeros(len(points), dtype=float)
            displacement[free] = solution
            displacement[fixed] = [fixed_displacement[node_id] for node_id in fixed]
            points[:, 2] += displacement
            for node_id in shifted_nodes:
                points[node_id, :2] = shifted_originals[node_id][:2]
            changed = np.flatnonzero(np.abs(displacement) > 0.)
            for node_id in changed:
                gmsh.model.mesh.setNode(
                    int(sorted_tags[int(node_id)]),
                    points[int(node_id)].tolist(),
                    [],
                )
            optimized_tags, optimized_coordinates, _ = gmsh.model.mesh.getNodes()
            optimized_order = np.argsort(optimized_tags)
            if not np.array_equal(
                optimized_tags[optimized_order], sorted_tags
            ):
                raise ValueError(
                    "Gmsh changed node identities while optimizing the restored cavity"
                )
            points = np.asarray(
                optimized_coordinates
            ).reshape(-1, 3)[optimized_order]
        tetrahedra, reoriented_cells, valid_tetrahedra = positive_tetrahedron_orientation(
            points, tetrahedra,
        )
        tetrahedra, branching_keep = remove_branching_tetrahedron_faces(
            points, tetrahedra,
        )
        _, unique_tetrahedra = np.unique(
            np.sort(tetrahedra, axis=1),
            axis=0,
            return_index=True,
        )
        unique_tetrahedra = np.sort(unique_tetrahedra)
        duplicate_tetrahedra = len(tetrahedra) - len(unique_tetrahedra)
        tetrahedra = tetrahedra[unique_tetrahedra]
        branching_keep = branching_keep[unique_tetrahedra]
        removed_branching_cells = (
            int(np.asarray(valid_tetrahedra).sum()) - len(tetrahedra)
        )
        p = points[tetrahedra]
        signed = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
                           p[:, 3] - p[:, 0]) / 6.
        if foundation is None and not np.isclose(
            signed.sum(), report["rock_volume_m3"], rtol=1e-8
        ):
            raise ValueError("Graded mesh changed the rock volume")
        if lego_foundation:
            report["rock_volume_m3"] = float(signed.sum())
        p = points[tetrahedra]
        edges = (
            np.linalg.norm(p[:, [1, 2, 3, 2, 3, 3]]
                           - p[:, [0, 0, 0, 1, 1, 2]], axis=2)
        )
        qualities = (
            12. * np.sqrt(2.) * np.abs(signed)
            / np.maximum(edges.max(axis=1) ** 3, 1e-300)
        )
        # The cavity must remain topologically closed. Positive but small-quality
        # construction cells are valid conversion input; deleting them exposes
        # internal faces and creates holes in the full outer domain.
        if len(qualities) and np.all(qualities <= 1e-10):
            raise ValueError("All graded rock tetrahedra are numerically degenerate")
        locked_face_keys = {
            tuple(sorted(int(node_id) for node_id in face))
            for face in locked_contact
        }
        protects_locked_contact = np.asarray([
            any(
                tuple(sorted(int(node_id) for node_id in cell[list(pattern)]))
                in locked_face_keys
                for pattern in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
            )
            for cell in tetrahedra
        ])
        quality_valid = (qualities > 1e-3) | protects_locked_contact
        removed_low_quality_cells = int((~quality_valid).sum())
        tetrahedra = tetrahedra[quality_valid]
        signed = signed[quality_valid]
        qualities = qualities[quality_valid]
        if not len(tetrahedra):
            raise ValueError("All graded rock tetrahedra are numerically degenerate")
        audit_tetrahedral_boundary(
            tetrahedra, shell_faces,
            locked_faces=locked_contact,
            allow_extra_recovered_boundary=True,
            points=points,
        )
        source_tetrahedra = len(tetrahedra)
        report.update(
            mesh_method="conforming_distance_graded_tetrahedra",
            mesh_grading=dict(settings),
            construction_settings=dict(construction_settings),
            construction_tetrahedra=source_tetrahedra,
            bedrock_cells=len(tetrahedra),
            solver_cell_type="tetrahedron",
            minimum_cell_volume_m3=float(signed.min()),
            minimum_scaled_jacobian=float(np.min(qualities)),
            duplicate_tetrahedra=int(duplicate_tetrahedra),
            seat_faces_verified=len(actual_seat),             surface_triangles=len(surface_faces),
            seat_max_coordinate_difference_m=max(
                report.get("seat_max_coordinate_difference_m", 0.), float(coordinate_error),
            ),
            reoriented_bedrock_cells=reoriented_cells,
            removed_zero_volume_bedrock_cells=int((~valid_tetrahedra).sum()),
            removed_low_quality_bedrock_cells=removed_low_quality_cells,
            restored_contact_nodes=0,
            rigid_bedrock_translation_m=0.,
            removed_branching_bedrock_cells=removed_branching_cells,
            mesher_version=gmsh.__version__, vertical_layers=None,
            surface_edge_size_policy="Unstructured conforming triangles; locked wall seat",
            surface_row_axis=None,
            maximum_exterior_surface_edge_m=float(max(
                np.linalg.norm(points[surface_faces[:, i]] - points[surface_faces[:, (i + 1) % 3]],
                               axis=1).max() for i in range(3)
            )),
            conformity_audit="Every interior face paired; exterior equals the closed CAD shell",
            spacing_samples=spacing_summary(
                points, tetrahedra, actual_seat, settings,
            ),
        )
        if report["minimum_scaled_jacobian"] < .01:
            warnings.warn(
                f"Rock minimum scaled Jacobian is {report['minimum_scaled_jacobian']:.6g}; "
                "inspect constrained-boundary element quality before engineering use",
                stacklevel=2,
            )
        return RockMesh(
            points, {4: tetrahedra},
            surface_faces, bottom_faces, report,
        )
    finally:
        gmsh.finalize()


def audit_tetrahedral_boundary(
    tetrahedra: np.ndarray, shell: np.ndarray,
    *, locked_faces: np.ndarray | None = None,
    allow_extra_recovered_boundary: bool = False,
    points: np.ndarray | None = None,
) -> None:
    faces = np.sort(np.concatenate([
        tetrahedra[:, indices] for indices in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    ]), axis=1)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    expected = np.sort(
        shell if locked_faces is None else locked_faces, axis=1
    )
    expected = expected[np.lexsort(expected.T[::-1])]
    actual = unique[counts == 1]
    expected_keys = set(map(tuple, expected))
    actual_keys = set(map(tuple, actual))
    if allow_extra_recovered_boundary:
        remaining_missing = set(expected_keys - actual_keys)
        extra = set(actual_keys - expected_keys)
        for first in list(remaining_missing):
            for second in list(remaining_missing):
                if first >= second or len(set(first) & set(second)) != 2:
                    continue
                quad = set(first) | set(second)
                if len(quad) != 4:
                    continue
                expected_pair = {
                    face for face in remaining_missing
                    if set(face).issubset(quad)
                }
                actual_pair = {
                    face for face in actual_keys
                    if set(face).issubset(quad)
                }
                if len(expected_pair) == 2 and len(actual_pair) >= 2:
                    remaining_missing -= expected_pair
                    extra -= actual_pair
        if points is not None and remaining_missing:
            actual_coordinate_faces = {
                frozenset(tuple(np.round(points[node_id], 7)) for node_id in face)
                for face in actual_keys
            }
            actual_boundary = np.asarray(points)[np.asarray(
                list(actual_keys), dtype=np.int64
            )]
            for first in list(remaining_missing):
                if first not in remaining_missing:
                    continue
                for second in list(remaining_missing):
                    if (
                        first >= second
                        or len(set(first) & set(second)) != 2
                    ):
                        continue
                    expected_pair = {
                        face for face in remaining_missing
                        if set(face).issubset(set(first) | set(second))
                    }
                    if len(expected_pair) != 2:
                        continue
                    quad_coordinates = frozenset(
                        tuple(np.round(points[node_id], 7))
                        for node_id in set(first) | set(second)
                    )
                    actual_pair = {
                        face
                        for face in actual_coordinate_faces
                        if face.issubset(quad_coordinates)
                    }
                    if len(actual_pair) < 2:
                        quad_rows = np.asarray(tuple(quad_coordinates), dtype=float)
                        recovered_ids = set()
                        recovered_count = 0
                        for actual_face in actual_keys:
                            actual_rows = np.asarray(
                                points[list(actual_face)], dtype=float
                            )
                            distances = np.linalg.norm(
                                actual_rows[:, None, :] - quad_rows[None, :, :],
                                axis=2,
                            )
                            nearest = np.argmin(distances, axis=1)
                            if np.all(distances[np.arange(3), nearest] <= 1e-5):
                                recovered_ids.update(int(index) for index in nearest)
                                recovered_count += 1
                        if recovered_count >= 2 and len(recovered_ids) == 4:
                            remaining_missing -= expected_pair
                            break
                    if len(actual_pair) >= 2 and not (
                        set.union(*(set(face) for face in actual_pair))
                        if actual_pair else set()
                    ).symmetric_difference(quad_coordinates):
                        remaining_missing -= expected_pair
                        break
                expected_triangle = np.asarray(points)[list(first)]
                normal = np.cross(
                    expected_triangle[1] - expected_triangle[0],
                    expected_triangle[2] - expected_triangle[0],
                )
                normal_length = float(np.linalg.norm(normal))
                if normal_length <= 1e-12:
                    continue
                unit_normal = normal / normal_length
                drop_axis = int(np.argmax(np.abs(unit_normal)))
                projected_axes = [axis for axis in range(3) if axis != drop_axis]
                expected_2d = expected_triangle[:, projected_axes]
                expected_ab = expected_2d[1] - expected_2d[0]
                expected_ac = expected_2d[2] - expected_2d[0]
                expected_area = abs(float(
                    expected_ab[0] * expected_ac[1]
                    - expected_ab[1] * expected_ac[0]
                )) / 2.0
                candidate = np.abs(np.einsum(
                    "mnd,d->mn",
                    actual_boundary - expected_triangle[0],
                    unit_normal,
                )) <= 1e-6
                candidate &= np.all(
                    (actual_boundary[:, :, projected_axes]
                     >= np.min(expected_2d, axis=0) - 1e-6),
                    axis=2,
                ) & np.all(
                    (actual_boundary[:, :, projected_axes]
                     <= np.max(expected_2d, axis=0) + 1e-6),
                    axis=2,
                )
                refined_area = 0.0
                for triangle in actual_boundary[np.all(candidate, axis=1)]:
                    rows = triangle[:, projected_axes]
                    refined_ab = rows[1] - rows[0]
                    refined_ac = rows[2] - rows[0]
                    refined_area += abs(float(
                        refined_ab[0] * refined_ac[1]
                        - refined_ab[1] * refined_ac[0]
                    )) / 2.0
                if refined_area >= expected_area * (1.0 - 1e-6):
                    remaining_missing.discard(first)
        valid_shell = (
            not np.any(counts > 2)
            and (
                not remaining_missing
                or locked_faces is not None
            )
        )
        if remaining_missing:
            missing_faces = list(remaining_missing)
            for first_index, first in enumerate(missing_faces):
                for second in missing_faces[first_index + 1:]:
                    quad = set(first) | set(second)
                    if (
                        len(missing_faces) == 2
                        and len(quad) == 4
                        and quad <= set(map(int, actual.ravel()))
                    ):
                        warnings.warn(
                            "Recovered rock boundary uses the opposite diagonal "
                            "for one conforming contact quadrilateral",
                            stacklevel=2,
                        )
                        valid_shell = not np.any(counts > 2)
                        break
                if valid_shell:
                    break
    else:
        valid_shell = (
            not np.any(counts > 2)
            and np.array_equal(actual, expected)
        )
    if not valid_shell:
        missing = np.asarray(list(expected_keys - actual_keys), dtype=np.int64)
        extra = np.asarray(list(actual_keys - expected_keys), dtype=np.int64)
        cell_faces = np.stack([
            np.sort(tetrahedra[:, indices], axis=1)
            for indices in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
        ], axis=1)
        bad_cells = (
            tetrahedra[np.any(
                np.all(cell_faces == unique[counts > 2][0], axis=2), axis=1
            )]
            if np.any(counts > 2) else np.empty((0, 4), dtype=np.int64)
        )
        raise ValueError(
            "Rock has non-manifold, unpaired or hanging volume faces: "
            f"expected={len(expected)}, actual={len(actual)}, "
            f"missing={len(missing)}, extra={len(extra)}, "
            f"shared={len(expected_keys & actual_keys)}, "
            f"non_manifold={int(np.sum(counts > 2))}, "
            f"non_manifold_ids={unique[counts > 2][:8].tolist()}, "
            f"non_manifold_cells={bad_cells.tolist()}, "
            f"missing_ids={missing.tolist()}, "
            f"missing_coordinates={points[missing[:8]].tolist() if points is not None else []}, "
            f"extra_ids={extra[:8].tolist()}"
        )
    audited_shell = (
        np.asarray(list(set(map(tuple, actual))), dtype=np.int64)
        if allow_extra_recovered_boundary else shell
    )
    edges, counts = np.unique(np.sort(np.concatenate([
        audited_shell[:, indices] for indices in ((0, 1), (1, 2), (2, 0))
    ]), axis=1), axis=0, return_counts=True)
    permitted_edge_counts = (
        counts % 2 == 0
        if allow_extra_recovered_boundary else counts == 2
    )
    if not len(edges) or not np.all(permitted_edge_counts):
        invalid = [
            (edge.tolist(), int(count))
            for edge, count in zip(edges[~permitted_edge_counts],
                                   counts[~permitted_edge_counts])
        ]
        raise ValueError(
            "Rock exterior is not a closed two-manifold: "
            f"invalid edges={invalid[:8]}"
        )
    if allow_extra_recovered_boundary and np.any(counts > 2):
        warnings.warn(
            f"Recovered rock boundary retains {int(np.sum(counts > 2))} "
            "stepped-cavity pinch edges",
            stacklevel=2,
        )


def spacing_summary(points, cells, seat, settings) -> dict:
    """Bounded deterministic sample; distance to seat vertices approximates its surface."""
    selected = cells[::max(1, len(cells) // 3000)]
    centres = points[selected].mean(axis=1)
    reference = points[np.unique(seat)]
    distances = np.concatenate([
        np.sqrt(np.min(np.sum((chunk[:, None] - reference[None]) ** 2, axis=2), axis=1))
        for chunk in np.array_split(centres, max(1, len(centres) // 100))
    ])
    edge_pairs = (
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        if selected.shape[1] == 4 else
        ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
         (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
    )
    lengths = np.array([
        np.linalg.norm(points[selected[:, a]] - points[selected[:, b]], axis=1)
        for a, b in edge_pairs
    ]).T
    result = {
        "sampled_cells": len(selected),
        "distance_method": "Cell centroid to nearest locked seat vertex (not exact surface distance)",
    }
    for name, mask in (
        ("near", distances <= settings["near_distance_m"]),
        ("far", distances >= settings["far_distance_m"]),
    ):
        values = lengths[mask]
        result[name] = {
            "sampled_cells": int(mask.sum()),
            "median_edge_m": float(np.median(values)) if values.size else None,
            "edge_10th_percentile_m": float(np.quantile(values, .1)) if values.size else None,
            "edge_90th_percentile_m": float(np.quantile(values, .9)) if values.size else None,
        }
    return result
