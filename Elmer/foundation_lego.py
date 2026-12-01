"""LEGO-column foundation and near-seat shell contract."""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from .foundation_trench import FoundationMesh
from .graded_bedrock import audit_tetrahedral_boundary
from .regions.model_groups import FOUNDATION_REGION_ID
from .regions.tetrahedral import _CELL_FACES, split_cell, split_face

_HEX_TETRAHEDRA = (
    (0, 1, 2, 6), (0, 2, 3, 6), (0, 4, 5, 6),
    (0, 5, 1, 6), (0, 3, 7, 6), (0, 7, 4, 6),
)


def foundation_course_counts(settings: dict, size: float) -> tuple[int, int]:
    """Resolve count controls, retaining metre-based job compatibility."""
    if not math.isfinite(size) or size <= 0:
        raise ValueError("Wall element size must be finite and positive")
    legacy_requested_depth = float(settings.get("depth_m", 0.))
    legacy_requested_margin = float(settings.get("side_margin_m", 0.))
    foundation_courses = int(settings.get(
        "depth_elements",
        max(1, math.floor(legacy_requested_depth / size + 1e-12)),
    ))
    margin_courses = int(settings.get(
        "side_margin_elements",
        max(0, round(legacy_requested_margin / size)),
    ))
    return foundation_courses, margin_courses


def build_lego_foundation(config: dict, concrete) -> FoundationMesh:
    from .model_config import wall_thickness_steps

    geometry = config["geometry"]
    settings, wall = geometry["foundation"], geometry["wall"]
    legacy_requested_depth = float(settings.get("depth_m", 0.))
    legacy_requested_margin = float(settings.get("side_margin_m", 0.))
    size = float(
        concrete.element_size_target_m
        if concrete.element_size_target_m is not None
        else geometry.get("_wall_lattice_size_m", geometry["global_element_size_m"])
    )
    foundation_courses, margin_courses = foundation_course_counts(settings, size)
    depth = foundation_courses * size
    margin = margin_courses * size
    requested_depth = (
        depth if "depth_elements" in settings else legacy_requested_depth
    )
    requested_margin = (
        margin if "side_margin_elements" in settings else legacy_requested_margin
    )
    upstream = float(wall["upstream_radius_m"])
    width = max(value for _, value in wall_thickness_steps(wall)) + 2 * margin
    inner, outer = upstream + margin - width, upstream + margin
    coordinates = np.asarray(concrete.nodes, dtype=float)
    wall_source = (
        [tuple(face) for face in concrete.foundation_faces]
        if concrete.foundation_faces is not None
        else [tuple(face) for tag, face in concrete.boundaries if tag == 1]
    )
    wall_ids = sorted({node for face in wall_source for node in face})
    wall_source_coordinates = np.asarray(
        coordinates[wall_ids], dtype=float
    )
    wall_coordinate_keys = {
        tuple(np.round(coordinates[node_id], 6)) for node_id in wall_ids
    }
    if len(wall_ids) < 4 or len(wall_source) < 2:
        raise ValueError("LEGO foundation requires a complete wall seat")

    points: list[tuple[float, float, float]] = []
    lookup: dict[tuple[float, float, float], int] = {}

    def node(point):
        key = tuple(np.round(point, 6))
        if key not in lookup:
            lookup[key] = len(points)
            points.append(tuple(key))
        return lookup[key]

    for wall_node in wall_ids:
        node(coordinates[wall_node])

    source_faces = [tuple(node(coordinates[n]) for n in face) for face in wall_source]
    source_triangles = [
        tuple(triangle)
        for face in source_faces
        for triangle in split_face(face)
    ]
    source_triangle_keys = {tuple(sorted(face)) for face in source_triangles}
    source_polygons: dict[tuple[float, float, float], list[np.ndarray]] = {}
    source_vertical_polygons: dict[float, list[np.ndarray]] = {}
    for face in source_faces:
        polygon = np.asarray(points)[list(face), :]
        angles = sorted({
            round(math.atan2(x, y), 10)
            for x, y, _ in polygon
        })
        if np.ptp(polygon[:, 2]) > 1e-7:
            if len(angles) == 1:
                source_vertical_polygons.setdefault(angles[0], []).append(polygon)
            continue
        if len(angles) != 2:
            continue
        key = (angles[0], angles[1], round(float(polygon[0, 2]), 8))
        source_polygons.setdefault(key, []).append(polygon)

    def on_source_surface(triangle: tuple[int, int, int]) -> bool:
        candidate = point_array[list(triangle), :]
        angles = sorted({
            round(math.atan2(x, y), 10)
            for x, y, _ in candidate
        })
        if np.ptp(candidate[:, 2]) <= 1e-7 and len(angles) == 2:
            key = (angles[0], angles[1], round(float(candidate[0, 2]), 8))
            polygons = source_polygons.get(key, ())
        elif len(angles) == 1:
            polygons = source_vertical_polygons.get(angles[0], ())
            radii = np.hypot(candidate[:, 0], candidate[:, 1])
            for polygon in polygons:
                polygon_radii = np.hypot(polygon[:, 0], polygon[:, 1])
                if (
                    radii.min() >= polygon_radii.min() - 1e-8
                    and radii.max() <= polygon_radii.max() + 1e-8
                    and candidate[:, 2].min() >= polygon[:, 2].min() - 1e-8
                    and candidate[:, 2].max() <= polygon[:, 2].max() + 1e-8
                ):
                    return True
        else:
            return False
        for polygon in polygons:
            p0, p1, p2 = polygon[:3]
            normal = np.cross(p1 - p0, p2 - p0)
            magnitude = np.linalg.norm(normal)
            if magnitude <= 1e-14:
                continue
            normal /= magnitude
            if np.max(np.abs((candidate - p0) @ normal)) > 1e-7:
                continue
            drop = int(np.argmax(np.abs(normal)))
            axes = [axis for axis in range(3) if axis != drop]
            polygon_2d = polygon[:, axes]
            points_2d = candidate[:, axes]
            inside = True
            for point in points_2d:
                crossings = 0
                for a, b in zip(polygon_2d, np.roll(polygon_2d, -1, axis=0)):
                    if (a[1] > point[1]) == (b[1] > point[1]):
                        continue
                    x = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                    if x >= point[0] - 1e-9:
                        crossings += 1
                if crossings % 2 == 0 and min(
                    np.linalg.norm(point - vertex) for vertex in polygon_2d
                ) > 1e-9:
                    inside = False
                    break
            if inside:
                return True
        return False

    seat_by_interval: dict[tuple[float, float], float] = {}
    for face in source_faces:
        xyz = np.asarray(points)[list(face)]
        if np.ptp(xyz[:, 2]) > 1e-7:
            continue
        angles = sorted({round(math.atan2(x, y), 10) for x, y, _ in xyz})
        if len(angles) != 2:
            continue
        key = tuple(angles)
        elevation = float(xyz[0, 2])
        previous = seat_by_interval.setdefault(key, elevation)
        if not math.isclose(previous, elevation, abs_tol=1e-7):
            raise ValueError("One LEGO wall interval has inconsistent bottom courses")
    if not seat_by_interval:
        horizontal_seats = np.asarray(concrete.foundation_faces, dtype=np.int64)
        if not len(horizontal_seats):
            raise ValueError("Wall seat has no foundation interface faces")

    station_angles = [
        round(chainage_m / 80., 10)
        for chainage_m in concrete.wall_chainages_m
    ]
    extension = max(size, depth) / inner
    angles = [station_angles[0] - extension, *station_angles,
              station_angles[-1] + extension]
    station_base_levels = list(getattr(concrete, "wall_base_levels_m", ()))
    if len(station_base_levels) == len(station_angles):
        source_interval_tops = [
            float(max(left, right))
            for left, right in zip(
                station_base_levels, station_base_levels[1:]
            )
        ]
        interval_tops = [
            float(station_base_levels[0]),
            *source_interval_tops,
            float(station_base_levels[-1]),
        ]
    else:
        interval_tops = [
            float(seat_by_interval[tuple((left, right))])
            if tuple((left, right)) in seat_by_interval
            else float(seat_by_interval[min(
                seat_by_interval,
                key=lambda pair: min(
                    abs(pair[0] - left) + abs(pair[1] - right),
                    abs(pair[0] - right) + abs(pair[1] - left),
                ),
            )])
            for left, right in zip(angles, angles[1:])
        ]

    source_radii = {round(math.hypot(x, y), 8) for x, y, _ in coordinates[wall_ids]}
    radii = sorted(source_radii | {round(inner, 8), round(outer, 8)})
    radii = list(map(float, radii))

    from scipy.spatial import cKDTree
    wall_xy_tree = cKDTree(wall_source_coordinates[:, :2])

    def grid(angle, radius, elevation):
        x, y = radius * math.sin(angle), radius * math.cos(angle)
        distance, source_index = wall_xy_tree.query((x, y))
        if distance <= 1e-6:
            source_point = wall_source_coordinates[int(source_index)]
            return node((source_point[0], source_point[1], elevation))
        return node((x, y, elevation))

    interval_bottoms = [top - depth for top in interval_tops]
    hexes: list[tuple[int, ...]] = []
    for column, top in enumerate(interval_tops):
        for radial in range(len(radii) - 1):
            for course in range(foundation_courses):
                lower_z = top - depth + course * size
                upper_z = lower_z + size
                hexes.append((
                    grid(angles[column], radii[radial], lower_z),
                    grid(angles[column + 1], radii[radial], lower_z),
                    grid(angles[column + 1], radii[radial + 1], lower_z),
                    grid(angles[column], radii[radial + 1], lower_z),
                    grid(angles[column], radii[radial], upper_z),
                    grid(angles[column + 1], radii[radial], upper_z),
                    grid(angles[column + 1], radii[radial + 1], upper_z),
                    grid(angles[column], radii[radial + 1], upper_z),
                ))

    overlap_hexes: list[tuple[int, ...]] = []
    for boundary, (left_top, right_top) in enumerate(
        zip(interval_tops, interval_tops[1:]), start=1
    ):
        high = max(left_top, right_top)
        low = min(left_top, right_top)
        if math.isclose(left_top, right_top, abs_tol=1e-9):
            continue
        overlap_column = boundary - 1 if left_top < right_top else boundary
        if overlap_column >= len(interval_tops):
            raise ValueError("LEGO riser overlap extends beyond the wall end")
        fill_courses = max(1, math.ceil((high - low) / size - 1e-12))
        if high - low > fill_courses * size + 1e-7:
            raise ValueError(
                "LEGO riser fill could not be quantized to wall courses: "
                f"rise={high - low}, element_size={size}"
            )
        for radial in range(len(radii) - 1):
            for course in range(fill_courses):
                lower_z = low + course * size
                upper_z = min(lower_z + size, high)
                if upper_z - lower_z <= 1e-9:
                    continue
                overlap_hexes.append((
                    grid(angles[overlap_column], radii[radial], lower_z),
                    grid(angles[overlap_column + 1], radii[radial], lower_z),
                    grid(angles[overlap_column + 1], radii[radial + 1], lower_z),
                    grid(angles[overlap_column], radii[radial + 1], lower_z),
                    grid(angles[overlap_column], radii[radial], upper_z),
                    grid(angles[overlap_column + 1], radii[radial], upper_z),
                    grid(angles[overlap_column + 1], radii[radial + 1], upper_z),
                    grid(angles[overlap_column], radii[radial + 1], upper_z),
                ))

    hexes.extend(overlap_hexes)
    point_array = np.asarray(points, dtype=float)
    tetrahedra = np.asarray([
        tetrahedron
        for cell in hexes
        for tetrahedron in split_cell(point_array.tolist(), 5, tuple(cell))
    ], dtype=np.int64).reshape(-1, 4)
    owner_count: Counter[tuple[int, ...]] = Counter()
    oriented: dict[tuple[int, ...], tuple[int, ...]] = {}
    cell_faces: list[list[tuple[int, ...]]] = []
    mixed_cells = [(4, tuple(cell)) for cell in tetrahedra]
    for element_type, cell in mixed_cells:
        faces = []
        cell_center = point_array[list(cell)].mean(axis=0)
        for pattern in _CELL_FACES[element_type]:
            face = tuple(cell[index] for index in pattern)
            for triangle in split_face(face):
                triangle = tuple(map(int, triangle))
                p = point_array[list(triangle)]
                normal = np.cross(p[1] - p[0], p[2] - p[0])
                if np.dot(normal, p.mean(axis=0) - cell_center) < 0:
                    triangle = (triangle[0], triangle[2], triangle[1])
                key = tuple(sorted(triangle))
                owner_count[key] += 1
                oriented[key] = triangle
                faces.append(triangle)
        cell_faces.append(faces)

    parent = list(range(len(mixed_cells)))

    def component_root(cell_id: int) -> int:
        while parent[cell_id] != cell_id:
            parent[cell_id] = parent[parent[cell_id]]
            cell_id = parent[cell_id]
        return cell_id

    face_cells: dict[tuple[int, ...], list[int]] = {}
    for cell_id, faces in enumerate(cell_faces):
        for face in faces:
            face_cells.setdefault(tuple(sorted(face)), []).append(cell_id)
    for owners in face_cells.values():
        if len(owners) != 2:
            continue
        first, second = map(component_root, owners)
        if first != second:
            parent[max(first, second)] = min(first, second)
    groups: dict[int, list[int]] = {}
    for cell_id in range(len(mixed_cells)):
        groups.setdefault(component_root(cell_id), []).append(cell_id)
    shell_components = []
    for cells_in_group in groups.values():
        component_cells = set(cells_in_group)
        triangles = []
        for key, count in owner_count.items():
            owners = face_cells[key]
            if count != 1 or owners[0] not in component_cells:
                continue
            triangles.extend(split_face(oriented[key]))
        shell_components.append(triangles)
    roof, wall_roof, contact, terrain_risers, top_wall_faces = [], [], [], [], []
    for key, count in owner_count.items():
        if count != 1:
            continue
        face = oriented[key]
        triangles = split_face(face)
        matches = all(
            tuple(sorted(triangle)) in source_triangle_keys
            or on_source_surface(tuple(triangle))
            for triangle in triangles
        )
        if matches and all(
            tuple(np.round(point_array[node_id], 6)) in wall_coordinate_keys
            for triangle in triangles for node_id in triangle
        ):
            roof.extend(triangles)
            wall_roof.extend(triangles)
            continue
        face_points = point_array[list(face)]
        face_z = face_points[:, 2]
        face_angles = {round(math.atan2(x, y), 10) for x, y, _ in face_points}
        is_internal_riser = (
            len(face_angles) == 1
            and next(iter(face_angles)) in set(station_angles[1:-1])
            and np.ptp(face_z) > 1e-7
            and np.ptp(np.hypot(face_points[:, 0], face_points[:, 1])) > 1e-7
        )
        is_top_surface = (
            np.ptp(face_z) <= 1e-7
            and any(
                math.isclose(float(face_z[0]), top, abs_tol=1e-7)
                for top in interval_tops
            )
        )
        station_pair = None
        if is_internal_riser:
            station = round(math.atan2(
                face_points[:, 0].mean(), face_points[:, 1].mean()
            ), 10)
            station_index = next(
                (index for index, angle_value in enumerate(angles)
                 if math.isclose(
                     station, angle_value, abs_tol=1e-9
                 )),
                None,
            )
            if station_index is not None and 0 < station_index < len(interval_tops):
                station_pair = (
                    sorted(interval_tops[station_index - 1:station_index + 1]),
                    sorted(interval_bottoms[station_index - 1:station_index + 1]),
                )
        face_levels = sorted((float(face_z.min()), float(face_z.max())))
        is_top_riser = (
            is_internal_riser
            and station_pair is not None
            and not (
                face_levels[0] >= station_pair[1][0] - 1e-7
                and face_levels[1] <= station_pair[1][1] + 1e-7
            )
        )
        if is_top_surface or is_top_riser:
            roof.extend(triangles)
            if is_top_riser:
                terrain_risers.extend(triangles)
        else:
            contact.extend(triangles)
    foundation_nodes = {
        int(node_id) for _, cell in mixed_cells for node_id in cell
    }
    exterior_face_keys = {
        key for key, count in owner_count.items() if count == 1
    }
    wall_faces = list(wall_roof)
    wall_faces = [
        face for face in wall_faces
        if np.linalg.norm(np.cross(
            point_array[face[1]] - point_array[face[0]],
            point_array[face[2]] - point_array[face[0]],
        )) > 1e-12
    ]
    if not wall_faces:
        roof_candidates = [
            np.linalg.norm(
                point_array[list(triangle), None, :]
                - wall_source_coordinates[None, :, :],
                axis=2,
            ).min(axis=1).max()
            for triangle in roof
        ]
        nearest_roof = int(np.argmin(roof_candidates)) if roof_candidates else -1
        roof_distance = (
            float(roof_candidates[nearest_roof]) if roof_candidates else float("inf")
        )
        roof_example = (
            point_array[list(roof[nearest_roof])].tolist()
            if nearest_roof >= 0 else []
        )
        wall_faces = [
            triangle for triangle in source_triangles
            if all(int(node_id) in foundation_nodes for node_id in triangle)
        ]
        if not wall_faces:
            raise ValueError(
                "LEGO foundation has no exact wall-seat triangles; "
                f"roof_faces={len(roof)}, source_faces={len(source_triangles)}, "
                f"minimum_roof_distance_m={roof_distance}, "
                f"roof_example={roof_example}, "
                f"owned_source_nodes={sum(int(node_id) in foundation_nodes for node_id in wall_ids)}"
            )
    wall_faces = [
        tuple(map(int, face))
        for face in np.unique(
            np.sort(np.asarray(wall_faces, dtype=np.int64), axis=1),
            axis=0,
        )
    ]
    if not wall_faces:
        raise ValueError("LEGO foundation has no exact wall-seat subtriangles")
    if not contact:
        raise ValueError("LEGO foundation has no bedrock contact")
    contact = [
        face for face in contact
        if np.linalg.norm(np.cross(
            point_array[face[1]] - point_array[face[0]],
            point_array[face[2]] - point_array[face[0]],
        )) > 1e-12
    ]
    contact = [
        tuple(map(int, face))
        for face in np.unique(
            np.sort(np.asarray(contact, dtype=np.int64), axis=1),
            axis=0,
        )
    ]
    roof = [
        tuple(map(int, face))
        for face in np.unique(
            np.sort(np.asarray(roof, dtype=np.int64), axis=1),
            axis=0,
        )
    ]
    terrain_risers = [
        tuple(map(int, face))
        for face in np.unique(
            np.sort(np.asarray(terrain_risers, dtype=np.int64), axis=1),
            axis=0,
        )
    ] if terrain_risers else []

    hexahedra = np.empty((0, 8), dtype=np.int64)
    volume = 0.
    if len(tetrahedra):
        xyz = point_array[tetrahedra]
        volume += float(np.abs(np.linalg.det(
            xyz[:, 1:] - xyz[:, :1]
        )).sum() / 6.)

    snap = np.asarray([
        np.linalg.norm(point_array[node(coordinates[n])] - coordinates[n])
        for n in wall_ids
    ])
    upper_angles = []
    p = point_array[np.asarray(wall_faces, dtype=np.int64)]
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("LEGO wall/foundation interface has a degenerate face")
    horizontal_normal = np.abs(normals[:, 2]) / lengths
    upper_angles.extend(np.degrees(np.arccos(
        horizontal_normal[
            (horizontal_normal > 1e-7)
            & (horizontal_normal < 1. - 1e-7)
        ]
    )).tolist())
    lower_angles = []
    for face in contact:
        p = point_array[np.asarray(face, dtype=np.int64)]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        magnitude = np.linalg.norm(normal)
        if magnitude <= 1e-12:
            raise ValueError("LEGO foundation/bedrock interface has a degenerate face")
        horizontal_normal = abs(float(normal[2])) / magnitude
        if 1e-7 < horizontal_normal < 1. - 1e-7:
            lower_angles.append(float(np.degrees(np.arccos(
                horizontal_normal
            ))))
    report = {
        "present": True,
        "material": "concrete",
        "region_id": 3,
        "depth_m": depth,
        "requested_depth_m": requested_depth,
        "quantized_depth_m": depth,
        "side_margin_m": margin,
        "side_margin_elements": margin_courses,
        "requested_side_margin_m": requested_margin,
        "quantized_side_margin_m": margin,
        "width_m": width,
        "radial_limits_m": [inner, outer],
        "seat_definition": "lego_interval_course",
        "depth_definition": "integer wall-element courses below the stepped wall seat",
        "construction_cell_type": "tetrahedron",
        "construction_hexahedra": 0,
        "construction_tetrahedra": len(tetrahedra),
        "foundation_courses_in_z": foundation_courses,
        "riser_fill_tetrahedra": len(overlap_hexes) * 6,
        "off_wedge_bedrock_tetrahedra": 0,
        "solver_cell_type": "tetrahedron",
        "solver_hexahedra": 0,
        "interfaces": {
            "wall_foundation_faces": len(wall_faces),
            "foundation_bedrock_faces": len(contact),
            "oblique_faces": len(upper_angles) + len(lower_angles),
        },
        "orthogonal_interfaces": {
            "wall_foundation_faces": len(wall_faces),
            "foundation_bedrock_faces": len(contact),
            "oblique_faces": len(upper_angles) + len(lower_angles),
        },
        "element_size_m": size,
        "minimum_vertical_thickness_m": depth,
        "minimum_normal_thickness_m": depth,
        "column_depths_m": [
            float(top - bottom)
            for top, bottom in zip(interval_tops, interval_bottoms)
        ],
        "maximum_column_depth_error_m": max(
            abs((top - bottom) - depth)
            for top, bottom in zip(interval_tops, interval_bottoms)
        ),
        "junction_overlap_m": 0.0,
        "core_cells_in_z": foundation_courses,
        "lower_wedge_tetrahedra": 0,
        "lower_wedge_slope_angles_deg": [],
        "upper_wedge_slope_angles_deg": [],
        "chamfer_count": 0,
        "volume_m3": volume,
        "open_excavation_volume_m3": 0.0,
        "wall_seat_node_snap": {
            "wall_nodes": len(wall_ids),
            "matched_nodes": int((snap <= 1e-6).sum()),
            "unmatched_nodes": int((snap > 1e-6).sum()),
            "maximum_coincidence_distance_m": float(snap.max()),
            "tolerance_m": 1e-6,
            "matched_faces": len(wall_faces),
        },
    }
    lego_lattice = {
        "station_angles": np.unique(np.arctan2(
            point_array[np.unique(np.asarray(contact, dtype=np.int64))][:, 0],
            point_array[np.unique(np.asarray(contact, dtype=np.int64))][:, 1],
        )),
        "radial_radii_m": np.unique(np.hypot(
            point_array[np.unique(np.asarray(contact, dtype=np.int64))][:, 0],
            point_array[np.unique(np.asarray(contact, dtype=np.int64))][:, 1],
        )),
        "interval_tops_m": np.asarray(interval_tops, dtype=float),
        "interval_bottoms_m": np.asarray(interval_bottoms, dtype=float),
        "contact_levels_m": np.unique(np.asarray(
            points, dtype=float
        )[np.unique(np.asarray(contact, dtype=np.int64)), 2]),
        "wall_face_nodes": np.asarray(
            source_triangles, dtype=np.int64
        ),
        "shell_components": [
            np.asarray(component, dtype=np.int64)
            for component in shell_components
        ],
    }
    return FoundationMesh(
        point_array, tetrahedra, np.asarray(roof, dtype=np.int64),
        np.asarray(wall_faces, dtype=np.int64),
        np.asarray(contact, dtype=np.int64), report,
        np.empty((0, 8), dtype=np.int64),
        np.asarray(roof, dtype=np.int64),
        np.asarray(terrain_risers, dtype=np.int64),
        lego_lattice,
        np.asarray(top_wall_faces, dtype=np.int64).reshape(-1, 3),
        np.full(len(tetrahedra), FOUNDATION_REGION_ID, dtype=np.int64),
    )
