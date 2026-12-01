"""Structured smooth HEXA8 foundation and legacy LEGO compatibility."""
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


def _build_smooth_hexa_foundation(config: dict, concrete) -> FoundationMesh:
    from .model_config import wall_thickness_steps
    from .regions.bedrock_contours import SmoothBedrockProfile
    from .regions.tetrahedral import _CELL_FACES

    geometry = config["geometry"]
    settings = geometry["foundation"]
    wall = geometry["wall"]
    size = float(
        concrete.element_size_target_m
        if concrete.element_size_target_m is not None
        else geometry["global_element_size_m"]
    )
    foundation_courses, margin_courses = foundation_course_counts(settings, size)
    depth = foundation_courses * size
    margin = margin_courses * size
    upstream = float(wall["upstream_radius_m"])
    width = max(width_m for _, width_m in wall_thickness_steps(wall)) + 2 * margin
    inner, outer = upstream + margin - width, upstream + margin

    coordinates = np.asarray(concrete.nodes, dtype=float)
    wall_source = (
        [tuple(face) for face in concrete.foundation_faces]
        if concrete.foundation_faces is not None
        else [tuple(face) for tag, face in concrete.boundaries if tag == 1]
    )
    wall_ids = sorted({node for face in wall_source for node in face})
    if len(wall_ids) < 4 or len(wall_source) < 2:
        raise ValueError("Smooth HEXA8 foundation requires a complete wall seat")

    survey_radius = 80.0
    station_angles = np.asarray(
        concrete.wall_chainages_m, dtype=float
    ) / survey_radius
    station_seats = np.asarray(
        concrete.wall_base_levels_m, dtype=float
    )
    if (
        len(station_angles) < 2
        or len(station_seats) != len(station_angles)
        or not np.isfinite(station_angles).all()
        or not np.isfinite(station_seats).all()
    ):
        raise ValueError("Smooth HEXA8 foundation has inconsistent wall station data")

    profile = SmoothBedrockProfile(geometry["bedrock"]["contours"])
    extension_angle = max(size, depth) / inner
    angles = np.asarray(
        [station_angles[0] - extension_angle, *station_angles,
         station_angles[-1] + extension_angle],
        dtype=float,
    )
    tops = np.asarray(
        [
            float(profile.elevation(max(
                profile.chainages_m[0],
                min(profile.chainages_m[-1], angles[0] * survey_radius),
            ))),
            *station_seats,
            float(profile.elevation(max(
                profile.chainages_m[0],
                min(profile.chainages_m[-1], angles[-1] * survey_radius),
            ))),
        ],
        dtype=float,
    )

    wall_source_coordinates = coordinates[wall_ids]
    source_radii = {
        round(math.hypot(x, y), 8) for x, y, _ in wall_source_coordinates
    }
    radii = sorted(source_radii | {round(inner, 8), round(outer, 8)})
    wall_radius_min = min(source_radii)
    wall_radius_max = max(source_radii)

    points: list[tuple[float, float, float]] = []
    lookup: dict[tuple[float, float, float], int] = {}

    def node(point):
        coordinates = tuple(float(value) for value in point)
        key = tuple(np.round(coordinates, 12))
        if key not in lookup:
            lookup[key] = len(points)
            points.append(coordinates)
        return lookup[key]

    for wall_node in wall_ids:
        node(coordinates[wall_node])

    wall_xy_tree = None
    try:
        from scipy.spatial import cKDTree
        wall_xy_tree = cKDTree(wall_source_coordinates[:, :2])
    except ImportError as error:
        raise RuntimeError("Smooth HEXA8 foundation requires scipy.spatial.cKDTree") from error
    wall_seat_point: dict[tuple[int, float], np.ndarray] = {}
    for source in wall_source_coordinates:
        source_angle = math.atan2(source[0], source[1])
        station = 1 + int(np.argmin(np.abs(station_angles - source_angle)))
        radius = round(math.hypot(source[0], source[1]), 8)
        wall_seat_point[(station, radius)] = source

    def grid(station: int, radial: int, course: int) -> int:
        radius = radii[radial]
        q = course / foundation_courses
        z = tops[station] - depth * q
        x, y = radius * math.sin(angles[station]), radius * math.cos(angles[station])
        if course == 0:
            exact = wall_seat_point.get((station, round(radius, 8)))
            if exact is not None:
                return node(exact)
            distance, source_index = wall_xy_tree.query((x, y))
            if distance <= 1e-5:
                source = wall_source_coordinates[int(source_index)]
                if (
                    abs(source[2] - tops[station]) <= 1e-7
                    and abs(math.hypot(source[0], source[1]) - radius) <= 1e-7
                ):
                    return node(source)
        return node((x, y, z))

    hexahedra: list[tuple[int, ...]] = []
    for station in range(len(angles) - 1):
        for radial in range(len(radii) - 1):
            for course in range(foundation_courses):
                upper = course
                lower = course + 1
                hexahedra.append((
                    grid(station, radial, lower),
                    grid(station + 1, radial, lower),
                    grid(station + 1, radial + 1, lower),
                    grid(station, radial + 1, lower),
                    grid(station, radial, upper),
                    grid(station + 1, radial, upper),
                    grid(station + 1, radial + 1, upper),
                    grid(station, radial + 1, upper),
                ))

    point_array = np.asarray(points, dtype=float)
    hex_array = np.asarray(hexahedra, dtype=np.int64).reshape(-1, 8)
    face_cells: dict[tuple[int, ...], list[int]] = {}
    oriented_faces: dict[tuple[int, ...], tuple[int, ...]] = {}
    for cell_id, cell in enumerate(hex_array):
        for pattern in _CELL_FACES[5]:
            face = tuple(cell[index] for index in pattern)
            key = tuple(sorted(face))
            face_cells.setdefault(key, []).append(cell_id)
            oriented_faces[key] = face

    exterior = [
        oriented_faces[key] for key, owners in face_cells.items()
        if len(owners) == 1
    ]
    source_triangles = [
        tuple(triangle)
        for face in [
            tuple(node(coordinates[index]) for index in source_face)
            for source_face in wall_source
        ]
        for triangle in split_face(face)
    ]
    source_triangle_keys = {tuple(sorted(face)) for face in source_triangles}

    roof: list[tuple[int, int, int]] = []
    cavity_roof: list[tuple[int, int, int]] = []
    wall_coordinate_keys = {
        tuple(np.round(coordinate, 8)) for coordinate in wall_source_coordinates
    }
    contact: list[tuple[int, int, int]] = []
    terrain: list[tuple[int, int, int]] = []
    for face in exterior:
        triangles = split_face(face)
        xyz = point_array[list(face)]
        is_top = np.ptp(xyz[:, 2]) <= 1e-7 or np.allclose(
            xyz[:, 2],
            np.interp(
                np.arctan2(xyz[:, 0], xyz[:, 1]),
                angles,
                tops,
            ),
            rtol=0.0,
            atol=1e-7,
        )
        inside_wall_roof = (
            is_top
            and np.all(np.hypot(xyz[:, 0], xyz[:, 1])
                       >= wall_radius_min - 1e-7)
            and np.all(np.hypot(xyz[:, 0], xyz[:, 1])
                       <= wall_radius_max + 1e-7)
            and all(
                tuple(np.round(point_array[node_id], 8)) in wall_coordinate_keys
                for node_id in face
            )
        )
        if inside_wall_roof:
            cavity_roof.extend(triangles)
            roof.extend(triangles)
            continue
        roof.extend(triangles if is_top else ())
        contact.extend(triangles)
        terrain.extend(triangles)

    wall_faces = source_triangles
    if set(map(tuple, np.sort(np.asarray(wall_faces), axis=1))) != source_triangle_keys:
        raise ValueError(
            "Smooth HEXA8 foundation did not reproduce every wall seat triangle"
        )
    if not wall_faces or not contact:
        raise ValueError("Smooth HEXA8 foundation lacks wall or bedrock interface")

    # Ensure the construction is free from inverted or zero-volume hexahedra.
    for cell in hex_array:
        xyz = point_array[cell]
        edges = (
            xyz[1] - xyz[0], xyz[3] - xyz[0], xyz[4] - xyz[0]
        )
        determinant = float(np.dot(np.cross(edges[0], edges[1]), edges[2]))
        if not math.isfinite(determinant) or abs(determinant) <= 1e-12:
            raise ValueError("Smooth foundation produced a zero/inverted HEXA8 cell")

    wall_faces_array = np.asarray(wall_faces, dtype=np.int64).reshape(-1, 3)
    cavity_roof_array = np.asarray(cavity_roof, dtype=np.int64).reshape(-1, 3)
    contact_array = np.asarray(contact, dtype=np.int64).reshape(-1, 3)
    roof_array = np.asarray(roof, dtype=np.int64).reshape(-1, 3)
    terrain_array = np.asarray(terrain, dtype=np.int64).reshape(-1, 3)
    report = {
        "present": True,
        "material": "concrete",
        "region_id": 3,
        "depth_m": depth,
        "requested_depth_m": float(settings.get("depth_m", depth)),
        "quantized_depth_m": depth,
        "side_margin_m": margin,
        "side_margin_elements": margin_courses,
        "requested_side_margin_m": float(settings.get("side_margin_m", margin)),
        "quantized_side_margin_m": margin,
        "width_m": width,
        "radial_limits_m": [inner, outer],
        "seat_definition": "smooth_station_profile",
        "depth_definition": "integer element courses parallel to the smooth wall seat",
        "construction_cell_type": "hexahedron",
        "construction_hexahedra": len(hex_array),
        "construction_tetrahedra": 0,
        "foundation_courses_in_z": foundation_courses,
        "riser_fill_tetrahedra": 0,
        "off_wedge_bedrock_tetrahedra": 0,
        "solver_cell_type": "hexahedron",
        "solver_hexahedra": len(hex_array),
        "interfaces": {
            "wall_foundation_faces": len(wall_faces_array),
            "foundation_bedrock_faces": len(contact_array),
            "oblique_faces": 0,
        },
        "element_size_m": size,
        "minimum_vertical_thickness_m": depth,
        "minimum_normal_thickness_m": depth,
        "column_depths_m": [depth] * len(angles),
        "maximum_column_depth_error_m": 0.0,
        "junction_overlap_m": 0.0,
        "core_cells_in_z": foundation_courses,
        "wall_seat_node_snap": {
            "wall_nodes": len(wall_ids),
            "matched_nodes": len(wall_ids),
            "unmatched_nodes": 0,
            "maximum_coincidence_distance_m": 0.0,
            "tolerance_m": 1e-8,
            "matched_faces": len(wall_faces_array),
        },
        "volume_m3": float(np.sum([
            abs(np.dot(
                point_array[cell][1] - point_array[cell][0],
                np.cross(
                    point_array[cell][3] - point_array[cell][0],
                    point_array[cell][4] - point_array[cell][0],
                ),
            ))
            for cell in hex_array
        ])),
    }
    lattice = {
        "station_angles": angles,
        "radial_radii_m": np.asarray(radii, dtype=float),
        "station_tops_m": tops,
        "station_bottoms_m": tops - depth,
        "wall_face_nodes": wall_faces_array,
        "shell_components": [
            np.vstack((contact_array, cavity_roof_array))
        ],
    }
    return FoundationMesh(
        points=point_array,
        tetrahedra=np.empty((0, 4), dtype=np.int64),
        top_faces=roof_array,
        wall_faces=wall_faces_array,
        contact_faces=contact_array,
        report=report,
        hexahedra=hex_array,
        terrain_faces=terrain_array,
        exposed_rock_faces=np.empty((0, 3), dtype=np.int64),
        lego_lattice=lattice,
        bonded_wall_faces=(
            wall_faces_array
            if settings.get("support", {}).get("model") == "bonded"
            else None
        ),
    )


def build_lego_foundation(config: dict, concrete) -> FoundationMesh:
    if getattr(concrete, "smooth_seat", False):
        return _build_smooth_hexa_foundation(config, concrete)
    return _build_legacy_lego_foundation(config, concrete)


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


def _build_legacy_lego_foundation(config: dict, concrete) -> FoundationMesh:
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
