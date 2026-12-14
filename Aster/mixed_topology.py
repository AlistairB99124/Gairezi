"""Aster-owned topology helpers for the native mixed concrete mesh.

This module deliberately has no FEniCSx dependency. Production wall,
foundation, and bedrock volumes are native HEXA8; wall crack interfaces are
QUAD4 faces. Legacy TETRA4 fixtures remain readable.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

WALL = 1
BEDROCK = 2
FOUNDATION = 3

HEX_FACES = (
    (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
    (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
)
TET_FACES = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))


@dataclass(frozen=True)
class NativeSplit:
    coordinates_m: np.ndarray
    parent_node_ids: np.ndarray
    source_faces: np.ndarray
    adjacent_cells: np.ndarray
    tied_source_faces: np.ndarray

    @property
    def faces(self):
        return self


@dataclass(frozen=True)
class MixedNativeSplit:
    coordinates_m: np.ndarray
    parent_node_ids: np.ndarray
    quad_faces: np.ndarray
    quad_owners: np.ndarray
    tri_faces: np.ndarray
    tri_owners: np.ndarray

    @property
    def candidate_count(self) -> int:
        return len(self.quad_faces) + len(self.tri_faces)


def has_native_wall(arrays: dict) -> bool:
    return "hexa8_wall" in arrays and len(arrays["hexa8_wall"]) > 0


def wall_faces(cells: np.ndarray) -> np.ndarray:
    rows = np.asarray(cells, dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] != 8:
        raise ValueError("Native wall topology requires HEXA8 cells")
    return rows[:, HEX_FACES].reshape(-1, 4)


def interior_wall_faces(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique interior QUAD4 faces and their two wall-cell owners."""
    faces = wall_faces(cells)
    keys = np.sort(faces, axis=1)
    owners = np.repeat(np.arange(len(cells), dtype=np.int64), len(HEX_FACES))
    unique, first, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True, return_index=True)
    interior = counts == 2
    order = np.argsort(inverse, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    pairs = np.stack((owners[order][starts[interior]], owners[order][starts[interior] + 1]), axis=1)
    return faces[first[interior]], pairs


def crackable_cell_inventory(arrays: dict) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    cells = []
    bodies = []
    kinds = []
    if len(arrays.get("hexa8_wall", ())):
        rows = np.asarray(arrays["hexa8_wall"], dtype=np.int64)
        cells.append(rows)
        bodies.append(np.full(len(rows), WALL, dtype=np.int64))
        kinds.append(np.full(len(rows), 8, dtype=np.int64))
    if len(arrays.get("tetra4_wall", ())):
        rows = np.asarray(arrays["tetra4_wall"], dtype=np.int64)
        cells.append(rows)
        bodies.append(np.full(len(rows), WALL, dtype=np.int64))
        kinds.append(np.full(len(rows), 4, dtype=np.int64))
    if len(arrays.get("hexa8_crest", ())):
        rows = np.asarray(arrays["hexa8_crest"], dtype=np.int64)
        cells.append(rows)
        bodies.append(np.full(len(rows), WALL, dtype=np.int64))
        kinds.append(np.full(len(rows), 8, dtype=np.int64))
    if len(arrays.get("tetra4_crest", ())):
        rows = np.asarray(arrays["tetra4_crest"], dtype=np.int64)
        cells.append(rows)
        bodies.append(np.full(len(rows), WALL, dtype=np.int64))
        kinds.append(np.full(len(rows), 4, dtype=np.int64))
    if bool(arrays.get("wall_region_include_foundation", False)):
        if len(arrays.get("hexa8_foundation", ())):
            rows = np.asarray(arrays["hexa8_foundation"], dtype=np.int64)
            cells.append(rows)
            bodies.append(np.full(len(rows), FOUNDATION, dtype=np.int64))
            kinds.append(np.full(len(rows), 8, dtype=np.int64))
        if len(arrays.get("tetra4_foundation", ())):
            rows = np.asarray(arrays["tetra4_foundation"], dtype=np.int64)
            cells.append(rows)
            bodies.append(np.full(len(rows), FOUNDATION, dtype=np.int64))
            kinds.append(np.full(len(rows), 4, dtype=np.int64))
    if not cells:
        raise ValueError("Mixed wall topology requires crackable wall cells")
    body_ids = np.concatenate(bodies)
    widths = np.concatenate(kinds)
    return cells, body_ids, widths


def mixed_interior_faces(arrays: dict) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Return QUAD4 and TRI3 faces plus two concrete-cell owners."""
    blocks, bodies, widths = crackable_cell_inventory(arrays)
    del bodies
    quad_records: dict[tuple[int, ...], list[tuple[np.ndarray, int]]] = {}
    tri_records: dict[tuple[int, ...], list[tuple[np.ndarray, int, tuple[int, ...] | None]]] = {}
    offset = 0
    for rows in blocks:
        # The inferred iteration above only supplies widths as a compact
        # helper; ownership below derives the actual row width.
        if rows.shape[1] == 8:
            for local, row in enumerate(rows):
                for pattern in HEX_FACES:
                    face = np.asarray(row[list(pattern)], dtype=np.int64)
                    quad_key = tuple(sorted(face.tolist()))
                    quad_records.setdefault(quad_key, []).append((face, offset + local))
                    start = int(np.argmin(face))
                    for indices in (
                        (start, (start + 1) % 4, (start + 2) % 4),
                        (start, (start + 2) % 4, (start + 3) % 4),
                    ):
                        triangle = face[list(indices)]
                        tri_records.setdefault(
                            tuple(sorted(triangle.tolist())), []
                        ).append((triangle, offset + local, quad_key))
        else:
            for local, row in enumerate(rows):
                for pattern in TET_FACES:
                    face = np.asarray(row[list(pattern)], dtype=np.int64)
                    tri_records.setdefault(
                        tuple(sorted(face.tolist())), []
                    ).append((face, offset + local, None))
        offset += len(rows)

    quad_faces, quad_owners = [], []
    paired_hex_quads = set()
    for key, records in quad_records.items():
        owners = [record[1] for record in records]
        if len(records) == 2 and len(set(owners)) == 2:
            quad_faces.append(records[0][0])
            quad_owners.append(owners)
            paired_hex_quads.add(key)
    tri_faces, tri_owners = [], []
    for records in tri_records.values():
        owners = np.unique([record[1] for record in records])
        if len(owners) != 2:
            continue
        if all(record[2] in paired_hex_quads for record in records):
            continue
        tri_faces.append(records[0][0])
        tri_owners.append([int(value) for value in owners])
    return (
        np.asarray(quad_faces, dtype=np.int64).reshape(-1, 4),
        np.asarray(quad_owners, dtype=np.int64).reshape(-1, 2),
        np.asarray(tri_faces, dtype=np.int64).reshape(-1, 3),
        np.asarray(tri_owners, dtype=np.int64).reshape(-1, 2),
        widths,
    )


def selected_wall_joint_faces(
    arrays: dict,
    contours: list[dict],
    *,
    radial_section_chainage_min_m: float,
    radial_section_chainage_max_m: float,
    horizontal_courses_above_seat: int,
    reference_radius_m: float = 80.0,
) -> dict:
    """Classify the requested radial-section and first base-course joints."""
    from Elmer.regions.bedrock_contours import bedrock_elevation

    nodes = np.asarray(arrays["nodes"], dtype=float)
    quads, quad_owners, tris, tri_owners, _ = mixed_interior_faces(arrays)
    if len(quads) + len(tris) == 0:
        raise ValueError("No interior wall faces are available for joint selection")
    if (
        not math.isfinite(radial_section_chainage_min_m)
        or not math.isfinite(radial_section_chainage_max_m)
        or radial_section_chainage_max_m <= radial_section_chainage_min_m
    ):
        raise ValueError("Radial joint chainage bounds must be finite and increasing")
    if (
        isinstance(horizontal_courses_above_seat, bool)
        or not isinstance(horizontal_courses_above_seat, int)
        or horizontal_courses_above_seat < 1
    ):
        raise ValueError("Horizontal joint course count must be a positive integer")
    if not math.isfinite(reference_radius_m) or reference_radius_m <= 0:
        raise ValueError("Reference radius must be finite and positive")

    def classify(faces: np.ndarray, owners: np.ndarray, width: int):
        selected, selected_owners, kinds = [], [], []
        centroids, normals, chainages, offsets = [], [], [], []
        for face, owner in zip(faces, owners):
            xyz = nodes[np.asarray(face, dtype=np.int64)]
            centroid = xyz.mean(axis=0)
            normal = (
                np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
                if width == 3 else
                np.linalg.svd(
                    xyz - centroid, full_matrices=False
                )[2][-1]
            )
            norm = float(np.linalg.norm(normal))
            if not math.isfinite(norm) or norm <= 1e-12:
                raise ValueError("Selected-joint candidate face is degenerate")
            normal /= norm
            radius = float(np.hypot(centroid[0], centroid[1]))
            if radius <= 0:
                raise ValueError("Interior wall face lies on the arch axis")
            radial = np.asarray(
                [centroid[0], centroid[1], 0.0], dtype=float
            ) / radius
            tangent = np.asarray(
                [-radial[1], radial[0], 0.0], dtype=float
            )
            chainage = (
                float(np.arctan2(centroid[0], centroid[1]))
                * reference_radius_m
            )
            vertex_chainages = (
                np.arctan2(xyz[:, 0], xyz[:, 1])
                * reference_radius_m
            )
            in_range = (
                radial_section_chainage_min_m - 1e-8
                <= chainage
                <= radial_section_chainage_max_m + 1e-8
            )
            radial_section = bool(
                in_range
                and abs(normal[2]) <= math.sin(math.radians(15.0))
                and abs(float(normal @ tangent)) >= math.cos(math.radians(15.0))
                and np.ptp(xyz[:, 2]) > 1e-8
                and np.ptp(np.hypot(xyz[:, 0], xyz[:, 1])) > 1e-8
            )
            seat = np.asarray([
                bedrock_elevation(contours, float(value))
                for value in vertex_chainages
            ], dtype=float)
            vertex_offsets = xyz[:, 2] - seat
            offset = float(vertex_offsets.mean())
            horizontal = bool(
                abs(normal[2]) >= math.cos(math.radians(30.0))
                and np.ptp(vertex_offsets) <= 1e-6
                and offset > 1e-6
            )
            selected.append(np.asarray(face, dtype=np.int64))
            selected_owners.append(np.asarray(owner, dtype=np.int64))
            centroids.append(centroid)
            normals.append(normal)
            chainages.append(chainage)
            offsets.append(offset)
            kinds.append((radial_section, horizontal, False))
        return (
            np.asarray(selected, dtype=np.int64).reshape(-1, width),
            np.asarray(selected_owners, dtype=np.int64).reshape(-1, 2),
            kinds,
            np.asarray(centroids, dtype=float).reshape(-1, 3),
            np.asarray(normals, dtype=float).reshape(-1, 3),
            np.asarray(chainages, dtype=float),
            np.asarray(offsets, dtype=float),
        )

    quad_data = classify(quads, quad_owners, 4)
    tri_data = classify(tris, tri_owners, 3)
    positive_horizontal = np.concatenate([
        data[6][
            np.asarray([kind[1] for kind in data[2]], dtype=bool)
        ]
        for data in (quad_data, tri_data)
        if len(data[0])
    ])
    if not len(positive_horizontal):
        raise ValueError("No horizontal interior wall interfaces exist")
    minimum_course = float(np.min(positive_horizontal))
    upper_offset = (
        minimum_course * horizontal_courses_above_seat + 1e-6
    )

    def finalize(data):
        faces, owners, kinds, centroids, normals, chainages, offsets = data
        flags = np.asarray(kinds, dtype=bool)
        if len(flags):
            flags[:, 2] = flags[:, 1] & (
                offsets <= upper_offset + 1e-6
            )
        keep = flags[:, 0] | flags[:, 2] if len(flags) else np.empty(0, bool)
        return (
            faces[keep],
            owners[keep],
            flags[keep].reshape(-1, 3),
            centroids[keep],
            normals[keep],
            chainages[keep],
            offsets[keep],
        )

    quad_final = finalize(quad_data)
    tri_final = finalize(tri_data)
    return {
        "quads": quad_final[0],
        "quad_owners": quad_final[1],
        "quad_flags": quad_final[2],
        "triangles": tri_final[0],
        "triangle_owners": tri_final[1],
        "triangle_flags": tri_final[2],
        "minimum_course_height_m": minimum_course,
        "maximum_base_course_height_m": upper_offset - 1e-6,
        "quad_centroids": quad_final[3],
        "quad_normals": quad_final[4],
        "quad_chainages_m": quad_final[5],
        "quad_offsets_m": quad_final[6],
        "tri_centroids": tri_final[3],
        "tri_normals": tri_final[4],
        "tri_chainages_m": tri_final[5],
        "tri_offsets_m": tri_final[6],
    }


def selected_wall_joint_region_faces(
    arrays: dict,
    contours: list[dict],
    *,
    center_y_m: float,
    center_z_m: float,
    radius_m: float,
    horizontal_courses_above_seat: int = 2,
) -> dict:
    """Select base-course and user-circle interior faces for later splitting."""
    from Elmer.regions.bedrock_contours import bedrock_elevation

    for name, value in (
        ("center_y_m", center_y_m),
        ("center_z_m", center_z_m),
        ("radius_m", radius_m),
    ):
        if not math.isfinite(value):
            raise ValueError(f"Selected joint region {name} must be finite")
    if radius_m <= 0.0:
        raise ValueError("Selected joint region radius must be positive")
    if (
        isinstance(horizontal_courses_above_seat, bool)
        or not isinstance(horizontal_courses_above_seat, int)
        or horizontal_courses_above_seat < 1
    ):
        raise ValueError("Base course count must be a positive integer")

    blocks, unused_bodies, unused_widths = crackable_cell_inventory(arrays)
    points = np.asarray(arrays["nodes"], dtype=float)
    cells = [
        np.asarray(block, dtype=np.int64) for block in blocks
    ]
    centroids = np.vstack([
        points[block].mean(axis=1) for block in cells
    ])
    reference_radius = float(
        np.asarray(arrays.get("wall_chainage_radius_m", 80.0)).item()
    )
    chainages = (
        np.arctan2(centroids[:, 0], centroids[:, 1])
        * reference_radius
    )
    seats = np.asarray([
        bedrock_elevation(contours, float(chainage))
        for chainage in chainages
    ], dtype=float)
    offsets = centroids[:, 2] - seats
    circle_cells = (
        np.hypot(
            centroids[:, 1] - center_y_m,
            centroids[:, 2] - center_z_m,
        ) <= radius_m
    )

    quads, quad_owners, tris, tri_owners, _ = mixed_interior_faces(arrays)
    horizontal_offsets = []
    for faces, owners in ((quads, quad_owners), (tris, tri_owners)):
        for face, owner in zip(faces, owners):
            xyz = points[np.asarray(face, dtype=np.int64)]
            normal = (
                np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
                if faces.shape[1] == 3
                else np.linalg.svd(
                    xyz - xyz.mean(axis=0), full_matrices=False
                )[2][-1]
            )
            norm = float(np.linalg.norm(normal))
            if norm <= 1e-12:
                raise ValueError("Interior wall face is degenerate")
            normal /= norm
            face_chainages = (
                np.arctan2(xyz[:, 0], xyz[:, 1]) * reference_radius
            )
            vertex_offsets = xyz[:, 2] - np.asarray([
                bedrock_elevation(contours, float(chainage))
                for chainage in face_chainages
            ])
            if (
                abs(float(normal[2])) >= math.cos(math.radians(30.0))
                and np.ptp(vertex_offsets) <= 1e-6
                and vertex_offsets.mean() > 1e-6
            ):
                horizontal_offsets.append(
                    float(vertex_offsets.mean())
                )
    if not horizontal_offsets:
        raise ValueError(
            "No horizontal interior wall interfaces exist above the seat"
        )
    minimum_course = float(np.min(horizontal_offsets))
    base_limit = (
        minimum_course * horizontal_courses_above_seat + 1e-6
    )
    base_cells = (
        (offsets >= -1e-6)
        & (offsets <= base_limit + 1e-6)
    )
    selected_cells = base_cells | circle_cells
    if not selected_cells.any():
        raise ValueError(
            "The selected Y-Z region and base courses contain no wall cells"
        )

    def classify(faces, owners):
        rows = np.asarray(faces, dtype=np.int64)
        pairs = np.asarray(owners, dtype=np.int64).reshape(-1, 2)
        circle_faces = circle_cells[pairs].all(axis=1)
        keep = circle_faces
        flags = np.zeros((len(rows), 3), dtype=bool)
        flags[:, 0] = circle_faces
        face_centroids = (
            points[rows].mean(axis=1)
            if len(rows) else np.empty((0, 3), dtype=float)
        )
        return (
            rows[keep],
            pairs[keep],
            flags[keep],
            face_centroids[keep],
        )

    quad = classify(quads, quad_owners)
    tri = classify(tris, tri_owners)
    if not len(quad[0]) and not len(tri[0]):
        raise ValueError(
            "The selected region contains no interior element interfaces"
        )
    return {
        "quads": quad[0],
        "quad_owners": quad[1],
        "quad_flags": quad[2],
        "triangles": tri[0],
        "triangle_owners": tri[1],
        "triangle_flags": tri[2],
        "minimum_course_height_m": minimum_course,
        "maximum_base_course_height_m": base_limit - 1e-6,
        "selected_cell_ids": np.flatnonzero(selected_cells),
        "base_cell_ids": np.flatnonzero(base_cells),
        "circle_cell_ids": np.flatnonzero(circle_cells),
        "quad_centroids": quad[3],
        "tri_centroids": tri[3],
        "center_y_m": float(center_y_m),
        "center_z_m": float(center_z_m),
        "radius_m": float(radius_m),
    }


def mixed_facet_normals(coordinates: np.ndarray, faces: np.ndarray) -> np.ndarray:
    points = np.asarray(coordinates, dtype=float)[np.asarray(faces, dtype=np.int64)]
    if len(points) == 0:
        return np.empty((0, 3))
    if points.shape[1] == 3:
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    else:
        centred = points - points.mean(axis=1)[:, None, :]
        normals = np.linalg.svd(centred, full_matrices=False)[2][:, -1]
    magnitude = np.linalg.norm(normals, axis=1)
    if np.any(magnitude <= 0):
        raise ValueError("Mixed wall facet is degenerate")
    return normals / magnitude[:, None]


def mixed_candidate_region(arrays: dict, selected: np.ndarray, rings: int) -> np.ndarray:
    blocks, _, _ = crackable_cell_inventory(arrays)
    count = sum(len(block) for block in blocks)
    member = np.zeros(count, dtype=bool)
    member[np.asarray(selected, dtype=np.int64)] = True
    offsets = np.cumsum([0, *(len(block) for block in blocks)])
    for _ in range(rings):
        nodes = np.unique(np.concatenate([
            block[member[offsets[index]:offsets[index + 1]]].ravel()
            for index, block in enumerate(blocks)
            if member[offsets[index]:offsets[index + 1]].any()
        ]))
        updated = []
        for block in blocks:
            updated.append(np.isin(block, nodes).any(axis=1))
        member |= np.concatenate(updated)
    return member


def mixed_candidate_faces(arrays: dict, member: np.ndarray) -> tuple[
    np.ndarray, np.ndarray
]:
    quads, quad_owners, triangles, triangle_owners, _ = mixed_interior_faces(arrays)
    selected = np.asarray(member, dtype=bool)
    return (
        quads[selected[quad_owners].all(axis=1)],
        triangles[selected[triangle_owners].all(axis=1)],
    )


def split_mixed_wall_faces(
    arrays: dict, selected: np.ndarray, rings: int
) -> MixedNativeSplit:
    member = mixed_candidate_region(arrays, selected, rings)
    quads, quad_owners, triangles, triangle_owners, _ = mixed_interior_faces(arrays)
    quad_mask = member[quad_owners].all(axis=1)
    tri_mask = member[triangle_owners].all(axis=1)
    return MixedNativeSplit(
        np.asarray(arrays["nodes"], dtype=float),
        np.arange(len(arrays["nodes"]), dtype=np.int64),
        quads[quad_mask],
        quad_owners[quad_mask],
        triangles[tri_mask],
        triangle_owners[tri_mask],
    )


def mixed_native_screening(
    arrays: dict, stress: np.ndarray, source_rows: np.ndarray,
    tensile_strength_pa: float, relative_tolerance: float = 0.0,
    max_damage_count: int | None = None,
) -> dict:
    tensors = np.asarray(stress, dtype=float)
    principal = np.linalg.eigvalsh(
        0.5 * (tensors + tensors.transpose(0, 2, 1))
    )[:, -1]
    threshold = float(tensile_strength_pa) * (1.0 - float(relative_tolerance))
    quads, quad_owners, triangles, triangle_owners, _ = mixed_interior_faces(arrays)
    selected_faces = []
    selected_owners = []
    for faces, owners in ((quads, quad_owners), (triangles, triangle_owners)):
        normal = mixed_facet_normals(arrays["nodes"], faces)
        if len(faces):
            facet = np.maximum(
                np.einsum("fi,fij,fj->f", normal, tensors[owners[:, 0]], normal),
                np.einsum("fi,fij,fj->f", normal, tensors[owners[:, 1]], normal),
            )
            critical = facet >= threshold
            selected_faces.append(faces[critical])
            selected_owners.append(owners[critical])
        else:
            selected_faces.append(np.empty((0, faces.shape[1]), dtype=np.int64))
            selected_owners.append(np.empty((0, 2), dtype=np.int64))
    critical_owners = np.concatenate(selected_owners, axis=0)
    selected = (np.unique(critical_owners)
                if len(critical_owners) else np.empty(0, dtype=np.int64))
    if max_damage_count is not None and len(selected) > max_damage_count:
        selected = selected[np.argsort(-principal[selected], kind="stable")[:max_damage_count]]
    peak = int(np.argmax(principal))
    blocks, _, _ = crackable_cell_inventory(arrays)
    remaining = peak
    peak_cell = None
    for block in blocks:
        if remaining < len(block):
            peak_cell = block[remaining]
            break
        remaining -= len(block)
    if peak_cell is None:
        raise ValueError("Mixed peak-cell index is outside the concrete inventory")
    return {
        "maximum_principal_tensile_stress_pa": float(principal[peak]),
        "peak_location_m": np.asarray(arrays["nodes"])[peak_cell].mean(0).tolist(),
        "peak_source_row": int(source_rows[peak]),
        "overstressed_source_rows": np.asarray(source_rows)[principal > threshold].astype(int).tolist(),
        "selection": {
            "enabled": True,
            "rule": "native Aster HEXA8/TETRA4 wall cell and one-sided facet stress",
            "selected_source_rows": np.unique(np.asarray(source_rows)[selected]).astype(int).tolist(),
            "selected_cells": int(len(selected)),
            "max_damage_count": max_damage_count,
            "critical_quads": selected_faces[0].tolist(),
            "critical_triangles": selected_faces[1].tolist(),
        },
        "facet_check": {
            "criterion": "one-sided: max over two concrete cell owners",
            "interior_wall_facets": int(len(quads) + len(triangles)),
            "critical_facets": int(sum(len(faces) for faces in selected_faces)),
        },
        "_selected_indices": selected,
        "_quad_faces": quads,
        "_quad_owners": quad_owners,
        "_tri_faces": triangles,
        "_tri_owners": triangle_owners,
    }


def interior_facet_normals(coordinates: np.ndarray, faces: np.ndarray) -> np.ndarray:
    points = np.asarray(coordinates, dtype=float)[np.asarray(faces, dtype=np.int64)]
    if points.size == 0:
        return np.empty((0, 3))
    centred = points - points.mean(axis=1)[:, None, :]
    normals = np.linalg.svd(centred, full_matrices=False)[2][:, -1]
    magnitude = np.linalg.norm(normals, axis=1)
    if np.any(magnitude <= 0):
        raise ValueError("Interior wall QUAD4 facet is degenerate")
    return normals / magnitude[:, None]


def facet_normal_stress(coordinates: np.ndarray, faces: np.ndarray, owners: np.ndarray,
                        cell_stress: np.ndarray) -> np.ndarray:
    normal = interior_facet_normals(coordinates, faces)
    stress = np.asarray(cell_stress, dtype=float)
    side = np.stack([
        np.einsum("fi,fij,fj->f", normal, stress[owners[:, side]], normal)
        for side in (0, 1)
    ], axis=1)
    return side.max(axis=1)


def candidate_region(cells: np.ndarray, selected: np.ndarray, rings: int) -> np.ndarray:
    wall = np.asarray(cells, dtype=np.int64)
    member = np.zeros(len(wall), dtype=bool)
    member[np.asarray(selected, dtype=np.int64)] = True
    for _ in range(rings):
        nodes = np.unique(wall[member])
        member |= np.isin(wall, nodes).any(axis=1)
    return member


def candidate_faces(cells: np.ndarray, member: np.ndarray) -> np.ndarray:
    faces, owners = interior_wall_faces(cells)
    return faces[np.asarray(member, dtype=bool)[owners].all(axis=1)]


def split_wall_faces(
    coordinates: np.ndarray,
    wall: np.ndarray,
    faces: np.ndarray,
) -> NativeSplit:
    """Split copies consistently across a node star; retain crack tips.

    The returned provenance is sufficient to build the paired QUAD8 joints
    directly in ``automatic_cohesive.split_for_joints``.  Faces are not
    triangulated.
    """
    points = np.asarray(coordinates, dtype=float)
    cells = np.asarray(wall, dtype=np.int64)
    cuts = np.asarray(faces, dtype=np.int64).reshape(-1, 4)
    inventory, owners = interior_wall_faces(cells)
    lookup = {
        tuple(sorted(face)): (np.asarray(face, dtype=np.int64), np.asarray(pair, dtype=np.int64))
        for face, pair in zip(inventory.tolist(), owners.tolist())
    }
    adjacent = []
    oriented = []
    for face in cuts.tolist():
        match = lookup.get(tuple(sorted(face)))
        if match is None:
            raise ValueError("Cut facet is not a native HEXA8 interior wall face")
        ordered, pair = match
        oriented.append(ordered)
        adjacent.append(pair)
    oriented = np.asarray(oriented, dtype=np.int64).reshape(-1, 4)
    adjacent = np.asarray(adjacent, dtype=np.int64).reshape(-1, 2)
    # This preparatory split records the topology and exact owners.  The Aster
    # native split below performs copy assignment while preserving node stars.
    return NativeSplit(
        points,
        np.arange(len(points), dtype=np.int64),
        oriented,
        adjacent,
        np.empty((0, 4), dtype=np.int64),
    )


def native_screening(
    arrays: dict,
    stress: np.ndarray,
    source_rows: np.ndarray,
    tensile_strength_pa: float,
    relative_tolerance: float = 0.0,
    max_damage_count: int | None = None,
) -> dict:
    """Initial wall screening from native Aster cell tensors."""
    wall = np.asarray(arrays["hexa8_wall"], dtype=np.int64)
    stress = np.asarray(stress, dtype=float)
    if stress.shape != (len(wall), 3, 3):
        raise ValueError("Native HEXA8 screening requires one stress tensor per wall cell")
    principal = np.linalg.eigvalsh(0.5 * (stress + stress.transpose(0, 2, 1)))[:, -1]
    faces, owners = interior_wall_faces(wall)
    facet = facet_normal_stress(arrays["nodes"], faces, owners, stress)
    threshold = float(tensile_strength_pa) * (1.0 - float(relative_tolerance))
    critical = facet >= threshold
    selected = np.unique(owners[critical]) if critical.any() else np.empty(0, dtype=np.int64)
    if max_damage_count is not None and len(selected) > max_damage_count:
        score = principal[selected]
        selected = selected[np.argsort(-score, kind="stable")[:int(max_damage_count)]]
    peak = int(np.argmax(principal))
    return {
        "maximum_principal_tensile_stress_pa": float(principal[peak]),
        "peak_location_m": np.asarray(arrays["nodes"])[wall[peak]].mean(0).tolist(),
        "peak_source_row": int(source_rows[peak]),
        "overstressed_source_rows": np.asarray(source_rows)[principal > threshold].astype(int).tolist(),
        "selection": {
            "enabled": True,
            "rule": "native Aster HEXA8 cell principal stress and one-sided QUAD4 facet normal stress",
            "selected_source_rows": np.unique(np.asarray(source_rows)[selected]).astype(int).tolist(),
            "selected_cells": int(len(selected)),
            "max_damage_count": max_damage_count,
            "critical_quads": faces[critical].tolist(),
        },
        "facet_check": {
            "criterion": "one-sided: max over the two native wall cells of n.sigma.n",
            "interior_wall_facets": int(len(faces)),
            "critical_facets": int(critical.sum()),
            "peak_facet_normal_stress_pa": float(facet.max(initial=0.0)),
            "peak_ratio_to_strength": float(facet.max(initial=0.0) / tensile_strength_pa),
            "initiates": bool(critical.any()),
        },
        "_cell_principal_stress_pa": principal,
        "_selected_indices": selected,
        "_faces": faces,
        "_owners": owners,
    }
