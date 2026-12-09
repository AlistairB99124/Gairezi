"""Curved wall seated directly on a smooth surveyed bedrock profile.

The wall runs from the rock surface up to the crest (z = 0). The production
uniform wall uses a shape-preserving C1 seat that passes exactly through every
survey point; compatible course elevations vary by station instead of forming
LEGO risers. Radial thickness steps retain smooth seat interpolation; exact
step-crossing stations are split locally into conforming tetrahedra where a
course collapses to a triangular prism.
The upstream face is a single cylinder; optional geometry.wall.thickness_steps
thicken the wall downstream below given elevations, leaving horizontal treads
on the downstream face.
With geometry.foundation present, smooth station rows align directly with the
HEXA8 foundation lattice. Optional
geometry.wall.step_end_taper_ratio narrows each step's extra width where the
seat is shallow below the step (whole radial-strip columns per station
interval), so the step ends taper into the abutment.
With split_joints=True each thickness band is its own concrete block: nodes on
a step level are duplicated and the two sides of every joint are tagged
(joint_boundary_ids) so a solver can join the blocks with springs.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .bedrock_contours import (
    CREST_Z_M,
    SmoothBedrockProfile,
    bedrock_elevation,
    load_global_element_size,
    load_model_contours,
)
from .model_groups import FACE_GROUP_IDS, joint_boundary_ids
from ..model_config import (
    load_config,
    tapered_wall_downstream_radius_at,
    wall_end_tetrahedral_band_m,
    wall_thickness_steps,
)


DOWNSTREAM_WALL_RADIUS_M = float(load_config()["geometry"]["wall"]["downstream_radius_m"])
UPSTREAM_RADIUS_M = float(load_config()["geometry"]["wall"]["upstream_radius_m"])
BASE_BOUNDARY_ID = FACE_GROUP_IDS["FOUNDATION"]
UPSTREAM_BOUNDARY_ID = FACE_GROUP_IDS["UPSTREAM"]
DOWNSTREAM_BOUNDARY_ID = FACE_GROUP_IDS["DOWNSTREAM"]
CREST_BOUNDARY_ID = FACE_GROUP_IDS["CREST"]
LEFT_END_BOUNDARY_ID = FACE_GROUP_IDS["LEFT_ABUTMENT"]
RIGHT_END_BOUNDARY_ID = FACE_GROUP_IDS["RIGHT_ABUTMENT"]
OTHER_BOUNDARY_ID = FACE_GROUP_IDS["OTHER_EXTERIOR"]


@dataclass
class UniformWallMesh:
    nodes: list[tuple[float, float, float]]
    cells: list[tuple[int, tuple[int, ...]]]
    boundaries: list[tuple[int, tuple[int, ...]]]
    chainages_m: list[float]
    base_levels_m: list[float]
    element_size_m: float
    # Thickness band (0 = crest block) of every node; all zero for a monolithic wall.
    node_blocks: list[int] | None = None
    # Step elevations (top to bottom) that are split into spring joints.
    joint_levels_m: tuple[float, ...] = ()
    region_ids: list[int] | None = None
    source_hexa8_count: int = 0
    foundation_faces: list[tuple[int, ...]] | None = None
    station_seat_levels_m: tuple[float, ...] = ()
    smooth_seat: bool = False
    end_tetrahedral_band_m: float = 0.0
    end_tetrahedral_transition_chainages_m: tuple[float, float] | None = None
    end_tetrahedral_construction_hexahedra: int = 0
    course_spacing_m: float = 0.0
    step_contour_indices: tuple[int, ...] = ()
    snapped_step_elevation_ranges_m: tuple[tuple[float, float], ...] = ()


def target_chainages(start_m: float, end_m: float, anchors_m: list[float], target_size_m: float) -> list[float]:
    anchors = [
        start_m,
        *sorted(set(value for value in anchors_m if start_m < value < end_m)),
        end_m,
    ]
    values = [start_m]
    for interval_start_m, interval_end_m in zip(anchors, anchors[1:]):
        segment_count = max(1, round((interval_end_m - interval_start_m) / target_size_m))
        values.extend(
            interval_start_m + (interval_end_m - interval_start_m) * index / segment_count
            for index in range(1, segment_count + 1)
        )
    return values


def excavated_seat_level(
    bedrock_z_m: float,
    element_size_m: float,
    step_levels_m: tuple[float, ...] = (),
    tolerance_m: float = 1.0e-6,
) -> float:
    """Highest horizontal wall course at or below the surveyed rock (or the crest).

    The wall keeps perfectly horizontal courses; the rock under the wall is
    excavated by less than one element so the seat lies on a course.
    """
    if bedrock_z_m >= CREST_Z_M - tolerance_m:
        return CREST_Z_M
    grid_z_m = math.floor((bedrock_z_m + tolerance_m) / element_size_m) * element_size_m
    candidates = [grid_z_m, *(z_m for z_m in step_levels_m if z_m <= bedrock_z_m + tolerance_m)]
    return round(max(candidates), 9)


def vertical_levels(
    bottom_z_m: float,
    top_z_m: float,
    element_size_m: float,
    step_levels_m: tuple[float, ...] = (),
) -> list[float]:
    """Seat, global grid courses at least half an element clear of both ends, and crest.

    Thickness-step elevations become courses too (when at least half an element
    above the seat), so each step tread is a flat course of the mesh.
    """
    if top_z_m - bottom_z_m <= 1.0e-9:
        return [round(top_z_m, 9)]
    clearance_m = 0.5 * element_size_m
    levels = [bottom_z_m]
    first = math.ceil((bottom_z_m + clearance_m) / element_size_m)
    last = math.floor((top_z_m - clearance_m) / element_size_m)
    levels.extend(index * element_size_m for index in range(first, last + 1))
    levels.extend(z_m for z_m in step_levels_m if bottom_z_m < z_m < top_z_m)
    levels.append(top_z_m)
    return sorted(set(round(level, 9) for level in levels))


def radial_node_radii(
    downstream_radii_m: list[float],
    upstream_radius_m: float,
    element_size_m: float,
    extra_radial_fractions: tuple[float, ...] = (),
) -> list[float]:
    """Radii from the deepest downstream face to the upstream face.

    Every downstream step radius is a node radius; each interval between them is
    split into near-element-size divisions. Extra fractions are measured over
    the full span (innermost downstream radius to upstream radius).
    """
    anchors = sorted({*downstream_radii_m, upstream_radius_m})
    radii = {anchors[0]}
    for inner_m, outer_m in zip(anchors, anchors[1:]):
        divisions = max(1, math.ceil((outer_m - inner_m) / element_size_m - 1.0e-9))
        radii.update(inner_m + (outer_m - inner_m) * index / divisions for index in range(1, divisions + 1))
    span_m = upstream_radius_m - anchors[0]
    for fraction in extra_radial_fractions:
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("Extra radial fractions must lie within the wall thickness")
        radii.add(anchors[0] + fraction * span_m)
    return sorted({round(radius, 9) for radius in radii})


def _triangulate_fan(vertices: list[tuple[int, int]]) -> list[tuple[tuple[int, int], ...]]:
    return [
        (vertices[0], vertices[index], vertices[index + 1])
        for index in range(1, len(vertices) - 1)
        if len({side for side, _ in (vertices[0], vertices[index], vertices[index + 1])}) > 1
    ]


def top_aligned_section_faces(
    left_levels: list[float],
    right_levels: list[float],
) -> list[tuple[tuple[int, int], ...]]:
    """Quads between matching crest-down courses; triangles take up extra seat levels."""
    left_extra = max(len(left_levels) - len(right_levels), 0)
    right_extra = max(len(right_levels) - len(left_levels), 0)
    faces = _triangulate_fan(
        [(0, index) for index in range(left_extra + 1)]
        + [(1, index) for index in range(right_extra, -1, -1)]
    )
    faces.extend(
        (
            (0, left_extra + index),
            (1, right_extra + index),
            (1, right_extra + index + 1),
            (0, left_extra + index + 1),
        )
        for index in range(min(len(left_levels), len(right_levels)) - 1)
    )
    return faces


def _determinant(a, b, c) -> float:
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _edge(nodes, cell, start: int, end: int) -> tuple[float, float, float]:
    first, second = nodes[cell[start] - 1], nodes[cell[end] - 1]
    return tuple(second[index] - first[index] for index in range(3))


def _prism_orientation(nodes: list[tuple[float, float, float]], cell: tuple[int, ...]) -> float:
    return _determinant(_edge(nodes, cell, 0, 1), _edge(nodes, cell, 0, 2), _edge(nodes, cell, 0, 3))


def _hex_orientation(nodes: list[tuple[float, float, float]], cell: tuple[int, ...]) -> float:
    return _determinant(_edge(nodes, cell, 0, 1), _edge(nodes, cell, 0, 3), _edge(nodes, cell, 0, 4))


def build_uniform_wall(
    root: Path,
    start_chainage_m: float,
    end_chainage_m: float,
    anchor_chainages_m: list[float],
    extra_radial_fractions: tuple[float, ...] = (),
    split_joints: bool = False,
    element_size_m: float | None = None,
) -> UniformWallMesh:
    element_size_m = (
        load_global_element_size(root / "config.json")
        if element_size_m is None else float(element_size_m)
    )
    if not math.isfinite(element_size_m) or element_size_m <= 0:
        raise ValueError("Element size must be finite and positive")
    geometry = load_config(root / "config.json")["geometry"]
    bedrock_rows = geometry["bedrock"]["contours"]
    wall = geometry["wall"]
    centerline_radius_m = float(wall["centerline_radius_m"])
    upstream_radius_m = float(wall["upstream_radius_m"])
    bands = wall_thickness_steps(wall)
    step_levels_m = tuple(top_z_m for top_z_m, _ in bands[1:])
    downstream_radii_m = [upstream_radius_m - width_m for _, width_m in bands]
    end_band_m = wall_end_tetrahedral_band_m(wall)
    tolerance = 1.0e-6
    smooth_profile = SmoothBedrockProfile(load_model_contours(root))
    chainages_m = target_chainages(
        start_chainage_m, end_chainage_m, anchor_chainages_m, element_size_m
    )
    surveyed_levels_m = [
        min(smooth_profile.elevation(value), CREST_Z_M)
        for value in chainages_m
    ]
    station_base_levels_m = list(surveyed_levels_m)
    if (
        not step_levels_m
        and len(chainages_m) > 2
        and abs(station_base_levels_m[0]) <= tolerance
        and abs(station_base_levels_m[-1]) <= tolerance
    ):
        chainages_m = chainages_m[1:-1]
        station_base_levels_m = station_base_levels_m[1:-1]
        surveyed_levels_m = surveyed_levels_m[1:-1]
    interval_base_levels_m = (
        [min(left, right) for left, right in zip(station_base_levels_m, station_base_levels_m[1:])]
        if not step_levels_m else
        [min(left, right) for left, right in zip(station_base_levels_m, station_base_levels_m[1:])]
    )
    for index, (base_z_m, left_z_m, right_z_m) in enumerate(zip(
            interval_base_levels_m, surveyed_levels_m, surveyed_levels_m[1:])):
        if base_z_m > max(left_z_m, right_z_m) + tolerance:
            raise ValueError(
                f"LEGO overlap interval {index} rises above both surveyed seat endpoints")
    smooth_course_count = max(
        1,
        math.ceil(
            max(-min(station_base_levels_m), 0.0) / element_size_m
        ),
    )
    course_spacing_m = max(
        element_size_m,
        max(-min(station_base_levels_m), 0.0) / smooth_course_count,
    )
    interval_levels_m = []
    for station_index in range(len(chainages_m) - 1):
        left_seat = station_base_levels_m[station_index]
        right_seat = station_base_levels_m[station_index + 1]
        native_levels = [
            (
                min(CREST_Z_M, left_seat + index * course_spacing_m),
                min(CREST_Z_M, right_seat + index * course_spacing_m),
            )
            for index in range(smooth_course_count + 1)
        ]
        levels: list[tuple[float, float]] = []
        for native_pair in native_levels:
            split_pairs = [native_pair]
            for step_m in step_levels_m:
                crossed = []
                for left_level, right_level in split_pairs:
                    if (
                        (left_level - step_m)
                        * (right_level - step_m)
                        < -tolerance * tolerance
                    ):
                        crossed.extend([
                            (
                                max(left_level, step_m),
                                max(right_level, step_m),
                            ),
                            (
                                min(left_level, step_m),
                                min(right_level, step_m),
                            ),
                        ])
                    else:
                        crossed.append((left_level, right_level))
                split_pairs = crossed
            levels.extend(split_pairs)
        for step_m in step_levels_m:
            levels.append((
                min(CREST_Z_M, max(left_seat, step_m)),
                min(CREST_Z_M, max(right_seat, step_m)),
            ))
        levels.sort(key=lambda pair: (
            0.5 * (pair[0] + pair[1]),
            pair[0],
            pair[1],
        ))
        deduplicated: list[tuple[float, float]] = []
        for pair in levels:
            rounded = (
                round(float(pair[0]), 9),
                round(float(pair[1]), 9),
            )
            if not deduplicated or (
                abs(deduplicated[-1][0] - rounded[0]) > tolerance
                or abs(deduplicated[-1][1] - rounded[1]) > tolerance
            ):
                deduplicated.append(rounded)
        separated: list[tuple[float, float]] = []
        for pair in deduplicated:
            fragments = [pair]
            for step_m in step_levels_m:
                next_fragments = []
                for left_level, right_level in fragments:
                    if (
                        (left_level - step_m) * (right_level - step_m)
                        < -tolerance * tolerance
                    ):
                        next_fragments.extend([
                            (
                                max(left_level, step_m),
                                max(right_level, step_m),
                            ),
                            (
                                min(left_level, step_m),
                                min(right_level, step_m),
                            ),
                        ])
                    else:
                        next_fragments.append((left_level, right_level))
                fragments = next_fragments
            for fragment in fragments:
                rounded_fragment = (
                    round(float(fragment[0]), 9),
                    round(float(fragment[1]), 9),
                )
                if not separated or separated[-1] != rounded_fragment:
                    separated.append(rounded_fragment)
        deduplicated = separated
        deduplicated.sort(key=lambda pair: (
            0.5 * (pair[0] + pair[1]),
            pair[0],
            pair[1],
        ))
        cut_safe: list[tuple[float, float]] = []
        for pair in deduplicated:
            if cut_safe:
                for step_m in step_levels_m:
                    previous = cut_safe[-1]
                    values = (*previous, *pair)
                    if (
                        min(values) < step_m - tolerance
                        and max(values) > step_m + tolerance
                    ):
                        exact = (float(step_m), float(step_m))
                        if exact != previous and exact != pair:
                            cut_safe.append(exact)
            if pair not in cut_safe[-1:]:
                cut_safe.append(pair)
        interval_levels_m.append(cut_safe)
    radii_m = radial_node_radii(downstream_radii_m, upstream_radius_m, element_size_m, extra_radial_fractions)
    step_joint_lattice = [
        {
            (
                station_index,
                round(float(step_m), 9),
                radial_index,
            )
            for station_index in range(len(chainages_m))
            if station_base_levels_m[station_index] < step_m - tolerance
            for radial_index in range(len(radii_m))
        }
        for step_m in step_levels_m
    ]
    snapped_step_elevation_ranges_m = tuple(
        (float(step_m), float(step_m)) for step_m in step_levels_m
    )
    base_levels_m = station_base_levels_m
    interval_mid_chainages_m = [
        0.5 * (left + right)
        for left, right in zip(chainages_m, chainages_m[1:])
    ]
    end_tetrahedral_intervals = [
        (
            end_band_m > 0.0
            and (
                midpoint <= chainages_m[0] + end_band_m + tolerance
                or midpoint >= chainages_m[-1] - end_band_m - tolerance
            )
        )
        for midpoint in interval_mid_chainages_m
    ]
    if any(end_tetrahedral_intervals):
        left_transition = next(
            (
                chainages_m[index]
                for index, is_tetrahedral in enumerate(end_tetrahedral_intervals)
                if not is_tetrahedral
            ),
            chainages_m[-1],
        )
        right_transition = next(
            (
                chainages_m[index + 1]
                for index in range(len(end_tetrahedral_intervals) - 1, -1, -1)
                if not end_tetrahedral_intervals[index]
            ),
            chainages_m[0],
        )
        end_transition = (
            float(left_transition),
            float(right_transition),
        )
    else:
        end_transition = (float(chainages_m[0]), float(chainages_m[-1]))
    # Lattice coordinates; only nodes used by a wall cell are kept below.
    lattice: dict[tuple[int, float, int], tuple[float, float, float]] = {}

    def lattice_key(station_index: int, z_m: float, radial_index: int):
        key = (station_index, round(float(z_m), 9), radial_index)
        if key not in lattice:
            angle = chainages_m[station_index] / centerline_radius_m
            radius_m = radii_m[radial_index]
            lattice[key] = (
                radius_m * math.sin(angle), radius_m * math.cos(angle), float(z_m),
            )
        return key

    split_joints = split_joints and bool(step_levels_m)
    # Cells reference (lattice key, block) pairs; ids are assigned once all cells exist.
    first_touch: dict[tuple[int, float, int], int] = {}
    keyed_cells: list[tuple[int, tuple[tuple[tuple[int, float, int], int], ...]]] = []
    keyed_base_faces: list[tuple[tuple[tuple[int, float, int], int], ...]] = []
    keyed_foundation_faces: list[tuple[tuple[tuple[int, float, int], int], ...]] = []
    keyed_region_ids: list[int] = []
    source_hexa8_count = 0

    for station_index in range(len(chainages_m) - 1):
        levels = interval_levels_m[station_index]
        interval_seat_m = interval_base_levels_m[station_index]
        left_seat_m = station_base_levels_m[station_index]
        right_seat_m = station_base_levels_m[station_index + 1]
        low_seat_m = min(left_seat_m, right_seat_m)
        high_seat_m = max(left_seat_m, right_seat_m)
        has_riser = high_seat_m - low_seat_m > tolerance
        # Taper uses the shallower endpoint, while the cell volume starts at the
        # conservative interval-minimum LEGO course.
        column_seat_m = max(
            station_base_levels_m[station_index],
            station_base_levels_m[station_index + 1],
        )
        overlap_ceiling_m = interval_seat_m
        for radial_index in range(len(radii_m) - 1):
            layer_pairs = list(zip(levels, levels[1:]))
            for layer_index, (
                (left_lower_m, right_lower_m),
                (left_upper_m, right_upper_m),
            ) in enumerate(layer_pairs):
                lower_m = min(left_lower_m, right_lower_m)
                upper_m = max(left_upper_m, right_upper_m)
                # A course may collapse at one station when the surveyed seat
                # reaches the crest. Keep that interval as a collapsed HEXA
                # construction cell; expansion turns it into a conforming
                # triangular-prism split and closes the wall before the crest
                # is attached.
                if upper_m - lower_m <= tolerance:
                    continue
                if (
                    step_levels_m and
                    overlap_ceiling_m - interval_seat_m > tolerance
                    and lower_m < overlap_ceiling_m - tolerance
                ):
                    continue
                z_m = .25 * (
                    left_lower_m + right_lower_m
                    + left_upper_m + right_upper_m
                )
                radial_lower_m = min(
                    left_lower_m,
                    right_lower_m,
                    left_upper_m,
                    right_upper_m,
                )
                radial_upper_m = max(
                    left_lower_m,
                    right_lower_m,
                    left_upper_m,
                    right_upper_m,
                )
                radial_test_z = 0.5 * (
                    radial_lower_m + radial_upper_m
                )
                selected_downstream_radius = tapered_wall_downstream_radius_at(
                    wall, radial_test_z, column_seat_m
                )
                if radii_m[radial_index] < selected_downstream_radius - tolerance:
                    continue
                step_ceilings = [
                    top_z
                    for top_z, width_m in bands[1:]
                    if radii_m[radial_index]
                    < upstream_radius_m - width_m + tolerance
                ]
                if step_ceilings and radial_upper_m > min(
                    step_ceilings
                ) + tolerance:
                    continue
                source_hexa8_count += 1
                block = (
                    sum(
                        radial_upper_m <= step_m + tolerance
                        for step_m in step_levels_m
                    )
                    if split_joints else 0
                )
                if step_levels_m and z_m > max(step_levels_m) + tolerance:
                    block = 0
                if (
                    left_upper_m >= CREST_Z_M - tolerance
                    or right_upper_m >= CREST_Z_M - tolerance
                ):
                    block = 0
                left_inner = lattice_key(station_index, left_lower_m, radial_index)
                right_inner = lattice_key(station_index + 1, right_lower_m, radial_index)
                right_outer = lattice_key(station_index + 1, right_lower_m, radial_index + 1)
                left_outer = lattice_key(station_index, left_lower_m, radial_index + 1)
                left_inner_top = lattice_key(station_index, left_upper_m, radial_index)
                right_inner_top = lattice_key(station_index + 1, right_upper_m, radial_index)
                right_outer_top = lattice_key(station_index + 1, right_upper_m, radial_index + 1)
                left_outer_top = lattice_key(station_index, left_upper_m, radial_index + 1)
                lattice_cell = (
                    left_inner, right_inner, right_outer, left_outer,
                    left_inner_top, right_inner_top, right_outer_top, left_outer_top,
                )
                keyed_nodes = tuple(
                    (
                        lattice_key_value,
                        0
                        if abs(
                            station_base_levels_m[
                                lattice_key_value[0]
                            ]
                            - CREST_Z_M
                        ) <= tolerance
                        else block,
                    )
                    for lattice_key_value in lattice_cell
                )
                if split_joints:
                    expected_block_below = sum(
                        radial_upper_m <= step_m + tolerance
                        for step_m in step_levels_m
                    )
                    if step_levels_m and z_m > max(step_levels_m) + tolerance:
                        expected_block_below = 0
                    if (
                        left_upper_m >= CREST_Z_M - tolerance
                        or right_upper_m >= CREST_Z_M - tolerance
                    ):
                        expected_block_below = 0
                    if block != expected_block_below:
                        raise ValueError(
                            "Wall cell block does not match its exact step level"
                        )
                for key in lattice_cell:
                    first_touch.setdefault(key, len(first_touch))
                points = [lattice[key] for key in lattice_cell]
                order = (
                    (0, 1, 2, 3, 4, 5, 6, 7) if _hex_orientation(points, tuple(range(1, 9))) >= 0.0
                    else (0, 3, 2, 1, 4, 7, 6, 5)
                )
                keyed_cells.append((5, tuple(keyed_nodes[i] for i in order)))
                keyed_region_ids.append(1)
                if (
                    abs(left_lower_m - left_seat_m) <= tolerance
                    and abs(right_lower_m - right_seat_m) <= tolerance
                ):
                    keyed_base_faces.append(tuple(keyed_nodes[:4]))
                    keyed_foundation_faces.append(
                        tuple(keyed_nodes[:4]))

    # Number nodes by first use of their lattice point, then block. Without joints this is the
    # original first-touch numbering; with joints the two copies of a node are adjacent, so
    # tetrahedral.split_face (lowest id) cuts both sides of a joint quad along the same diagonal.
    node_keys = sorted({key for _, cell in keyed_cells for key in cell}, key=lambda item: (first_touch[item[0]], item[1]))
    node_ids = {key: index for index, key in enumerate(node_keys, start=1)}
    nodes = [lattice[lattice_key] for lattice_key, _ in node_keys]
    node_blocks = [block for _, block in node_keys]
    expanded: list[tuple[int, tuple[int, ...], tuple[tuple[int, float, int], int], ...]] = []
    region_ids = []
    id_to_key = {node_id: key for key, node_id in node_ids.items()}
    from .tetrahedral import split_cell
    end_tetrahedral_construction_hexahedra = 0
    for (element_type, cell), region_id in zip(keyed_cells, keyed_region_ids):
        numeric = tuple(node_ids[key] for key in cell)
        cell_z = np.asarray([nodes[node_id - 1][2] for node_id in numeric])
        if any(
            cell_z.min() < step_m - tolerance
            and cell_z.max() > step_m + tolerance
            for step_m in step_levels_m
        ):
            raise ValueError(
                "Construction cell crosses an exact thickness step without "
                f"a conforming cut: z={sorted(set(map(float, cell_z)))}, "
                f"keys={[item[0] for item in cell]}"
            )
        station_index = min(
            key[0][0] for key in cell
        )
        collapsed = len({
            tuple(round(float(value), 12) for value in nodes[node_id - 1])
            for node_id in numeric
        }) < len(numeric)
        tetrahedralize = (
            element_type == 5
            and (end_tetrahedral_intervals[station_index] or collapsed)
        )
        if element_type == 6 or tetrahedralize:
            prism = None
            if collapsed:
                if numeric[0] == numeric[4] and numeric[3] == numeric[7]:
                    prism = (
                        numeric[0], numeric[1], numeric[5],
                        numeric[3], numeric[2], numeric[6],
                    )
                elif numeric[1] == numeric[5] and numeric[2] == numeric[6]:
                    prism = (
                        numeric[1], numeric[0], numeric[4],
                        numeric[2], numeric[3], numeric[7],
                    )
                else:
                    raise ValueError(
                        "Collapsed wall construction cell is not a triangular prism"
                    )
            if tetrahedralize and not collapsed:
                end_tetrahedral_construction_hexahedra += 1
            for tetra_zero in split_cell(
                nodes,
                6 if prism is not None else element_type,
                tuple(node_id - 1 for node_id in (prism or numeric)),
            ):
                tetra = tuple(node_id + 1 for node_id in tetra_zero)
                expanded.append((4, tetra, tuple(id_to_key[node_id] for node_id in tetra)))
                region_ids.append(region_id)
        else:
            expanded.append((element_type, numeric, cell))
            region_ids.append(region_id)
    cells = [(element_type, cell) for element_type, cell, _ in expanded]
    from .tetrahedral import split_face
    base_face_keys = {
        tuple(sorted(triangle))
        for face in keyed_base_faces for triangle in split_face(tuple(node_ids[key] for key in face))
    }
    node_coordinates = np.asarray(nodes, dtype=float)
    foundation_faces = []
    for face in keyed_foundation_faces:
        numeric_face = tuple(node_ids[key] for key in face)
        for triangle in split_face(numeric_face):
            xyz = node_coordinates[[node_id - 1 for node_id in triangle]]
            if (
                len({int(node_id) for node_id in triangle}) == 3
                and np.linalg.norm(np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0]))
                > 1e-10
            ):
                foundation_faces.append(tuple(triangle))
    # Lattice faces shared by cells of two different blocks are the joints between bands.
    lattice_face_blocks: dict[tuple[tuple[int, int, int], ...], set[int]] = {}

    face_patterns = {
        4: ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)),
        5: ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)),
        6: ((0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)),
    }
    face_counts: Counter[tuple[int, ...]] = Counter()
    oriented_faces: dict[tuple[int, ...], tuple[int, ...]] = {}
    for (element_type, cell, keyed_cell), region_id in zip(expanded, region_ids):
        for pattern in face_patterns[element_type]:
            face = tuple(cell[index] for index in pattern)
            key = tuple(sorted(face))
            face_counts[key] += 1
            oriented_faces[key] = face
            lattice_face = tuple(sorted(keyed_cell[index][0] for index in pattern))
            lattice_face_blocks.setdefault(lattice_face, set()).add(keyed_cell[pattern[0]][1])
    joint_lattice_faces = {face for face, blocks in lattice_face_blocks.items() if len(blocks) > 1}
    lattice_blocks: dict[tuple[int, float, int], set[int]] = {}
    for lattice_key_value, block_id in node_keys:
        lattice_blocks.setdefault(lattice_key_value, set()).add(block_id)
    lattice_of_node = [lattice_key for lattice_key, _ in node_keys]

    boundaries = []
    print(
        f"      Wall lattice expanded to {len(cells):,} volume cells and "
        f"{len(face_counts):,} unique faces; classifying boundaries ...",
        flush=True,
    )
    thickening_inner_m, crest_downstream_m = min(downstream_radii_m), downstream_radii_m[0]
    for key, count in face_counts.items():
        if count != 1:
            continue
        face = oriented_faces[key]
        face_lattice = tuple(
            lattice_of_node[value - 1] for value in face
        )
        matching_joints = [
            index
            for index, contour_nodes in enumerate(step_joint_lattice)
            if split_joints
            and tuple(sorted(face_lattice)) in joint_lattice_faces
            and all(value in contour_nodes for value in face_lattice)
        ]
        matching_joint = (
            matching_joints[0]
            if len(matching_joints) == 1
            else None
        )
        z_values_m = [nodes[value - 1][2] for value in face]
        on_step_plane = (
            split_joints
            and tuple(sorted(face_lattice)) in joint_lattice_faces
            and len(step_levels_m) > 0
            and max(z_values_m) - min(z_values_m) <= tolerance
            and any(
                abs(z_values_m[0] - step_m) <= tolerance
                for step_m in step_levels_m
            )
            and all(len(lattice_blocks[value]) > 1 for value in face_lattice)
        )
        crest_tooth = any(
            abs(station_base_levels_m[value[0]] - CREST_Z_M) <= tolerance
            and abs(value[1] - CREST_Z_M) <= tolerance
            for value in face_lattice
        )
        if not crest_tooth and (
            matching_joint is not None
            or on_step_plane
        ):
            # Upper side of joint k belongs to block k, the lower side to block k + 1.
            block = node_blocks[face[0] - 1]
            if matching_joint is None:
                z_m = nodes[face[0] - 1][2]
                joint = min(
                    range(len(step_levels_m)),
                    key=lambda index: abs(step_levels_m[index] - z_m),
                )
            else:
                joint = matching_joint
            upper_id, lower_id = joint_boundary_ids(joint)
            boundaries.append((upper_id if block == joint else lower_id, face))
            continue
        coordinates = [nodes[value - 1] for value in face]
        if len(face) == 3:
            points = np.asarray(coordinates, dtype=float)
            if np.linalg.norm(np.cross(
                points[1] - points[0], points[2] - points[0]
            )) <= 1e-10:
                continue
        elif len({
            tuple(round(float(value), 12) for value in coordinate)
            for coordinate in coordinates
        }) < len(coordinates):
            continue
        radii = [math.hypot(x_m, y_m) for x_m, y_m, _ in coordinates]
        stations_m = [centerline_radius_m * math.atan2(x_m, y_m) for x_m, y_m, _ in coordinates]
        station_indices = {
            lattice_of_node[value - 1][0] for value in face
        }
        z_values_m = [z_m for _, _, z_m in coordinates]
        if max(abs(radius_m - upstream_radius_m) for radius_m in radii) < tolerance:
            boundary_id = UPSTREAM_BOUNDARY_ID
        elif any(
            max(abs(radius_m - downstream_m) for radius_m in radii) < tolerance
            for downstream_m in downstream_radii_m
        ):
            boundary_id = DOWNSTREAM_BOUNDARY_ID
        elif max(abs(z_m - CREST_Z_M) for z_m in z_values_m) < tolerance:
            boundary_id = CREST_BOUNDARY_ID
        elif (
            key in base_face_keys
            or all(
                tuple(sorted(triangle)) in base_face_keys
                for triangle in split_face(face)
            )
        ):
            boundary_id = BASE_BOUNDARY_ID
        elif (step_levels_m and len(station_indices) == 1
              and 0 < next(iter(station_indices)) < len(chainages_m) - 1
              and max(z_values_m) - min(z_values_m) > tolerance):
            # Vertical riser where adjacent LEGO columns meet. It is part of the
            # excavation/ground seat, not an unrelated exterior wall face.
            boundary_id = BASE_BOUNDARY_ID
        elif max(abs(station_m - start_chainage_m) for station_m in stations_m) < tolerance:
            boundary_id = LEFT_END_BOUNDARY_ID
        elif max(abs(station_m - end_chainage_m) for station_m in stations_m) < tolerance:
            boundary_id = RIGHT_END_BOUNDARY_ID
        elif all(
            thickening_inner_m - tolerance
            <= radius_m
            <= upstream_radius_m + tolerance
            for radius_m in radii
        ):
            # Step treads, riser transitions and jagged wall-surface closure
            # all face the downstream/outside side of the concrete volume.
            boundary_id = DOWNSTREAM_BOUNDARY_ID
        else:
            boundary_id = OTHER_BOUNDARY_ID
        boundaries.append((boundary_id, face))

    print(
        f"      Wall construction complete: {len(cells):,} volume cells, "
        f"{len(boundaries):,} boundary faces",
        flush=True,
    )
    return UniformWallMesh(
        nodes, cells, boundaries, chainages_m, base_levels_m, element_size_m,
        node_blocks, step_levels_m if split_joints else (),
        region_ids, source_hexa8_count, foundation_faces,
        tuple(station_base_levels_m), True,
        end_band_m, end_transition,
        end_tetrahedral_construction_hexahedra,
        course_spacing_m,
        tuple(range(len(step_levels_m))),
        snapped_step_elevation_ranges_m,
    )


def build_bedrock_seated_wall(
    root: Path,
    extra_radial_fractions: tuple[float, ...] = (),
    split_joints: bool = False,
    element_size_m: float | None = None,
) -> UniformWallMesh:
    contours = load_model_contours(root)
    return build_uniform_wall(
        root,
        contours[0].chainage_m,
        contours[-1].chainage_m,
        [point.chainage_m for point in contours],
        extra_radial_fractions,
        split_joints,
        element_size_m,
    )
