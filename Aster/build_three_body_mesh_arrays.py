"""Export a saved Elmer mesh with every volume cell and interface node intact.

Saved SIF coefficients define all joint springs and directional outer supports.
Their surface integration is nodally lumped, not Elmer's consistent Galerkin
assembly. See Aster_Porting.md for the remaining elastic acceptance gates.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "01_three_body_baseline"


def _exterior_concrete_faces(
    faces: np.ndarray,
    concrete_blocks: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Retain only tagged concrete faces owned by exactly one volume cell."""
    from Elmer.regions.tetrahedral import split_face

    owners: Counter[tuple[int, ...]] = Counter()
    face_patterns = {
        8: (
            (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
            (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
        ),
        4: (
            (0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3),
        ),
    }
    for block in concrete_blocks:
        cells = np.asarray(block, dtype=np.int64)
        if not len(cells):
            continue
        for cell in cells:
            for pattern in face_patterns[int(cells.shape[1])]:
                for triangle in split_face(tuple(
                    int(cell[index]) for index in pattern
                )):
                    owners[tuple(sorted(map(int, triangle)))] += 1
    retained = []
    for face in np.asarray(faces, dtype=np.int64):
        if all(
            owners[tuple(sorted(map(int, triangle)))] == 1
            for triangle in split_face(tuple(map(int, face)))
        ):
            retained.append(face)
    return np.asarray(retained, dtype=np.int64).reshape(
        -1, np.asarray(faces, dtype=np.int64).shape[1]
    )


def find_latest_source_mesh() -> Path | None:
    """Locate the most-recently-solved ``Elmer.three_body_solver`` run's
    ``model/three_body.msh`` under its ephemeral per-run job directory
    (``Elmer.three_body_solver.default_output_root()``,
    ``%LOCALAPPDATA%\\Lamb\\three-body-solver\\<run-id>\\`` on Windows), so
    this exporter can be run with no arguments (e.g. from a VS Code task)
    right after running that solver, instead of requiring the run-id to be
    typed in by hand each time. Returns None if no such run exists yet."""
    elmer_dir = ROOT / "Elmer"
    if str(elmer_dir) not in sys.path:
        sys.path.insert(0, str(elmer_dir))
    from Elmer.three_body_solver import default_output_root

    root = default_output_root()
    if not root.is_dir():
        return None
    candidates = sorted(root.glob("*/model/three_body.msh"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None

# Gmsh physical tags actually written into three_body.msh by
# Elmer.three_body_diagnostic/write_combined_gmsh. NOTE: these do NOT match
# Elmer/regions/model_groups.py's FACE_GROUP_IDS numbering -- that module's
# own comment says "IDs in diagnostic.json are semantic source IDs;
# boundary_id_map maps them to saved mesh/SIF IDs", i.e. the numbers below
# are the renumbered *saved-mesh* tags, empirically identified by matching
# each candidate tag's geometry (area, z-range) against diagnostic.json's
# per-face area_m2 values (rock_outer_support.faces) and the legacy
# single-wall mesh_manifest.json's UPSTREAM/DOWNSTREAM/CREST areas -- do not
# assume these numbers are stable across other three-body runs/mesh
# revisions without re-verifying the same way.
WALL_VOLUME_TAG = 1
BEDROCK_VOLUME_TAG = 2
FOUNDATION_VOLUME_TAG = 3
CREST_VOLUME_TAG = 5
FOUNDATION_ROCK_CONTACT_TAG = 2000
# Optional mortar fill on the wall's thickness steps (Elmer/regions/mortar_fill.py). It is
# exported as its own block ("tetra4_mortar", MED group MORTAR) and never as concrete, so
# concrete volume, material and stress reporting stay wall + foundation only.
MORTAR_FILL_VOLUME_TAG = 4

UPSTREAM_FACE_TAG = 1  # area ~3053 m^2, z in [-29, 0]; matches legacy UPSTREAM (~3132 m^2)
DOWNSTREAM_FACE_TAG = 2  # area ~2986 m^2, z in [-29, 0]; matches legacy DOWNSTREAM (~3063 m^2)
CREST_FACE_TAG = 3  # area ~655 m^2, z == 0 exactly (flat top); matches legacy CREST (~672 m^2)
ROCK_BOTTOM_FACE_TAG = 6  # area 41801.38 m^2, z == -87 exactly; matches diagnostic.json "bottom"
ROCK_SIDE_FACE_TAGS = (7, 8, 9, 10)  # areas 14770.65 (banks) x2 + 20572.98 (streams) x2

GRID_CELL_SIZE_M = 0.01
WELD_TOLERANCE_M = 1e-6

# MED/Code_Aster group names used for the wall/foundation discrete DIS_T
# spring elements (one SEG2 per node pair). Must match the names
# convert_three_body_to_med.py assigns to the level-(-2) cells it creates
# from the ``seg2_wall_foundation_springs``/``wall_foundation_tributary_area_m2``
# npz arrays below.
WALL_FOUNDATION_SPRING_GROUP = "WALL_FOUNDATION_SPRINGS"
WALL_FOUNDATION_SPRING_PREFIX = "SPR_WF_"

# The bedrock volume (inherited directly from Elmer's graded_bedrock.py mesh
# grading near the outer domain-truncation surface, far laterally from the
# dam) contains a small number of severely sliver tetrahedra -- element
# shape quality here is max_edge_length^3 / volume, which is <= ~93 for
# every CONCRETE element but reaches ~4800 for the worst BEDROCK elements
# (max/min edge ratio up to ~190:1). Code_Aster's MECA_STATIQUE solves
# "successfully" (ARRET NORMAL, no pivot/singularity diagnostic) on the full
# mesh but silently produces an all-NaN DEPL field -- confirmed by removing
# all loading except gravity and fully fixing every outer bedrock boundary,
# which still produced all-NaN displacements, ruling out the load functions
# and RIGI_PARASOL spring magnitude as the cause. Dropping bedrock
# tetrahedra above this quality threshold (~0.34% of bedrock cells; verified
# to leave the mesh a single connected component) is the documented fix;
# the dropped elements sit at the free bedrock top surface >50 m laterally
# from the dam, in the semi-infinite-domain truncation region, not the
# region being compared against Elmer.
BEDROCK_SLIVER_QUALITY_THRESHOLD = 50.0

# Even after dropping the worst-shaped slivers above, MECA_STATIQUE's MUMPS
# factorization still hits a "pivot nul ou presque nul" (FACTOR_11) exception
# at a handful of individual bedrock nodes. Root cause (confirmed by direct
# inspection of the mesh_arrays.npz): these are *free* bedrock nodes -- not on
# ROCK_BOTTOM/ROCK_SIDES (so they get no explicit DDL_IMPO/RIGI_PARASOL) and
# not shared with CONCRETE -- that are supported by only 1-2 tetrahedra in the
# whole mesh. A node whose entire stiffness connection to the rest of the
# structure runs through a single (or pair of) tetrahedra sits at the tip of
# Elmer's graded_bedrock.py mesh-grading transition and produces a
# near-singular local stiffness block regardless of that tet's own shape
# quality (raising BEDROCK_SLIVER_QUALITY_THRESHOLD alone just moves the
# failure to a different such node -- confirmed empirically: threshold 300
# failed at node 140520, threshold 150 failed at a different node, 135762).
# MIN_FREE_NODE_SUPPORT below drops any bedrock tetrahedra that are the
# sole/near-sole support of such a node; the node itself then has zero
# remaining elements and is pruned by the existing re-densification pass.
MIN_FREE_NODE_SUPPORT = 3


class MeshExportError(ValueError):
    """The source Gmsh file is missing an expected section or group."""


def _read_gmsh_ascii(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse a Gmsh 2.2 ASCII mesh with tetrahedra (type 4) and triangles
    (type 2) only. Returns (node_coords[N,3] 1-indexed-to-row-0 array,
    tet_node_ids[T,4], tet_tags[T], tri_node_ids[F,3], tri_tags[F])."""
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0

    def find(tag: str) -> int:
        nonlocal index
        while lines[index].strip() != tag:
            index += 1
        return index

    find("$Nodes")
    index += 1
    node_count = int(lines[index])
    index += 1
    coords = np.zeros((node_count + 1, 3), dtype=np.float64)  # row 0 unused (Gmsh IDs are 1-based)
    for row in range(node_count):
        parts = lines[index + row].split()
        node_id = int(parts[0])
        coords[node_id, 0] = float(parts[1])
        coords[node_id, 1] = float(parts[2])
        coords[node_id, 2] = float(parts[3])
    index += node_count

    find("$Elements")
    index += 1
    element_count = int(lines[index])
    index += 1
    tet_rows: list[list[int]] = []
    tet_tags: list[int] = []
    tri_rows: list[list[int]] = []
    tri_tags: list[int] = []
    for row in range(element_count):
        parts = lines[index + row].split()
        element_type = int(parts[1])
        tag_count = int(parts[2])
        tag = int(parts[3])
        node_ids = [int(value) for value in parts[3 + tag_count:]]
        if element_type == 4:
            tet_rows.append(node_ids)
            tet_tags.append(tag)
        elif element_type == 2:
            tri_rows.append(node_ids)
            tri_tags.append(tag)
    return coords, np.asarray(tet_rows, dtype=np.int64), np.asarray(tet_tags, dtype=np.int64), \
        np.asarray(tri_rows, dtype=np.int64), np.asarray(tri_tags, dtype=np.int64)


def _read_gmsh_mixed_ascii(path: Path):
    """Parse Gmsh TRI3/QUAD4 boundaries and TETRA4/HEXA8 volumes."""
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0

    def find(tag: str):
        nonlocal index
        while lines[index].strip() != tag:
            index += 1

    find("$Nodes")
    index += 1
    count = int(lines[index])
    index += 1
    coords = np.zeros((count + 1, 3), dtype=float)
    for row in range(count):
        fields = lines[index + row].split()
        node = int(fields[0])
        coords[node] = np.asarray(fields[1:4], dtype=float)
    index += count
    find("$Elements")
    index += 1
    count = int(lines[index])
    index += 1
    rows: dict[int, tuple[list, list, list]] = {
        2: ([], [], []), 3: ([], [], []), 4: ([], [], []), 5: ([], [], []),
    }
    for row_number in range(count):
        fields = lines[index + row_number].split()
        kind = int(fields[1])
        if kind not in rows:
            continue
        tag_count = int(fields[2])
        tag = int(fields[3])
        nodes = [int(value) for value in fields[3 + tag_count:]]
        rows[kind][0].append(nodes)
        rows[kind][1].append(tag)
        rows[kind][2].append(row_number)

    def packed(kind):
        cells, tags, source = rows[kind]
        return (np.asarray(cells, dtype=np.int64).reshape(-1, {2: 3, 3: 4, 4: 4, 5: 8}[kind]),
                np.asarray(tags, dtype=np.int64), np.asarray(source, dtype=np.int64))

    return coords, packed(5), packed(4), packed(2), packed(3)


def _weld_coincident_nodes(
    coords: np.ndarray, used_node_ids: np.ndarray,
    touches_wall: np.ndarray | None = None, touches_foundation: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return a remap array (indexed by original 1-based node id) sending every
    node to the lowest-numbered node id at the same coordinate (grid-bucket
    search, same technique as Aster/postprocess_baseline.py), plus the list
    of (wall_node_id, foundation_node_id) pairs that were deliberately left
    UNMERGED because they sit on the wall/foundation spring interface (see
    module docstring's "known, documented simplifications" -- this is the
    carve-out that lets that one interface be modelled with real DIS_T
    springs instead of being welded bonded like everything else).

    A coincident-node group is treated as a wall/foundation interface
    (unmerged, paired) only when it splits cleanly into nodes touched
    exclusively by WALL tetrahedra and nodes touched exclusively by
    FOUNDATION tetrahedra, with no third kind of member (e.g. a node also
    touching BEDROCK, or touching both WALL and FOUNDATION already). Any
    other group (including wall-internal-joint groups, where every member is
    WALL-only) is merged/bonded exactly as before.
    """
    remap = np.arange(coords.shape[0], dtype=np.int64)
    interface_pairs: list[tuple[int, int]] = []
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for node_id in used_node_ids:
        xyz = coords[node_id]
        key = tuple(np.floor(xyz / GRID_CELL_SIZE_M).astype(np.int64))
        buckets.setdefault(key, []).append(int(node_id))

    def neighbours(key: tuple[int, int, int]):
        kx, ky, kz = key
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    neighbour = (kx + dx, ky + dy, kz + dz)
                    if neighbour in buckets:
                        yield from buckets[neighbour]

    visited: set[int] = set()
    for node_id in used_node_ids:
        node_id = int(node_id)
        if node_id in visited:
            continue
        xyz = coords[node_id]
        key = tuple(np.floor(xyz / GRID_CELL_SIZE_M).astype(np.int64))
        group = [
            other for other in neighbours(key)
            if other not in visited and np.linalg.norm(coords[other] - xyz) <= WELD_TOLERANCE_M
        ]
        if not group:
            continue
        group = group + [node_id]
        for member in group:
            visited.add(member)

        if touches_wall is not None and touches_foundation is not None:
            wall_only = [n for n in group if touches_wall[n] and not touches_foundation[n]]
            foundation_only = [n for n in group if touches_foundation[n] and not touches_wall[n]]
            if wall_only and foundation_only and len(wall_only) + len(foundation_only) == len(group):
                canonical_wall = min(wall_only)
                canonical_foundation = min(foundation_only)
                for other in wall_only:
                    remap[other] = canonical_wall
                for other in foundation_only:
                    remap[other] = canonical_foundation
                interface_pairs.append((canonical_wall, canonical_foundation))
                continue

        canonical = min(group)
        for other in group:
            remap[other] = canonical
    return remap, interface_pairs


def _extract_boundary_triangles(tet_nodes: np.ndarray) -> np.ndarray:
    """Faces (as sorted node-id triples) that belong to exactly one
    tetrahedron in ``tet_nodes`` -- i.e. the exposed boundary surface of that
    (sub)set of tetrahedra, independent of any face-tag information."""
    if tet_nodes.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    faces = np.concatenate([
        tet_nodes[:, [0, 1, 2]], tet_nodes[:, [0, 1, 3]], tet_nodes[:, [0, 2, 3]], tet_nodes[:, [1, 2, 3]],
    ], axis=0)
    sorted_faces = np.sort(faces, axis=1)
    unique_faces, counts = np.unique(sorted_faces, axis=0, return_counts=True)
    return unique_faces[counts == 1]


def _extract_hexa_boundary_triangles(hex_nodes: np.ndarray) -> np.ndarray:
    if hex_nodes.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    quad_patterns = (
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0),
    )
    faces = np.concatenate([
        hex_nodes[:, pattern] for pattern in quad_patterns
    ], axis=0)
    sorted_faces = np.sort(faces, axis=1)
    oriented = {
        tuple(key): tuple(face)
        for face, key in zip(faces, sorted_faces)
    }
    unique_faces, counts = np.unique(
        sorted_faces, axis=0, return_counts=True
    )
    exterior = np.asarray([
        oriented[tuple(key)] for key in unique_faces[counts == 1]
    ], dtype=np.int64)
    if not len(exterior):
        return np.empty((0, 3), dtype=np.int64)
    triangles = []
    for face in exterior:
        start = int(np.argmin(face))
        a, b, c, d = np.roll(face, -start)
        triangles.extend(((a, b, c), (a, c, d)))
    return np.sort(np.asarray(triangles, dtype=np.int64), axis=1)


def _foundation_contains_bedrock_centroids(
    points: np.ndarray,
    foundation_hex: np.ndarray,
    bedrock_tet: np.ndarray,
) -> np.ndarray:
    """Return bedrock cells whose centroid lies inside a foundation HEXA8."""
    if not len(foundation_hex) or not len(bedrock_tet):
        return np.zeros(len(bedrock_tet), dtype=bool)
    from scipy.spatial import cKDTree

    patterns = np.asarray([
        (0, 1, 2, 6), (0, 2, 3, 6),
        (0, 4, 5, 6), (0, 5, 1, 6),
        (0, 3, 7, 6), (0, 7, 4, 6),
    ])
    foundation_centres = points[foundation_hex].mean(axis=1)
    bedrock_centres = points[bedrock_tet].mean(axis=1)
    queries = bedrock_centres
    query_cells = np.arange(len(bedrock_tet))
    candidates = cKDTree(foundation_centres).query(
        queries, k=min(12, len(foundation_hex))
    )[1]
    if candidates.ndim == 1:
        candidates = candidates[:, None]
    inside = np.zeros(len(bedrock_tet), dtype=bool)
    for foundation_id in range(len(foundation_hex)):
        rows = np.flatnonzero(
            np.any(candidates == foundation_id, axis=1)
        )
        if not len(rows):
            continue
        selected = queries[rows]
        found = np.zeros(len(rows), dtype=bool)
        for tetrahedron in points[foundation_hex[foundation_id][patterns]]:
            barycentric = np.linalg.solve(
                (tetrahedron[1:] - tetrahedron[0]).T,
                np.broadcast_to(
                    (selected - tetrahedron[0]).T,
                    (3, len(selected)),
                ),
            ).T
            found |= (
                (barycentric.min(axis=1) > 1e-7)
                & (barycentric.sum(axis=1) < 1. - 1e-7)
            )
        inside[query_cells[rows]] |= found

    bedrock_centres = points[bedrock_tet].mean(axis=1)
    near_bedrock = cKDTree(bedrock_centres).query(
        foundation_centres, k=min(20, len(bedrock_tet))
    )[1]
    if near_bedrock.ndim == 1:
        near_bedrock = near_bedrock[:, None]
    for foundation_id, candidates in enumerate(near_bedrock):
        point = foundation_centres[foundation_id]
        for bedrock_id in candidates:
            tetrahedron = points[bedrock_tet[int(bedrock_id)]]
            try:
                barycentric = np.linalg.solve(
                    (tetrahedron[1:] - tetrahedron[0]).T,
                    point - tetrahedron[0],
                )
            except np.linalg.LinAlgError:
                continue
            if (
                barycentric.min() > 1e-7
                and barycentric.sum() < 1. - 1e-7
            ):
                inside[int(bedrock_id)] = True
                break
    return inside


def _bedrock_cells_in_foundation_trench(
    points: np.ndarray,
    foundation_hex: np.ndarray,
    bedrock_tet: np.ndarray,
) -> np.ndarray:
    """Cells occupying the vertical prism removed for the foundation trench."""
    if not len(foundation_hex) or not len(bedrock_tet):
        return np.zeros(len(bedrock_tet), dtype=bool)
    from scipy.spatial import cKDTree

    foundation_xy = points[foundation_hex, :2]
    foundation_centres = foundation_xy.mean(axis=1)
    bedrock_centres = points[bedrock_tet].mean(axis=1)
    candidates = cKDTree(foundation_centres).query(
        bedrock_centres[:, :2], k=min(12, len(foundation_hex))
    )[1]
    if candidates.ndim == 1:
        candidates = candidates[:, None]
    inside = np.zeros(len(bedrock_tet), dtype=bool)

    def within_polygon_xy(point: np.ndarray, polygon: np.ndarray) -> bool:
        crossings = False
        previous = polygon[-1]
        for current in polygon:
            if (current[1] > point[1]) != (previous[1] > point[1]):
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

    bottom_z = points[foundation_hex, 2].min(axis=1)
    top_z = points[foundation_hex, 2].max(axis=1)
    for bedrock_id, nearby in enumerate(candidates):
        centre = bedrock_centres[bedrock_id]
        for foundation_id in nearby:
            polygon = foundation_xy[int(foundation_id), [0, 1, 2, 3]]
            if (
                centre[2] >= bottom_z[int(foundation_id)] - 1e-8
                and centre[2] <= top_z[int(foundation_id)] + 1e-8
                and within_polygon_xy(centre[:2], polygon)
            ):
                inside[bedrock_id] = True
                break
    return inside


def _wall_foundation_tributary_areas(
    coords: np.ndarray, wall_tet_nodes: np.ndarray, wall_interface_nodes: set[int],
) -> dict[int, float]:
    """Lumped nodal tributary area (m^2) for each wall-side interface node,
    computed from the WALL body's own exposed boundary faces restricted to
    the wall/foundation interface (i.e. excluding UPSTREAM/DOWNSTREAM/CREST/
    wall-internal-joint faces, which don't touch any foundation-only node).
    This mirrors how Elmer's Mortar BC integrates a surface traction
    coefficient (N/m^3) over the boundary mesh to get a nodal force; here we
    lump it the same way medcoupling/Code_Aster's own mass-lumped spring
    elements would, so that DIS_T stiffness = spring_n_per_m3 * tributary_area_m2."""
    boundary_faces = _extract_boundary_triangles(wall_tet_nodes)
    areas: dict[int, float] = {}
    for face in boundary_faces:
        if not all(int(n) in wall_interface_nodes for n in face):
            continue
        p0, p1, p2 = coords[face[0]], coords[face[1]], coords[face[2]]
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        for n in face:
            areas[int(n)] = areas.get(int(n), 0.0) + area / 3.0
    return areas


def _drop_sliver_tetrahedra(coords: np.ndarray, cells: np.ndarray, quality_threshold: float) -> tuple[np.ndarray, int]:
    """Remove tetrahedra whose shape quality (max edge length cubed / volume,
    a scale-invariant degeneracy measure) exceeds ``quality_threshold``.
    Returns the filtered cell array and the number of cells dropped. See
    ``BEDROCK_SLIVER_QUALITY_THRESHOLD``'s docstring for why this is needed."""
    p0, p1, p2, p3 = coords[cells[:, 0]], coords[cells[:, 1]], coords[cells[:, 2]], coords[cells[:, 3]]
    edge_pairs = ((p0, p1), (p0, p2), (p0, p3), (p1, p2), (p1, p3), (p2, p3))
    max_edge = np.max([np.linalg.norm(a - b, axis=1) for a, b in edge_pairs], axis=0)
    volume = np.abs(np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))) / 6.0
    quality = max_edge**3 / np.maximum(volume, 1e-300)
    keep = quality <= quality_threshold
    return cells[keep], int((~keep).sum())


def _prune_weakly_supported_free_nodes(
    bedrock_cells: np.ndarray, concrete_cells: np.ndarray, protected_mask: np.ndarray,
    min_support: int, node_count: int,
    protected_cells: np.ndarray | None = None,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Iteratively drop bedrock tetrahedra that are the sole/near-sole
    support of a free (non-boundary, non-concrete) node. See
    ``MIN_FREE_NODE_SUPPORT``'s docstring for why this is needed. Converges
    quickly in practice (a handful of iterations) since each pass only
    removes elements, never adds them."""
    concrete_mask = np.zeros(node_count, dtype=bool)
    concrete_mask[np.unique(concrete_cells.ravel())] = True
    total_dropped = 0
    retained = np.ones(len(bedrock_cells), dtype=bool)
    if protected_cells is None:
        protected_cells = np.zeros(len(bedrock_cells), dtype=bool)
    else:
        protected_cells = np.asarray(protected_cells, dtype=bool).copy()
        if protected_cells.shape != (len(bedrock_cells),):
            raise ValueError(
                "Protected bedrock cells must match the input cell count"
            )
    while True:
        counts = np.zeros(node_count, dtype=np.int64)
        for col in range(4):
            np.add.at(counts, bedrock_cells[:, col], 1)
        free = (counts > 0) & ~concrete_mask & ~protected_mask
        weak_nodes = free & (counts < min_support)
        if not weak_nodes.any():
            return bedrock_cells, total_dropped, retained
        touches_weak = (
            np.any(weak_nodes[bedrock_cells], axis=1)
            & ~protected_cells
        )
        if not touches_weak.any():
            return bedrock_cells, total_dropped, retained
        total_dropped += int(touches_weak.sum())
        live_indices = np.flatnonzero(retained)
        retained[live_indices[touches_weak]] = False
        bedrock_cells = bedrock_cells[~touches_weak]
        protected_cells = protected_cells[~touches_weak]


def _coordinate_face_key(
    points: np.ndarray, face
) -> tuple[tuple[float, float, float], ...]:
    return tuple(sorted(
        tuple(np.round(np.asarray(points[int(node)], dtype=float), 9))
        for node in face
    ))


def _matching_contact_surface(
    points: np.ndarray,
    expected_faces: np.ndarray,
    bedrock_faces: np.ndarray,
    *,
    relative_area_tolerance: float = 5.0e-3,
    relative_missing_node_tolerance: float = 1.0e-3,
) -> tuple[bool, dict[str, object]]:
    expected = {
        _coordinate_face_key(points, face)
        for face in np.asarray(expected_faces, dtype=np.int64)
    }
    actual_faces = np.asarray(bedrock_faces, dtype=np.int64)
    actual = {
        _coordinate_face_key(points, face)
        for face in actual_faces
    }
    resolved = expected & actual
    by_edge = {}
    for face in expected:
        for edge in (
            tuple(sorted((face[0], face[1]))),
            tuple(sorted((face[0], face[2]))),
            tuple(sorted((face[1], face[2]))),
        ):
            by_edge.setdefault(edge, []).append(face)
    for faces in by_edge.values():
        for left_index, left in enumerate(faces):
            for right in faces[left_index + 1:]:
                quad = set(left) | set(right)
                if len(quad) != 4:
                    continue
                alternative = {
                    tuple(sorted(candidate))
                    for candidate in (
                        tuple(quad - {omitted})
                        for omitted in quad
                    )
                } - {left, right}
                if alternative <= actual:
                    resolved.update((left, right))

    expected_nodes = {node for face in expected for node in face}
    actual_nodes = {node for face in actual for node in face}
    missing_nodes = expected_nodes - actual_nodes
    actual_coordinates = np.asarray(list(actual_nodes), dtype=float)
    missing_coordinates = [
        np.asarray(node, dtype=float) for node in sorted(missing_nodes)
    ]
    nearest = []
    for coordinate in missing_coordinates:
        if not len(actual_coordinates):
            nearest.append({"coordinate": coordinate.tolist(), "distance_m": None})
            continue
        distances = np.linalg.norm(actual_coordinates - coordinate, axis=1)
        nearest.append({
            "coordinate": coordinate.tolist(),
            "nearest_coordinate": actual_coordinates[int(distances.argmin())].tolist(),
            "distance_m": float(distances.min()),
        })

    def area(faces):
        return sum(
            0.5 * float(np.linalg.norm(np.cross(
                np.asarray(face[1]) - np.asarray(face[0]),
                np.asarray(face[2]) - np.asarray(face[0]),
            )))
            for face in faces
        )

    expected_area = area(expected)
    actual_area = area(resolved)
    area_coverage = actual_area / max(expected_area, 1.0e-12)
    missing_node_fraction = len(missing_nodes) / max(
        len(expected_nodes), 1
    )
    return (
        area_coverage >= 1.0 - relative_area_tolerance
        and area_coverage <= 1.0 + relative_area_tolerance
        and missing_node_fraction <= relative_missing_node_tolerance,
        {
        "expected_faces": len(expected),
        "resolved_faces": len(resolved),
        "bedrock_faces": len(actual),
        "missing_nodes": len(missing_nodes),
        "missing_node_fraction": missing_node_fraction,
        "missing_node_geometry": nearest,
        "expected_area_m2": expected_area,
        "bedrock_area_m2": actual_area,
        "area_coverage": area_coverage,
        },
    )


def _retained_support(
    dense: np.ndarray, source_nodes: np.ndarray, source_matrices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop only orphan support records whose source node owns no volume cell."""
    mapped = np.asarray(dense[source_nodes], dtype=np.int64)
    matrices = np.asarray(source_matrices, dtype=float)
    if len(matrices) != len(source_nodes):
        raise MeshExportError("Outer-support node/matrix lengths differ")
    valid = mapped >= 0
    retained_nodes, retained_matrices = mapped[valid], matrices[valid]
    if not len(retained_nodes):
        raise MeshExportError("No retained nodes remain for outer rock support")
    return retained_nodes, retained_matrices


def _export_native_mixed(output_dir: Path, source_mesh: Path) -> dict:
    """Export native HEXA8 wall with conforming foundation/bedrock volumes."""
    coords, (hexes, hex_tags, hex_rows), (tets, tet_tags, tet_rows), \
        (tris, tri_tags, tri_rows), (quads, quad_tags, quad_rows) = _read_gmsh_mixed_ascii(source_mesh)
    wall = hexes[hex_tags == WALL_VOLUME_TAG]
    tet_wall = tets[tet_tags == WALL_VOLUME_TAG]
    tet_wall_rows = tet_rows[tet_tags == WALL_VOLUME_TAG]
    hex_bedrock = hexes[hex_tags == BEDROCK_VOLUME_TAG]
    hex_bedrock_rows = hex_rows[hex_tags == BEDROCK_VOLUME_TAG]
    hex_foundation = hexes[hex_tags == FOUNDATION_VOLUME_TAG]
    hex_foundation_rows = hex_rows[hex_tags == FOUNDATION_VOLUME_TAG]
    tet_foundation = tets[tet_tags == FOUNDATION_VOLUME_TAG]
    tet_foundation_rows = tet_rows[tet_tags == FOUNDATION_VOLUME_TAG]
    hex_crest = hexes[hex_tags == CREST_VOLUME_TAG]
    hex_crest_rows = hex_rows[hex_tags == CREST_VOLUME_TAG]
    tet_crest = tets[tet_tags == CREST_VOLUME_TAG]
    tet_crest_rows = tet_rows[tet_tags == CREST_VOLUME_TAG]
    tet_bedrock = tets[tet_tags == BEDROCK_VOLUME_TAG]
    tet_bedrock_rows = tet_rows[tet_tags == BEDROCK_VOLUME_TAG]
    if not len(wall) or not (len(hex_foundation) or len(tet_foundation)):
        raise MeshExportError(
            "Native mesh requires HEXA8 wall and foundation HEXA8/TETRA4 cells"
        )
    wall_rows = hex_rows[hex_tags == WALL_VOLUME_TAG]
    diagnostic_path = source_mesh.parent / "diagnostic.json"
    if not diagnostic_path.is_file():
        raise MeshExportError("Native mixed export requires source diagnostic.json")
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    source_config_path = source_mesh.parent / "config.json"
    if not source_config_path.is_file():
        raise MeshExportError("Native mixed export requires source config.json")
    from Elmer.model_config import bedrock_analysis_mode, concrete_hexahedral_order
    source_configuration = json.loads(
        source_config_path.read_text(encoding="utf-8")
    )
    analysis_mode = bedrock_analysis_mode(source_configuration)
    hexahedral_order = concrete_hexahedral_order(
        source_configuration["geometry"]
    )
    rock_bottom_tag: int | None = None
    rock_side_tags: tuple[int, ...] = ()
    if analysis_mode == "full_volume":
        boundary_id_map = diagnostic.get("boundary_id_map", {})
        try:
            rock_bottom_tag = int(boundary_id_map["10"])
            rock_side_tags = tuple(
                int(boundary_id_map[str(tag)]) for tag in (13, 14, 15, 16)
            )
        except (KeyError, TypeError, ValueError) as error:
            raise MeshExportError(
                "Full-volume source diagnostic lacks a complete rock "
                "outer-boundary tag map"
            ) from error
    if analysis_mode == "full_volume":
        if bool(len(hex_bedrock)) == bool(len(tet_bedrock)):
            raise MeshExportError(
                "Full-volume native mesh requires exactly one bedrock cell topology"
            )
        saved_contact_tag = diagnostic.get("boundary_id_map", {}).get(
            str(FOUNDATION_ROCK_CONTACT_TAG)
        )
        if saved_contact_tag is None:
            raise MeshExportError(
                "Source mesh lacks the tagged foundation/bedrock contact"
            )
        source_foundation_rock_contact = tris[
            tri_tags == int(saved_contact_tag)
        ]
        if not len(source_foundation_rock_contact):
            raise MeshExportError(
                "Tagged foundation/bedrock contact has no triangles"
            )
    else:
        if len(hex_bedrock) or len(tet_bedrock):
            raise MeshExportError(
                "Elastic-layer native mesh unexpectedly contains bedrock volume cells"
            )
        source_foundation_rock_contact = np.empty(
            (0, 3), dtype=np.int64
        )
    source_contact_faces = [
        frozenset(map(int, face))
        for face in source_foundation_rock_contact
    ]
    locked_contact_faces = set(source_contact_faces)
    contact_index_by_edge: dict[frozenset[int], list[frozenset[int]]] = {}
    for face in source_contact_faces:
        vertices = sorted(face)
        for edge in (
            frozenset(vertices[:2]),
            frozenset((vertices[0], vertices[2])),
            frozenset(vertices[1:]),
        ):
            contact_index_by_edge.setdefault(edge, []).append(face)
    for edge_faces in contact_index_by_edge.values():
        for left_index, left in enumerate(edge_faces):
            for right in edge_faces[left_index + 1:]:
                quad = sorted(left | right)
                if len(quad) != 4:
                    continue
                locked_contact_faces.update(
                    frozenset(triangle)
                    for triangle in (
                        quad[:3],
                        quad[:2] + quad[3:],
                        quad[0:1] + quad[2:],
                        quad[1:],
                    )
                )
    locked_face_patterns = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    locked_contact_nodes = {
        int(node_id)
        for face in locked_contact_faces
        for node_id in face
    }
    locked_contact_coordinates = {
        tuple(np.round(coords[int(node_id)], 9))
        for node_id in locked_contact_nodes
    }
    locked_contact_coordinate_nodes = {
        int(node_id)
        for node_id, point in enumerate(coords)
        if tuple(np.round(point, 9)) in locked_contact_coordinates
    }
    protected_bedrock_cells = np.asarray([
        any(
            frozenset(map(int, cell[list(pattern)])) in locked_contact_faces
            for pattern in locked_face_patterns
        )
        or any(
            int(node_id) in locked_contact_coordinate_nodes
            for node_id in cell
        )
        for cell in tet_bedrock
    ], dtype=bool)
    removed_foundation_connectors = 0
    # The connector cells are deliberately retained: removing them makes the
    # foundation a collection of edge-touching solids and Code_Aster rejects
    # the disconnected 3-D model. They are reported separately from the
    # quantized requested depth.
    concrete_for_support = np.concatenate((
        wall.ravel(),
        tet_wall.ravel(),
        hex_crest.ravel(),
        tet_crest.ravel(),
        hex_foundation.ravel(),
        tet_foundation.ravel(),
    )).reshape(-1, 1)
    protected_mask = np.zeros(len(coords), dtype=bool)
    protected_mask[np.unique(concrete_for_support)] = True
    protected_mask[np.asarray(
        sorted(locked_contact_coordinate_nodes), dtype=np.int64
    )] = True
    if rock_bottom_tag is not None:
        outer_tags = (rock_bottom_tag, *rock_side_tags)
        protected_mask[np.unique(tris[np.isin(tri_tags, outer_tags)])] = True
        protected_mask[np.unique(quads[np.isin(quad_tags, outer_tags)])] = True
    trench_bedrock_dropped = 0
    for _ in range(12):
        trench_cells = _bedrock_cells_in_foundation_trench(
            coords,
            hex_foundation,
            tet_bedrock,
        )
        trench_cells |= _foundation_contains_bedrock_centroids(
            coords,
            hex_foundation,
            tet_bedrock,
        )
        if len(protected_bedrock_cells):
            trench_cells &= ~protected_bedrock_cells
        removed = int(trench_cells.sum())
        trench_bedrock_dropped += removed
        if not removed:
            break
        tet_bedrock = tet_bedrock[~trench_cells]
        tet_bedrock_rows = tet_bedrock_rows[~trench_cells]
        protected_bedrock_cells = protected_bedrock_cells[~trench_cells]
    bedrock_slivers_dropped = 0
    if len(tet_bedrock):
        for _ in range(24):
            p = coords[tet_bedrock]
            maximum_edge = np.max([
                np.linalg.norm(p[:, first] - p[:, second], axis=1)
                for first, second in (
                    (0, 1), (0, 2), (0, 3),
                    (1, 2), (1, 3), (2, 3),
                )
            ], axis=0)
            cell_volume = np.abs(np.einsum(
                "ij,ij->i",
                np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
                p[:, 3] - p[:, 0],
            )) / 6.
            cell_quality = maximum_edge ** 3 / np.maximum(
                cell_volume, 1e-300
            )
            support_counts = np.bincount(
                tet_bedrock.ravel(), minlength=len(coords)
            )
            bad_quality_by_node = np.ones(len(coords), dtype=bool)
            for cell_id, cell in enumerate(tet_bedrock):
                if cell_quality[cell_id] <= 2000.:
                    bad_quality_by_node[cell] = False
            poor_tips = (
                (support_counts > 0)
                & (support_counts <= 3)
                & ~protected_mask
                & bad_quality_by_node
            )
            remove = (
                np.any(poor_tips[tet_bedrock], axis=1)
                & ~protected_bedrock_cells
            )
            count = int(remove.sum())
            if not count:
                break
            bedrock_slivers_dropped += count
            tet_bedrock = tet_bedrock[~remove]
            tet_bedrock_rows = tet_bedrock_rows[~remove]
            protected_bedrock_cells = protected_bedrock_cells[~remove]
    concrete_cells = np.concatenate((
        wall.ravel(), tet_wall.ravel(), hex_foundation.ravel(),
        tet_foundation.ravel(), hex_crest.ravel(), tet_crest.ravel(),
    )).reshape(-1, 1)
    tet_bedrock, weak_bedrock_dropped, retained_bedrock = (
        _prune_weakly_supported_free_nodes(
            tet_bedrock,
            concrete_cells,
            protected_mask,
            MIN_FREE_NODE_SUPPORT,
            len(coords),
            protected_bedrock_cells,
        )
    )
    tet_bedrock_rows = tet_bedrock_rows[retained_bedrock]
    protected_bedrock_cells = protected_bedrock_cells[retained_bedrock]
    buried_bedrock = _foundation_contains_bedrock_centroids(
        coords,
        hex_foundation,
        tet_bedrock,
    )
    buried_bedrock &= ~protected_bedrock_cells
    if np.any(buried_bedrock):
        if len(protected_bedrock_cells):
            buried_bedrock &= ~protected_bedrock_cells
        tet_bedrock = tet_bedrock[~buried_bedrock]
        tet_bedrock_rows = tet_bedrock_rows[~buried_bedrock]
        protected_bedrock_cells = protected_bedrock_cells[~buried_bedrock]
        trench_bedrock_dropped += int(buried_bedrock.sum())
        buried_bedrock = _foundation_contains_bedrock_centroids(
            coords,
            hex_foundation,
            tet_bedrock,
        )
        buried_bedrock &= ~protected_bedrock_cells
    if np.any(buried_bedrock):
        examples = np.flatnonzero(buried_bedrock)[:8].tolist()
        raise MeshExportError(
            "Bedrock occupies the foundation trench: "
            f"{int(buried_bedrock.sum())} tetrahedra have centroids inside "
            f"foundation HEXA8 cells; examples={examples}"
        )
    unknown = hex_tags[~np.isin(
        hex_tags, (
            WALL_VOLUME_TAG, FOUNDATION_VOLUME_TAG, CREST_VOLUME_TAG,
            BEDROCK_VOLUME_TAG,
        )
    )]
    if len(unknown):
        raise MeshExportError(f"Unexpected hexa tags in native mixed mesh: {sorted(set(unknown))}")
    unknown = tet_tags[~np.isin(
        tet_tags, (WALL_VOLUME_TAG, FOUNDATION_VOLUME_TAG,
                   CREST_VOLUME_TAG, BEDROCK_VOLUME_TAG,
                   MORTAR_FILL_VOLUME_TAG)
    )]
    if len(unknown):
        raise MeshExportError(f"Unexpected tetra tags in native mixed mesh: {sorted(set(unknown))}")
    kept = np.unique(np.concatenate((
        wall.ravel(),
        tet_wall.ravel(),
        hex_crest.ravel(),
        tet_crest.ravel(),
        hex_foundation.ravel(),
        tet_foundation.ravel(),
        (hex_bedrock if len(hex_bedrock) else tet_bedrock).ravel(),
    ), dtype=np.int64))
    dense = np.full(len(coords), -1, dtype=np.int64)
    dense[kept] = np.arange(len(kept))
    nodes = coords[kept]
    wall = dense[wall]
    tet_wall = dense[tet_wall]
    hex_crest = dense[hex_crest]
    tet_crest = dense[tet_crest]
    hex_foundation = dense[hex_foundation]
    tet_foundation = dense[tet_foundation]
    hex_bedrock = dense[hex_bedrock]
    tet_bedrock = dense[tet_bedrock]
    tri = dense[tris] if len(tris) else np.empty((0, 3), dtype=np.int64)
    quad = dense[quads] if len(quads) else np.empty((0, 4), dtype=np.int64)
    face_rows = {}
    for width, values, tags, names in (
        (3, tri, tri_tags, ("tri3_upstream", "tri3_downstream", "tri3_crest",
                            "tri3_rock_bottom", "tri3_rock_sides")),
        (4, quad, quad_tags, ("quad4_upstream", "quad4_downstream", "quad4_crest",
                              "quad4_rock_bottom", "quad4_rock_sides")),
    ):
        for name, selected in (
            (names[0], tags == UPSTREAM_FACE_TAG), (names[1], tags == DOWNSTREAM_FACE_TAG),
            (names[2], tags == CREST_FACE_TAG),
            (names[3], tags == rock_bottom_tag
             if rock_bottom_tag is not None else np.zeros(len(tags), dtype=bool)),
            (names[4], np.isin(tags, rock_side_tags)),
        ):
            face_rows[name] = values[selected] if len(values) else np.empty((0, width), dtype=np.int64)
    for name, faces in face_rows.items():
        if len(faces):
            face_rows[name] = faces[np.all(faces >= 0, axis=1)]

    for name in ("tri3_upstream", "tri3_downstream", "tri3_crest",
                 "quad4_upstream", "quad4_downstream", "quad4_crest"):
        face_rows[name] = _exterior_concrete_faces(
            face_rows[name],
            (wall, tet_wall, hex_crest, tet_crest),
        )

    from Aster.source_contract import source_springs
    if len(quads):
        quad_triangles = np.concatenate((
            quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]
        ))
        spring_tris = np.concatenate((tris, quad_triangles))
        spring_tags = np.concatenate((tri_tags, quad_tags, quad_tags))
    else:
        spring_tris, spring_tags = tris, tri_tags
    contract = source_springs(source_mesh, coords, spring_tris, spring_tags)
    pairs = dense[contract["pairs"]]
    invalid_pairs = np.flatnonzero(np.any(pairs < 0, axis=1))
    if len(invalid_pairs):
        examples = [
            {
                "spring": int(row),
                "interface": str(contract["interfaces"][row]),
                "source_nodes": [int(value) for value in contract["pairs"][row]],
            }
            for row in invalid_pairs[:8]
        ]
        raise MeshExportError(
            "Wall/foundation spring endpoints do not belong to retained volume "
            f"cells; invalid_springs={len(invalid_pairs)}, examples={examples}"
        )
    dense_joint_slave = dense[contract["joint_slave_tri3"]]
    foundation_boundary_blocks = []
    if len(hex_foundation):
        foundation_boundary_blocks.append(
            _extract_hexa_boundary_triangles(hex_foundation)
        )
    if len(tet_foundation):
        foundation_boundary_blocks.append(
            _extract_boundary_triangles(tet_foundation)
        )
    foundation_boundary = (
        np.unique(np.concatenate(foundation_boundary_blocks), axis=0)
        if foundation_boundary_blocks else np.empty((0, 3), dtype=np.int64)
    )
    if len(hex_bedrock):
        bedrock_boundary = _extract_hexa_boundary_triangles(hex_bedrock)
    else:
        bedrock_boundary = _extract_boundary_triangles(tet_bedrock)
    bedrock_boundary_keys = set(map(tuple, bedrock_boundary.tolist()))
    for name in (
        "tri3_upstream", "tri3_downstream", "tri3_crest",
        "quad4_upstream", "quad4_downstream", "quad4_crest",
    ):
        rows = np.asarray(face_rows[name], dtype=np.int64)
        if not len(rows):
            continue
        if rows.shape[1] == 3:
            face_keys = rows
        else:
            face_keys = np.concatenate((rows[:, [0, 1, 2]], rows[:, [0, 2, 3]]))
        if rows.shape[1] == 3:
            touches_rock = np.asarray([
                tuple(sorted(face)) in bedrock_boundary_keys for face in rows
            ], dtype=bool)
        else:
            half = len(rows)
            flags = np.asarray([
                tuple(sorted(face)) in bedrock_boundary_keys for face in face_keys
            ], dtype=bool)
            touches_rock = flags[:half] | flags[half:]
        face_rows[name] = rows[~touches_rock]
    source_contact = np.asarray(
        sorted(set(map(tuple, np.sort(
            dense[source_foundation_rock_contact], axis=1
        ).tolist()))),
        dtype=np.int64,
    ).reshape(-1, 3)
    foundation_bedrock_contact_coverage = None
    if len(foundation_boundary) and len(bedrock_boundary):
        retained_contact_keys = set(map(
            tuple, foundation_boundary.tolist()
        )) & set(map(tuple, source_contact.tolist()))
        expected_keys = retained_contact_keys
        contact_matches, contact_diagnostics = _matching_contact_surface(
            nodes,
            np.asarray(sorted(expected_keys), dtype=np.int64).reshape(-1, 3),
            bedrock_boundary,
            relative_area_tolerance=1.0e-2,
        )
        if not contact_matches:
            raise MeshExportError(
                "Trench cutting removed a tagged foundation/bedrock contact "
                "surface; "
                f"bedrock_cells_removed={trench_bedrock_dropped}, "
                f"weak_cells_removed={weak_bedrock_dropped}, "
                f"contact_diagnostics={contact_diagnostics}"
            )
        foundation_bedrock_contact_coverage = contact_diagnostics
        foundation_rock_contact = np.asarray(
            sorted(expected_keys), dtype=np.int64
        ).reshape(-1, 3)
    else:
        foundation_rock_contact = np.empty((0, 3), dtype=np.int64)
    if (len(hex_bedrock) or len(tet_bedrock)) and not len(foundation_rock_contact):
        raise MeshExportError(
            "Native foundation and bedrock do not share an exact contact mesh"
        )
    wall_boundary = _extract_hexa_boundary_triangles(wall)
    if len(tet_wall):
        wall_boundary = np.unique(np.concatenate((
            wall_boundary, _extract_boundary_triangles(tet_wall)
        )), axis=0)
    wall_bedrock_faces = (
        set(map(tuple, wall_boundary.tolist()))
        & set(map(tuple, bedrock_boundary.tolist()))
    )
    wall_bedrock_nodes = set(np.concatenate((
        wall.ravel(), tet_wall.ravel()
    ))) & set(
        (
            hex_bedrock if len(hex_bedrock) else tet_bedrock
        ).ravel()
    )
    if wall_bedrock_faces:
        raise MeshExportError(
            "Wall shares a face directly with bedrock: "
            f"shared_nodes={len(wall_bedrock_nodes)}, "
            f"shared_faces={len(wall_bedrock_faces)}"
        )
    foundation_bedrock_nodes = set(np.concatenate((
        hex_foundation.ravel(), tet_foundation.ravel(),
    ))) & set(
        (hex_bedrock if len(hex_bedrock) else tet_bedrock).ravel()
    )
    wall_foundation_points = nodes[dense_joint_slave]
    foundation_bedrock_points = nodes[foundation_rock_contact]
    wall_foundation_treads = np.ptp(
        wall_foundation_points[:, :, 2], axis=1
    ) <= 1e-8
    foundation_bedrock_treads = np.ptp(
        foundation_bedrock_points[:, :, 2], axis=1
    ) <= 1e-8
    wall_contact_overlay = dense_joint_slave
    support_nodes, support_matrices = _retained_support(
        dense, contract["support_nodes"], contract["support_matrices"],
    )
    if hexahedral_order == 20:
        from Aster.hexa20 import elevate_hexa8, elevate_quad4
        elevated = elevate_hexa8(nodes, (wall, hex_crest, hex_foundation))
        nodes = elevated.nodes
        wall, hex_crest, hex_foundation = elevated.blocks
        elevated_faces = {}
        for name, rows in face_rows.items():
            if name in (
                "quad4_upstream", "quad4_downstream", "quad4_crest"
            ) and len(rows):
                elevated_faces[name.replace("quad4_", "quad8_")] = (
                    elevate_quad4(rows, elevated.edge_nodes)
                )
            else:
                elevated_faces[name] = rows
        face_rows = elevated_faces
        source_node_ids = np.concatenate((
            np.asarray(kept, dtype=np.int64),
            np.full(len(elevated.added_node_edges), -1, dtype=np.int64),
        ))
    else:
        source_node_ids = np.asarray(kept, dtype=np.int64)
    arrays = {
        "nodes": nodes,
        "tetra4_wall": tet_wall,
        "tetra4_crest": tet_crest,
        "tetra4_foundation": tet_foundation,
        "hexa8_bedrock": hex_bedrock,
        "tetra4_bedrock": tet_bedrock,
        **(
            {
                "hexa20_wall": wall,
                "hexa20_foundation": hex_foundation,
                "hexa20_crest": hex_crest,
            }
            if hexahedral_order == 20
            else {
                "hexa8_wall": wall,
                "hexa8_foundation": hex_foundation,
                "hexa8_crest": hex_crest,
            }
        ),
        **face_rows,
        "poi1_rock_bottom_nodes": np.unique(np.concatenate((
            face_rows["tri3_rock_bottom"].ravel(), face_rows["quad4_rock_bottom"].ravel()
        ))).astype(np.int64),
        "seg2_wall_foundation_springs": pairs,
        "wall_foundation_tributary_area_m2": contract["areas"],
        "interface_stiffness_n_per_m": contract["stiffness"],
        "interface_names": np.asarray(contract["interfaces"]),
        "joint_slave_tri3": dense[contract["joint_slave_tri3"]],
        "joint_master_tri3": dense[contract["joint_master_tri3"]],
        "tri3_wall_foundation_contact": wall_contact_overlay,
        "tri3_foundation_bedrock_contact": foundation_rock_contact,
        "joint_coefficients_n_per_m3": contract["joint_coefficients_n_per_m3"],
        "support_nodes": support_nodes,
        "support_matrices_n_per_m": support_matrices,
        "source_cell_rows": np.concatenate((
            hex_rows[hex_tags == WALL_VOLUME_TAG],
            tet_wall_rows,
            hex_crest_rows,
            tet_crest_rows,
            hex_foundation_rows,
            tet_foundation_rows,
            hex_bedrock_rows,
            tet_bedrock_rows,
        )),
        "source_node_ids": source_node_ids,
        "compact_spring_groups": np.array(True),
        "concrete_hexahedral_order": np.array(hexahedral_order, dtype=np.int64),
    }
    if contract["bedrock_analysis_mode"] == "elastic_layer":
        from Aster.support_trace import add_consistent_support
        add_consistent_support(
            arrays,
            dense[contract["support_faces"]],
            contract["support_face_tensors_n_per_m3"],
        )
    element_body_report = None
    source_configuration = json.loads(Path(contract["source_config"]).read_text(
        encoding="utf-8"
    ))
    from Elmer.model_config import wall_element_joint_support
    element_support = wall_element_joint_support(
        source_configuration["geometry"]["wall"]
    )
    if element_support is not None:
        from Aster.wall_element_bodies import split_wall_into_element_bodies
        arrays, element_body_report = split_wall_into_element_bodies(
            arrays, element_support["spring_n_per_m3"]
        )
        nodes = np.asarray(arrays["nodes"], dtype=float)
        wall = np.asarray(
            arrays.get("hexa8_wall", arrays.get("hexa20_wall")),
            dtype=np.int64,
        )
        pairs = np.asarray(
            arrays["seg2_wall_foundation_springs"], dtype=np.int64
        )
        dense_joint_slave = np.asarray(
            arrays["tri3_wall_foundation_contact"], dtype=np.int64
        )
        hex_crest = np.asarray(
            arrays.get("hexa8_crest", arrays.get("hexa20_crest", ())),
            dtype=np.int64,
        ).reshape(-1, 8)
        tet_wall = np.asarray(arrays["tetra4_wall"], dtype=np.int64)
        tet_crest = np.asarray(arrays["tetra4_crest"], dtype=np.int64)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "three_body_mesh_arrays.npz", **arrays)
    manifest = {
        "schema_version": 2,
        "native_wall_topology": (
            (
                "MIXED_HEXA20_TETRA4"
                if hexahedral_order == 20 and len(tet_wall)
                else "HEXA20"
                if hexahedral_order == 20
                else "MIXED_HEXA8_TETRA4"
                if len(tet_wall)
                else "HEXA8"
            )
        ),
        "native_foundation_topology": (
            "MIXED_HEXA8_TETRA4"
            if len(hex_foundation) and len(tet_foundation)
            else "HEXA20"
            if hexahedral_order == 20 and len(hex_foundation)
            else "HEXA8" if len(hex_foundation) else "TETRA4"
        ),
        "native_crest_topology": (
            "MIXED_HEXA20_TETRA4"
            if hexahedral_order == 20 and len(hex_crest) and len(tet_crest)
            else "HEXA20"
            if hexahedral_order == 20 and len(hex_crest)
            else "MIXED_HEXA8_TETRA4"
            if len(hex_crest) and len(tet_crest)
            else "HEXA8" if len(hex_crest) else "TETRA4"
            if len(tet_crest) else "OMITTED"
        ),
        "native_bedrock_topology": (
            "HEXA8" if len(hex_bedrock)
            else "TETRA4" if len(tet_bedrock)
            else "OMITTED"
        ),
        "bedrock_analysis_mode": contract["bedrock_analysis_mode"],
        **(
            {"wall_element_bodies": element_body_report}
            if element_body_report is not None else {}
        ),
        "bedrock_slivers_dropped": bedrock_slivers_dropped,
        "bedrock_weakly_supported_dropped": weak_bedrock_dropped,
        "bedrock_cells_removed_for_trench": trench_bedrock_dropped,
        "source_mesh": str(source_mesh.resolve()), "source_config": contract["source_config"],
        "source_hashes": contract["source_hashes"], "source_pressures": contract["pressures"],
        "source_crest_pressure_pa": contract["crest_pressure_pa"],
        **(
            {"elastic_layer_support": contract["elastic_layer_support"]}
            if contract["bedrock_analysis_mode"] == "elastic_layer"
            else {}
        ),
        "support_springs": [
            {"group": f"SPR_OUT_{i:05d}", "matrix_n_per_m": matrix.tolist()}
            for i, matrix in enumerate(arrays["support_matrices_n_per_m"])
        ],
        "simplifications_vs_elmer": [
            f"Native HEXA{hexahedral_order} wall with {len(tet_wall)} TETRA4 transition wall cells, "
            f"{len(hex_crest)} HEXA{hexahedral_order} and {len(tet_crest)} TETRA4 "
            f"crest cells, "
            f"{len(hex_foundation)} HEXA{hexahedral_order} and {len(tet_foundation)} TETRA4 "
            f"foundation cells, "
            f"and {('HEXA8 bedrock' if len(hex_bedrock) else 'TETRA4 bedrock' if len(tet_bedrock) else 'elastic-layer support')}; "
            "mixed TRI/QUAD boundaries."
        ],
        "node_count": int(len(nodes)),
        "wall_foundation_spring_pairs": len(pairs),
        "wall_foundation_contact_faces": int(len(dense_joint_slave)),
        "wall_bedrock_shared_nodes": len(wall_bedrock_nodes),
        "wall_bedrock_shared_faces": len(wall_bedrock_faces),
        "foundation_bedrock_contact_faces": int(
            len(foundation_rock_contact)
        ),
        "foundation_bedrock_contact_coverage": (
            foundation_bedrock_contact_coverage
        ),
        "foundation_bedrock_shared_nodes": len(
            foundation_bedrock_nodes
        ),
        "foundation_connector_cells_removed": (
            removed_foundation_connectors
        ),
        "bedrock_cells_inside_foundation": 0,
        "bedrock_trench_cut_from_terrain": bool(
            trench_bedrock_dropped > 0
        ),
        "wall_foundation_contact_tread_faces": int(
            wall_foundation_treads.sum()
        ),
        "wall_foundation_contact_sloped_faces": int(
            (~wall_foundation_treads).sum()
        ),
        "foundation_bedrock_contact_tread_faces": int(
            foundation_bedrock_treads.sum()
        ),
        "foundation_bedrock_contact_sloped_faces": int(
            (~foundation_bedrock_treads).sum()
        ),
        "wall_foundation_spring_total_area_m2": float(
            arrays["wall_foundation_tributary_area_m2"].sum()
        ),
        "wall_foundation_spring_group_all": WALL_FOUNDATION_SPRING_GROUP,
        "wall_foundation_springs": [
            {
                "group": f"{WALL_FOUNDATION_SPRING_PREFIX}{i:05d}",
                "tributary_area_m2": float(area),
                "interface": str(arrays["interface_names"][i]),
                "stiffness_n_per_m": (
                    arrays["interface_stiffness_n_per_m"][i].tolist()
                ),
            }
            for i, area in enumerate(
                arrays["wall_foundation_tributary_area_m2"]
            )
        ],
        "groups": {
            "WALL": {"cells": len(wall), "min_xyz_m": nodes[wall].min((0, 1)).tolist(),
                     "max_xyz_m": nodes[wall].max((0, 1)).tolist()},
            "CREST_BODY": {
                "cells": len(hex_crest) + len(tet_crest),
                **(
                    {
                        "min_xyz_m": nodes[np.concatenate(
                            (hex_crest.ravel(), tet_crest.ravel())
                        )].min(0).tolist(),
                        "max_xyz_m": nodes[np.concatenate(
                            (hex_crest.ravel(), tet_crest.ravel())
                        )].max(0).tolist(),
                    }
                    if len(hex_crest) + len(tet_crest) else {}
                ),
            },
            "FOUNDATION": {"cells": len(hex_foundation) + len(tet_foundation)},
            "BEDROCK": {"cells": len(hex_bedrock) + len(tet_bedrock)},
        },
        "coordinate_bounds": {"min_xyz_m": nodes.min(0).tolist(), "max_xyz_m": nodes.max(0).tolist()},
    }
    (output_dir / "mesh_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def export(output_dir: Path = DEFAULT_OUTPUT_DIR, source_mesh: Path | None = None) -> dict:
    if source_mesh is None:
        raise MeshExportError(
            "source_mesh is required: point it at an already-solved "
            "Elmer.three_body_solver run's <run>/model/three_body.msh",
        )
    if not source_mesh.is_file():
        raise MeshExportError(f"Missing three-body combined mesh: {source_mesh}")

    text = source_mesh.read_text(encoding="utf-8", errors="ignore")
    native = any(line.split()[1] == "5" for line in text.splitlines()
                 if len(line.split()) > 2 and line.split()[0].isdigit()
                 and line.split()[1].isdigit() and line.split()[2].isdigit())
    if native:
        return _export_native_mixed(output_dir, source_mesh)
    coords, tet_nodes, tet_tags, tri_nodes, tri_tags = _read_gmsh_ascii(source_mesh)
    from Aster.source_contract import source_springs
    contract = source_springs(source_mesh, coords, tri_nodes, tri_tags)
    if tet_nodes.size == 0:
        raise MeshExportError(f"{source_mesh} contains no tetrahedra")

    is_wall = tet_tags == WALL_VOLUME_TAG
    is_foundation = tet_tags == FOUNDATION_VOLUME_TAG
    is_bedrock = tet_tags == BEDROCK_VOLUME_TAG
    is_mortar = tet_tags == MORTAR_FILL_VOLUME_TAG
    unknown_tet = ~(is_wall | is_foundation | is_bedrock | is_mortar)
    if unknown_tet.any():
        raise MeshExportError(f"Unexpected tetra tags: {sorted(set(tet_tags[unknown_tet].tolist()))}")

    kept_ids = np.unique(tet_nodes)
    if not np.isin(tri_nodes, kept_ids).all():
        raise MeshExportError("Surface references a node outside the volume mesh")
    dense_of = np.full(coords.shape[0], -1, dtype=np.int64)
    dense_of[kept_ids] = np.arange(len(kept_ids), dtype=np.int64)
    dense_coords = coords[kept_ids]
    tet_nodes_dense = dense_of[tet_nodes]
    tri_nodes_dense = dense_of[tri_nodes]

    concrete_cells = tet_nodes_dense[is_wall | is_foundation]
    bedrock_cells = tet_nodes_dense[is_bedrock]
    mortar_cells = tet_nodes_dense[is_mortar]
    if len(mortar_cells) and (contract["bedrock_analysis_mode"] != "elastic_layer"
                              or np.isin(mortar_cells, concrete_cells).any()):
        raise MeshExportError("A mortar fill needs the elastic-layer bedrock and its own nodes")
    n_slivers_dropped = 0

    def face_group(tag: int) -> np.ndarray:
        return tri_nodes_dense[tri_tags == tag]

    upstream_faces = face_group(UPSTREAM_FACE_TAG)
    downstream_faces = face_group(DOWNSTREAM_FACE_TAG)
    crest_faces = face_group(CREST_FACE_TAG)
    rock_bottom_faces = face_group(ROCK_BOTTOM_FACE_TAG)
    rock_side_faces = np.concatenate([face_group(tag) for tag in ROCK_SIDE_FACE_TAGS], axis=0) \
        if any((tri_tags == tag).any() for tag in ROCK_SIDE_FACE_TAGS) else np.empty((0, 3), dtype=np.int64)

    required_faces = [
        ("UPSTREAM", upstream_faces), ("DOWNSTREAM", downstream_faces), ("CREST", crest_faces),
    ]
    if contract["bedrock_analysis_mode"] != "elastic_layer":
        required_faces.extend((("ROCK_BOTTOM", rock_bottom_faces), ("ROCK_SIDES", rock_side_faces)))
    for name, faces in required_faces:
        if faces.size == 0:
            raise MeshExportError(f"Required face group {name} is empty after export")

    n_weak_dropped = 0
    wall_foundation_springs = dense_of[contract["pairs"]]
    wall_foundation_tributary_area_m2 = contract["areas"]
    support_nodes = dense_of[contract["support_nodes"]]

    rock_bottom_nodes = np.unique(rock_bottom_faces.ravel())
    rock_side_nodes = np.unique(rock_side_faces.ravel())

    def bounds(indices: np.ndarray) -> dict:
        xyz = dense_coords[indices]
        return {"min_xyz_m": xyz.min(axis=0).tolist(), "max_xyz_m": xyz.max(axis=0).tolist()}

    def tri_area_m2(faces: np.ndarray) -> float:
        p0, p1, p2 = dense_coords[faces[:, 0]], dense_coords[faces[:, 1]], dense_coords[faces[:, 2]]
        cross = np.cross(p1 - p0, p2 - p0)
        return float(0.5 * np.linalg.norm(cross, axis=1).sum())

    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        nodes=dense_coords,
        tetra4_concrete=concrete_cells,
        tetra4_bedrock=bedrock_cells,
        tri3_upstream=upstream_faces,
        tri3_downstream=downstream_faces,
        tri3_crest=crest_faces,
        tri3_rock_bottom=rock_bottom_faces,
        tri3_rock_sides=rock_side_faces,
        poi1_rock_bottom_nodes=rock_bottom_nodes,
        seg2_wall_foundation_springs=wall_foundation_springs,
        wall_foundation_tributary_area_m2=wall_foundation_tributary_area_m2,
        interface_stiffness_n_per_m=contract["stiffness"],
        interface_names=np.asarray(contract["interfaces"]),
        joint_slave_tri3=dense_of[contract["joint_slave_tri3"]],
        joint_master_tri3=dense_of[contract["joint_master_tri3"]],
        joint_coefficients_n_per_m3=contract["joint_coefficients_n_per_m3"],
        support_nodes=support_nodes,
        support_matrices_n_per_m=contract["support_matrices"],
        concrete_body_ids=tet_tags[is_wall | is_foundation],
        source_cell_rows=np.concatenate((np.flatnonzero(is_wall | is_foundation),
                                         np.flatnonzero(is_bedrock))),
        source_node_ids=kept_ids,
        compact_spring_groups=np.array(True),
    )
    if len(mortar_cells):
        # Cell order everywhere downstream: concrete, bedrock, then the fill.
        arrays["tetra4_mortar"] = mortar_cells
        arrays["source_cell_rows"] = np.concatenate((arrays["source_cell_rows"], np.flatnonzero(is_mortar)))
    if contract["bedrock_analysis_mode"] == "elastic_layer":
        from Aster.support_trace import add_consistent_support
        add_consistent_support(arrays, dense_of[contract["support_faces"]],
                               contract["support_face_tensors_n_per_m3"])
        support_nodes = arrays["support_nodes"]
    np.savez_compressed(output_dir / "three_body_mesh_arrays.npz", **arrays)

    manifest = {
        "schema_version": 1,
        "bedrock_analysis_mode": contract["bedrock_analysis_mode"],
        **({"elastic_layer_support": contract["elastic_layer_support"]}
           if contract["bedrock_analysis_mode"] == "elastic_layer" else {}),
        "source_mesh": str(source_mesh.resolve()),
        "source_config": contract["source_config"],
        "source_hashes": contract["source_hashes"],
        "source_pressures": contract["pressures"],
        "source_crest_pressure_pa": contract["crest_pressure_pa"],
        "support_springs": [
            {"group": f"SPR_OUT_{i:05d}", "matrix_n_per_m": matrix.tolist()}
            for i, matrix in enumerate(arrays["support_matrices_n_per_m"])
        ],
        "simplifications_vs_elmer": [
            "Surface interface springs use nodal area lumping rather than Elmer's consistent Galerkin projector; "
            "all source volume cells and interface node identities are preserved.",
            *(["Elastic-layer supports use exact P1 face integration in all three solvers; "
               "Aster point springs use degree-two quadrature with exact displacement trace constraints."]
              if contract["bedrock_analysis_mode"] == "elastic_layer" else []),
        ],
        "node_count": int(len(arrays["nodes"])),
        "support_integration": ("consistent_P1_face" if contract["bedrock_analysis_mode"] == "elastic_layer"
                                else "lumped_outer_support"),
        "concrete_cells": int(concrete_cells.shape[0]),
        "bedrock_cells": int(bedrock_cells.shape[0]),
        "bedrock_slivers_dropped": n_slivers_dropped,
        "bedrock_weakly_supported_dropped": n_weak_dropped,
        "wall_foundation_spring_pairs": int(wall_foundation_springs.shape[0]),
        "wall_foundation_spring_total_area_m2": float(wall_foundation_tributary_area_m2.sum()),
        "wall_foundation_spring_group_all": WALL_FOUNDATION_SPRING_GROUP,
        "wall_foundation_springs": [
            {"group": f"{WALL_FOUNDATION_SPRING_PREFIX}{i:05d}", "tributary_area_m2": float(area),
             "interface": contract["interfaces"][i], "stiffness_n_per_m": contract["stiffness"][i].tolist()}
            for i, area in enumerate(wall_foundation_tributary_area_m2)
        ],
        "groups": {
            "CONCRETE": {"cells": int(concrete_cells.shape[0]), **bounds(np.unique(concrete_cells.ravel()))},
            "UPSTREAM": {"faces": int(upstream_faces.shape[0]), "area_m2": tri_area_m2(upstream_faces), **bounds(np.unique(upstream_faces.ravel()))},
            "DOWNSTREAM": {"faces": int(downstream_faces.shape[0]), "area_m2": tri_area_m2(downstream_faces), **bounds(np.unique(downstream_faces.ravel()))},
            "CREST": {"faces": int(crest_faces.shape[0]), "area_m2": tri_area_m2(crest_faces), **bounds(np.unique(crest_faces.ravel()))},
        },
        "coordinate_bounds": bounds(np.arange(dense_coords.shape[0])),
    }
    groups = manifest["groups"]
    if len(mortar_cells):
        xyz = dense_coords[mortar_cells]
        manifest["mortar_cells"] = int(mortar_cells.shape[0])
        groups["MORTAR"] = {
            "cells": int(mortar_cells.shape[0]),
            "volume_m3": float((np.abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])) / 6.).sum()),
            **bounds(np.unique(mortar_cells.ravel())),
        }
    if len(bedrock_cells):
        groups["BEDROCK"] = {
            "cells": int(bedrock_cells.shape[0]), **bounds(np.unique(bedrock_cells.ravel())),
        }
    if contract["bedrock_analysis_mode"] == "elastic_layer":
        groups.update({
            "ROCK_BOTTOM": {"faces": 0, "area_m2": 0.},
            "ROCK_SIDES": {"faces": 0, "area_m2": 0.},
        })
    else:
        groups.update({
            "ROCK_BOTTOM": {"faces": int(rock_bottom_faces.shape[0]),
                            "area_m2": tri_area_m2(rock_bottom_faces), **bounds(rock_bottom_nodes)},
            "ROCK_SIDES": {"faces": int(rock_side_faces.shape[0]),
                           "area_m2": tri_area_m2(rock_side_faces), **bounds(rock_side_nodes)},
        })
    (output_dir / "mesh_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    if len(sys.argv) == 2:
        source_mesh = Path(sys.argv[1])
    elif len(sys.argv) == 1:
        source_mesh = find_latest_source_mesh()
        if source_mesh is None:
            print(
                "usage: "
                f"{sys.argv[0]} [path to three_body.msh] -- no explicit path was given and no "
                "Elmer.three_body_solver run was found under its default output root "
                "(run Elmer.three_body_solver / the 'Elmer: Run combined solver' task first)",
                file=sys.stderr,
            )
            raise SystemExit(2)
        print(f"No path given; using the latest Elmer.three_body_solver run: {source_mesh}", file=sys.stderr)
    else:
        print(f"usage: {sys.argv[0]} [path to three_body.msh]", file=sys.stderr)
        raise SystemExit(2)
    manifest = export(source_mesh=source_mesh)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
