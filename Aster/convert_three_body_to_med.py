"""Convert ``three_body_mesh_arrays.npz`` (written by
``build_three_body_mesh_arrays.py``) into a real ``.med`` mesh using
Code_Aster's bundled ``medcoupling`` module.

Same rationale and bootstrap as ``convert_arrays_to_med.py`` (must run under
Code_Aster's own bundled Python, not this repo's ``.venv``); this script only
differs in cell geometry (all-tetrahedral, no hex/wedge) and group set
(CONCRETE/BEDROCK volumes; UPSTREAM/DOWNSTREAM/CREST/ROCK_BOTTOM/ROCK_SIDES
faces; ROCK_BOTTOM_POI1 points for RIGI_PARASOL; WALL_FOUNDATION_SPRINGS +
per-element SPR_WF_NNNNN SEG2 groups at level -2 for the wall/foundation
interface's discrete DIS_T springs).

Usage::

    <code_aster_install>\\external\\Python3.10\\python.exe convert_three_body_to_med.py \\
        <three_body_mesh_arrays.npz> <output mesh.med>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _bootstrap_medcoupling() -> None:
    python_exe = Path(sys.executable).resolve()
    external_dir = python_exe.parent.parent
    dll_dirs = [
        external_dir / "hdf51.10.5" / "bin",
        external_dir / "hdf51.10.5" / "lib",
        external_dir / "MED-4.4.1" / "lib",
        external_dir / "medcoupling-9.11.0" / "lib",
        Path(r"C:\Windows\System32"),
        external_dir,
    ]
    for d in dll_dirs:
        if d.is_dir() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(d))
    site_packages = external_dir / "medcoupling-9.11.0" / "lib" / "python3.10" / "site-packages"
    if site_packages.is_dir():
        sys.path.insert(0, str(site_packages))


_bootstrap_medcoupling()

import numpy as np  # noqa: E402
import medcoupling as mc  # noqa: E402

MESH_NAME = "THREE_BODY"


def _med_connectivity(norm_type: int, row: np.ndarray) -> list[int]:
    return [int(value) for value in row]


def _build_level(name: str, dim: int, node_coords: "mc.DataArrayDouble",
                  cell_blocks: list[tuple[int, np.ndarray, str]],
                  *,
                  return_permutation: bool = False):
    """Build one mesh level from ``(norm_type, connectivity, group_name)``
    blocks (every row of a block shares the same group), same ordering/group
    convention as ``convert_arrays_to_med.py``."""
    total_cells = sum(len(conn) for _norm, conn, _group in cell_blocks)
    mesh = mc.MEDCouplingUMesh.New(name, dim)
    mesh.allocateCells(total_cells)
    indices_by_group: dict[str, list[int]] = {}
    global_index = 0
    for norm_type, conn, group_name in cell_blocks:
        for row in conn:
            mesh.insertNextCell(norm_type, _med_connectivity(norm_type, row))
            if group_name:
                indices_by_group.setdefault(group_name, []).append(global_index)
            global_index += 1
    mesh.setCoords(node_coords)
    mesh.finishInsertingCells()
    old_to_new = mesh.sortCellsInMEDFileFrmt()
    group_arrays = []
    for group_name, indices in indices_by_group.items():
        remapped = [old_to_new[i] for i in indices]
        arr = mc.DataArrayInt.New(remapped)
        arr.setName(group_name)
        group_arrays.append(arr)
    if return_permutation:
        return mesh, group_arrays, np.asarray(
            [old_to_new[row] for row in range(total_cells)],
            dtype=np.int64,
        )
    return mesh, group_arrays


def _build_seg2_spring_level(
    name: str,
    coords: "mc.DataArrayDouble",
    pairs: np.ndarray,
    *,
    compact: bool = False,
) -> tuple["mc.MEDCouplingUMesh", list["mc.DataArrayInt"], list[int]]:
    """Build the level-(-2) 1-D mesh of wall/foundation interface spring
    elements: one zero-length SEG2 per (wall_node, foundation_node) pair,
    each in its OWN group (``SPR_WF_00000``, ...) so
    ``generate_three_body_case.py`` can give every element its own
    ``AFFE_CARA_ELEM``/``DISCRET`` stiffness (tributary area varies per
    node), plus one combined group spanning every spring element for
    ``AFFE_MODELE``."""
    mesh = mc.MEDCouplingUMesh.New(name, 1)
    mesh.allocateCells(len(pairs))
    for row in pairs:
        mesh.insertNextCell(mc.NORM_SEG2, [int(row[0]), int(row[1])])
    mesh.setCoords(coords)
    mesh.finishInsertingCells()
    if compact:
        old_to_new = list(range(len(pairs)))
    else:
        old_to_new = mesh.sortCellsInMEDFileFrmt()

    all_arr = mc.DataArrayInt.New(sorted(int(old_to_new[i]) for i in range(len(pairs))))
    all_arr.setName("WALL_FOUNDATION_SPRINGS")
    sorted_ids = [int(old_to_new[i]) for i in range(len(pairs))]
    per_element_arrays = [all_arr]
    if not compact:
        for i, sorted_id in enumerate(sorted_ids):
            arr = mc.DataArrayInt.New([sorted_id])
            arr.setName(f"SPR_WF_{i:05d}")
            per_element_arrays.append(arr)
    return mesh, per_element_arrays, sorted_ids


def convert(npz_path: Path, med_path: Path) -> None:
    data = np.load(npz_path, allow_pickle=True)
    nodes = data["nodes"]
    coords = mc.DataArrayDouble(nodes.tolist(), nodes.shape[0], nodes.shape[1])
    coords.setInfoOnComponents(["X [m]", "Y [m]", "Z [m]"])

    hexa20_wall = "hexa20_wall" in data and len(data["hexa20_wall"])
    native_wall = hexa20_wall or (
        "hexa8_wall" in data and len(data["hexa8_wall"])
    )
    if native_wall:
        has_hexa_foundation = (
            (
                "hexa20_foundation" in data
                and len(data["hexa20_foundation"]) > 0
            )
            or (
                "hexa8_foundation" in data
                and len(data["hexa8_foundation"]) > 0
            )
        )
        volume_blocks = [
            (
                mc.NORM_HEXA20 if hexa20_wall else mc.NORM_HEXA8,
                data["hexa20_wall"] if hexa20_wall else data["hexa8_wall"],
                "WALL",
            ),
            (
                mc.NORM_TETRA4,
                data["tetra4_wall"] if "tetra4_wall" in data
                else np.empty((0, 4), dtype=np.int64),
                "WALL_TETRA",
            ),
        ]
        crest_hexa = (
            data["hexa20_crest"] if "hexa20_crest" in data
            else data["hexa8_crest"] if "hexa8_crest" in data
            else np.empty((0, 20 if hexa20_wall else 8), dtype=np.int64)
        )
        if len(crest_hexa):
            volume_blocks.append((
                mc.NORM_HEXA20 if hexa20_wall else mc.NORM_HEXA8,
                crest_hexa,
                "CREST_BODY",
            ))
        if "tetra4_crest" in data and len(data["tetra4_crest"]):
            volume_blocks.append((
                mc.NORM_TETRA4, data["tetra4_crest"], "CREST_BODY"
            ))
        if has_hexa_foundation:
            volume_blocks.append((
                mc.NORM_HEXA20
                if "hexa20_foundation" in data
                else mc.NORM_HEXA8,
                data["hexa20_foundation"]
                if "hexa20_foundation" in data
                else data["hexa8_foundation"],
                "FOUNDATION",
            ))
        if len(data["tetra4_foundation"]):
            volume_blocks.append((
                mc.NORM_TETRA4, data["tetra4_foundation"], "FOUNDATION"
            ))
    else:
        volume_blocks = [(mc.NORM_TETRA4, data["tetra4_concrete"], "CONCRETE")]
    if "hexa8_bedrock" in data and len(data["hexa8_bedrock"]):
        volume_blocks.append((mc.NORM_HEXA8, data["hexa8_bedrock"], "BEDROCK"))
    elif len(data["tetra4_bedrock"]):
        volume_blocks.append((mc.NORM_TETRA4, data["tetra4_bedrock"], "BEDROCK"))
    # Optional mortar fill: its own group after concrete and bedrock, so their cell indices stay.
    mortar_count = len(data["tetra4_mortar"]) if "tetra4_mortar" in data else 0
    if mortar_count:
        volume_blocks.append((mc.NORM_TETRA4, data["tetra4_mortar"], "MORTAR"))
    # Mixed wall models contain real QUAD8 and PENTA6 banks. Legacy
    # integrated TETRA4 models can still carry their original PENTA input rows
    # as source metadata; those are not additional joint elements.
    mixed_joints = "tetra4_wall" in data and len(data["tetra4_wall"]) > 0
    # Both native joint types sort after TETRA4 in MED order, preserving body indices.
    joint_source_start = sum(len(rows) for unused, rows, unused_name in volume_blocks)
    joint_source_count = 0
    if "hexa8_joints" in data and len(data["hexa8_joints"]):
        volume_blocks.append((mc.NORM_HEXA8, data["hexa8_joints"], "JOINTS"))
        joint_source_count += len(data["hexa8_joints"])
    if mixed_joints and "penta6_joints" in data and len(data["penta6_joints"]):
        volume_blocks.append((mc.NORM_PENTA6, data["penta6_joints"], "JOINTS"))
        joint_source_count += len(data["penta6_joints"])
    volume_mesh, volume_group_arrays, volume_old_to_new = _build_level(
        MESH_NAME, 3, coords, volume_blocks, return_permutation=True
    )
    if "controlled_crack_joint_cell_interface_ids" in data:
        joint_interface_ids = np.asarray(
            data["controlled_crack_joint_cell_interface_ids"],
            dtype=np.int64,
        )
        if len(joint_interface_ids) != joint_source_count:
            raise ValueError(
                "Controlled crack joint cells and interface IDs differ"
            )
        for interface_id in np.unique(joint_interface_ids):
            rows = np.flatnonzero(joint_interface_ids == interface_id)
            group = mc.DataArrayInt.New(
                np.asarray(volume_old_to_new)[
                    joint_source_start + rows
                ].tolist()
            )
            group.setName(f"CRK_JNT_{int(interface_id):05d}")
            volume_group_arrays.append(group)
    if "wall_region_count" in data:
        region_source_rows: list[tuple[int, str]] = []
        block_offset = 0
        for key in (
            "hexa20_wall"
            if hexa20_wall
            else "hexa8_wall",
            "tetra4_wall",
            "hexa20_crest"
            if "hexa20_crest" in data
            else "hexa8_crest",
            "tetra4_crest",
            "hexa20_foundation"
            if "hexa20_foundation" in data
            else "hexa8_foundation",
            "tetra4_foundation",
        ):
            rows = np.asarray(
                data[key], dtype=np.int64
            ) if key in data else np.empty((0, 1), dtype=np.int64)
            region_source_rows.extend(
                (block_offset + row, key) for row in range(len(rows))
            )
            block_offset += len(rows)
        region_count = int(data["wall_region_count"])
        region_source_ids: dict[int, list[int]] = {
            region: [] for region in range(1, region_count + 1)
        }
        consumed: dict[str, int] = {key: 0 for unused, key in region_source_rows}
        for old_index, key in region_source_rows:
            local = consumed[key]
            region_ids = np.asarray(
                data[f"wall_region_id_{key}"], dtype=np.int64
            )
            region_source_ids[int(region_ids[local])].append(old_index)
            consumed[key] += 1
        for region, old_ids in region_source_ids.items():
            if not old_ids:
                continue
            group = mc.DataArrayInt.New(
                np.asarray(volume_old_to_new)[old_ids].tolist()
            )
            group.setName(f"WALL_REGION_{region}")
            volume_group_arrays.append(group)
    if "concrete_body_ids" in data and not native_wall:
        for body, name in ((1, "WALL"), (3, "FOUNDATION")):
            ids = np.flatnonzero(data["concrete_body_ids"] == body)
            if len(ids):
                group = mc.DataArrayInt.New(ids.tolist())
                group.setName(name)
                volume_group_arrays.append(group)
    if "damaged_cells" in data and native_wall:
        selected = np.asarray(data["damaged_cells"])
        native_concrete_count = sum(
            len(rows)
            for unused_type, rows, group in volume_blocks[
                :next(
                    (
                        index
                        for index, (_, _, name) in enumerate(volume_blocks)
                        if name == "BEDROCK"
                    ),
                    len(volume_blocks),
                )
            ]
            if group
            in ("WALL", "WALL_TETRA", "CREST_BODY", "FOUNDATION")
        )
        expected = len(data["source_cell_rows"])
        if (
            selected.dtype != np.dtype(bool)
            or selected.shape != (expected,)
            or selected[native_concrete_count:].any()
        ):
            raise ValueError(
                "DAMAGED_ELEMENTS must contain only selected native "
                "wall/crest/foundation volume cells"
            )
        if selected.any():
            group = mc.DataArrayInt.New(
                np.asarray(volume_old_to_new)[
                    np.flatnonzero(selected)
                ].tolist()
            )
            group.setName("DAMAGED_ELEMENTS")
            volume_group_arrays.append(group)
    elif "damaged_cells" in data:
        selected = np.asarray(data["damaged_cells"])
        bedrock_count = len(data["tetra4_bedrock"]) + (
            len(data["hexa8_bedrock"]) if "hexa8_bedrock" in data else 0
        )
        if (selected.dtype != np.dtype(bool)
                or selected.shape != (len(data["tetra4_concrete"]) + bedrock_count,)
                or selected[len(data["tetra4_concrete"]):].any()
                or np.any(~np.isin(data["concrete_body_ids"][selected[:len(data["tetra4_concrete"])]], (1, 3)))):
            raise ValueError("Damaged material group must contain only selected wall/foundation tetrahedra")
        if selected.any():
            group = mc.DataArrayInt.New(np.flatnonzero(selected).tolist())
            group.setName("DAMAGED_ELEMENTS")
            volume_group_arrays.append(group)
    if "damaged_joint_faces" in data and "hexa8_joints" in data:
        # Four joint classes: weak lift planes (JOINT_MECA_RUPT), facets of degraded elements
        # (damaged-material CZM or friction), the vertical crack path through the tensile peak
        # (CZM) and intact facets. Lift and damaged facets are never vertical or each other.
        damaged = np.asarray(data["damaged_joint_faces"], dtype=bool)
        lift = (np.asarray(data["lift_joint_faces"], dtype=bool) if "lift_joint_faces" in data
                else np.zeros_like(damaged))
        vertical = (np.asarray(data["vertical_joint_faces"], dtype=bool) if "vertical_joint_faces" in data
                    else np.zeros_like(damaged))
        if (lift.shape != damaged.shape or vertical.shape != damaged.shape or np.any(lift & damaged)
                or np.any(vertical & (lift | damaged))):
            raise ValueError("Lift and vertical joint facets must match the candidate facets and be mutually distinct")
        classes = ((lift, "LIFT_JOINTS"), (damaged, "DAMAGED_JOINTS"), (vertical, "VERTICAL_JOINTS"),
                   (~lift & ~damaged & ~vertical, "INTACT_JOINTS"))
        for selected, name in classes:
            mask = selected[data["joint_parent_faces"]]
            ids = np.asarray(volume_old_to_new)[
                joint_source_start + np.flatnonzero(mask)
            ]
            if len(ids):
                group = mc.DataArrayInt.New(ids.tolist())
                group.setName(name)
                volume_group_arrays.append(group)

    face_blocks = []
    omit_bedrock_faces = bool(
        data.get("controlled_crack_omit_redundant_bedrock_faces", False)
    ) and bool(data.get("controlled_crack_unilateral_joints", False))
    for name, group in (
        ("tri3_upstream", "UPSTREAM"), ("tri3_downstream", "DOWNSTREAM"),
        ("tri3_crest", "CREST"), ("tri3_rock_bottom", "ROCK_BOTTOM"),
        ("tri3_rock_sides", "ROCK_SIDES"),
        ("tri3_heel_wall", "HEEL_WALL"),
        ("tri3_heel_foundation", "HEEL_FOUNDATION"),
    ):
        if omit_bedrock_faces and group in ("ROCK_BOTTOM", "ROCK_SIDES"):
            continue
        if name in data and len(data[name]):
            face_blocks.append((mc.NORM_TRI3, data[name], group))
    for name, group in (
        ("quad4_upstream", "UPSTREAM"), ("quad4_downstream", "DOWNSTREAM"),
        ("quad4_crest", "CREST"), ("quad4_rock_bottom", "ROCK_BOTTOM"),
        ("quad4_rock_sides", "ROCK_SIDES"),
    ):
        if omit_bedrock_faces and group in ("ROCK_BOTTOM", "ROCK_SIDES"):
            continue
        if name in data and len(data[name]):
            face_blocks.append((mc.NORM_QUAD4, data[name], group))
    for name, group in (
        ("quad8_upstream", "UPSTREAM"),
        ("quad8_downstream", "DOWNSTREAM"),
        ("quad8_crest", "CREST"),
    ):
        if name in data and len(data[name]):
            face_blocks.append((mc.NORM_QUAD8, data[name], group))
    if (
        "tri3_controlled_crack_slave_faces" in data
        and "controlled_crack_slave_interface_ids" in data
    ):
        slave_faces = np.asarray(
            data["tri3_controlled_crack_slave_faces"], dtype=np.int64
        ).reshape(-1, 3)
        slave_ids = np.asarray(
            data["controlled_crack_slave_interface_ids"], dtype=np.int64
        )
        if len(slave_faces) != len(slave_ids):
            raise ValueError(
                "Controlled crack slave faces and interface IDs differ"
            )
        for interface_id in np.unique(slave_ids):
            face_blocks.append((
                mc.NORM_TRI3,
                slave_faces[slave_ids == interface_id],
                f"CRK_SLAVE_{int(interface_id):05d}",
            ))
    face_mesh, face_group_arrays = _build_level(MESH_NAME, 2, coords, face_blocks)

    condensed = "condensed_gravity_load_n" in data
    poi1_nodes = data["point_node_ids"] if condensed else data["support_nodes"]
    point_blocks = [(mc.NORM_POINT1, poi1_nodes.reshape(-1, 1),
                     "QS_POINTS" if condensed else "OUTER_SPRINGS")]
    point_mesh, point_group_arrays = _build_level(MESH_NAME, 0, coords, point_blocks)
    compact = bool(data.get("compact_spring_groups", False))
    compact_interface = bool(
        data.get("compact_interface_spring_groups", compact)
    )
    if compact and not condensed:
        tensors = data["support_matrices_n_per_m"]
        groups = {}
        for row, tensor in enumerate(tensors):
            key = tuple(tensor[i, j] for j in range(3) for i in range(3))
            groups.setdefault(key, []).append(row)
        for index, rows in enumerate(groups.values()):
            group = mc.DataArrayInt.New(rows)
            group.setName(f"K_OUT_{index:05d}")
            point_group_arrays.append(group)
    elif not condensed:
        for i in range(len(poi1_nodes)):
            group = mc.DataArrayInt.New([i])
            group.setName(f"SPR_OUT_{i:05d}")
            point_group_arrays.append(group)

    spring_pairs = data["link_node_ids"] if condensed else data["seg2_wall_foundation_springs"]
    if condensed:
        spring_mesh, spring_group_arrays = _build_level(
            MESH_NAME, 1, coords, [(mc.NORM_SEG2, spring_pairs, "QS_LINKS")])
    else:
        spring_mesh, spring_group_arrays, spring_sorted_ids = (
            _build_seg2_spring_level(
                MESH_NAME,
                coords,
                spring_pairs,
                compact=compact_interface,
            )
        )
    if compact_interface and not condensed:
        if "interface_compact_group_ids" in data:
            group_ids = np.asarray(
                data["interface_compact_group_ids"], dtype=np.int64
            )
            groups = [
                [] for _ in range(int(group_ids.max(initial=-1)) + 1)
            ]
            for row, group_id in enumerate(group_ids):
                groups[int(group_id)].append(spring_sorted_ids[row])
        else:
            # The explicit per-row groups preserve the MED sort permutation.
            groups_dict = {}
            for row, stiffness in enumerate(data["interface_stiffness_n_per_m"]):
                groups_dict.setdefault(tuple(stiffness), []).append(
                    spring_sorted_ids[row]
                )
            groups = list(groups_dict.values())
        spring_group_arrays = spring_group_arrays[:1]
        for index, rows in enumerate(groups):
            group = mc.DataArrayInt.New(rows)
            group.setName(f"K_IF_{index:05d}")
            spring_group_arrays.append(group)

    mfu = mc.MEDFileUMesh.New()
    mfu.setName(MESH_NAME)
    mfu.setMeshAtLevel(0, volume_mesh)
    mfu.setMeshAtLevel(-1, face_mesh)
    mfu.setMeshAtLevel(-2, spring_mesh)
    if len(poi1_nodes):
        mfu.setMeshAtLevel(-3, point_mesh)
    mfu.setGroupsAtLevel(0, volume_group_arrays)
    mfu.setGroupsAtLevel(-1, face_group_arrays)
    mfu.setGroupsAtLevel(-2, spring_group_arrays)
    if len(poi1_nodes):
        mfu.setGroupsAtLevel(-3, point_group_arrays)

    med_path.parent.mkdir(parents=True, exist_ok=True)
    node_groups = []
    if "fixed_support_nodes" in data and len(data["fixed_support_nodes"]):
        group = mc.DataArrayInt.New(data["fixed_support_nodes"].tolist())
        group.setName("FIXED_SEAT")
        node_groups.append(group)
    if "tie_node_pairs" in data and len(data["tie_node_pairs"]):
        # One single-node group per side of each tie, so the case pairs nodes explicitly
        # (coincident split copies make geometric pairing ambiguous).
        for index, (node, copy) in enumerate(data["tie_node_pairs"].tolist()):
            for name, value in ((f"TIEA{index:05d}", node), (f"TIEB{index:05d}", copy)):
                group = mc.DataArrayInt.New([int(value)])
                group.setName(name)
                node_groups.append(group)
    if node_groups:
        mfu.setGroupsAtLevel(1, node_groups)
    mfu.write(str(med_path), 2)
    print(f"WROTE {med_path} ({med_path.stat().st_size} bytes)")
    print("volume groups:", sorted(a.getName() for a in volume_group_arrays))
    print("face groups:", sorted(a.getName() for a in face_group_arrays))
    print("spring elements:", spring_mesh.getNumberOfCells())
    print("level0 cells:", volume_mesh.getNumberOfCells(), "level-1 cells:", face_mesh.getNumberOfCells())


def main() -> None:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <three_body_mesh_arrays.npz> <output mesh.med>", file=sys.stderr)
        raise SystemExit(2)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))


if __name__ == "__main__":
    main()
