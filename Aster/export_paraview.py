"""Export a whole-model nodal displacement field without using deformed coordinates."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def export_whole_model_topology(arrays: dict, output: Path) -> dict:
    """Write every physical body with stable ParaView IDs for topology inspection."""
    import meshio

    points = np.asarray(arrays["nodes"], dtype=float)
    blocks = []
    body_ids = []
    wall_region_ids = []
    body_labels = []
    named_bodies = {}
    if "hexa20_wall" in arrays and len(arrays["hexa20_wall"]):
        blocks.append(("hexahedron20", np.asarray(
            arrays["hexa20_wall"], dtype=np.int64
        )))
        body_ids.append(np.full(len(arrays["hexa20_wall"]), 1, dtype=np.int32))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_hexa20_wall",
                np.zeros(len(arrays["hexa20_wall"]), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("wall", len(arrays["hexa20_wall"])))
        named_bodies["wall"] = (
            "hexahedron20", np.asarray(arrays["hexa20_wall"], dtype=np.int64), 1
        )
    elif "hexa8_wall" in arrays and len(arrays["hexa8_wall"]):
        blocks.append(("hexahedron", np.asarray(
            arrays["hexa8_wall"], dtype=np.int64
        )))
        body_ids.append(np.full(len(arrays["hexa8_wall"]), 1, dtype=np.int32))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_hexa8_wall",
                np.zeros(len(arrays["hexa8_wall"]), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("wall", len(arrays["hexa8_wall"])))
        named_bodies["wall"] = (
            "hexahedron", np.asarray(arrays["hexa8_wall"], dtype=np.int64), 1
        )
    elif "tetra4_concrete" in arrays and len(arrays["tetra4_concrete"]):
        concrete = np.asarray(arrays["tetra4_concrete"], dtype=np.int64)
        body = np.asarray(arrays["concrete_body_ids"], dtype=np.int64)
        blocks.append(("tetra", concrete))
        body_ids.append(body.astype(np.int32, copy=False))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_tetra4_concrete",
                np.zeros(len(concrete), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("concrete", len(concrete)))
        named_bodies["wall"] = (
            "tetra", concrete[body == 1], 1
        )
        if np.any(body == 3):
            named_bodies["foundation"] = (
                "tetra", concrete[body == 3], 3
            )
    wall_tet = np.asarray(arrays.get(
        "tetra4_wall", np.empty((0, 4), dtype=np.int64)
    ), dtype=np.int64)
    if len(wall_tet):
        blocks.append(("tetra", wall_tet))
        body_ids.append(np.full(len(wall_tet), 1, dtype=np.int32))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_tetra4_wall",
                np.zeros(len(wall_tet), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("wall_transition", len(wall_tet)))
        named_bodies["wall_transition"] = ("tetra", wall_tet, 1)
    crest_hex20 = np.asarray(arrays.get(
        "hexa20_crest", np.empty((0, 20), dtype=np.int64)
    ), dtype=np.int64)
    crest_hex = np.asarray(arrays.get(
        "hexa8_crest", np.empty((0, 8), dtype=np.int64)
    ), dtype=np.int64)
    crest_tet = np.asarray(arrays.get(
        "tetra4_crest", np.empty((0, 4), dtype=np.int64)
    ), dtype=np.int64)
    if len(crest_hex20):
        blocks.append(("hexahedron20", crest_hex20))
        body_ids.append(np.full(len(crest_hex20), 5, dtype=np.int32))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_hexa20_crest",
                np.zeros(len(crest_hex20), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("crest", len(crest_hex20)))
        named_bodies["crest"] = ("hexahedron20", crest_hex20, 5)
    elif len(crest_hex):
        blocks.append(("hexahedron", crest_hex))
        body_ids.append(np.full(len(crest_hex), 5, dtype=np.int32))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_hexa8_crest",
                np.zeros(len(crest_hex), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("crest", len(crest_hex)))
        named_bodies["crest"] = ("hexahedron", crest_hex, 5)
    if len(crest_tet):
        blocks.append(("tetra", crest_tet))
        body_ids.append(np.full(len(crest_tet), 5, dtype=np.int32))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_tetra4_crest",
                np.zeros(len(crest_tet), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("crest_fill", len(crest_tet)))
        named_bodies["crest_fill"] = ("tetra", crest_tet, 5)
    foundation_hex20 = np.asarray(arrays.get(
        "hexa20_foundation", np.empty((0, 20), dtype=np.int64)
    ), dtype=np.int64)
    foundation_hex = np.asarray(arrays.get(
        "hexa8_foundation", np.empty((0, 8), dtype=np.int64)
    ), dtype=np.int64)
    foundation_tet = np.asarray(arrays.get(
        "tetra4_foundation", np.empty((0, 4), dtype=np.int64)
    ), dtype=np.int64)
    if len(foundation_hex20):
        blocks.append(("hexahedron20", foundation_hex20))
        body_ids.append(np.full(len(foundation_hex20), 3, dtype=np.int32))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_hexa20_foundation",
                np.zeros(len(foundation_hex20), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("foundation", len(foundation_hex20)))
        named_bodies["foundation"] = ("hexahedron20", foundation_hex20, 3)
    elif len(foundation_hex):
        blocks.append(("hexahedron", foundation_hex))
        body_ids.append(np.full(len(foundation_hex), 3, dtype=np.int32))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_hexa8_foundation",
                np.zeros(len(foundation_hex), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("foundation", len(foundation_hex)))
        named_bodies["foundation"] = ("hexahedron", foundation_hex, 3)
    if len(foundation_tet):
        blocks.append(("tetra", foundation_tet))
        body_ids.append(np.full(len(foundation_tet), 3, dtype=np.int32))
        wall_region_ids.append(np.asarray(
            arrays.get(
                "wall_region_id_tetra4_foundation",
                np.zeros(len(foundation_tet), dtype=np.int32),
            ),
            dtype=np.int32,
        ))
        body_labels.append(("foundation_wedge", len(foundation_tet)))
        named_bodies["foundation_wedge"] = ("tetra", foundation_tet, 3)
    bedrock_hex = np.asarray(arrays.get(
        "hexa8_bedrock", np.empty((0, 8), dtype=np.int64)
    ), dtype=np.int64)
    bedrock_tet = np.asarray(arrays.get(
        "tetra4_bedrock", np.empty((0, 4), dtype=np.int64)
    ), dtype=np.int64)
    if len(bedrock_hex):
        blocks.append(("hexahedron", bedrock_hex))
        body_ids.append(np.full(len(bedrock_hex), 2, dtype=np.int32))
        wall_region_ids.append(np.zeros(len(bedrock_hex), dtype=np.int32))
        body_labels.append(("bedrock", len(bedrock_hex)))
        named_bodies["bedrock"] = ("hexahedron", bedrock_hex, 2)
    elif len(bedrock_tet):
        blocks.append(("tetra", bedrock_tet))
        body_ids.append(np.full(len(bedrock_tet), 2, dtype=np.int32))
        wall_region_ids.append(np.zeros(len(bedrock_tet), dtype=np.int32))
        body_labels.append(("bedrock", len(bedrock_tet)))
        named_bodies["bedrock"] = ("tetra", bedrock_tet, 2)

    if not blocks or not any(name == "wall" for name, _ in body_labels):
        raise ValueError("Whole-model topology export requires a wall volume")
    wall_foundation_contact = np.asarray(arrays.get(
        "tri3_wall_foundation_contact",
        np.empty((0, 3), dtype=np.int64),
    ), dtype=np.int64)
    foundation_bedrock_contact = np.asarray(arrays.get(
        "tri3_foundation_bedrock_contact",
        np.empty((0, 3), dtype=np.int64),
    ), dtype=np.int64)
    if len(wall_foundation_contact):
        named_bodies["wall_foundation_contact"] = (
            "triangle", wall_foundation_contact, 17
        )
    if len(foundation_bedrock_contact):
        named_bodies["foundation_bedrock_contact"] = (
            "triangle", foundation_bedrock_contact, 18
        )
    dormant_quads = np.asarray(
        arrays.get(
            "dormant_wall_region_quad_faces",
            np.empty((0, 4), dtype=np.int64),
        ),
        dtype=np.int64,
    ).reshape(-1, 4)
    dormant_quad_ids = np.asarray(
        arrays.get(
            "dormant_wall_region_quad_boundary_ids",
            np.empty(0, dtype=np.int64),
        ),
        dtype=np.int32,
    )
    dormant_tris = np.asarray(
        arrays.get(
            "dormant_wall_region_tri_faces",
            np.empty((0, 3), dtype=np.int64),
        ),
        dtype=np.int64,
    ).reshape(-1, 3)
    dormant_tri_ids = np.asarray(
        arrays.get(
            "dormant_wall_region_tri_boundary_ids",
            np.empty(0, dtype=np.int64),
        ),
        dtype=np.int32,
    )
    dormant_blocks = []
    if len(dormant_quads):
        if len(dormant_quad_ids) != len(dormant_quads):
            raise ValueError("Dormant wall-region quad IDs are inconsistent")
        dormant_blocks.append((
            np.vstack((
                dormant_quads[:, [0, 1, 2]],
                dormant_quads[:, [0, 2, 3]],
            )),
            np.concatenate((dormant_quad_ids, dormant_quad_ids)),
        ))
    if len(dormant_tris):
        if len(dormant_tri_ids) != len(dormant_tris):
            raise ValueError("Dormant wall-region triangle IDs are inconsistent")
        dormant_blocks.append((dormant_tris, dormant_tri_ids))
    dormant_ids_by_block = [
        np.zeros(len(ids), dtype=np.int32) for ids in body_ids
    ]
    for cells, boundary_ids in dormant_blocks:
        blocks.append(("triangle", cells))
        body_ids.append(np.full(len(cells), 19, dtype=np.int32))
        wall_region_ids.append(np.zeros(len(cells), dtype=np.int32))
        dormant_ids_by_block.append(boundary_ids)
    if dormant_blocks:
        named_bodies["wall_region_boundaries"] = (
            "triangle",
            np.vstack([cells for cells, unused in dormant_blocks]),
            19,
        )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "whole_model_topology.vtu"
    meshio.write(
        path,
        meshio.Mesh(
            points,
            blocks,
            cell_data={
                "GeometryIds": body_ids,
                "Wall_Region_Id": wall_region_ids,
                "Dormant_Region_Boundary_Id": dormant_ids_by_block,
            },
        ),
    )
    vtm_root = ET.Element(
        "VTKFile", type="vtkMultiBlockDataSet", version="1.0",
        byte_order="LittleEndian",
    )
    collection = ET.SubElement(vtm_root, "vtkMultiBlockDataSet")
    body_files = []
    for index, name in enumerate((
        "wall", "wall_transition", "crest", "crest_fill",
        "foundation", "foundation_wedge",
        "bedrock",
        "wall_foundation_contact", "foundation_bedrock_contact",
        "wall_region_boundaries",
    )):
        if name not in named_bodies:
            continue
        cell_type, cells, geometry_id = named_bodies[name]
        body_path = output / f"whole_model_{name}.vtu"
        region_ids = np.zeros(len(cells), dtype=np.int32)
        key = {
            "wall": (
                "wall_region_id_hexa20_wall"
                if "hexa20_wall" in arrays
                else "wall_region_id_hexa8_wall"
            ),
            "wall_transition": "wall_region_id_tetra4_wall",
            "crest": (
                "wall_region_id_hexa20_crest"
                if "hexa20_crest" in arrays
                else "wall_region_id_hexa8_crest"
            ),
            "crest_fill": "wall_region_id_tetra4_crest",
            "foundation": (
                "wall_region_id_hexa20_foundation"
                if "hexa20_foundation" in arrays
                else "wall_region_id_hexa8_foundation"
            ),
            "foundation_wedge": "wall_region_id_tetra4_foundation",
        }.get(name)
        if key in arrays:
            region_ids = np.asarray(arrays[key], dtype=np.int32)
        boundary_ids = np.zeros(len(cells), dtype=np.int32)
        if name == "wall_region_boundaries":
            boundary_ids = np.concatenate([
                ids for unused, ids in dormant_blocks
            ])
        meshio.write(
            body_path,
            meshio.Mesh(
                points, [(cell_type, cells)],
                cell_data={
                    "GeometryIds": [
                        np.full(len(cells), geometry_id, dtype=np.int32)
                    ],
                    "Wall_Region_Id": [region_ids],
                    "Dormant_Region_Boundary_Id": [boundary_ids],
                },
            ),
        )
        body_files.append(str(body_path.resolve()))
        ET.SubElement(
            collection, "DataSet", index=str(index),
            name=name.replace("_", " ").title(),
            file=body_path.name,
        )
    vtm_path = output / "whole_model_topology.vtm"
    ET.ElementTree(vtm_root).write(
        vtm_path, encoding="utf-8", xml_declaration=True
    )
    return {
        "vtu": str(path.resolve()),
        "vtm": str(vtm_path.resolve()),
        "body_files": body_files,
        "bodies": dict(body_labels),
        "geometry_ids": {
            "wall": 1,
            "wall_transition": 1,
            "crest": 5,
            "crest_fill": 5,
            "bedrock": 2,
            "foundation": 3,
            "foundation_wedge": 3,
            "wall_foundation_contact": 17,
            "foundation_bedrock_contact": 18,
        },
    }


def export_mesh(arrays: dict, displacement: np.ndarray, output: Path,
                damage: np.ndarray, opening: np.ndarray,
                concrete_cell_stress: dict | None = None) -> dict:
    import meshio

    points = np.asarray(arrays["nodes"], dtype=float)
    native_wall = "hexa8_wall" in arrays
    concrete = np.asarray(
        arrays["hexa8_wall"] if native_wall else arrays["tetra4_concrete"], dtype=np.int64)
    tet_wall = np.asarray(arrays.get(
        "tetra4_wall", np.empty((0, 4), dtype=np.int64)
    ), dtype=np.int64) if native_wall else np.empty((0, 4), dtype=np.int64)
    hex_crest = np.asarray(
        arrays.get("hexa8_crest", np.empty((0, 8), dtype=np.int64)),
        dtype=np.int64,
    ) if native_wall else np.empty((0, 8), dtype=np.int64)
    tet_crest = np.asarray(
        arrays.get("tetra4_crest", np.empty((0, 4), dtype=np.int64)),
        dtype=np.int64,
    ) if native_wall else np.empty((0, 4), dtype=np.int64)
    hex_foundation = np.asarray(
        arrays.get("hexa8_foundation", np.empty((0, 8), dtype=np.int64)),
        dtype=np.int64,
    ) if native_wall else np.empty((0, 8), dtype=np.int64)
    tet_foundation = np.asarray(
        arrays["tetra4_foundation"],
        dtype=np.int64,
    ) if native_wall else np.empty((0, 4), dtype=np.int64)
    tet_rock = np.asarray(arrays["tetra4_bedrock"], dtype=np.int64)
    hex_rock = np.asarray(
        arrays.get("hexa8_bedrock", np.empty((0, 8), dtype=np.int64)),
        dtype=np.int64,
    )
    rock_count = len(tet_rock) + len(hex_rock)
    tetra = (np.vstack((tet_wall, tet_crest, tet_foundation, tet_rock))
             if native_wall and (
                 len(tet_wall) or len(tet_crest)
                 or len(tet_foundation) or len(tet_rock)
             )
             else np.vstack((concrete, tet_rock)) if not native_wall and (len(concrete) or len(tet_rock))
             else np.empty((0, 4), dtype=int))
    if native_wall:
        regions = np.concatenate((
            np.ones(len(concrete), int),
            np.full(len(hex_crest), 5, int),
            np.full(len(hex_foundation), 3, int),
            np.full(len(hex_rock), 2, int),
            np.ones(len(tet_wall), int),
            np.full(len(tet_crest), 5, int),
            np.full(len(tet_foundation), 3, int),
            np.full(len(tet_rock), 2, int),
        ))
    else:
        regions = np.concatenate((arrays["concrete_body_ids"], np.full(rock_count, 2)))
    if displacement.shape != points.shape or not np.isfinite(displacement).all():
        raise ValueError("Aster ParaView export requires a finite full nodal displacement field")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "aster_final.vtu"
    hexa = np.vstack((concrete, hex_crest, hex_foundation, hex_rock)) if native_wall and (
        len(concrete) or len(hex_crest) or len(hex_foundation) or len(hex_rock)
    ) else concrete if native_wall else np.empty((0, 8), dtype=np.int64)
    blocks = ([("hexahedron", hexa)] if len(hexa) else [])
    block_lengths = [len(hexa)] if blocks else []
    if len(tetra):
        blocks.append(("tetra", tetra))
        block_lengths.append(len(tetra))
    def by_block(values):
        if len(block_lengths) <= 1:
            return [values]
        result = []
        offset = 0
        for length in block_lengths:
            result.append(values[offset:offset + length])
            offset += length
        return result
    cell_data = {"GeometryIds": by_block(regions)}
    if "damaged_cells" in arrays:
        cell_data["selected_material"] = by_block(arrays["damaged_cells"].astype(np.int32))
    if concrete_cell_stress:
        # Final-state constant P1 stress per concrete (wall + foundation) cell; rock
        # cells carry NaN because no rock constitutive stress is recovered here.
        for name, values in concrete_cell_stress.items():
            values = np.asarray(values, dtype=float)
            if values.shape != (
                len(concrete) + len(tet_wall) + len(hex_crest)
                + len(tet_crest) + len(tet_foundation)
                + len(hex_foundation),
            ):
                raise ValueError(f"Concrete cell stress array {name} does not match the concrete cells")
            positions = np.cumsum((
                0, len(concrete), len(tet_wall), len(hex_crest),
                len(tet_crest), len(hex_foundation), len(tet_foundation),
            ))
            ordered = np.concatenate((
                values[positions[0]:positions[1]],
                values[positions[2]:positions[3]],
                values[positions[4]:positions[5]],
                np.full(len(hex_rock), np.nan),
                values[positions[1]:positions[2]],
                values[positions[3]:positions[4]],
                values[positions[5]:positions[6]],
                np.full(len(tet_rock), np.nan),
            ))
            cell_data[name] = by_block(ordered)
    meshio.write(path, meshio.Mesh(points, blocks,
                                  point_data={"displacement": displacement},
                                  cell_data=cell_data))
    mixed_joints = bool(
        len(arrays.get("tetra4_wall", ()))
    )
    quad_joints = np.asarray(arrays.get(
        "quad8_joints", np.empty((0, 8), dtype=np.int64)
    ), dtype=np.int64)
    penta_joints = np.asarray((arrays.get(
        "penta6_joints", np.empty((0, 6), dtype=np.int64)
    ) if mixed_joints or not len(quad_joints) else np.empty((0, 6))),
        dtype=np.int64)
    joint_count = len(quad_joints) + len(penta_joints)
    if damage.shape != (joint_count,) or opening.shape != damage.shape or not (
            np.isfinite(damage).all() and np.isfinite(opening).all()):
        raise ValueError("Aster joint export requires finite per-facet damage and opening")
    joint_path = output / "aster_joints.vtu"
    if joint_count:
        blocks, damage_blocks, opening_blocks = [], [], []
        if len(quad_joints):
            blocks.append(("quad", quad_joints[:, :4]))
            damage_blocks.append(damage[:len(quad_joints)])
            opening_blocks.append(opening[:len(quad_joints)])
        if len(penta_joints):
            blocks.append(("triangle", penta_joints[:, :3]))
            damage_blocks.append(damage[len(quad_joints):])
            opening_blocks.append(opening[len(quad_joints):])
        meshio.write(joint_path, meshio.Mesh(
            points, blocks,
            cell_data={
                "joint_damage_state": damage_blocks,
                "normal_opening_m": opening_blocks,
            },
        ))
    root = ET.Element("VTKFile", type="vtkMultiBlockDataSet", version="1.0", byte_order="LittleEndian")
    blocks = ET.SubElement(root, "vtkMultiBlockDataSet")
    ET.SubElement(blocks, "DataSet", index="0", name="Whole model displacement", file=path.name)
    if joint_count:
        ET.SubElement(blocks, "DataSet", index="1", name="Wall cohesive joints", file=joint_path.name)
    collection = output / "aster_results.vtm"
    ET.ElementTree(root).write(collection, encoding="utf-8", xml_declaration=True)
    return {"vtu": str(path.resolve()), "joint_vtu": str(joint_path.resolve()) if joint_count else None, "vtm": str(collection.resolve()),
            "coordinate_convention": "undeformed",
            "displacement_units": "m"}


def export_joint_series(arrays: dict, load_factors: np.ndarray, damage: np.ndarray,
                        opening: np.ndarray, output: Path) -> dict | None:
    """Write one VTP/VTU time state per converged cohesive load factor."""
    import meshio

    points = np.asarray(arrays["nodes"], dtype=float)
    quad_joints = np.asarray(arrays.get(
        "quad8_joints", np.empty((0, 8), dtype=np.int64)
    ), dtype=np.int64)
    penta_joints = np.asarray(arrays.get(
        "penta6_joints", np.empty((0, 6), dtype=np.int64)
    ), dtype=np.int64)
    joint_count = len(quad_joints) + len(penta_joints)
    damage = np.asarray(damage, dtype=float)
    opening = np.asarray(opening, dtype=float)
    factors = np.asarray(load_factors, dtype=float)
    if not joint_count:
        return None
    if damage.shape != opening.shape or damage.shape != (len(factors), joint_count):
        raise ValueError("Cohesive time-series fields do not match joint and load-step counts")
    output.mkdir(parents=True, exist_ok=True)
    root = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    collection = ET.SubElement(root, "Collection")
    snapshots = []
    for index, factor in enumerate(factors):
        path = output / f"joint_state_{index:04d}.vtu"
        blocks, damage_blocks, opening_blocks, opening_mm_blocks = [], [], [], []
        if len(quad_joints):
            blocks.append(("quad", quad_joints[:, :4]))
            damage_blocks.append(damage[index, :len(quad_joints)])
            opening_blocks.append(opening[index, :len(quad_joints)])
            opening_mm_blocks.append(1000.0 * opening[index, :len(quad_joints)])
        if len(penta_joints):
            blocks.append(("triangle", penta_joints[:, :3]))
            damage_blocks.append(damage[index, len(quad_joints):])
            opening_blocks.append(opening[index, len(quad_joints):])
            opening_mm_blocks.append(1000.0 * opening[index, len(quad_joints):])
        meshio.write(path, meshio.Mesh(
            points, blocks,
            cell_data={
                "joint_damage_state": damage_blocks,
                "normal_opening_m": opening_blocks,
                "normal_opening_mm": opening_mm_blocks,
            }))
        ET.SubElement(collection, "DataSet", timestep=repr(float(factor)),
                      part="0", file=path.name)
        snapshots.append({
            "load_factor": float(factor),
            "vtu": path.name,
            "peak_opening_mm": float(1000.0 * max(0.0, opening[index].max())),
        })
    pvd = output / "joint_history.pvd"
    ET.ElementTree(root).write(pvd, encoding="utf-8", xml_declaration=True)
    return {
        "pvd": str(pvd.resolve()),
        "snapshots": snapshots,
        "time_parameter": "load_factor",
        "opening_units": "normal_opening_m and normal_opening_mm",
    }
