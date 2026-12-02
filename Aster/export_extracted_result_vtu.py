"""Export extracted Code_Aster fields to ParaView without MED coupling."""
from __future__ import annotations

from pathlib import Path

import meshio
import numpy as np


def export(fields_path: Path, vtu_path: Path | None = None) -> Path:
    vtu_path = vtu_path or fields_path.with_name("result_stress.vtu")
    with np.load(fields_path, allow_pickle=False) as fields:
        points = np.asarray(fields["points_m"], dtype=float)
        displacement = np.asarray(fields["displacement_m"], dtype=float)
        stress = np.asarray(fields["stress_pa"], dtype=float)
        cells = []
        geometry = []
        for name, cell_type in (
            ("vtu_hexa20", "hexahedron20"),
            ("vtu_hexa8", "hexahedron"),
            ("vtu_tetra4", "tetra"),
        ):
            if name not in fields or len(fields[name]) == 0:
                continue
            block = np.asarray(fields[name], dtype=np.int64)
            block_geometry = np.asarray(
                fields[name + "_geometry_ids"], dtype=np.int64
            )
            cells.append((cell_type, block))
            geometry.append(block_geometry)
        contact = (
            np.asarray(fields["vtu_contact"], dtype=np.int64)
            if "vtu_contact" in fields and len(fields["vtu_contact"])
            else np.empty((0, 3), dtype=np.int64)
        )
        contact_geometry = (
            np.asarray(fields["vtu_contact_geometry_ids"], dtype=np.int64)
            if "vtu_contact_geometry_ids" in fields
            else np.empty(0, dtype=np.int64)
        )
        arrays_path = fields_path.parent.parent / "three_body_mesh_arrays.npz"
        if not len(contact) and arrays_path.is_file():
            with np.load(arrays_path, allow_pickle=False) as arrays:
                source_contact = np.asarray(
                    arrays.get(
                        "tri3_wall_foundation_contact",
                        np.empty((0, 3), dtype=np.int64),
                    ),
                    dtype=np.int64,
                )
                if len(source_contact):
                    coordinate_index = {
                        tuple(np.round(point, 8)): index
                        for index, point in enumerate(points)
                    }
                    contact = np.asarray([
                        [
                            coordinate_index[tuple(np.round(
                                arrays["nodes"][node_id], 8
                            ))]
                            for node_id in triangle
                        ]
                        for triangle in source_contact
                    ], dtype=np.int64)
                    contact_geometry = np.full(
                        len(contact), 17, dtype=np.int64
                    )
        if len(contact):
            cells.append((
                "triangle",
                contact,
            ))
            geometry.append(contact_geometry)
    if not cells:
        raise RuntimeError("Extracted result fields contain no concrete volume cells")
    tensor = np.empty((len(stress), 3, 3), dtype=float)
    tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2] = stress[:, :3].T
    tensor[:, 0, 1] = tensor[:, 1, 0] = stress[:, 3]
    tensor[:, 0, 2] = tensor[:, 2, 0] = stress[:, 4]
    tensor[:, 1, 2] = tensor[:, 2, 1] = stress[:, 5]
    principal = np.linalg.eigvalsh(tensor)
    point_data = {
        "Displacement_m": displacement,
        **{
            f"Stress_{component}_Pa": stress[:, index]
            for index, component in enumerate(("xx", "yy", "zz", "xy", "xz", "yz"))
        },
        "Principal_Min_Pa": principal[:, 0],
        "Principal_Mid_Pa": principal[:, 1],
        "Principal_Max_Pa": principal[:, 2],
        "Von_Mises_Pa": np.sqrt(
            (
                (principal[:, 2] - principal[:, 1]) ** 2
                + (principal[:, 1] - principal[:, 0]) ** 2
                + (principal[:, 0] - principal[:, 2]) ** 2
            ) / 2.0
        ),
    }
    meshio.write(
        vtu_path,
        meshio.Mesh(
            points,
            cells,
            point_data=point_data,
            cell_data={"GeometryIds": geometry},
        ),
        file_format="vtu",
    )
    return vtu_path

