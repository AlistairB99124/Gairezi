"""Extract the nodal result fields Code_Aster wrote into ``result.med``
(``DEPL``, ``SIGM_NOEU``) into a plain ``.npz`` archive that the rest of the
toolchain (``.venv``, Python 3.15) can read without needing ``medcoupling``.
Also writes ``result_stress.vtu`` beside the archive for stock ParaView,
which does not include Salome's MED reader. This contains nodal stress
components, principal stresses and von Mises stress in Pa on the stress
field's concrete volume mesh (wall and foundation only).

Must be run with Code_Aster's own bundled Python interpreter
(``<install>/external/Python3.10/python.exe``), exactly like
``convert_arrays_to_med.py``, because ``medcoupling``/``MEDLoader`` are only
importable from that interpreter.

Field name/mesh name notes learned by inspecting a real ``result.med``
(not documented anywhere obvious):

* The MED mesh is renamed internally by Code_Aster to a generic name (e.g.
  ``"00000001"``), not the ``NOM_MED`` used at ``LIRE_MAILLAGE`` -- use
  ``MEDLoader.GetMeshNames`` to discover it rather than assuming ``"WALL"``.
* ``IMPR_RESU(... RESU=_F(RESULTAT=RESU, NOM_CHAM=('DEPL', 'SIGM_NOEU', ...)))``
  writes field names prefixed with the result-object name:
  ``"RESU____DEPL"``, ``"RESU____SIGM_NOEU"`` (the prefix is whatever
  variable name receives ``MECA_STATIQUE`` in the ``.comm`` file, padded
  with underscores).
* ``SIGM_NOEU``'s 6 Voigt components are ordered
  ``(SIXX, SIYY, SIZZ, SIXY, SIXZ, SIYZ)`` -- note ``xz``/``yz`` are swapped
  relative to ``Elmer.analyze_stress.stress_tensor``'s
  ``(xx, yy, zz, xy, yz, xz)`` convention; this script reorders to match
  Elmer's convention so the rest of the comparison code can be shared.

Usage::

    <code_aster_install>\\external\\Python3.10\\python.exe extract_result_fields.py \\
        <result.med> <output aster_result_fields.npz>
"""
from __future__ import annotations

import os
import json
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

import MEDLoader as ml  # noqa: E402
import numpy as np  # noqa: E402

# RESU is the variable name MECA_STATIQUE/CALC_CHAMP assign to in
# Aster/generate_elastic_case.py; IMPR_RESU pads it to 8 chars with
# underscores to build the on-disk field name.
RESULT_NAME_PREFIX = "RESU____"
# SIGM_NOEU order (SIXX, SIYY, SIZZ, SIXY, SIXZ, SIYZ) -> Elmer's
# (xx, yy, zz, xy, yz, xz): swap the last two components.
_SIGM_NOEU_TO_ELMER_ORDER = (0, 1, 2, 3, 5, 4)


def concrete_cell_keys(
    points: np.ndarray, cells: np.ndarray, decimals: int = 8
) -> list[bytes]:
    """Return geometry keys independent of cell node ordering."""
    cell_points = np.rint(
        np.asarray(points, dtype=float)[np.asarray(cells, dtype=np.int64)]
        * (10.0 ** decimals)
    ).astype(np.int64)
    order = np.lexsort((
        cell_points[:, :, 2],
        cell_points[:, :, 1],
        cell_points[:, :, 0],
    ), axis=1)
    ordered = np.take_along_axis(
        cell_points, order[:, :, np.newaxis], axis=1
    )
    return [cell.tobytes() for cell in ordered]


def stress_scalars(stress_raw: np.ndarray) -> dict[str, np.ndarray]:
    """Scalar fields from Code_Aster's (xx, yy, zz, xy, xz, yz) stresses, in Pa."""
    if stress_raw.ndim != 2 or stress_raw.shape[1] != 6 or not np.isfinite(stress_raw).all():
        raise ValueError("Expected finite nodal stresses with shape (node_count, 6)")
    fields = {
        f"stress_{component}_pa": stress_raw[:, i]
        for i, component in enumerate(("xx", "yy", "zz", "xy", "xz", "yz"))
    }
    tensor = np.empty((len(stress_raw), 3, 3), dtype=np.float64)
    tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2] = stress_raw[:, :3].T
    tensor[:, 0, 1] = tensor[:, 1, 0] = stress_raw[:, 3]
    tensor[:, 0, 2] = tensor[:, 2, 0] = stress_raw[:, 4]
    tensor[:, 1, 2] = tensor[:, 2, 1] = stress_raw[:, 5]
    principal = np.linalg.eigvalsh(tensor)
    for i, name in enumerate(("min", "mid", "max")):
        fields[f"principal_{name}_pa"] = principal[:, i]
    fields["von_mises_pa"] = np.sqrt(
        ((principal[:, 2] - principal[:, 1]) ** 2
         + (principal[:, 1] - principal[:, 0]) ** 2
         + (principal[:, 0] - principal[:, 2]) ** 2) / 2.0,
    )
    return fields


def export_stress_vtu(
    sigm, out_path: Path, geometry_ids: np.ndarray | None = None,
) -> Path:
    """Preserve the MED stress support and node order, including coincident joint nodes."""
    stress_raw = np.array(sigm.getArray().toNumPyArray(), dtype=np.float64)
    fields = []
    for name, values in stress_scalars(stress_raw).items():
        field = ml.MEDCouplingFieldDouble(ml.ON_NODES, ml.ONE_TIME)
        field.setMesh(sigm.getMesh())
        field.setName(name)
        field.setArray(ml.DataArrayDouble(values.reshape(-1, 1).copy()))
        field.setTime(*sigm.getTime())
        field.checkConsistencyLight()
        fields.append(field)
    if geometry_ids is not None:
        geometry_ids = np.asarray(geometry_ids, dtype=np.int64)
        if geometry_ids.ndim != 1 or len(geometry_ids) != sigm.getMesh().getNumberOfCells():
            raise ValueError("Geometry IDs must contain one value per concrete cell")
        geometry = ml.MEDCouplingFieldDouble(ml.ON_CELLS, ml.ONE_TIME)
        geometry.setMesh(sigm.getMesh())
        geometry.setName("GeometryIds")
        geometry.setArray(ml.DataArrayDouble(
            geometry_ids.astype(np.float64).reshape(-1, 1).copy()
        ))
        geometry.setTime(*sigm.getTime())
        geometry.checkConsistencyLight()
        fields.append(geometry)
    written = Path(ml.MEDCouplingFieldDouble.WriteVTK(str(out_path.with_suffix("")), fields))
    if not written.is_file() or written.stat().st_size == 0:
        raise RuntimeError(f"Stress VTU export did not produce a nonempty file: {written}")
    return written


def extract(result_med_path: Path, out_path: Path) -> dict:
    print("Extracting mesh and nodal result fields...", flush=True)
    mesh_names = ml.GetMeshNames(str(result_med_path))
    if not mesh_names:
        raise RuntimeError(f"{result_med_path} contains no mesh")
    mesh_name = mesh_names[0]

    depl = ml.ReadFieldNode(str(result_med_path), mesh_name, 0, RESULT_NAME_PREFIX + "DEPL", 1, 1)
    sigm = ml.ReadFieldNode(str(result_med_path), mesh_name, 0, RESULT_NAME_PREFIX + "SIGM_NOEU", 1, 1)
    print("Restricting result fields to concrete groups...", flush=True)
    mesh_arrays_path = result_med_path.parent.parent / "three_body_mesh_arrays.npz"
    if mesh_arrays_path.is_file():
        with np.load(mesh_arrays_path) as arrays:
            if "source_node_ids" in arrays:
                full_points = np.asarray(depl.getMesh().getCoords().toNumPyArray())
                np.testing.assert_allclose(full_points, arrays["nodes"], rtol=0., atol=1e-9)
                np.savez_compressed(
                    mesh_arrays_path.parent / "aster_full_displacement.npz",
                    coordinates_m=full_points,
                    displacement_m=depl.getArray().toNumPyArray(),
                    source_node_ids=arrays["source_node_ids"],
                )
                np.savez_compressed(
                    result_med_path.parent / "_diagnostic_displacement.npz",
                    displacement_m=depl.getArray().toNumPyArray(),
                )

    med_mesh = ml.MEDFileUMesh(str(result_med_path))
    groups = med_mesh.getGroupsOnSpecifiedLev(0)
    mode = "full_volume"
    if mesh_arrays_path.is_file():
        manifest_path = mesh_arrays_path.parent / "mesh_manifest.json"
        if manifest_path.is_file():
            mode = json.loads(manifest_path.read_text(encoding="utf-8")).get(
                "bedrock_analysis_mode", "full_volume",
            )
    native_wall = False
    native_hexa_foundation = False
    has_crest = False
    if mesh_arrays_path.is_file():
        with np.load(mesh_arrays_path) as array_file:
            native_wall = (
                "hexa20_wall" in array_file or "hexa8_wall" in array_file
            )
            native_hexa_foundation = (
                (
                    "hexa20_foundation" in array_file
                    and len(array_file["hexa20_foundation"]) > 0
                )
                or (
                    "hexa8_foundation" in array_file
                    and len(array_file["hexa8_foundation"]) > 0
                )
            )
            has_crest = (
                any(len(array_file[key]) > 0 for key in (
                    "hexa20_crest", "hexa8_crest", "tetra4_crest",
                ) if key in array_file)
            )
    if native_wall and "FOUNDATION" in groups:
        required_groups = {"WALL", "FOUNDATION"}
        if not required_groups.issubset(groups):
            raise RuntimeError(
                "Native mixed concrete result is missing a concrete body group"
            )
        wall_cell_ids = np.asarray(
            med_mesh.getGroupArr(0, "WALL").toNumPyArray(), dtype=np.int64
        )
        wall_tetra_cell_ids = (
            np.asarray(med_mesh.getGroupArr(0, "WALL_TETRA").toNumPyArray(),
                       dtype=np.int64)
            if "WALL_TETRA" in groups else np.empty(0, dtype=np.int64)
        )
        foundation_cell_ids = np.asarray(
            med_mesh.getGroupArr(0, "FOUNDATION").toNumPyArray(), dtype=np.int64
        )
        crest_cell_ids = (
            np.asarray(
                med_mesh.getGroupArr(0, "CREST_BODY").toNumPyArray(),
                dtype=np.int64,
            )
            if has_crest and "CREST_BODY" in groups
            else np.empty(0, dtype=np.int64)
        )
        if has_crest and not len(crest_cell_ids):
            raise RuntimeError(
                "Native mixed concrete result is missing the CREST_BODY group"
            )
        cell_ids = np.concatenate((
            wall_cell_ids, wall_tetra_cell_ids, crest_cell_ids,
            foundation_cell_ids,
        ))
        geometry_ids = np.concatenate((
            np.ones(len(wall_cell_ids), dtype=np.int64),
            np.ones(len(wall_tetra_cell_ids), dtype=np.int64),
            np.full(len(crest_cell_ids), 5, dtype=np.int64),
            np.full(len(foundation_cell_ids), 3, dtype=np.int64),
        ))
        group = "CONCRETE"
    else:
        group = (
            "WALL" if native_wall or mode == "elastic_layer"
            else "CONCRETE" if "CONCRETE" in groups else "WALL"
        )
        if group not in groups:
            raise RuntimeError("Result MED has no concrete volume group (CONCRETE or WALL)")
        cell_ids = med_mesh.getGroupArr(0, group)
        geometry_ids = np.ones(len(cell_ids), dtype=np.int64)
    if group not in ("CONCRETE", "WALL"):
        raise RuntimeError("Result MED has no concrete volume group (CONCRETE or WALL)")
    scope = (
        "wall" if mode == "elastic_layer" else
        "concrete" if native_hexa_foundation or group == "CONCRETE"
        else "legacy_wall"
    )
    # Subset by cell identity, not coordinates: opposite interface sides
    # have coincident nodes with different stresses.
    ids = (
        np.asarray(cell_ids.toNumPyArray(), dtype=np.int64)
        if hasattr(cell_ids, "toNumPyArray")
        else np.asarray(cell_ids, dtype=np.int64)
    ).tolist()
    depl = depl[ids]
    sigm = sigm[ids]
    print("Checking concrete result topology...", flush=True)
    points = np.array(depl.getMesh().getCoords().toNumPyArray(), dtype=np.float64)
    displacement = np.array(depl.getArray().toNumPyArray(), dtype=np.float64)
    sigm_points = np.array(sigm.getMesh().getCoords().toNumPyArray(), dtype=np.float64)
    if not np.array_equal(points, sigm_points) or not np.array_equal(
        depl.getMesh().getNodalConnectivity().toNumPyArray(),
        sigm.getMesh().getNodalConnectivity().toNumPyArray(),
    ):
        raise RuntimeError("Concrete displacement and stress supports do not share node/cell ordering")
    stress = np.array(sigm.getArray().toNumPyArray(), dtype=np.float64)[:, _SIGM_NOEU_TO_ELMER_ORDER]

    if points.shape != displacement.shape or stress.shape != (len(points), 6):
        raise RuntimeError(
            f"Unexpected field shapes: points={points.shape}, "
            f"displacement={displacement.shape}, stress={stress.shape}",
        )

    result_vtu_path = out_path.parent / "result_stress.vtu"
    print("Mapping extracted concrete topology to source arrays...", flush=True)
    extra = {}
    if mesh_arrays_path.is_file():
        with np.load(mesh_arrays_path) as arrays:
            if "source_node_ids" in arrays:
                source_coordinates = np.asarray(arrays["nodes"], dtype=float)
                source_node_ids = np.asarray(
                    arrays["source_node_ids"], dtype=np.int64
                )
                packed = np.asarray(sigm.getMesh().getNodalConnectivity().toNumPyArray())
                offsets = np.asarray(
                    sigm.getMesh().getNodalConnectivityIndex().toNumPyArray(),
                    dtype=np.int64,
                )
                if native_wall:
                    result_cells = [
                        np.asarray(packed[start + 1:end], dtype=np.int64)
                        for start, end in zip(offsets[:-1], offsets[1:])
                    ]
                    catalog_blocks = []
                    for category, key, body in (
                        (
                            "wall_hex",
                            "hexa20_wall"
                            if "hexa20_wall" in arrays
                            else "hexa8_wall",
                            1,
                        ),
                        ("wall_tet", "tetra4_wall", 1),
                        (
                            "crest_hex",
                            "hexa20_crest"
                            if "hexa20_crest" in arrays
                            else "hexa8_crest",
                            5,
                        ),
                        ("crest_tet", "tetra4_crest", 5),
                        (
                            "foundation_hex",
                            "hexa20_foundation"
                            if "hexa20_foundation" in arrays
                            else "hexa8_foundation",
                            3,
                        ),
                        ("foundation_tet", "tetra4_foundation", 3),
                    ):
                        source = np.asarray(arrays.get(
                            key, np.empty((0, 20 if key.startswith("hexa20")
                                           else 8 if "hex" in key else 4),
                                           dtype=np.int64)
                        ), dtype=np.int64)
                        catalog_blocks.append((category, body, source))

                    catalog = {}
                    for category, body, source in catalog_blocks:
                        if not len(source):
                            continue
                        for local, (cell, key) in enumerate(zip(
                            source,
                            concrete_cell_keys(
                                np.asarray(arrays["nodes"]), source
                            ),
                        )):
                            if key in catalog:
                                raise RuntimeError(
                                    "Mixed concrete source cells have identical "
                                    "coordinate sets"
                                )
                            catalog[key] = (category, local, body, cell)
                    matched = [None] * len(result_cells)
                    result_indices_by_width = {}
                    for index, actual in enumerate(result_cells):
                        result_indices_by_width.setdefault(
                            len(actual), []
                        ).append(index)
                    for width, indices in result_indices_by_width.items():
                        actual_block = np.asarray(
                            [result_cells[index] for index in indices],
                            dtype=np.int64,
                        ).reshape(-1, width)
                        for index, key in zip(
                            indices,
                            concrete_cell_keys(points, actual_block),
                        ):
                            entry = catalog.pop(key, None)
                            if entry is None:
                                raise RuntimeError(
                                    "Mixed concrete result cell cannot be "
                                    "matched to a source wall/crest/"
                                    "foundation cell"
                                )
                            matched[index] = (
                                *entry, result_cells[index]
                            )
                    if catalog:
                        raise RuntimeError(
                            "Mixed concrete result is missing source cells"
                        )
                    print(f"Matched {len(matched)} concrete cells.", flush=True)
                    source_cells = [entry[3] for entry in matched]
                    cell_bodies = np.asarray([entry[2] for entry in matched], dtype=np.int64)
                    if (len(result_cells) != len(source_cells)
                            or any(len(actual) != len(expected)
                                   for actual, expected in zip(result_cells, source_cells))):
                        raise RuntimeError("Concrete result topology differs from exported source")
                    cells = np.empty(0, dtype=np.int64)
                else:
                    cells = packed.reshape(-1, 5)[:, 1:]
                    source_cells = arrays["tetra4_concrete"]
                    cell_bodies = arrays["concrete_body_ids"]
                if mode == "elastic_layer" and not native_wall:
                    source_cells = source_cells[cell_bodies == 1]
                    cell_bodies = cell_bodies[cell_bodies == 1]
                if not native_wall and cells.shape != source_cells.shape:
                    raise RuntimeError("Concrete result topology differs from exported source")
                mapped = np.full(len(points), -1, dtype=np.int64)
                if native_wall:
                    cells_by_width = {}
                    for entry, actual in zip(matched, result_cells):
                        cells_by_width.setdefault(len(actual), []).append(
                            (np.asarray(actual, dtype=np.int64), entry[3])
                        )
                    source_points = source_coordinates
                    for width, mapped_cells in cells_by_width.items():
                        actual_block = np.asarray(
                            [actual for actual, _ in mapped_cells],
                            dtype=np.int64,
                        ).reshape(-1, width)
                        source_block = np.asarray(
                            [source for _, source in mapped_cells],
                            dtype=np.int64,
                        ).reshape(-1, width)
                        np.testing.assert_allclose(
                            points[actual_block],
                            source_points[source_block],
                            rtol=0.,
                            atol=1e-9,
                        )
                        actual_nodes = actual_block.reshape(-1)
                        expected_ids = source_node_ids[source_block].reshape(-1)
                        existing = mapped[actual_nodes]
                        assigned = existing >= 0
                        if np.any(existing[assigned] != expected_ids[assigned]):
                            raise RuntimeError(
                                "A concrete node maps to inconsistent source "
                                "identities across adjacent result cells"
                            )
                        mapped[actual_nodes] = expected_ids
                else:
                    mapped[cells.ravel()] = source_node_ids[
                        source_cells
                    ].ravel()
                if not native_wall and not np.array_equal(
                    mapped[cells], source_node_ids[source_cells]
                ):
                    raise RuntimeError("Result node identity is inconsistent")
                if not native_wall:
                    np.testing.assert_allclose(
                        points[cells], source_coordinates[source_cells],
                        rtol=0., atol=1e-9,
                    )
                if native_wall:
                    extra["vtu_hexa20"] = np.asarray(
                        [actual for actual, entry in zip(result_cells, matched)
                         if len(actual) == 20],
                        dtype=np.int64,
                    ).reshape(-1, 20)
                    extra["vtu_hexa20_geometry_ids"] = np.asarray(
                        [entry[2] for actual, entry in zip(result_cells, matched)
                         if len(actual) == 20],
                        dtype=np.int64,
                    )
                    extra["vtu_hexa8"] = np.asarray(
                        [actual for actual, entry in zip(result_cells, matched)
                         if len(actual) == 8],
                        dtype=np.int64,
                    ).reshape(-1, 8)
                    extra["vtu_hexa8_geometry_ids"] = np.asarray(
                        [entry[2] for actual, entry in zip(result_cells, matched)
                         if len(actual) == 8],
                        dtype=np.int64,
                    )
                    extra["vtu_tetra4"] = np.asarray(
                        [actual for actual, entry in zip(result_cells, matched)
                         if len(actual) == 4],
                        dtype=np.int64,
                    ).reshape(-1, 4)
                    extra["vtu_tetra4_geometry_ids"] = np.asarray(
                        [entry[2] for actual, entry in zip(result_cells, matched)
                         if len(actual) == 4],
                        dtype=np.int64,
                    )
                else:
                    extra["vtu_tetra4"] = np.asarray(cells, dtype=np.int64)
                    extra["vtu_tetra4_geometry_ids"] = np.asarray(
                        cell_bodies, dtype=np.int64
                    )
                extra["source_node_ids"] = mapped
                contact = np.asarray(
                    arrays.get("tri3_wall_foundation_contact",
                               np.empty((0, 3), dtype=np.int64)),
                    dtype=np.int64,
                )
                if len(contact):
                    coordinate_index = {
                        tuple(np.round(point, 8)): index
                        for index, point in enumerate(points)
                    }
                    extra["vtu_contact"] = np.asarray([
                        [coordinate_index[tuple(np.round(
                            source_coordinates[node_id], 8
                        ))] for node_id in triangle]
                        for triangle in contact
                    ], dtype=np.int64)
                    extra["vtu_contact_geometry_ids"] = np.full(
                        len(contact), 17, dtype=np.int64
                    )
                print("Mapped concrete source node identities.", flush=True)
                concrete_bodies = (1, 3, 5) if has_crest else (1, 3)
                for body in (
                    concrete_bodies
                    if native_wall or native_hexa_foundation
                    else (1,) if mode == "elastic_layer"
                    else (1, 3)
                ):
                    mask = np.zeros(len(points), dtype=bool)
                    if native_wall:
                        node_ids = [
                            node for cell, owner in zip(result_cells, cell_bodies)
                            if owner == body for node in cell
                        ]
                        if node_ids:
                            mask[np.unique(np.asarray(
                                node_ids, dtype=np.int64
                            ))] = True
                    else:
                        mask[np.unique(cells[cell_bodies == body])] = True
                    extra[f"body_{body}_mask"] = mask
                if native_wall:
                    sizes = {
                        "wall_hex": len(
                            arrays["hexa20_wall"]
                            if "hexa20_wall" in arrays
                            else arrays["hexa8_wall"]
                        ),
                        "wall_tet": len(arrays.get("tetra4_wall", ())),
                    }
                    tensors = {
                        name: np.empty((count, 3, 3), dtype=float)
                        for name, count in sizes.items()
                    }
                    for name, count in sizes.items():
                        if not count:
                            continue
                        indices = [
                            index
                            for index, entry in enumerate(matched)
                            if entry[0] == name
                        ]
                        block = np.asarray(
                            [result_cells[index] for index in indices],
                            dtype=np.int64,
                        )
                        six = stress[block].mean(axis=1)
                        tensors[name][:, 0, :] = six[:, [0, 3, 4]]
                        tensors[name][:, 1, :] = six[:, [3, 1, 5]]
                        tensors[name][:, 2, :] = six[:, [4, 5, 2]]
                    extra["wall_cell_stress_pa"] = tensors["wall_hex"]
                    extra["wall_tetra_cell_stress_pa"] = tensors["wall_tet"]
                    extra["crackable_cell_stress_pa"] = np.concatenate((
                        extra["wall_cell_stress_pa"],
                        extra["wall_tetra_cell_stress_pa"],
                    ))
                    extra["wall_source_cell_rows"] = np.asarray(
                        arrays["source_cell_rows"][
                            :sizes["wall_hex"] + sizes["wall_tet"]
                        ],
                        dtype=np.int64)
    np.savez_compressed(
        out_path,
        points_m=points,
        displacement_m=displacement,
        stress_pa=stress,
        reporting_scope=scope,
        **extra,
    )
    print("Extraction complete.", flush=True)
    return {
        "mesh_name": mesh_name,
        "node_count": int(len(points)),
        "reporting_scope": scope,
        "out_path": str(out_path.resolve()),
        "result_vtu_path": str(result_vtu_path.resolve()),
    }


def main() -> None:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <result.med> <aster_result_fields.npz>", file=sys.stderr)
        sys.exit(2)
    result = extract(Path(sys.argv[1]), Path(sys.argv[2]))
    print(result)


if __name__ == "__main__":
    main()
