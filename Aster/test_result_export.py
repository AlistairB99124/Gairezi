"""Stress visualization tests; run with Code_Aster's bundled Python for MED support."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

try:
    from Aster import extract_result_fields as exporter
except ModuleNotFoundError as error:
    if error.name != "MEDLoader":
        raise
    exporter = None


class WholeModelTopologyTests(unittest.TestCase):
    def test_extracted_vtu_preserves_wall_hex_and_foundation_tet(self):
        from Aster.export_extracted_result_vtu import export

        points = np.asarray([
            [0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
            [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.],
            [.5, .5, -1.],
        ])
        wall = np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
        foundation = np.asarray([
            [0, 1, 3, 8], [1, 2, 3, 8],
        ], dtype=np.int64)
        with tempfile.TemporaryDirectory() as directory:
            fields_path = Path(directory) / "fields.npz"
            np.savez(
                fields_path,
                points_m=points,
                displacement_m=np.zeros_like(points),
                stress_pa=np.zeros((len(points), 6)),
                vtu_hexa8=wall,
                vtu_hexa8_geometry_ids=np.asarray([1]),
                vtu_tetra4=foundation,
                vtu_tetra4_geometry_ids=np.asarray([3, 3]),
                vtu_contact=np.empty((0, 3), dtype=np.int64),
                vtu_contact_geometry_ids=np.empty(0, dtype=np.int64),
            )
            target = export(fields_path)
            mesh = __import__("meshio").read(target)
            np.testing.assert_array_equal(mesh.cells_dict["hexahedron"], wall)
            np.testing.assert_array_equal(mesh.cells_dict["tetra"], foundation)
            self.assertEqual(mesh.cells_dict["hexahedron"].shape[1], 8)
            self.assertEqual(mesh.cells_dict["tetra"].shape[1], 4)

    def test_native_crack_export_accepts_unrecovered_foundation_stress(self):
        from Aster.export_paraview import export_mesh
        arrays = {
            "nodes": np.asarray([
                [0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.],
                [0., 0., -1.], [1., 0., -1.], [1., 1., -1.], [0., 1., -1.],
                [0., 0., 2.], [1., 0., 2.],
                [1., 1., 2.], [0., 1., 2.],
            ]),
            "hexa8_wall": np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]]),
            "hexa8_crest": np.asarray([[4, 5, 6, 7, 12, 13, 14, 15]]),
            "tetra4_crest": np.empty((0, 4), dtype=np.int64),
            "hexa8_foundation": np.asarray([[8, 9, 10, 11, 0, 1, 2, 3]]),
            "tetra4_foundation": np.empty((0, 4), dtype=np.int64),
            "tetra4_bedrock": np.asarray([[8, 9, 10, 11]]),
            "hexa8_bedrock": np.empty((0, 8), dtype=np.int64),
            "quad8_joints": np.empty((0, 8), dtype=np.int64),
            "tri3_wall_foundation_contact": np.empty((0, 3), dtype=np.int64),
            "tri3_foundation_bedrock_contact": np.empty((0, 3), dtype=np.int64),
        }
        with tempfile.TemporaryDirectory() as directory:
            result = export_mesh(
                arrays, np.zeros_like(arrays["nodes"]), Path(directory),
                np.empty(0), np.empty(0),
                concrete_cell_stress={
                    "max_principal_stress_pa": np.array([1., 2., np.nan])
                },
            )
            self.assertTrue(Path(result["vtu"]).is_file())
            mesh = __import__("meshio").read(result["vtu"])
            self.assertIn(5, set(mesh.cell_data["GeometryIds"][0]))

    def test_buried_bedrock_centroid_is_detected(self):
        from Aster.build_three_body_mesh_arrays import (
            _bedrock_cells_in_foundation_trench,
            _foundation_contains_bedrock_centroids,
        )
        points = np.asarray([
            [-1., -1., -1.], [1., -1., -1.],
            [1., 1., -1.], [-1., 1., -1.],
            [-1., -1., 1.], [1., -1., 1.],
            [1., 1., 1.], [-1., 1., 1.],
            [-1., -1., 2.], [1., -1., 2.],
            [1., 1., 2.], [-1., 1., 2.],
            [.13, .07, .11], [.14, .07, .11],
            [.13, .08, .11], [.13, .07, .12],
        ])
        foundation = np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]])
        buried = np.asarray([[12, 13, 14, 15]])
        outside = np.asarray([[8, 9, 10, 11]])
        self.assertTrue(_foundation_contains_bedrock_centroids(
            points, foundation, buried
        )[0])
        self.assertFalse(_foundation_contains_bedrock_centroids(
            points, foundation, outside
        )[0])
        cap = np.asarray([[8, 9, 10, 11]])
        self.assertFalse(_bedrock_cells_in_foundation_trench(
            points, foundation, cap
        )[0])

    def test_whole_model_has_distinct_wall_foundation_and_bedrock_blocks(self):
        from Aster.export_paraview import export_whole_model_topology
        arrays = {
            "nodes": np.asarray([
                [0., 0., 0.], [1., 0., 0.], [1., 1., 0.],
                [0., 1., 0.], [0., 0., 1.], [1., 0., 1.],
                [1., 1., 1.], [0., 1., 1.], [0., 0., -1.],
                [1., 0., -1.], [1., 1., -1.], [0., 1., -1.],
                [0., 0., 2.], [1., 0., 2.],
                [1., 1., 2.], [0., 1., 2.],
            ]),
            "hexa8_wall": np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]]),
            "hexa8_foundation": np.asarray([
                [8, 9, 10, 11, 0, 1, 2, 3],
            ]),
            "tetra4_foundation": np.empty((0, 4), dtype=np.int64),
            "hexa8_crest": np.asarray([
                [4, 5, 6, 7, 12, 13, 14, 15],
            ]),
            "tetra4_crest": np.empty((0, 4), dtype=np.int64),
            "tetra4_bedrock": np.asarray([
                [8, 9, 10, 11],
            ]),
            "hexa8_bedrock": np.empty((0, 8), dtype=np.int64),
            "tri3_wall_foundation_contact": np.asarray([[0, 1, 2]]),
            "tri3_foundation_bedrock_contact": np.asarray([[8, 9, 10]]),
            "wall_region_id_hexa8_wall": np.asarray([3], dtype=np.int64),
            "wall_region_id_hexa8_crest": np.asarray([6], dtype=np.int64),
            "wall_region_id_hexa8_foundation": np.asarray([3], dtype=np.int64),
            "dormant_wall_region_quad_faces": np.asarray(
                [[0, 1, 5, 4]], dtype=np.int64
            ),
            "dormant_wall_region_quad_boundary_ids": np.asarray(
                [2], dtype=np.int64
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            result = export_whole_model_topology(arrays, Path(directory))
            collection = ET.parse(result["vtm"]).getroot()
            names = {
                item.attrib["name"]
                for item in collection.findall(".//DataSet")
            }
            self.assertEqual(names, {
                "Wall", "Foundation", "Bedrock",
                "Crest",
                "Wall Foundation Contact",
                "Foundation Bedrock Contact",
                "Wall Region Boundaries",
            })
            self.assertEqual(
                result["bodies"],
                {"wall": 1, "crest": 1, "foundation": 1, "bedrock": 1},
            )
            import meshio

            foundation = meshio.read(
                Path(directory) / "whole_model_foundation.vtu"
            )
            self.assertEqual(
                int(foundation.cell_data["Wall_Region_Id"][0][0]),
                3,
            )
            mesh = meshio.read(result["vtu"])
            self.assertIn("Wall_Region_Id", mesh.cell_data)
            self.assertIn("Dormant_Region_Boundary_Id", mesh.cell_data)
            all_region_ids = np.concatenate(mesh.cell_data["Wall_Region_Id"])
            all_boundary_ids = np.concatenate(
                mesh.cell_data["Dormant_Region_Boundary_Id"]
            )
            self.assertTrue(np.isin([3, 6], np.unique(all_region_ids)).all())
            self.assertEqual(
                int(np.count_nonzero(all_boundary_ids == 2)), 2
            )


@unittest.skipIf(exporter is None, "Requires Code_Aster's bundled MEDLoader")
class StressExportTests(unittest.TestCase):
    def test_uniaxial_hydrostatic_and_shear_invariants(self):
        stress = np.array([
            [12., 0., 0., 0., 0., 0.],
            [-8., -8., -8., 0., 0., 0.],
            [0., 0., 0., 0., 5., 0.],
            [0., 0., 0., 0., 0., 7.],
        ])
        fields = exporter.stress_scalars(stress)
        np.testing.assert_allclose(fields["principal_min_pa"], [0., -8., -5., -7.])
        np.testing.assert_allclose(fields["principal_mid_pa"], [0., -8., 0., 0.])
        np.testing.assert_allclose(fields["principal_max_pa"], [12., -8., 5., 7.])
        np.testing.assert_allclose(fields["von_mises_pa"], [12., 0., np.sqrt(75), np.sqrt(147)])
        for i, component in enumerate(("xx", "yy", "zz", "xy", "xz", "yz")):
            np.testing.assert_array_equal(fields[f"stress_{component}_pa"], stress[:, i])

    def test_invalid_stress_is_rejected(self):
        for stress in (np.zeros((3, 5)), np.zeros(6), np.full((4, 6), np.nan),
                       np.full((4, 6), np.inf)):
            with self.subTest(shape=stress.shape):
                with self.assertRaisesRegex(ValueError, "finite nodal stresses"):
                    exporter.stress_scalars(stress)

    def test_vtu_contains_scalar_point_fields_on_original_mesh(self):
        ml = exporter.ml
        mesh = ml.MEDCouplingUMesh.New("stress_support", 3)
        mesh.setCoords(ml.DataArrayDouble(np.array([
            [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
        ])))
        mesh.allocateCells(1)
        mesh.insertNextCell(ml.NORM_TETRA4, [0, 1, 2, 3])
        mesh.finishInsertingCells()
        sigm = ml.MEDCouplingFieldDouble(ml.ON_NODES, ml.ONE_TIME)
        sigm.setMesh(mesh)
        sigm.setArray(ml.DataArrayDouble(np.tile([12., 0., 0., 0., 0., 0.], (4, 1))))
        sigm.setTime(1., 1, 1)
        with tempfile.TemporaryDirectory(suffix=".aster") as directory:
            target = Path(directory) / "result_stress.vtu"
            self.assertEqual(
                exporter.export_stress_vtu(sigm, target, np.asarray([3])),
                target,
            )
            # MEDCoupling appends raw binary after the XML metadata.
            header = target.read_bytes().split(b"<AppendedData", 1)[0]
            root = ET.fromstring(header + b"</VTKFile>")
            piece = root.find(".//Piece")
            self.assertEqual(piece.attrib["NumberOfPoints"], "4")
            self.assertEqual(piece.attrib["NumberOfCells"], "1")
            arrays = piece.findall("./PointData/DataArray")
            self.assertEqual({array.attrib["Name"] for array in arrays},
                             set(exporter.stress_scalars(np.zeros((4, 6)))))
            self.assertTrue(all(array.attrib.get("NumberOfComponents", "1") == "1" for array in arrays))
            cell_arrays = piece.findall("./CellData/DataArray")
            self.assertEqual(
                {array.attrib["Name"] for array in cell_arrays},
                {"GeometryIds"},
            )

    def test_extract_excludes_reference_cells_and_preserves_coincident_sides(self):
        ml = exporter.ml
        tetra = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        mesh = ml.MEDCouplingUMesh.New("test_mesh", 3)
        mesh.setCoords(ml.DataArrayDouble(np.vstack([tetra, tetra, tetra + 20.])))
        mesh.allocateCells(3)
        for i in range(3):
            mesh.insertNextCell(ml.NORM_TETRA4, list(range(i * 4, (i + 1) * 4)))
        mesh.finishInsertingCells()
        med = ml.MEDFileUMesh.New()
        med.setMeshAtLevel(0, mesh)
        group = ml.DataArrayInt.New([0, 1])
        group.setName("CONCRETE")
        other = ml.DataArrayInt.New([2])
        other.setName("BEDROCK")
        med.setGroupsAtLevel(0, [group, other])
        with tempfile.TemporaryDirectory(suffix=".aster") as directory:
            path = Path(directory) / "result.med"
            archive = Path(directory) / "fields.npz"
            med.write(str(path), 2)
            for name, values in (
                ("DEPL", np.zeros((12, 3))),
                ("SIGM_NOEU", np.column_stack([
                    np.repeat([1e6, 2e6, 99e6], 4), np.zeros((12, 5)),
                ])),
            ):
                field = ml.MEDCouplingFieldDouble(ml.ON_NODES, ml.ONE_TIME)
                field.setName(exporter.RESULT_NAME_PREFIX + name)
                field.setMesh(mesh)
                field.setArray(ml.DataArrayDouble(values))
                field.setTime(0., 1, 1)
                ml.WriteFieldUsingAlreadyWrittenMesh(str(path), field)
            result = exporter.extract(path, archive)
            self.assertEqual(result["reporting_scope"], "concrete")
            with np.load(archive) as data:
                self.assertEqual(data["points_m"].shape, (8, 3))
                np.testing.assert_array_equal(data["points_m"][:4], data["points_m"][4:])
                np.testing.assert_array_equal(data["stress_pa"][:, 0], np.repeat([1e6, 2e6], 4))


if __name__ == "__main__":
    unittest.main()
