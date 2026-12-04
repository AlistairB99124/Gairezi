"""Exact nodal hydrostatic loads for moving reservoir surfaces."""
from __future__ import annotations

import numpy as np
from Aster.hydraulic_loads import boundary_faces, triangle_pressure_forces


class ReservoirPressure:
    def __init__(self, arrays: dict, gradient: float):
        if not np.isfinite(gradient) or gradient <= 0:
            raise ValueError("Reservoir pressure gradient must be finite and positive")
        self.nodes = arrays["nodes"]
        self.gradient = gradient
        source = arrays["source_node_ids"]
        if "hexa8_wall" in arrays:
            volumes = [
                np.asarray(arrays["hexa8_wall"], dtype=np.int64),
                np.asarray(arrays.get("tetra4_wall", ()), dtype=np.int64).reshape(-1, 4),
                np.asarray(arrays.get("hexa8_crest", ()), dtype=np.int64).reshape(-1, 8),
                np.asarray(arrays.get("tetra4_crest", ()), dtype=np.int64).reshape(-1, 4),
                np.asarray(arrays.get("hexa8_foundation", ()), dtype=np.int64).reshape(-1, 8),
                np.asarray(arrays.get("hexa8_bedrock", ()), dtype=np.int64).reshape(-1, 8),
                np.asarray(arrays.get("tetra4_foundation", ()), dtype=np.int64).reshape(-1, 4),
                np.asarray(arrays.get("tetra4_bedrock", ()), dtype=np.int64).reshape(-1, 4),
            ]
            boundaries = [
                boundary_faces(cells, self.nodes, source)
                for cells in volumes if len(cells)
            ]
        else:
            volumes = np.vstack((
                arrays["tetra4_concrete"], arrays["tetra4_bedrock"]
            ))
            boundaries = [boundary_faces(volumes, self.nodes, source)]
        boundary = np.concatenate([faces for faces, _ in boundaries])
        normals = np.concatenate([normal for _, normal in boundaries])
        lookup = {tuple(sorted(face)): normal for face, normal in zip(source[boundary], normals)}
        self.surfaces = {}
        for name in ("tri3_upstream", "tri3_downstream", "tri3_crest"):
            quad_name = name.replace("tri3_", "quad4_")
            quads = np.asarray(arrays.get(quad_name, np.empty((0, 4))), dtype=np.int64).reshape(-1, 4)
            if len(quads):
                faces, outward = [], []
                boundary_source = [set(map(int, row)) for row in source[boundary]]
                boundary_normals = np.asarray(normals)
                for quad in quads:
                    ids = set(map(int, source[quad]))
                    candidates = [
                        index for index, triangle in enumerate(boundary_source)
                        if triangle <= ids
                    ]
                    if not candidates or set().union(*(boundary_source[index] for index in candidates)) != ids:
                        raise ValueError(f"{name} is not an exterior volume surface")
                    normal = boundary_normals[candidates].mean(axis=0)
                    magnitude = np.linalg.norm(normal)
                    if magnitude <= 0 or np.linalg.norm(boundary_normals[candidates] - normal, axis=1).max() > 1e-7:
                        raise ValueError(f"{name} has inconsistent exterior-face orientation")
                    normal /= magnitude
                    faces.extend((quad[[0, 1, 2]], quad[[0, 2, 3]]))
                    outward.extend((normal, normal))
                faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
                outward = np.asarray(outward, dtype=float).reshape(-1, 3)
            else:
                faces = np.asarray(arrays.get(name, np.empty((0, 3))), dtype=np.int64).reshape(-1, 3)
                try:
                    outward = np.asarray([lookup[tuple(sorted(face))] for face in source[faces]]).reshape(-1, 3)
                except KeyError as error:
                    raise ValueError(f"{name} is not an exterior volume surface") from error
            self.surfaces[name] = faces, outward

    def forces(self, surface_z: float, groups: tuple[str, ...]) -> np.ndarray:
        if not np.isfinite(surface_z):
            raise ValueError("Water surface elevation must be finite")
        forces = np.zeros_like(self.nodes)
        for group in groups:
            faces, normals = self.surfaces[group]
            for face, normal in zip(faces, normals):
                weights = triangle_pressure_forces(
                    self.nodes[face], surface_z - self.nodes[face, 2]) * self.gradient
                np.add.at(forces, face, -weights[:, None] * normal)
        return forces
