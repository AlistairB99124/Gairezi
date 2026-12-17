"""Stress recovery and candidate-region helpers for native Code_Aster selection."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from Aster.automatic_screening import WALL_REGION, _wall_faces


def isotropic_elasticity(young_pa: float, poisson: float) -> np.ndarray:
    mu = float(young_pa) / (2 * (1 + float(poisson)))
    lam = float(young_pa) * float(poisson) / (
        (1 + float(poisson)) * (1 - 2 * float(poisson))
    )
    matrix = np.zeros((6, 6))
    matrix[:3, :3] = lam
    matrix[np.arange(3), np.arange(3)] += 2 * mu
    matrix[np.arange(3, 6), np.arange(3, 6)] = mu
    return matrix


def cell_stress_tensors(
    coordinates_m: np.ndarray,
    cells: np.ndarray,
    displacement_m: np.ndarray,
    elasticity: np.ndarray,
) -> np.ndarray:
    cells = np.asarray(cells)
    if not len(cells):
        return np.zeros((0, 3, 3))
    points = np.asarray(coordinates_m)[cells]
    homogeneous = np.concatenate((np.ones((len(cells), 4, 1)), points), axis=2)
    gradients = np.linalg.inv(homogeneous)[:, 1:, :]
    grad_u = np.einsum(
        "nia,naj->nij",
        gradients,
        np.asarray(displacement_m).reshape(-1, 3)[cells],
    )
    strain = 0.5 * (grad_u + np.swapaxes(grad_u, 1, 2))
    voigt = np.stack(
        (
            strain[:, 0, 0],
            strain[:, 1, 1],
            strain[:, 2, 2],
            2 * strain[:, 0, 1],
            2 * strain[:, 1, 2],
            2 * strain[:, 2, 0],
        ),
        axis=1,
    )
    stress = voigt @ np.asarray(elasticity).T
    return np.stack(
        (
            np.stack((stress[:, 0], stress[:, 3], stress[:, 5]), axis=1),
            np.stack((stress[:, 3], stress[:, 1], stress[:, 4]), axis=1),
            np.stack((stress[:, 5], stress[:, 4], stress[:, 2]), axis=1),
        ),
        axis=1,
    )


def region_cell_stresses(
    coordinates_m: np.ndarray,
    cells: np.ndarray,
    region_ids: np.ndarray,
    displacement_m: np.ndarray,
    material: dict,
) -> np.ndarray:
    cells, region_ids = np.asarray(cells), np.asarray(region_ids)
    if not np.isin(region_ids, (1, 2, 3)).all():
        raise ValueError(
            "Cell stress needs canonical wall/bedrock/foundation body tags"
        )
    stress = np.zeros((len(cells), 3, 3))
    for name, tags in (("concrete", (1, 3)), ("bedrock", (2,))):
        mask = np.isin(region_ids, tags)
        if mask.any():
            properties = material[name]
            stress[mask] = cell_stress_tensors(
                coordinates_m,
                cells[mask],
                displacement_m,
                isotropic_elasticity(
                    float(properties["youngs_modulus"]),
                    float(properties["poisson_ratio"]),
                ),
            )
    return stress


def candidate_region(
    tetrahedra: np.ndarray, regions: np.ndarray, seed_cells: np.ndarray, rings: int
) -> np.ndarray:
    tetrahedra = np.asarray(tetrahedra)
    wall = np.asarray(regions) == WALL_REGION
    incidence = sparse.csr_matrix(
        (
            np.ones(tetrahedra.size),
            (np.repeat(np.arange(len(tetrahedra)), 4), tetrahedra.ravel()),
        ),
        shape=(len(tetrahedra), int(tetrahedra.max()) + 1),
    )
    selected = np.zeros(len(tetrahedra), dtype=bool)
    selected[np.asarray(seed_cells, dtype=int)] = True
    selected &= wall
    for _ in range(int(rings)):
        nodes = np.asarray(incidence[selected].sum(axis=0)).ravel() > 0
        selected |= (np.asarray(incidence @ nodes.astype(float)).ravel() > 0) & wall
        selected &= wall
    return selected


def region_candidate_faces(
    tetrahedra: np.ndarray, regions: np.ndarray, selected: np.ndarray
) -> np.ndarray:
    faces, owners = _wall_faces(np.asarray(tetrahedra), np.asarray(regions))
    return faces[np.asarray(selected)[owners].all(axis=1)]


def maximum_overload_factor(config: dict) -> float:
    selection = config.get("damage_selection")
    value = (
        selection.get("maximum_overload_factor")
        if isinstance(selection, dict)
        else None
    )
    return 1.0 if value is None else float(value)
