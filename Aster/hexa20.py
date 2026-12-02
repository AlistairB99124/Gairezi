"""Shared-edge elevation of linear HEXA8 topology to quadratic HEXA20."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


HEX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


@dataclass(frozen=True)
class Hexa20Elevation:
    nodes: np.ndarray
    blocks: tuple[np.ndarray, ...]
    edge_nodes: dict[tuple[int, int], int]
    added_node_edges: np.ndarray


def elevate_hexa8(
    nodes: np.ndarray,
    blocks: tuple[np.ndarray, ...] | list[np.ndarray],
) -> Hexa20Elevation:
    points = np.asarray(nodes, dtype=float)
    selected = tuple(
        np.asarray(block, dtype=np.int64).reshape(-1, 8)
        for block in blocks
    )
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("HEXA20 elevation requires finite 3-D coordinates")
    if not selected or any(len(block) == 0 for block in selected):
        raise ValueError("HEXA20 elevation requires every selected HEXA8 block to be nonempty")
    if min(block.min() for block in selected) < 0 or max(
        block.max() for block in selected
    ) >= len(points):
        raise ValueError("HEXA20 source connectivity is outside the node array")
    edges = np.unique(np.sort(np.concatenate([
        block[:, edge]
        for block in selected
        for edge in HEX_EDGES
    ], axis=0), axis=1), axis=0)
    edge_nodes = {
        tuple(map(int, edge)): len(points) + index
        for index, edge in enumerate(edges)
    }
    midpoint_nodes = (points[edges[:, 0]] + points[edges[:, 1]]) / 2.0
    elevated_blocks = []
    for block in selected:
        midsides = np.asarray([
            [
                edge_nodes[tuple(sorted((int(cell[a]), int(cell[b]))))]
                for a, b in HEX_EDGES
            ]
            for cell in block
        ], dtype=np.int64)
        elevated_blocks.append(np.column_stack((block, midsides)))
    return Hexa20Elevation(
        nodes=np.vstack((points, midpoint_nodes)),
        blocks=tuple(elevated_blocks),
        edge_nodes=edge_nodes,
        added_node_edges=edges,
    )


def elevate_quad4(
    quad: np.ndarray,
    edge_nodes: dict[tuple[int, int], int],
) -> np.ndarray:
    rows = np.asarray(quad, dtype=np.int64).reshape(-1, 4)
    try:
        midsides = np.asarray([
            [
                edge_nodes[
                    tuple(sorted((int(face[index]), int(face[(index + 1) % 4]))))
                ]
                for index in range(4)
            ]
            for face in rows
        ], dtype=np.int64)
    except KeyError as error:
        raise ValueError(
            "QUAD4 face edge does not belong to the elevated HEXA8 topology"
        ) from error
    return np.column_stack((rows, midsides))
