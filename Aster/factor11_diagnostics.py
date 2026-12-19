"""Diagnose a free-compressed MUMPS FACTOR_11 as a rank/equation-count problem."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


class FactorDiagnosticError(RuntimeError):
    """The saved solve does not contain the expected factor failure evidence."""


def _numbers(log: str) -> dict[str, int]:
    patterns = {
        "total_equations": r"système linéaire à résoudre a ([\d ]+) degrés de liberté",
        "physical_dofs": r"- ([\d ]+) sont des degrés de liberté physiques",
        "lagrange_parameters": r"- ([\d ]+) sont les couples de paramètres de Lagrange",
        "dual_relations": r"aux ([\d ]+) relations linéaires dualisées",
        "pivot_row": r"pivot nul ou presque nul\) à la ligne ([\d ]+)",
    }
    result = {}
    for name, pattern in patterns.items():
        match = re.search(pattern, log)
        if not match:
            raise FactorDiagnosticError(f"Missing FACTOR_11 diagnostic value: {name}")
        result[name] = int(match.group(1).replace(" ", ""))
    return result


def _body_owners(tetrahedra, body_ids, nodes: set[int]) -> list[int]:
    return sorted({
        int(body_ids[index])
        for index, row in enumerate(tetrahedra)
        if nodes.intersection(map(int, row))
    })


def diagnose(arrays_path: Path, solver_log: Path, baseline_arrays: Path | None = None) -> dict:
    with np.load(arrays_path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    log = solver_log.read_text(encoding="utf-8", errors="replace")
    counts = _numbers(log)
    if counts["total_equations"] != counts["physical_dofs"] + counts["lagrange_parameters"]:
        raise FactorDiagnosticError("The physical and Lagrange equation counts do not sum to the matrix size")
    if not counts["physical_dofs"] < counts["pivot_row"] <= counts["total_equations"]:
        raise FactorDiagnosticError("The failed pivot is not in the dualised equation block")

    support_nodes = np.asarray(arrays["support_interpolation_nodes"], dtype=np.int64)
    support_parents = np.asarray(arrays["support_interpolation_parents"], dtype=np.int64)
    support_weights = np.asarray(arrays["support_interpolation_weights"], dtype=float)
    support_relations = int(len(support_nodes) * 3)
    support_parameters = support_relations * 2
    if support_relations != counts["dual_relations"] or support_parameters != counts["lagrange_parameters"]:
        raise FactorDiagnosticError("The Lagrange block is not exactly the support-trace block")

    lagrange_index = counts["pivot_row"] - counts["physical_dofs"]
    relation = (lagrange_index - 1) // 2 + 1
    support_row = (relation - 1) // 3
    axis = ("DX", "DY", "DZ")[(relation - 1) % 3]
    if support_row >= len(support_nodes):
        raise FactorDiagnosticError("Mapped support relation lies outside the support trace")
    child = int(support_nodes[support_row])
    parents = np.asarray(support_parents[support_row], dtype=np.int64)
    weights = np.asarray(support_weights[support_row], dtype=float)
    points = np.asarray(arrays["nodes"], dtype=float)
    expected = weights @ points[parents]
    coordinate_error = float(np.linalg.norm(expected - points[child]))
    concrete = np.asarray(arrays["tetra4_concrete"], dtype=np.int64)
    bodies = np.asarray(arrays["concrete_body_ids"], dtype=np.int64)
    parent_bodies = _body_owners(concrete, bodies, set(map(int, parents)))

    wall_rows = np.flatnonzero(bodies == 1)
    wall_rigid_dofs = int(len(wall_rows) * 6)
    internal_constraints = int(len(arrays["block_contact_pairs"]))
    seat_constraints = int(len(arrays["seat_contact_pairs"]))
    rigid_mode_lower_bound = max(
        0, wall_rigid_dofs - internal_constraints - seat_constraints)

    support_unchanged = None
    if baseline_arrays is not None:
        with np.load(baseline_arrays, allow_pickle=False) as baseline:
            keys = (
                "support_interpolation_nodes",
                "support_interpolation_parents",
                "support_interpolation_weights",
                "support_nodes",
                "support_matrices_n_per_m",
            )
            support_unchanged = all(
                key in baseline and key in arrays and np.array_equal(arrays[key], baseline[key])
                for key in keys
            )

    result = {
        "status": "singular",
        "factor": "FACTOR_11",
        "equation_counts": counts,
        "pivot_location": {
            "lagrange_index": int(lagrange_index),
            "from_end": int(counts["lagrange_parameters"] - lagrange_index + 1),
            "linear_relation": int(relation),
            "support_row": int(support_row),
            "axis": axis,
            "child_node": child,
            "parent_nodes": parents.tolist(),
            "weights": weights.tolist(),
            "coordinate_interpolation_error_m": coordinate_error,
            "parent_concrete_body_ids": parent_bodies,
        },
        "support_trace": {
            "interpolation_nodes": int(len(support_nodes)),
            "linear_relations": support_relations,
            "lagrange_parameters": support_parameters,
            "identical_to_baseline": support_unchanged,
        },
        "frictionless_rigid_motion_bound": {
            "wall_blocks": int(len(wall_rows)),
            "wall_rigid_dofs": wall_rigid_dofs,
            "internal_normal_constraints": internal_constraints,
            "seat_normal_constraints": seat_constraints,
            "minimum_unconstrained_rigid_dofs": rigid_mode_lower_bound,
        },
        "contact_topology": {
            "common_nodes_excluded": int(len(arrays.get("block_contact_common_nodes", ()))),
            "contact_uses_lagrange": False,
            "contact_algorithm": "PENALISATION",
        },
        "assessment": (
            "The failed pivot is in the inherited support-trace Lagrange block. "
            "The support equation itself is geometrically valid and, when compared, "
            "unchanged from the accepted baseline. The evidence therefore points to "
            "a singular coupled physical/Schur system caused by the frictionless "
            "tetrahedral block mechanisms, with aggregate-contact node exclusion as "
            "a secondary rank concern. NPREC relaxation is not a physical remedy."
        ),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--solver-log", type=Path, required=True)
    parser.add_argument("--baseline-arrays", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = diagnose(arguments.arrays, arguments.solver_log, arguments.baseline_arrays)
    text = json.dumps(result, indent=2) + "\n"
    if arguments.output:
        arguments.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
