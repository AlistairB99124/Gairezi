"""One-shot pre-MUMPS tangent capture for an opt-in diagnostic process."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np


SCHEMA_VERSION = 1
_ACTIVE_HOOK = None


class CaptureHook:
    """Process-local MUMPS capture hook with explicit rollback."""

    def __init__(
        self,
        output_path: Path,
        target_node: str,
        target_component: str,
        *,
        problem_solver_module: Any = None,
        capture_solver_factory: Any = None,
        mpi_rank: int | None = None,
        mpi_size: int | None = None,
    ) -> None:
        self.output_path = output_path
        self.error_path = output_path.with_name(
            f"{output_path.stem}_error.json")
        self.target_node = target_node
        self.target_component = target_component
        self._attempted = False
        self._installed = False
        self._context: dict[str, object] = {}
        self._status_events: list[dict[str, object]] = []
        self._problem_solver_module = problem_solver_module
        self._capture_solver_factory = capture_solver_factory
        self._original_incremental_solver_class = None
        self._capture_incremental_solver_class = None
        self._mpi_rank = mpi_rank
        self._mpi_size = mpi_size

    def install(self) -> "CaptureHook":
        try:
            if self._problem_solver_module is None:
                from code_aster.Solvers.ProblemSolver import (
                    problem_solver as problem_solver_module,
                )
                self._problem_solver_module = problem_solver_module
            module = self._problem_solver_module
            self._original_incremental_solver_class = (
                module.IncrementalSolver)
            if self._mpi_rank is None or self._mpi_size is None:
                from code_aster.Utilities import MPI
                self._mpi_rank = int(MPI.ASTER_COMM_WORLD.Get_rank())
                self._mpi_size = int(MPI.ASTER_COMM_WORLD.Get_size())
            if self._mpi_rank != 0:
                self._installed = True
                return self

            self._capture_incremental_solver_class = (
                self._capture_solver_factory(
                    self._original_incremental_solver_class, self)
                if self._capture_solver_factory is not None
                else self._build_capture_incremental_solver(
                    self._original_incremental_solver_class)
            )
            module.IncrementalSolver = self._capture_incremental_solver_class
            self._installed = True
            self._write_status("installed", {
                "mpi_rank": self._mpi_rank,
                "mpi_size": self._mpi_size,
                "original_incremental_solver": (
                    f"{self._original_incremental_solver_class.__module__}."
                    f"{self._original_incremental_solver_class.__name__}"
                ),
                "capture_incremental_solver": (
                    f"{self._capture_incremental_solver_class.__module__}."
                    f"{self._capture_incremental_solver_class.__name__}"
                ),
            })
        except Exception as error:
            self._write_error(error)
            self.uninstall()
        return self

    def uninstall(self) -> None:
        if (self._problem_solver_module is not None
                and self._original_incremental_solver_class is not None):
            self._problem_solver_module.IncrementalSolver = (
                self._original_incremental_solver_class)
        self._installed = False

    def _capture_before_factorize(
        self, linear_solver: Any, matrix: Any, matrix_type: object,
        time_increment: float,
    ) -> None:
        try:
            solver_name = (
                linear_solver.solverName()
                if linear_solver is not None
                and hasattr(linear_solver, "solverName")
                else ""
            )
            self._context = {
                "matrix_type": str(matrix_type),
                "time_increment": float(time_increment),
            }
            self._write_status("factorize_dispatch_seen", {
                "solver_name": solver_name,
                "solver_class": (
                    f"{type(linear_solver).__module__}."
                    f"{type(linear_solver).__name__}"
                    if linear_solver is not None else "",
                ),
                "matrix_present": matrix is not None,
            })
            if solver_name == "MUMPS":
                self._capture_once(matrix)
            else:
                self._write_error(RuntimeError(
                    f"Factorize dispatch was not MUMPS: {solver_name!r}"))
        except Exception as error:
            self._write_error(error)

    def _build_capture_incremental_solver(self, base_class):
        capture = self
        if not base_class.__module__.startswith("code_aster."):
            class CaptureIncrementalSolver(base_class):
                def solve(self, matrix_type, matrix=None):
                    jacobian = matrix
                    linear_solver = self.mumps
                    capture._capture_before_factorize(
                        linear_solver,
                        jacobian,
                        matrix_type,
                        self.phys_state.time_curr,
                    )
                    return linear_solver.factorize(
                        jacobian, raiseException=True)
            CaptureIncrementalSolver.__name__ = (
                f"Capture{base_class.__name__}")
            return CaptureIncrementalSolver

        from code_aster.Objects import DiscreteComputation
        from code_aster.Solvers.Basics import SolverFeature
        from code_aster.Solvers.Basics import SolverOptions as SOP
        from code_aster.Utilities import profile

        class CaptureIncrementalSolver(base_class):
            @profile
            @SolverFeature.check_once
            def solve(self, matrix_type, matrix=None):
                """Solve the iteration.

                Arguments:
                    matrix_type (str): type of matrix used.
                    matrix (AssemblyMatrixDisplacementReal, optional): Stiffness matrix
                        to be reused.

                Returns:
                    tuple (FieldOnNodesReal, AssemblyMatrixDisplacementReal): Tuple
                    with incremental primal, Jacobian matrix used (if computed).
                """
                contact_manager = self.get_feature(SOP.Contact, optional=True)

                if contact_manager:
                    contact_manager.update(self.phys_state)
                    contact_manager.pairing(self.phys_pb)

                if not matrix:
                    jacobian = self.opers_manager.getJacobian(matrix_type)
                else:
                    jacobian = matrix

                scaling = self.opers_manager.getLagrangeScaling(matrix_type)
                residuals = self.opers_manager.getResidual(scaling)
                convManager = self.get_feature(SOP.ConvergenceManager)
                convManager.evalNormResidual(residuals)

                if not convManager.isConverged():
                    disc_comp = DiscreteComputation(self.phys_pb)
                    diriBCs = disc_comp.getIncrementalDirichletBC(
                        self.phys_state.time_curr,
                        self.phys_state.primal_curr,
                    )
                    linear_solver = self.get_feature(SOP.LinearSolver)
                    if not jacobian.isFactorized():
                        capture._capture_before_factorize(
                            linear_solver,
                            jacobian,
                            matrix_type,
                            self.phys_state.time_curr,
                        )
                        linear_solver.factorize(
                            jacobian, raiseException=True)
                    primal_incr = linear_solver.solve(
                        residuals.resi, diriBCs)

                    lineSearch = self.get_feature(SOP.LineSearch)
                    lineSearch.use(self.opers_manager)
                    if lineSearch.activated():
                        primal_incr = lineSearch.solve(primal_incr, scaling)
                else:
                    primal_incr = self.phys_state.createPrimal(
                        self.phys_pb, 0.0)

                convManager.evalGeometricResidual(primal_incr)
                self.notifyObservers(convManager, matrix_type)
                return primal_incr, jacobian

        CaptureIncrementalSolver.__name__ = (
            f"Capture{base_class.__name__}")
        return CaptureIncrementalSolver

    def _capture_once(self, matrix: Any) -> None:
        if self._attempted:
            return
        self._attempted = True
        try:
            self._capture(matrix)
        except Exception as error:
            self._write_error(error)

    def _capture(self, matrix: Any) -> None:
        values, rows, columns, dimension = matrix.getValuesWithDescription()
        values = np.asarray(values, dtype=np.float64)
        rows = np.asarray(rows, dtype=np.int64)
        columns = np.asarray(columns, dtype=np.int64)
        if not (len(values) == len(rows) == len(columns)):
            raise RuntimeError("Sparse matrix arrays have inconsistent lengths")

        numbering = matrix.getDOFNumbering()
        physical_dofs = np.asarray(
            numbering.getPhysicalDOFs(), dtype=np.int64)
        lagrange_dofs = np.asarray(
            numbering.getLagrangeDOFs(True), dtype=np.int64)
        mesh = numbering.getMesh()
        target_equation = self._find_target_equation(
            numbering, mesh, physical_dofs)
        row_mask = rows == target_equation
        column_mask = columns == target_equation
        coupled = np.unique(np.concatenate((
            columns[row_mask],
            rows[column_mask],
        ))).astype(np.int64)
        identities = [
            self._equation_identity(numbering, mesh, int(equation))
            for equation in coupled
        ]
        diagonal = values[(rows == target_equation) & (columns == target_equation)]

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                    dir=self.output_path.parent,
                    prefix=f".{self.output_path.name}.",
                    suffix=".npz",
                    delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(
                    stream,
                    schema_version=np.asarray(SCHEMA_VERSION),
                    captured_at_utc=np.asarray(
                        datetime.now(timezone.utc).isoformat()),
                    time_increment=np.asarray(
                        self._context.get("time_increment", np.nan),
                        dtype=np.float64),
                    matrix_type=np.asarray(
                        str(self._context.get("matrix_type", "unknown"))),
                    matrix_dimension=np.asarray(int(dimension), dtype=np.int64),
                    matrix_symmetric=np.asarray(bool(matrix.isSymmetric())),
                    matrix_value_count=np.asarray(
                        len(values), dtype=np.int64),
                    physical_equation_count=np.asarray(
                        len(physical_dofs), dtype=np.int64),
                    lagrange_equation_count=np.asarray(
                        len(lagrange_dofs), dtype=np.int64),
                    matrix_values=values,
                    matrix_rows=rows,
                    matrix_columns=columns,
                    target_node=np.asarray(self.target_node),
                    target_component=np.asarray(self.target_component),
                    target_equation_zero_based=np.asarray(
                        target_equation, dtype=np.int64),
                    target_equation_one_based=np.asarray(
                        target_equation + 1, dtype=np.int64),
                    target_diagonal_values=diagonal,
                    target_row_columns=columns[row_mask],
                    target_row_values=values[row_mask],
                    target_column_rows=rows[column_mask],
                    target_column_values=values[column_mask],
                    coupled_equations=coupled,
                    coupled_nodes=np.asarray(
                        [item["node"] for item in identities]),
                    coupled_components=np.asarray(
                        [item["component"] for item in identities]),
                    coupled_physical=np.asarray(
                        [item["physical"] for item in identities],
                        dtype=np.bool_),
                )
            temporary.replace(self.output_path)
            self._write_status("captured", {
                "npz_sha256": hashlib.sha256(
                    self.output_path.read_bytes()).hexdigest(),
                "matrix_dimension": int(dimension),
                "matrix_value_count": int(len(values)),
                "matrix_symmetric": bool(matrix.isSymmetric()),
                "target_equation_zero_based": int(target_equation),
                "target_equation_one_based": int(target_equation + 1),
            })
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink(missing_ok=True)

    def _find_target_equation(
        self, numbering: Any, mesh: Any, physical_dofs: np.ndarray) -> int:
        matches = []
        for equation in physical_dofs:
            equation = int(equation)
            try:
                node = mesh.getNodeName(numbering.getNodeFromDOF(
                    equation))
                component = numbering.getComponentFromDOF(
                    equation)
            except Exception:
                continue
            if node == self.target_node and component == self.target_component:
                matches.append(equation)
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one equation for "
                f"{self.target_node}/{self.target_component}, found {len(matches)}")
        return matches[0]

    @staticmethod
    def _equation_identity(
        numbering: Any, mesh: Any, equation: int) -> dict[str, object]:
        try:
            node_id = numbering.getNodeFromDOF(equation)
            node = mesh.getNodeName(node_id)
        except Exception:
            node = ""
        try:
            component = numbering.getComponentFromDOF(equation)
        except Exception:
            component = ""
        try:
            physical = bool(numbering.isPhysicalDOF(equation))
        except Exception:
            physical = False
        return {
            "node": str(node),
            "component": str(component),
            "physical": physical,
        }

    def _write_error(self, error: Exception) -> None:
        try:
            self.error_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema_version": SCHEMA_VERSION,
                "status": "capture_failed_factorization_continues",
                "error_type": type(error).__name__,
                "message": str(error),
                "target_node": self.target_node,
                "target_component": self.target_component,
                "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            self._atomic_write_json(self.error_path, payload)
            self._write_status("capture_failed", {
                "error_type": type(error).__name__,
                "message": str(error),
            })
        except Exception as write_error:
            print(
                f"PRE_MUMPS_CAPTURE_ERROR={type(error).__name__}: {error}; "
                f"could not persist evidence: {write_error}",
                file=sys.stderr,
            )

    def _write_status(self, status: str, evidence: dict[str, object]) -> None:
        status_path = self.output_path.with_name(
            f"{self.output_path.stem}_status.json")
        event = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "target_node": self.target_node,
            "target_component": self.target_component,
            **evidence,
        }
        self._status_events.append(event)
        payload = {
            **event,
            "events": list(self._status_events),
        }
        try:
            status_path.parent.mkdir(parents=True, exist_ok=True)
            self._atomic_write_json(status_path, payload)
        except Exception as status_error:
            print(
                f"PRE_MUMPS_CAPTURE_STATUS_ERROR={type(status_error).__name__}: "
                f"{status_error}",
                file=sys.stderr,
            )

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                    mode="w",
                    dir=path.parent,
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                    delete=False,
                    encoding="utf-8") as stream:
                temporary = Path(stream.name)
                stream.write(json.dumps(payload, indent=2) + "\n")
            temporary.replace(path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink(missing_ok=True)


def install_pre_mumps_capture(
    output_path: str | Path,
    target_node: str,
    target_component: str,
    *,
    problem_solver_module: Any = None,
    capture_solver_factory: Any = None,
    mpi_rank: int | None = None,
    mpi_size: int | None = None,
) -> CaptureHook:
    """Install a process-local, one-shot pre-factorisation capture."""
    global _ACTIVE_HOOK
    if _ACTIVE_HOOK is not None:
        _ACTIVE_HOOK.uninstall()
    _ACTIVE_HOOK = CaptureHook(
        Path(output_path),
        target_node,
        target_component,
        problem_solver_module=problem_solver_module,
        capture_solver_factory=capture_solver_factory,
        mpi_rank=mpi_rank,
        mpi_size=mpi_size,
    ).install()
    return _ACTIVE_HOOK


def uninstall_pre_mumps_capture() -> None:
    """Roll back the process-local hook, if one is active."""
    global _ACTIVE_HOOK
    if _ACTIVE_HOOK is not None:
        _ACTIVE_HOOK.uninstall()
        _ACTIVE_HOOK = None
