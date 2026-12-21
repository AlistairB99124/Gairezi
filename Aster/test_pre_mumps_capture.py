import json
import ast
import inspect
import tempfile
from pathlib import Path
import textwrap
import unittest

import numpy as np

from Aster.pre_mumps_capture import install_pre_mumps_capture


class FakeMesh:
    def __init__(self) -> None:
        self.names = {
            1: "N1",
            2: "N2",
            31270: "N31270",
        }

    def getNodeName(self, node):
        return self.names[int(node)]


class FakeNumbering:
    def __init__(self) -> None:
        self.mesh = FakeMesh()
        self.by_equation = {
            0: (1, "DX"),
            1: (2, "DZ"),
            2: (31270, "DY"),
            3: (2, "LAGS_C"),
        }

    def getMesh(self):
        return self.mesh

    def getPhysicalDOFs(self, local=True):
        return [0, 1, 2]

    def getLagrangeDOFs(self, local=True):
        return [3]

    def getNodeFromDOF(self, equation, local=True):
        return self.by_equation[int(equation)][0]

    def getComponentFromDOF(self, equation, local=True):
        return self.by_equation[int(equation)][1]

    def isPhysicalDOF(self, equation):
        return int(equation) in {0, 1, 2}


class FakeMatrix:
    def __init__(self, fail=False) -> None:
        self.fail = fail
        self.numbering = FakeNumbering()
        self.values = np.asarray([10.0, -2.0, 5.0, 7.0, -1.0, 3.0])
        self.rows = np.asarray([0, 0, 1, 2, 2, 3], dtype=np.int64)
        self.columns = np.asarray([0, 2, 1, 2, 3, 2], dtype=np.int64)

    def getValuesWithDescription(self):
        if self.fail:
            raise RuntimeError("capture read failure")
        return self.values, self.rows, self.columns, 4

    def getDOFNumbering(self):
        return self.numbering

    def isSymmetric(self):
        return False

    def toNumpy(self):
        raise AssertionError("Dense matrix construction is forbidden")


class FakeMumpsSolver:
    calls = []

    @classmethod
    def reset(cls):
        cls.calls = []

    @classmethod
    def solverName(cls):
        return "MUMPS"

    def factorize(self, matrix, *args, **kwargs):
        type(self).calls.append((matrix, args, dict(kwargs)))


class FakeIncrementalSolver:
    def __init__(self) -> None:
        self.phys_state = type("State", (), {"time_curr": 0.2})()
        self.mumps = FakeMumpsSolver()

    def solve(self, matrix_type, matrix=None):
        linear_solver = self.mumps
        jacobian = matrix
        linear_solver.factorize(jacobian, raiseException=True)
        return None


class FakeLinearSolver:
    calls = []

    @classmethod
    def reset(cls):
        cls.calls = []

    @classmethod
    def solverName(cls):
        return "MUMPS"

    def factorize(self, matrix, *args, **kwargs):
        type(self).calls.append((matrix, args, dict(kwargs)))


class FailingFakeMumpsSolver(FakeMumpsSolver):
    def factorize(self, matrix, *args, **kwargs):
        type(self).calls.append((matrix, args, dict(kwargs)))
        raise RuntimeError("MUMPS factorization failed")


class InheritedMumpsSolver(FakeLinearSolver):
    pass


class FakeProblemSolverModule:
    IncrementalSolver = FakeIncrementalSolver


def fake_capture_solver_factory(base_class, capture):
    class CaptureIncrementalSolver(base_class):
        def solve(self, matrix_type, matrix=None):
            jacobian = matrix
            linear_solver = self.mumps
            capture._capture_before_factorize(
                linear_solver, jacobian, matrix_type,
                self.phys_state.time_curr)
            return linear_solver.factorize(
                jacobian, raiseException=True)
    return CaptureIncrementalSolver


def install_fake(output):
    FakeProblemSolverModule.IncrementalSolver = FakeIncrementalSolver
    return install_pre_mumps_capture(
        output,
        "N31270",
        "DY",
        mpi_rank=0,
        mpi_size=1,
        problem_solver_module=FakeProblemSolverModule,
        capture_solver_factory=fake_capture_solver_factory,
    )


class PreMumpsCaptureTests(unittest.TestCase):
    def setUp(self):
        FakeMumpsSolver.reset()

    def test_exports_full_sparse_matrix_and_target_couplings_before_factorize(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pre_mumps_tangent_capture.npz"
            hook = install_fake(output)
            matrix = FakeMatrix()
            FakeProblemSolverModule.IncrementalSolver().solve(
                "PRED_TANGENTE", matrix)
            hook.uninstall()

            self.assertTrue(output.is_file())
            self.assertEqual(len(FakeMumpsSolver.calls), 1)
            self.assertIs(FakeMumpsSolver.calls[0][0], matrix)
            self.assertEqual(
                FakeMumpsSolver.calls[0][2], {"raiseException": True})
            with np.load(output, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["matrix_values"], matrix.values)
                np.testing.assert_array_equal(data["matrix_rows"], matrix.rows)
                np.testing.assert_array_equal(data["matrix_columns"], matrix.columns)
                self.assertEqual(int(data["matrix_dimension"]), 4)
                self.assertFalse(bool(data["matrix_symmetric"]))
                self.assertEqual(int(data["target_equation_zero_based"]), 2)
                self.assertEqual(int(data["target_equation_one_based"]), 3)
                self.assertEqual(float(data["time_increment"]), 0.2)
                self.assertEqual(str(data["matrix_type"]), "PRED_TANGENTE")
                np.testing.assert_array_equal(
                    data["coupled_equations"], [0, 2, 3])
                self.assertIn("N31270", set(data["coupled_nodes"].tolist()))
                self.assertIn("DY", set(data["coupled_components"].tolist()))
                np.testing.assert_array_equal(
                    data["target_row_columns"], [2, 3])
                np.testing.assert_array_equal(
                    data["target_row_values"], [7.0, -1.0])
                np.testing.assert_array_equal(
                    data["target_column_rows"], [0, 2, 3])
                np.testing.assert_array_equal(
                    data["target_column_values"], [-2.0, 7.0, 3.0])

    def test_capture_failure_is_isolated_and_factorization_continues(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pre_mumps_tangent_capture.npz"
            hook = install_fake(output)
            matrix = FakeMatrix(fail=True)
            FakeProblemSolverModule.IncrementalSolver().solve(
                "PRED_TANGENTE", matrix)
            hook.uninstall()

            self.assertEqual(len(FakeMumpsSolver.calls), 1)
            self.assertFalse(output.exists())
            error = json.loads(
                output.with_name(f"{output.stem}_error.json").read_text(
                    encoding="utf-8"))
            self.assertEqual(
                error["status"], "capture_failed_factorization_continues")
            self.assertEqual(error["error_type"], "RuntimeError")

    def test_dispatch_marker_precedes_matrix_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pre_mumps_tangent_capture.npz"
            hook = install_fake(output)

            class OrderMatrix(FakeMatrix):
                def getValuesWithDescription(self):
                    status = json.loads(output.with_name(
                        f"{output.stem}_status.json").read_text(
                            encoding="utf-8"))
                    events = [
                        event["status"] for event in status["events"]
                    ]
                    if events != ["installed", "factorize_dispatch_seen"]:
                        raise AssertionError(
                            f"Matrix extraction preceded dispatch marker: "
                            f"{events}")
                    return super().getValuesWithDescription()

            try:
                FakeProblemSolverModule.IncrementalSolver().solve(
                    "PRED_TANGENTE", OrderMatrix())
            finally:
                hook.uninstall()
            self.assertTrue(output.is_file())

    def test_hook_captures_once_and_uninstalls(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pre_mumps_tangent_capture.npz"
            hook = install_fake(output)
            solver = FakeProblemSolverModule.IncrementalSolver()
            solver.solve("PRED_TANGENTE", FakeMatrix())
            first_stat = output.stat().st_mtime_ns
            solver.solve("TANGENTE", FakeMatrix())
            hook.uninstall()
            self.assertEqual(output.stat().st_mtime_ns, first_stat)
            self.assertEqual(len(FakeMumpsSolver.calls), 2)
            self.assertIs(
                FakeProblemSolverModule.IncrementalSolver,
                FakeIncrementalSolver)

    def test_problem_solver_module_uses_capture_subclass(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pre_mumps_tangent_capture.npz"
            hook = install_fake(output)
            self.assertIsNot(
                FakeProblemSolverModule.IncrementalSolver,
                FakeIncrementalSolver)
            FakeProblemSolverModule.IncrementalSolver().solve(
                "PRED_TANGENTE", FakeMatrix())
            hook.uninstall()
            self.assertTrue(output.is_file())
            self.assertEqual(len(FakeMumpsSolver.calls), 1)

    def test_factorization_failure_preserves_capture_and_dispatch_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pre_mumps_tangent_capture.npz"
            install_fake(output)
            class FailingIncremental(FakeIncrementalSolver):
                def __init__(self):
                    super().__init__()
                    self.mumps = FailingFakeMumpsSolver()
            with self.assertRaisesRegex(RuntimeError, "MUMPS"):
                class FailingCapture(
                    FakeProblemSolverModule.IncrementalSolver):
                    def __init__(self):
                        self.phys_state = type(
                            "State", (), {"time_curr": 0.2})()
                        self.mumps = FailingFakeMumpsSolver()
                FailingCapture().solve(
                    "PRED_TANGENTE", FakeMatrix())
            self.assertTrue(output.is_file())
            status = json.loads(
                output.with_name(
                    f"{output.stem}_status.json").read_text(
                        encoding="utf-8"))
            self.assertEqual(status["status"], "captured")
            self.assertEqual(
                [event["status"] for event in status["events"]],
                ["installed", "factorize_dispatch_seen", "captured"],
            )

    def test_nonzero_mpi_rank_does_not_race_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pre_mumps_tangent_capture.npz"
            FakeProblemSolverModule.IncrementalSolver = FakeIncrementalSolver
            hook = install_pre_mumps_capture(
                output,
                "N31270",
                "DY",
                mpi_rank=3,
                mpi_size=4,
                problem_solver_module=FakeProblemSolverModule,
                capture_solver_factory=fake_capture_solver_factory,
            )
            self.assertTrue(hook._installed)
            self.assertIsNone(hook._capture_incremental_solver_class)
            self.assertFalse(output.exists())
            self.assertFalse(
                output.with_name(
                    f"{output.stem}_status.json").exists())
            hook.uninstall()

    def test_real_code_aster_problem_solver_lookup_instantiates_capture_class(
            self):
        try:
            from code_aster.Solvers.ProblemSolver import (
                problem_solver as problem_solver_module,
            )
        except ImportError as error:
            self.skipTest(f"Code_Aster runtime unavailable: {error}")

        class Provider:
            def __init__(self, provide):
                self.provide = provide

        class ProductionLookup:
            def __init__(self):
                self.incremental_solver = None

            def get_feature(self, option, optional=False):
                return None

            def _get(self, option, required):
                return Provider(option)

            def use(self, feature):
                self.incremental_solver = feature

        original = problem_solver_module.IncrementalSolver
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pre_mumps_tangent_capture.npz"
            hook = install_pre_mumps_capture(
                output,
                "N31270",
                "DY",
                mpi_rank=0,
                mpi_size=1,
                problem_solver_module=problem_solver_module,
            )
            self.addCleanup(hook.uninstall)
            lookup = ProductionLookup()
            incremental = (
                problem_solver_module.ProblemSolver
                ._get_incremental_solver(lookup)
            )
            self.assertIs(incremental, lookup.incremental_solver)
            self.assertIs(
                type(incremental),
                hook._capture_incremental_solver_class,
            )
            self.assertIs(
                problem_solver_module.IncrementalSolver,
                hook._capture_incremental_solver_class,
            )
            self.assertIsInstance(incremental, original)
            hook.uninstall()
            self.assertIs(
                problem_solver_module.IncrementalSolver, original)

    def test_real_code_aster_solve_body_only_adds_capture_call(self):
        try:
            from code_aster.Solvers.ProblemSolver import (
                problem_solver as problem_solver_module,
            )
        except ImportError as error:
            self.skipTest(f"Code_Aster runtime unavailable: {error}")

        class StripCaptureCall(ast.NodeTransformer):
            def visit_Expr(self, node):
                call = node.value if isinstance(
                    node.value, ast.Call) else None
                function = call.func if call is not None else None
                if (
                    isinstance(function, ast.Attribute)
                    and function.attr == "_capture_before_factorize"
                ):
                    return None
                return self.generic_visit(node)

        original = problem_solver_module.IncrementalSolver
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "pre_mumps_tangent_capture.npz"
            hook = install_pre_mumps_capture(
                output,
                "N31270",
                "DY",
                mpi_rank=0,
                mpi_size=1,
                problem_solver_module=problem_solver_module,
            )
            self.addCleanup(hook.uninstall)
            try:
                original_ast = ast.parse(textwrap.dedent(
                    inspect.getsource(original.solve)))
                capture_ast = ast.parse(textwrap.dedent(
                    inspect.getsource(
                        hook._capture_incremental_solver_class.solve)))
                capture_ast = StripCaptureCall().visit(capture_ast)
                ast.fix_missing_locations(capture_ast)
                self.assertEqual(
                    ast.dump(original_ast, include_attributes=False),
                    ast.dump(capture_ast, include_attributes=False),
                )
                self.assertEqual(
                    inspect.signature(original.solve),
                    inspect.signature(
                        hook._capture_incremental_solver_class.solve),
                )
            finally:
                hook.uninstall()


if __name__ == "__main__":
    unittest.main()
