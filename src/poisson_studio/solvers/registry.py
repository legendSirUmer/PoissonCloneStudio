"""Solver factory and metadata catalog for UI selectors and benchmarking."""

from __future__ import annotations

from poisson_studio.contracts import SolverMethod
from poisson_studio.solvers.base import BaseSolver
from poisson_studio.solvers.conjugate_gradient import ConjugateGradientSolver
from poisson_studio.solvers.gauss_seidel import GaussSeidelSolver
from poisson_studio.solvers.jacobi import JacobiSolver
from poisson_studio.solvers.sor import SORSolver

_SOLVER_CLASSES: dict[SolverMethod, type[BaseSolver]] = {
    SolverMethod.JACOBI: JacobiSolver,
    SolverMethod.GAUSS_SEIDEL: GaussSeidelSolver,
    SolverMethod.SOR: SORSolver,
    SolverMethod.CONJUGATE_GRADIENT: ConjugateGradientSolver,
}


def list_solvers() -> list[BaseSolver]:
    """Instantiate all four registered solvers in curriculum order."""
    return [cls() for cls in _SOLVER_CLASSES.values()]


def get_solver(method: SolverMethod) -> BaseSolver:
    """Return a solver instance for ``method``."""
    if method not in _SOLVER_CLASSES:
        raise ValueError(f"Unknown solver method: {method!r}")
    return _SOLVER_CLASSES[method]()
