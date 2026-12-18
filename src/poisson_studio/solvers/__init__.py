"""Module 3: Iterative Numerical Solvers (Typed Stubs)."""

from poisson_studio.solvers.base import BaseSolver
from poisson_studio.solvers.conjugate_gradient import ConjugateGradientSolver
from poisson_studio.solvers.gauss_seidel import GaussSeidelSolver
from poisson_studio.solvers.jacobi import JacobiSolver
from poisson_studio.solvers.registry import get_solver, list_solvers
from poisson_studio.solvers.sor import SORSolver

__all__ = [
    "BaseSolver",
    "ConjugateGradientSolver",
    "GaussSeidelSolver",
    "JacobiSolver",
    "SORSolver",
    "get_solver",
    "list_solvers",
]
