"""Average convergence rate of an iterative solver, computed from its residual history.

If the relative residual falls from r_0 to r_k in k iterations, the average
factor by which it shrinks per iteration is

    rho = (r_k / r_0) ** (1 / k)

rho close to 1 means slow convergence (e.g. Jacobi, about 0.999), and a smaller
rho means faster convergence. "Iterations per digit" = -1 / log10(rho) is the
number of iterations needed to make the error 10 times smaller.

This is read-only: it only uses numbers the solvers already recorded.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def average_convergence_factor(
    steps: Sequence[int],
    residuals: Sequence[float],
) -> float | None:
    """Return rho = (r_k / r_0)^(1/k), or None when it cannot be computed."""
    if len(steps) < 2 or len(residuals) < 2 or len(steps) != len(residuals):
        return None
    k = int(steps[-1]) - int(steps[0])
    r0 = float(residuals[0])
    rk = float(residuals[-1])
    if k <= 0 or r0 <= 0.0 or rk <= 0.0 or not math.isfinite(r0) or not math.isfinite(rk):
        return None
    return (rk / r0) ** (1.0 / k)


def iterations_per_digit(rho: float | None) -> float | None:
    """Iterations needed to reduce the residual 10x: -1 / log10(rho)."""
    if rho is None or not (0.0 < rho < 1.0):
        return None
    return -1.0 / math.log10(rho)
