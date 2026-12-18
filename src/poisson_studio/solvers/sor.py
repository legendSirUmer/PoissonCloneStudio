"""Module 3: Successive Over-Relaxation (SOR) iterative solver implemented from scratch."""

from __future__ import annotations

import numpy as np
from scipy import sparse as sp

from poisson_studio.contracts import SolverConfig, SolverMethod
from poisson_studio.solvers._kernels import sor_csr_loop, warmup_solver_kernels
from poisson_studio.solvers.base import BaseSolver


class SORSolver(BaseSolver):
    """Successive Over-Relaxation (SOR) with tunable relaxation factor omega in (0, 2)."""

    method = SolverMethod.SOR
    display_name = "Successive Over-Relaxation (SOR)"
    short_label = "SOR"
    formula_latex = (
        r"(D + \omega L)\,x^{(k+1)} = \omega b - \left[\omega U + (\omega - 1)D\right] x^{(k)}"
    )
    convergence_note = "In-place over-relaxed sweep achieving O(sqrt(N)) iterations near optimal omega*."
    uses_omega = True
    is_implemented = True

    def solve_channel(
        self,
        matrix_a: sp.csr_matrix,
        rhs_b: np.ndarray,
        config: SolverConfig,
        x0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[int], list[float], bool]:
        omega = float(config.omega)
        if not (0.0 < omega < 2.0):
            raise ValueError(
                f"SOR requires relaxation factor omega strictly in (0, 2) for SPD convergence; got {omega}."
            )

        warmup_solver_kernels()
        indptr, indices, data = self._prepare_csr(matrix_a)
        b = np.ascontiguousarray(rhs_b, dtype=np.float64)
        n = b.shape[0]

        x = (
            np.zeros(n, dtype=np.float64)
            if x0 is None
            else np.ascontiguousarray(x0, dtype=np.float64).copy()
        )

        max_iter = max(1, int(config.max_iter))
        rec = max(1, int(config.record_every))
        max_records = (max_iter // rec) + 3
        out_steps = np.empty(max_records, dtype=np.int32)
        out_res = np.empty(max_records, dtype=np.float64)

        count, converged = sor_csr_loop(
            indptr,
            indices,
            data,
            b,
            x,
            omega,
            max_iter,
            float(config.tol),
            rec,
            out_steps,
            out_res,
        )
        return x, out_steps[:count].tolist(), out_res[:count].tolist(), bool(converged)
