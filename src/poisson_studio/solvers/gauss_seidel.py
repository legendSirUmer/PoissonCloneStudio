"""Module 3: In-place Gauss-Seidel iterative solver implemented from scratch."""

from __future__ import annotations

import numpy as np
from scipy import sparse as sp

from poisson_studio.contracts import SolverConfig, SolverMethod
from poisson_studio.solvers._kernels import sor_csr_loop, warmup_solver_kernels
from poisson_studio.solvers.base import BaseSolver


class GaussSeidelSolver(BaseSolver):
    """In-place Gauss-Seidel iteration: (D + L) x^(k+1) = b - U x^(k)."""

    method = SolverMethod.GAUSS_SEIDEL
    display_name = "Gauss-Seidel iteration"
    short_label = "Gauss-Seidel"
    formula_latex = r"(D + L)\,x^{(k+1)} = b - U\,x^{(k)}"
    convergence_note = "In-place forward sweep reusing updated neighbors immediately; ~2x faster than Jacobi."
    uses_omega = False
    is_implemented = True

    def solve_channel(
        self,
        matrix_a: sp.csr_matrix,
        rhs_b: np.ndarray,
        config: SolverConfig,
        x0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[int], list[float], bool]:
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
            1.0,  # Gauss-Seidel corresponds strictly to omega = 1.0
            max_iter,
            float(config.tol),
            rec,
            out_steps,
            out_res,
        )
        return x, out_steps[:count].tolist(), out_res[:count].tolist(), bool(converged)
