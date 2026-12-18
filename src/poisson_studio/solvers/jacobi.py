"""Module 3: Stationary Jacobi iterative solver implemented from scratch."""

from __future__ import annotations

import numpy as np
from scipy import sparse as sp

from poisson_studio.contracts import SolverConfig, SolverMethod
from poisson_studio.solvers._kernels import jacobi_csr_loop, warmup_solver_kernels
from poisson_studio.solvers.base import BaseSolver


class JacobiSolver(BaseSolver):
    """Stationary Jacobi iteration: x^(k+1) = D^-1 (b - (L + U) x^(k))."""

    method = SolverMethod.JACOBI
    display_name = "Jacobi iteration"
    short_label = "Jacobi"
    formula_latex = r"x^{(k+1)} = D^{-1}\left(b - (L + U)\,x^{(k)}\right)"
    convergence_note = "Embarrassingly parallel double-buffered updates; O(N) asymptotic iterations."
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

        diag = np.asarray(matrix_a.diagonal(), dtype=np.float64)
        if np.any(np.abs(diag) <= 1e-15):
            raise ValueError("JacobiSolver requires non-zero diagonal entries.")
        inv_diag = np.ascontiguousarray(1.0 / diag, dtype=np.float64)

        x_curr = (
            np.zeros(n, dtype=np.float64)
            if x0 is None
            else np.ascontiguousarray(x0, dtype=np.float64).copy()
        )
        x_next = np.empty(n, dtype=np.float64)

        max_iter = max(1, int(config.max_iter))
        rec = max(1, int(config.record_every))
        max_records = (max_iter // rec) + 3
        out_steps = np.empty(max_records, dtype=np.int32)
        out_res = np.empty(max_records, dtype=np.float64)

        count, converged = jacobi_csr_loop(
            indptr,
            indices,
            data,
            b,
            x_curr,
            x_next,
            inv_diag,
            max_iter,
            float(config.tol),
            rec,
            out_steps,
            out_res,
        )
        return x_curr, out_steps[:count].tolist(), out_res[:count].tolist(), bool(converged)
