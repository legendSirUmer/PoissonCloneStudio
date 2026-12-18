"""Module 3: Conjugate Gradient (CG) Krylov solver implemented from scratch."""

from __future__ import annotations

import numpy as np
from scipy import sparse as sp

from poisson_studio.contracts import SolverConfig, SolverMethod
from poisson_studio.solvers._kernels import cg_csr_loop, warmup_solver_kernels
from poisson_studio.solvers.base import BaseSolver


class ConjugateGradientSolver(BaseSolver):
    """Conjugate Gradient method exploiting symmetry & positive-definiteness of A."""

    method = SolverMethod.CONJUGATE_GRADIENT
    display_name = "Conjugate Gradient (CG)"
    short_label = "Conjugate Gradient"
    formula_latex = (
        r"\alpha_k = \frac{r_k^T r_k}{p_k^T A p_k},\quad "
        r"x_{k+1} = x_k + \alpha_k p_k,\quad "
        r"p_{k+1} = r_{k+1} + \frac{r_{k+1}^T r_{k+1}}{r_k^T r_k} p_k"
    )
    convergence_note = "Parameter-free Krylov subspace solver; superlinear convergence on SPD Poisson A."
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
        r = np.empty(n, dtype=np.float64)
        p = np.empty(n, dtype=np.float64)
        ap = np.empty(n, dtype=np.float64)

        max_iter = max(1, int(config.max_iter))
        rec = max(1, int(config.record_every))
        max_records = (max_iter // rec) + 4
        out_steps = np.empty(max_records, dtype=np.int32)
        out_res = np.empty(max_records, dtype=np.float64)

        count, converged = cg_csr_loop(
            indptr,
            indices,
            data,
            b,
            x,
            r,
            p,
            ap,
            max_iter,
            float(config.tol),
            rec,
            out_steps,
            out_res,
        )
        return x, out_steps[:count].tolist(), out_res[:count].tolist(), bool(converged)
