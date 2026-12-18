"""Abstract base contract and shared RGB driver for Module 3 iterative solvers."""

from __future__ import annotations

import time
import tracemalloc
from abc import ABC, abstractmethod

import numpy as np
from scipy import sparse as sp

from poisson_studio.contracts import (
    PoissonSystem,
    PreparedCompositeInput,
    SolverConfig,
    SolverMethod,
    SolverResult,
)
from poisson_studio.poisson_model.system_builder import PoissonSystemBuilder
from poisson_studio.solvers._kernels import (
    jacobi_rgb_csr_loop,
    sor_rgb_csr_loop,
    warmup_solver_kernels,
)


def _merge_channel_histories(
    channel_steps: list[list[int]],
    channel_residuals: list[list[float]],
) -> tuple[list[int], list[float]]:
    """Combine R, G, B residual traces onto their union of recorded steps (max across channels)."""
    all_steps = sorted({step for steps in channel_steps for step in steps})
    if not all_steps:
        return [0], [0.0]

    step_maps = [dict(zip(steps, vals)) for steps, vals in zip(channel_steps, channel_residuals)]
    last_vals = [vals[0] if vals else 0.0 for vals in channel_residuals]

    merged: list[float] = []
    for step in all_steps:
        cur_max = 0.0
        for ch in range(len(step_maps)):
            if step in step_maps[ch]:
                last_vals[ch] = step_maps[ch][step]
            if last_vals[ch] > cur_max:
                cur_max = last_vals[ch]
        merged.append(float(cur_max))

    return all_steps, merged


class BaseSolver(ABC):
    """Contract shared by Jacobi, Gauss-Seidel, SOR, and Conjugate Gradient solvers."""

    method: SolverMethod
    display_name: str
    short_label: str
    formula_latex: str
    convergence_note: str
    uses_omega: bool = False
    is_implemented: bool = True

    @staticmethod
    def _prepare_csr(matrix_a: sp.spmatrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        csr = matrix_a.tocsr() if not sp.isspmatrix_csr(matrix_a) else matrix_a
        indptr = np.ascontiguousarray(csr.indptr, dtype=np.int32)
        indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
        data = np.ascontiguousarray(csr.data, dtype=np.float64)
        return indptr, indices, data

    @abstractmethod
    def solve_channel(
        self,
        matrix_a: sp.csr_matrix,
        rhs_b: np.ndarray,
        config: SolverConfig,
        x0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[int], list[float], bool]:
        """Solve A x = b for a single color channel from scratch."""

    def solve_rgb(
        self,
        system: PoissonSystem,
        config: SolverConfig,
        inputs: PreparedCompositeInput | None = None,
        x0_channels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> SolverResult:
        """Solve all three RGB channels and bundle wall time, memory, and residual history."""
        warmup_solver_kernels()

        csr_bytes = (
            system.matrix_a.data.nbytes
            + system.matrix_a.indices.nbytes
            + system.matrix_a.indptr.nbytes
            + sum(ch.nbytes for ch in system.rhs_channels)
        )

        already_tracing = tracemalloc.is_tracing()
        if already_tracing:
            tracemalloc.reset_peak()
        else:
            tracemalloc.start()

        t0 = time.perf_counter()
        try:
            n = int(system.matrix_a.shape[0])
            max_iter = max(1, int(config.max_iter))
            rec = max(1, int(config.record_every))
            max_records = (max_iter // rec) + 4

            if self.method in (SolverMethod.JACOBI, SolverMethod.GAUSS_SEIDEL, SolverMethod.SOR):
                indptr, indices, data = self._prepare_csr(system.matrix_a)
                b_rgb = np.ascontiguousarray(
                    np.column_stack(system.rhs_channels),
                    dtype=np.float64,
                )
                x_rgb = (
                    np.zeros((n, 3), dtype=np.float64)
                    if x0_channels is None
                    else np.ascontiguousarray(np.column_stack(x0_channels), dtype=np.float64).copy()
                )
                out_steps = np.empty(max_records, dtype=np.int32)
                out_res = np.empty(max_records, dtype=np.float64)

                if self.method == SolverMethod.JACOBI:
                    diag = np.asarray(system.matrix_a.diagonal(), dtype=np.float64)
                    inv_diag = np.ascontiguousarray(1.0 / diag, dtype=np.float64)
                    x_next = np.empty((n, 3), dtype=np.float64)
                    count, all_converged = jacobi_rgb_csr_loop(
                        indptr,
                        indices,
                        data,
                        b_rgb,
                        x_rgb,
                        x_next,
                        inv_diag,
                        max_iter,
                        float(config.tol),
                        rec,
                        out_steps,
                        out_res,
                    )
                else:
                    omega = 1.0 if self.method == SolverMethod.GAUSS_SEIDEL else float(config.omega)
                    if not (0.0 < omega < 2.0):
                        raise ValueError(f"SOR requires omega in (0, 2); got {omega}.")
                    count, all_converged = sor_rgb_csr_loop(
                        indptr,
                        indices,
                        data,
                        b_rgb,
                        x_rgb,
                        omega,
                        max_iter,
                        float(config.tol),
                        rec,
                        out_steps,
                        out_res,
                    )

                merged_steps = out_steps[:count].tolist()
                merged_res = out_res[:count].tolist()
                final_it = int(merged_steps[-1]) if merged_steps else 0
                iters = [final_it, final_it, final_it]
                x_tuple = (
                    x_rgb[:, 0].copy(),
                    x_rgb[:, 1].copy(),
                    x_rgb[:, 2].copy(),
                )
                all_converged = bool(all_converged)
            else:
                xs: list[np.ndarray] = []
                iters = []
                ch_steps: list[list[int]] = []
                ch_res: list[list[float]] = []
                ch_conv: list[bool] = []

                for idx in range(3):
                    x_init = None if x0_channels is None else x0_channels[idx]
                    x_sol, steps, residuals, conv = self.solve_channel(
                        system.matrix_a,
                        system.rhs_channels[idx],
                        config,
                        x0=x_init,
                    )
                    xs.append(x_sol)
                    iters.append(int(steps[-1]) if steps else 0)
                    ch_steps.append(steps)
                    ch_res.append(residuals)
                    ch_conv.append(conv)

                merged_steps, merged_res = _merge_channel_histories(ch_steps, ch_res)
                all_converged = all(ch_conv)
                x_tuple = (xs[0], xs[1], xs[2])

            wall_time = time.perf_counter() - t0
            _, peak_alloc = tracemalloc.get_traced_memory()
        finally:
            if not already_tracing:
                tracemalloc.stop()

        peak_memory_mb = round((csr_bytes + peak_alloc) / (1024.0 * 1024.0), 3)
        final_res = float(merged_res[-1]) if merged_res else 0.0

        blended_rgb: np.ndarray | None = None
        if inputs is not None:
            blended_rgb = PoissonSystemBuilder().reconstruct_image(
                inputs,
                x_tuple,
                pixel_coords=system.pixel_coords,
            )

        status_str = "Converged" if all_converged else f"Reached max_iter ({config.max_iter:,})"
        return SolverResult(
            method=self.method,
            blended_rgb_uint8=blended_rgb,
            x_channels=x_tuple,
            iterations_per_channel=(iters[0], iters[1], iters[2]),
            residual_history=merged_res,
            iteration_steps=merged_steps,
            wall_time_sec=round(wall_time, 5),
            peak_memory_mb=peak_memory_mb,
            converged=all_converged,
            final_relative_residual=final_res,
            is_preview_mock=False,
            notes=f"{status_str} across RGB channels ({iters[0]}/{iters[1]}/{iters[2]} iters).",
        )
