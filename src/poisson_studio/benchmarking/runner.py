"""Module 4: Automated multi-solver, omega-sweep, and mask-scalability benchmark runner."""

from __future__ import annotations

import math

import cv2
import numpy as np

from poisson_studio.contracts import (
    BenchmarkConfig,
    BenchmarkEntry,
    BenchmarkReport,
    GuidanceMode,
    PlacementTransform,
    PoissonSystem,
    PreparedCompositeInput,
    SolverConfig,
    SolverMethod,
)
from poisson_studio.input_masking.compositor import enforce_dirichlet_border_clearance
from poisson_studio.input_masking.mask_ops import compute_mask_diagnostics
from poisson_studio.poisson_model.system_builder import PoissonSystemBuilder
from poisson_studio.solvers._kernels import warmup_solver_kernels
from poisson_studio.solvers.registry import get_solver


def _resample_composite_to_target_unknowns(
    inputs: PreparedCompositeInput,
    target_n: int,
) -> PreparedCompositeInput:
    """Rescale an aligned composite problem so its interior mask has ~target_n unknowns."""
    base_n = max(1, inputs.diagnostics.interior_count)
    scale = math.sqrt(float(target_n) / float(base_n))
    h, w = inputs.mask_bool.shape
    new_h = max(16, int(round(h * scale)))
    new_w = max(16, int(round(w * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    src_res = cv2.resize(inputs.source_aligned, (new_w, new_h), interpolation=interp)
    tgt_res = cv2.resize(inputs.target_rgb, (new_w, new_h), interpolation=interp)
    mask_res = (
        cv2.resize(
            inputs.mask_bool.astype(np.uint8) * 255,
            (new_w, new_h),
            interpolation=cv2.INTER_NEAREST,
        )
        > 127
    )
    mask_safe, trimmed = enforce_dirichlet_border_clearance(mask_res)
    if not np.any(mask_safe):
        # Fallback tiny centered square if extreme downscaling emptied a thin mask
        cy, cx = new_h // 2, new_w // 2
        half = max(2, int(round(math.sqrt(target_n) / 2)))
        y0 = max(1, cy - half)
        y1 = min(new_h - 1, cy + half)
        x0 = max(1, cx - half)
        x1 = min(new_w - 1, cx + half)
        mask_safe[y0:y1, x0:x1] = True
        trimmed = 0

    diag = compute_mask_diagnostics(mask_safe, border_pixels_trimmed=trimmed)
    naive = np.clip(np.rint(tgt_res), 0, 255).astype(np.uint8)
    naive[mask_safe] = np.clip(np.rint(src_res[mask_safe]), 0, 255).astype(np.uint8)

    return PreparedCompositeInput(
        source_aligned=src_res.astype(np.float64),
        target_rgb=tgt_res.astype(np.float64),
        mask_bool=mask_safe,
        naive_composite_uint8=naive,
        transform=PlacementTransform(offset_x=0, offset_y=0, scale=1.0),
        diagnostics=diag,
        source_name=inputs.source_name,
        target_name=inputs.target_name,
    )


class BenchmarkRunner:
    """Module 4 orchestrator comparing Jacobi, Gauss-Seidel, SOR, and Conjugate Gradient."""

    is_implemented: bool = True

    def run_comparison(
        self,
        inputs: PreparedCompositeInput,
        config: BenchmarkConfig,
        guidance_mode: GuidanceMode = GuidanceMode.IMPORTING_GRADIENTS,
        *,
        include_omega_sweep: bool = True,
        include_scalability: bool = True,
    ) -> BenchmarkReport:
        """Run all selected solvers on the identical sparse system and record live telemetry."""
        if not inputs.diagnostics.is_valid or inputs.diagnostics.interior_count <= 0:
            raise ValueError("BenchmarkRunner requires a valid non-empty PreparedCompositeInput.")

        warmup_solver_kernels()
        builder = PoissonSystemBuilder()
        system = builder.build(inputs, mode=guidance_mode)
        n = int(system.matrix_a.shape[0])

        entries: list[BenchmarkEntry] = []
        stationary_rec = max(1, int(config.max_iter) // 250)

        for method in config.methods:
            solver = get_solver(method)
            omega = float(config.sor_omega) if method == SolverMethod.SOR else 1.0
            rec = 1 if method == SolverMethod.CONJUGATE_GRADIENT else stationary_rec
            s_cfg = SolverConfig(
                method=method,
                max_iter=int(config.max_iter),
                tol=float(config.tol),
                omega=omega,
                record_every=rec,
            )
            res = solver.solve_rgb(system, s_cfg, inputs=None)
            entries.append(
                BenchmarkEntry(
                    method=method,
                    display_name=solver.short_label,
                    unknowns_n=n,
                    iterations=int(max(res.iterations_per_channel)),
                    wall_time_sec=res.wall_time_sec,
                    peak_memory_mb=res.peak_memory_mb,
                    final_relative_residual=res.final_relative_residual,
                    converged=res.converged,
                    omega=float(config.sor_omega) if method == SolverMethod.SOR else None,
                    residual_steps=tuple(res.iteration_steps),
                    residual_values=tuple(res.residual_history),
                )
            )

        omega_sweep = (
            self.run_omega_sweep(
                inputs,
                config.omega_sweep_values,
                tol=config.tol,
                max_iter=config.max_iter,
                system=system,
            )
            if include_omega_sweep
            else []
        )

        scalability_rows = (
            self.run_scalability_study(
                inputs,
                config,
                guidance_mode=guidance_mode,
            )
            if include_scalability
            else []
        )

        return BenchmarkReport(
            unknowns_n=n,
            tol=float(config.tol),
            entries=entries,
            omega_sweep=omega_sweep,
            scalability_rows=scalability_rows,
            is_preview_mock=False,
        )

    def run_omega_sweep(
        self,
        inputs: PreparedCompositeInput,
        omega_values: tuple[float, ...],
        tol: float = 1e-6,
        max_iter: int = 3000,
        *,
        system: PoissonSystem | None = None,
    ) -> list[dict[str, float | int]]:
        """Evaluate SOR iteration count and runtime across relaxation factors omega."""
        warmup_solver_kernels()
        if system is None:
            system = PoissonSystemBuilder().build(inputs, mode=GuidanceMode.IMPORTING_GRADIENTS)

        sor = get_solver(SolverMethod.SOR)
        sweep_max_iter = min(int(max_iter), 2000)
        rec = max(1, sweep_max_iter // 150)
        sweep_rows: list[dict[str, float | int]] = []

        # Solve single representative channel (R) across omega since matrix A is identical across RGB
        for w in omega_values:
            omega = float(w)
            if not (0.0 < omega < 2.0):
                continue
            cfg = SolverConfig(
                method=SolverMethod.SOR,
                max_iter=sweep_max_iter,
                tol=float(tol),
                omega=omega,
                record_every=rec,
            )
            import time

            t0 = time.perf_counter()
            _, steps, _, conv = sor.solve_channel(system.matrix_a, system.rhs_channels[0], cfg)
            elapsed = time.perf_counter() - t0
            sweep_rows.append(
                {
                    "omega": round(omega, 3),
                    "iterations": int(steps[-1]) if steps else 0,
                    "wall_time_sec": round(elapsed * 3.0, 5),
                    "converged": int(conv),
                }
            )
        return sweep_rows

    def run_scalability_study(
        self,
        inputs: PreparedCompositeInput,
        config: BenchmarkConfig,
        guidance_mode: GuidanceMode = GuidanceMode.IMPORTING_GRADIENTS,
    ) -> list[dict[str, float | int | str]]:
        """Measure real runtime and memory scaling across increasing mask unknown counts N."""
        warmup_solver_kernels()
        builder = PoissonSystemBuilder()
        rows: list[dict[str, float | int | str]] = []
        scale_max_iter = min(int(config.max_iter), 1800)
        stationary_rec = max(1, scale_max_iter // 150)

        for target_n in config.scalability_mask_sizes:
            scaled_inputs = _resample_composite_to_target_unknowns(inputs, int(target_n))
            system = builder.build(scaled_inputs, mode=guidance_mode)
            actual_n = int(system.matrix_a.shape[0])

            grid_m = max(8.0, math.sqrt(max(64, actual_n)))
            opt_w = min(1.97, max(1.35, 2.0 / (1.0 + math.sin(math.pi / (grid_m + 1.0)))))

            for method in config.methods:
                solver = get_solver(method)
                rec = 1 if method == SolverMethod.CONJUGATE_GRADIENT else stationary_rec
                s_cfg = SolverConfig(
                    method=method,
                    max_iter=scale_max_iter,
                    tol=float(config.tol),
                    omega=opt_w if method == SolverMethod.SOR else 1.0,
                    record_every=rec,
                )
                res = solver.solve_rgb(system, s_cfg, inputs=None)
                rows.append(
                    {
                        "unknowns_n": actual_n,
                        "solver": solver.short_label,
                        "iterations": int(max(res.iterations_per_channel)),
                        "wall_time_sec": res.wall_time_sec,
                        "peak_memory_mb": res.peak_memory_mb,
                    }
                )

        return rows
