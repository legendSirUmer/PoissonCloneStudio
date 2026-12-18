"""Deterministic, theoretically anchored PREVIEW telemetry for Modules 3 & 4 UI views.

Every object returned from this module sets ``is_preview_mock=True`` so the UI
always displays a prominent preview badge and never confuses preview curves with
real solver output. Once Modules 2–4 are completed, callers swap to real
``PoissonSystemBuilder``, ``BaseSolver``, and ``BenchmarkRunner`` results.
"""

from __future__ import annotations

import math

import numpy as np

from poisson_studio.contracts import (
    BenchmarkConfig,
    BenchmarkEntry,
    BenchmarkReport,
    SolverConfig,
    SolverMethod,
    SolverResult,
)
from poisson_studio.solvers.registry import get_solver


def theoretical_optimal_omega(unknowns_n: int) -> float:
    """Approximate 2D model-problem optimal SOR relaxation factor omega* for N unknowns."""
    grid_m = max(8.0, math.sqrt(max(64, unknowns_n)))
    omega = 2.0 / (1.0 + math.sin(math.pi / (grid_m + 1.0)))
    return round(float(np.clip(omega, 1.35, 1.97)), 3)


def _simulate_decay_curve(
    method: SolverMethod,
    unknowns_n: int,
    tol: float,
    max_iter: int,
    omega: float,
) -> tuple[list[int], list[float], int, bool]:
    """Generate a smooth textbook-shaped relative residual curve for UI preview."""
    m = max(12.0, math.sqrt(max(100, unknowns_n)))
    rho_j = math.cos(math.pi / (m + 1.0))

    if method == SolverMethod.JACOBI:
        rate = -math.log(max(0.92, rho_j))
        rate = max(rate, 0.0022)
    elif method == SolverMethod.GAUSS_SEIDEL:
        rate = -2.0 * math.log(max(0.92, rho_j))
        rate = max(rate, 0.0044)
    elif method == SolverMethod.SOR:
        opt = theoretical_optimal_omega(unknowns_n)
        dist = abs(omega - opt)
        penalty = 1.0 + 18.0 * (dist**1.65)
        if omega <= 1.02:
            rate = max(0.0044, -2.0 * math.log(max(0.92, rho_j)))
        else:
            opt_rate = max(0.025, 2.0 * math.pi / (m + 1.0))
            rate = max(0.0035, opt_rate / penalty)
    else:  # Conjugate Gradient
        # CG behaves as O(sqrt(kappa)) ~ O(m) with faster effective per-step decay
        rate = max(0.055, 3.4 * math.pi / (m + 1.0))

    needed_iters = max(8, int(math.ceil(abs(math.log(max(tol, 1e-12))) / rate)))
    converged = needed_iters <= max_iter
    total_iters = min(needed_iters, max_iter)

    num_samples = min(80, max(12, total_iters))
    steps = sorted(set(np.linspace(0, total_iters, num_samples, dtype=int).tolist()))
    values: list[float] = []
    for k in steps:
        # Mild realistic early transient + asymptotic exponential decay
        transient = 0.18 * math.exp(-0.18 * k)
        val = (1.0 - 0.18) * math.exp(-rate * k) + transient * math.exp(-0.5 * rate * k)
        if method == SolverMethod.CONJUGATE_GRADIENT and k > 0:
            # Slight Krylov superlinear ripple
            val *= 1.0 + 0.04 * math.sin(0.65 * k)
        values.append(float(max(tol * 0.65 if converged else 1e-12, min(1.0, val))))

    if converged and values:
        values[-1] = float(tol * 0.88)

    return steps, values, total_iters, converged


def _estimate_wall_time_sec(method: SolverMethod, unknowns_n: int, iterations: int) -> float:
    """Estimate plausible Python/SciPy wall-clock runtime for preview telemetry."""
    n_k = max(1.0, unknowns_n / 1000.0)
    per_iter_ms_per_k = {
        SolverMethod.JACOBI: 0.042,
        SolverMethod.GAUSS_SEIDEL: 0.095,
        SolverMethod.SOR: 0.102,
        SolverMethod.CONJUGATE_GRADIENT: 0.068,
    }[method]
    return round(max(0.008, (iterations * n_k * per_iter_ms_per_k) / 1000.0), 4)


def _estimate_peak_memory_mb(method: SolverMethod, unknowns_n: int) -> float:
    """Estimate CSR + solver working-vector peak RAM footprint in MB."""
    base_csr_mb = (unknowns_n * 84.0) / (1024.0 * 1024.0)
    overhead = {
        SolverMethod.JACOBI: 2.1,
        SolverMethod.GAUSS_SEIDEL: 1.6,
        SolverMethod.SOR: 1.65,
        SolverMethod.CONJUGATE_GRADIENT: 2.4,
    }[method]
    return round(max(0.35, base_csr_mb * overhead + 0.45), 2)


def build_preview_solver_result(
    unknowns_n: int,
    config: SolverConfig,
) -> SolverResult:
    """Return a clearly-flagged preview SolverResult for Solver Lab charts."""
    eff_n = max(100, int(unknowns_n))
    steps, values, iters, converged = _simulate_decay_curve(
        config.method,
        eff_n,
        config.tol,
        config.max_iter,
        config.omega,
    )
    wall_time = _estimate_wall_time_sec(config.method, eff_n, iters)
    peak_mb = _estimate_peak_memory_mb(config.method, eff_n)
    return SolverResult(
        method=config.method,
        blended_rgb_uint8=None,
        x_channels=None,
        iterations_per_channel=(iters, max(1, iters - 2), iters + 1),
        residual_history=values,
        iteration_steps=steps,
        wall_time_sec=wall_time,
        peak_memory_mb=peak_mb,
        converged=converged,
        final_relative_residual=values[-1] if values else 1.0,
        is_preview_mock=True,
        notes="Preview trajectory scaled to your active mask size N (awaiting Modules 2 & 3).",
    )


def build_preview_benchmark_report(
    unknowns_n: int,
    config: BenchmarkConfig,
) -> BenchmarkReport:
    """Build a complete badged preview BenchmarkReport scaled to active N."""
    eff_n = max(250, int(unknowns_n))
    entries: list[BenchmarkEntry] = []

    for method in config.methods:
        solver = get_solver(method)
        omega = config.sor_omega if method == SolverMethod.SOR else None
        steps, values, iters, converged = _simulate_decay_curve(
            method,
            eff_n,
            config.tol,
            config.max_iter,
            config.sor_omega,
        )
        entries.append(
            BenchmarkEntry(
                method=method,
                display_name=solver.short_label,
                unknowns_n=eff_n,
                iterations=iters,
                wall_time_sec=_estimate_wall_time_sec(method, eff_n, iters),
                peak_memory_mb=_estimate_peak_memory_mb(method, eff_n),
                final_relative_residual=values[-1] if values else 1.0,
                converged=converged,
                omega=omega,
                residual_steps=tuple(steps),
                residual_values=tuple(values),
            )
        )

    # SOR omega sensitivity sweep
    omega_sweep: list[dict[str, float | int]] = []
    for w in config.omega_sweep_values:
        _, _, iters_w, _ = _simulate_decay_curve(
            SolverMethod.SOR,
            eff_n,
            config.tol,
            config.max_iter,
            w,
        )
        omega_sweep.append(
            {
                "omega": round(float(w), 3),
                "iterations": int(iters_w),
                "wall_time_sec": _estimate_wall_time_sec(SolverMethod.SOR, eff_n, iters_w),
            }
        )

    # Mask-size scalability study across selected solvers
    scalability_rows: list[dict[str, float | int | str]] = []
    for mask_n in config.scalability_mask_sizes:
        opt_w = theoretical_optimal_omega(mask_n)
        for method in config.methods:
            solver = get_solver(method)
            _, _, iters_n, _ = _simulate_decay_curve(
                method,
                mask_n,
                config.tol,
                max(config.max_iter, 4500),
                opt_w,
            )
            scalability_rows.append(
                {
                    "unknowns_n": int(mask_n),
                    "solver": solver.short_label,
                    "iterations": int(iters_n),
                    "wall_time_sec": _estimate_wall_time_sec(method, mask_n, iters_n),
                    "peak_memory_mb": _estimate_peak_memory_mb(method, mask_n),
                }
            )

    return BenchmarkReport(
        unknowns_n=eff_n,
        tol=config.tol,
        entries=entries,
        omega_sweep=omega_sweep,
        scalability_rows=scalability_rows,
        is_preview_mock=True,
    )
