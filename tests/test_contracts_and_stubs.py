"""Rigorous numerical tests for Modules 2 (Poisson PDE), 3 (Iterative Solvers), and 4 (Benchmarks)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.sparse import linalg as spla

from poisson_studio.benchmarking import (
    BenchmarkRunner,
    compute_gradient_fidelity_rmse,
    compute_psnr_db,
    compute_relative_residual,
    compute_seam_gradient_error,
    export_report_csv,
    export_report_json,
    render_matplotlib_residual_figure,
    theoretical_optimal_omega,
)
from poisson_studio.contracts import (
    BenchmarkConfig,
    GuidanceMode,
    PlacementTransform,
    SolverConfig,
    SolverMethod,
)
from poisson_studio.input_masking import (
    compute_mask_diagnostics,
    load_demo_pair,
    prepare_composite_input,
)
from poisson_studio.poisson_model import PoissonSystemBuilder, estimate_system_specs
from poisson_studio.solvers import get_solver, list_solvers


def test_poisson_matrix_spd_structure_and_exact_nnz() -> None:
    src = np.full((15, 15, 3), 180.0, dtype=np.uint8)
    tgt = np.full((15, 15, 3), 60.0, dtype=np.uint8)
    mask = np.zeros((15, 15), dtype=bool)
    mask[4:9, 4:9] = True  # 5x5 square -> N=25, nnz=105

    diag = compute_mask_diagnostics(mask)
    est = estimate_system_specs(diag, mask)
    assert est.unknowns_n == 25
    assert est.estimated_nnz == 105

    prepared = prepare_composite_input(src, tgt, mask, PlacementTransform(0, 0, 1.0))
    system = PoissonSystemBuilder().build(prepared, mode=GuidanceMode.IMPORTING_GRADIENTS)

    a = system.matrix_a
    assert a.shape == (25, 25)
    assert a.nnz == 105
    # Exact symmetry: A == A^T
    assert (a - a.T).nnz == 0
    # Diagonal is strictly +4
    assert np.allclose(a.diagonal(), 4.0)
    # Off-diagonal entries are strictly -1 and row sums are >= 0 (strictly > 0 on boundary rows)
    row_sums = np.asarray(a.sum(axis=1)).ravel()
    assert np.all(row_sums >= 0.0)
    assert np.sum(row_sums > 0.0) == 16  # 16 perimeter cells of a 5x5 square touch dOmega


def test_poisson_constant_offset_elimination_invariant() -> None:
    """Adding a constant brightness offset +80 to source must completely disappear after Poisson solve."""
    yy, xx = np.mgrid[:48, :64]
    tgt_u8 = np.stack(
        [
            (40 + xx * 1.5).astype(np.uint8),
            (50 + yy * 1.8).astype(np.uint8),
            np.full((48, 64), 90, dtype=np.uint8),
        ],
        axis=-1,
    )
    # Source has identical gradients as target, shifted uniformly brighter by +80
    src_u8 = np.clip(tgt_u8.astype(np.int32) + 80, 0, 255).astype(np.uint8)
    mask = np.zeros((48, 64), dtype=bool)
    mask[12:36, 16:48] = True

    prepared = prepare_composite_input(src_u8, tgt_u8, mask, PlacementTransform(0, 0, 1.0))
    builder = PoissonSystemBuilder()
    system = builder.build(prepared, mode=GuidanceMode.IMPORTING_GRADIENTS)

    cg = get_solver(SolverMethod.CONJUGATE_GRADIENT)
    res = cg.solve_rgb(
        system,
        SolverConfig(method=SolverMethod.CONJUGATE_GRADIENT, max_iter=500, tol=1e-9),
        inputs=prepared,
    )
    assert res.converged is True
    assert res.blended_rgb_uint8 is not None

    # Blended output must recover target_rgb almost identically despite +80 source offset!
    psnr = compute_psnr_db(tgt_u8, res.blended_rgb_uint8, prepared.mask_bool)
    assert psnr > 55.0

    naive_seam = compute_seam_gradient_error(
        prepared.naive_composite_uint8, prepared.target_rgb, prepared.mask_bool
    )
    poisson_seam = compute_seam_gradient_error(
        res.blended_rgb_uint8, prepared.target_rgb, prepared.mask_bool
    )
    assert naive_seam > 70.0
    assert poisson_seam < 1.0


def test_all_four_from_scratch_solvers_match_direct_oracle_and_theory_ordering() -> None:
    """All 4 solvers must converge to the exact unique SPD solution and obey theoretical iteration order."""
    pair = load_demo_pair("sunset_balloon", max_edge=160)
    prepared = prepare_composite_input(
        pair.source_asset.rgb_uint8,
        pair.target_asset.rgb_uint8,
        pair.starter_mask,
        pair.default_transform,
    )
    builder = PoissonSystemBuilder()
    system = builder.build(prepared, mode=GuidanceMode.IMPORTING_GRADIENTS)
    n = system.matrix_a.shape[0]
    assert 300 < n < 5000

    # Independent direct reference solution (used strictly as test oracle)
    oracle_r = spla.spsolve(system.matrix_a, system.rhs_channels[0])
    opt_w = theoretical_optimal_omega(n)

    results = {}
    for solver in list_solvers():
        assert solver.is_implemented is True
        cfg = SolverConfig(
            method=solver.method,
            max_iter=8000,
            tol=1e-7,
            omega=opt_w if solver.method == SolverMethod.SOR else 1.0,
            record_every=5 if solver.method != SolverMethod.CONJUGATE_GRADIENT else 1,
        )
        res = solver.solve_rgb(system, cfg, inputs=prepared)
        assert res.is_preview_mock is False
        assert res.converged is True, f"{solver.short_label} did not converge: {res.final_relative_residual}"
        assert res.final_relative_residual <= 1e-7
        assert res.x_channels is not None
        assert res.blended_rgb_uint8 is not None

        # Verify solution matches independent sparse direct oracle within < 0.05 intensity units
        max_err = float(np.max(np.abs(res.x_channels[0] - oracle_r)))
        assert max_err < 5e-2, f"{solver.short_label} max error vs direct oracle = {max_err}"

        # Verify independent residual metric
        rel_r = compute_relative_residual(system.matrix_a, res.x_channels[0], system.rhs_channels[0])
        assert rel_r <= 1e-7
        results[solver.method] = res

    iters_j = results[SolverMethod.JACOBI].iterations_per_channel[0]
    iters_gs = results[SolverMethod.GAUSS_SEIDEL].iterations_per_channel[0]
    iters_sor = results[SolverMethod.SOR].iterations_per_channel[0]
    iters_cg = results[SolverMethod.CONJUGATE_GRADIENT].iterations_per_channel[0]

    # Classic numerical analysis hierarchy: CG & optimal SOR << Gauss-Seidel < Jacobi
    assert iters_cg < iters_gs < iters_j
    assert iters_sor < iters_gs < iters_j

    # Mixing gradients mode must also assemble and solve cleanly
    mix_sys = builder.build(prepared, mode=GuidanceMode.MIXING_GRADIENTS)
    mix_res = get_solver(SolverMethod.CONJUGATE_GRADIENT).solve_rgb(
        mix_sys,
        SolverConfig(method=SolverMethod.CONJUGATE_GRADIENT, tol=1e-6),
        inputs=prepared,
    )
    assert mix_res.converged is True
    assert mix_res.blended_rgb_uint8 is not None

    # Invalid SOR relaxation factor must raise ValueError
    with pytest.raises(ValueError):
        get_solver(SolverMethod.SOR).solve_channel(
            system.matrix_a,
            system.rhs_channels[0],
            SolverConfig(method=SolverMethod.SOR, omega=2.05),
        )


def test_module4_live_benchmark_runner_metrics_and_exports() -> None:
    pair = load_demo_pair("golden_emblem", max_edge=180)
    prepared = prepare_composite_input(
        pair.source_asset.rgb_uint8,
        pair.target_asset.rgb_uint8,
        pair.starter_mask,
        pair.default_transform,
    )

    runner = BenchmarkRunner()
    cfg = BenchmarkConfig(
        methods=(
            SolverMethod.JACOBI,
            SolverMethod.GAUSS_SEIDEL,
            SolverMethod.SOR,
            SolverMethod.CONJUGATE_GRADIENT,
        ),
        tol=1e-5,
        max_iter=4000,
        sor_omega=theoretical_optimal_omega(prepared.diagnostics.interior_count),
        omega_sweep_values=(1.0, 1.4, 1.72, 1.92),
        scalability_mask_sizes=(400, 1200, 2500),
    )
    report = runner.run_comparison(
        prepared,
        cfg,
        include_omega_sweep=True,
        include_scalability=True,
    )

    assert report.is_preview_mock is False
    assert len(report.entries) == 4
    assert len(report.omega_sweep) == 4
    assert len(report.scalability_rows) == 3 * 4

    # Optimal omega (~1.72) should require strictly fewer iterations than omega=1.0 (Gauss-Seidel)
    sweep_by_w = {row["omega"]: row["iterations"] for row in report.omega_sweep}
    assert sweep_by_w[1.72] < sweep_by_w[1.0]

    # Gradient fidelity metric check
    rmse = compute_gradient_fidelity_rmse(
        prepared.naive_composite_uint8,
        prepared.source_aligned,
        prepared.mask_bool,
    )
    assert rmse < 1e-6  # Inside Omega, naive copy-paste has exact source pixels

    # Exports: CSV, JSON, and 180-DPI Matplotlib PNG
    csv_bytes = export_report_csv(report)
    assert b"Conjugate Gradient" in csv_bytes
    assert b"False" in csv_bytes  # is_preview_mock == False

    json_payload = json.loads(export_report_json(report).decode("utf-8"))
    assert json_payload["is_preview_mock"] is False
    assert len(json_payload["entries"]) == 4

    png_bytes = render_matplotlib_residual_figure(report)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 5000
