"""Module 4: Benchmarking, Metrics, Report Export, and UI Preview Telemetry."""

from poisson_studio.benchmarking.export import (
    export_report_csv,
    export_report_json,
    render_matplotlib_residual_figure,
)
from poisson_studio.benchmarking.metrics import (
    compute_gradient_fidelity_rmse,
    compute_psnr_db,
    compute_relative_residual,
    compute_seam_gradient_error,
)
from poisson_studio.benchmarking.preview_data import (
    build_preview_benchmark_report,
    build_preview_solver_result,
    theoretical_optimal_omega,
)
from poisson_studio.benchmarking.runner import BenchmarkRunner

__all__ = [
    "BenchmarkRunner",
    "build_preview_benchmark_report",
    "build_preview_solver_result",
    "compute_gradient_fidelity_rmse",
    "compute_psnr_db",
    "compute_relative_residual",
    "compute_seam_gradient_error",
    "export_report_csv",
    "export_report_json",
    "render_matplotlib_residual_figure",
    "theoretical_optimal_omega",
]
