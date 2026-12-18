"""Module 4 export utilities: CSV/JSON serializers and Matplotlib publication figure."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from poisson_studio.contracts import BenchmarkReport  # noqa: E402

_MPL_COLORS: dict[str, str] = {
    "Jacobi": "#ec4899",
    "Gauss-Seidel": "#f59e0b",
    "SOR": "#6366f1",
    "Conjugate Gradient": "#0284c7",
}


def export_report_csv(report: BenchmarkReport) -> bytes:
    """Serialize a BenchmarkReport summary table into UTF-8 CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "solver",
            "unknowns_n",
            "iterations",
            "wall_time_sec",
            "peak_memory_mb",
            "final_relative_residual",
            "converged",
            "omega",
            "is_preview_mock",
        ]
    )
    for entry in report.entries:
        writer.writerow(
            [
                entry.display_name,
                entry.unknowns_n,
                entry.iterations,
                f"{entry.wall_time_sec:.5f}",
                f"{entry.peak_memory_mb:.3f}",
                f"{entry.final_relative_residual:.3e}",
                entry.converged,
                "" if entry.omega is None else f"{entry.omega:.3f}",
                report.is_preview_mock,
            ]
        )
    return buf.getvalue().encode("utf-8")


def export_report_json(report: BenchmarkReport) -> bytes:
    """Serialize the full BenchmarkReport (including sweeps & scalability) to UTF-8 JSON."""
    payload = asdict(report)
    return json.dumps(payload, indent=2).encode("utf-8")


def render_matplotlib_residual_figure(report: BenchmarkReport) -> bytes:
    """Render a publication-ready 2-panel Matplotlib benchmark PNG (180 DPI)."""
    has_omega = len(report.omega_sweep) > 1
    fig, axes = plt.subplots(
        1,
        2 if has_omega else 1,
        figsize=(11.5, 4.6) if has_omega else (6.8, 4.6),
        dpi=180,
    )
    ax_conv = axes[0] if has_omega else axes

    for entry in report.entries:
        color = _MPL_COLORS.get(entry.display_name, "#0284c7")
        steps = list(entry.residual_steps)
        vals = [max(v, 1e-15) for v in entry.residual_values]
        label = (
            f"{entry.display_name} (ω={entry.omega:.2f}, {entry.iterations} it)"
            if entry.omega is not None
            else f"{entry.display_name} ({entry.iterations} it)"
        )
        ax_conv.semilogy(steps, vals, label=label, color=color, linewidth=2.0)

    ax_conv.axhline(
        report.tol,
        color="#10b981",
        linestyle="--",
        linewidth=1.3,
        label=f"Tolerance ({report.tol:.0e})",
    )
    status_tag = " [Preview]" if report.is_preview_mock else ""
    ax_conv.set_title(
        f"Poisson Convergence (N = {report.unknowns_n:,}){status_tag}",
        fontsize=11,
        fontweight="bold",
    )
    ax_conv.set_xlabel("Iteration k", fontsize=10)
    ax_conv.set_ylabel(r"Relative Residual  $\|Ax^{(k)} - b\|_2 / \|b\|_2$", fontsize=10)
    ax_conv.grid(True, which="both", linestyle=":", alpha=0.55)
    ax_conv.legend(fontsize=8.5, loc="upper right")

    if has_omega:
        ax_w = axes[1]
        omegas = [float(r["omega"]) for r in report.omega_sweep]
        iters = [int(r["iterations"]) for r in report.omega_sweep]
        ax_w.plot(
            omegas,
            iters,
            marker="o",
            markersize=5,
            linewidth=2.0,
            color="#6366f1",
            label="SOR iterations",
        )
        best_idx = int(min(range(len(iters)), key=lambda idx: iters[idx]))
        ax_w.axvline(
            omegas[best_idx],
            color="#f59e0b",
            linestyle=":",
            linewidth=1.5,
            label=f"Empirical best ω = {omegas[best_idx]:.2f}",
        )
        ax_w.set_title("SOR Relaxation Factor (ω) Sensitivity", fontsize=11, fontweight="bold")
        ax_w.set_xlabel("Relaxation Factor ω", fontsize=10)
        ax_w.set_ylabel("Iterations to Convergence", fontsize=10)
        ax_w.grid(True, linestyle=":", alpha=0.55)
        ax_w.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
