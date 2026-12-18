"""Dark-studio Plotly figure builders for convergence, benchmarks, and PDE stencils."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from poisson_studio.contracts import BenchmarkReport, SolverMethod, SolverResult

SOLVER_COLORS: dict[str, str] = {
    "Jacobi": "#f472b6",
    "Gauss-Seidel": "#fbbf24",
    "SOR": "#818cf8",
    "Conjugate Gradient": "#38bdf8",
    SolverMethod.JACOBI.value: "#f472b6",
    SolverMethod.GAUSS_SEIDEL.value: "#fbbf24",
    SolverMethod.SOR.value: "#818cf8",
    SolverMethod.CONJUGATE_GRADIENT.value: "#38bdf8",
}

_BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15, 17, 23, 0.45)",
    font=dict(family="Inter, sans-serif", color="#e2e8f0", size=12),
    margin=dict(l=52, r=24, t=42, b=46),
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1.0,
        bgcolor="rgba(0,0,0,0)",
    ),
)

_GRID_STYLE = dict(
    gridcolor="rgba(51, 65, 85, 0.45)",
    zerolinecolor="rgba(71, 85, 105, 0.6)",
    linecolor="rgba(51, 65, 85, 0.7)",
)


def build_single_convergence_chart(result: SolverResult, tol: float) -> go.Figure:
    """Build a log-scale relative residual decay chart for a single solver run."""
    fig = go.Figure()
    color = SOLVER_COLORS.get(result.method.value, "#38bdf8")

    fig.add_trace(
        go.Scatter(
            x=result.iteration_steps,
            y=result.residual_history,
            mode="lines",
            name=result.method.value.replace("_", " ").title(),
            line=dict(color=color, width=2.8),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.08)",
            hovertemplate="Iter %{x}<br>Rel. residual: %{y:.2e}<extra></extra>",
        )
    )
    fig.add_hline(
        y=tol,
        line_dash="dash",
        line_color="#34d399",
        line_width=1.4,
        annotation_text=f"Tolerance ({tol:.0e})",
        annotation_position="top right",
        annotation_font_color="#34d399",
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="Relative residual decay  ||Ax - b||₂ / ||b||₂", font=dict(size=14)),
        xaxis=dict(title="Iteration k", **_GRID_STYLE),
        yaxis=dict(
            title="Relative residual (log₁₀)",
            type="log",
            exponentformat="e",
            **_GRID_STYLE,
        ),
        height=310,
    )
    return fig


def build_multi_convergence_chart(report: BenchmarkReport) -> go.Figure:
    """Overlay log-scale convergence curves for all benchmarked solvers."""
    fig = go.Figure()
    for entry in report.entries:
        color = SOLVER_COLORS.get(entry.display_name, "#38bdf8")
        fig.add_trace(
            go.Scatter(
                x=list(entry.residual_steps),
                y=list(entry.residual_values),
                mode="lines",
                name=entry.display_name,
                line=dict(color=color, width=2.6),
                hovertemplate=f"{entry.display_name}<br>Iter %{{x}}: %{{y:.2e}}<extra></extra>",
            )
        )

    fig.add_hline(
        y=report.tol,
        line_dash="dash",
        line_color="#34d399",
        line_width=1.4,
        annotation_text=f"Target tol {report.tol:.0e}",
        annotation_position="bottom right",
        annotation_font_color="#34d399",
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="Convergence curves across solvers", font=dict(size=14)),
        xaxis=dict(title="Iteration k", **_GRID_STYLE),
        yaxis=dict(
            title="Relative residual (log)",
            type="log",
            exponentformat="e",
            **_GRID_STYLE,
        ),
        height=340,
    )
    return fig


def build_runtime_iterations_chart(report: BenchmarkReport) -> go.Figure:
    """Side-by-side comparison of wall-clock runtime and iteration counts."""
    names = [e.display_name for e in report.entries]
    colors = [SOLVER_COLORS.get(name, "#38bdf8") for name in names]
    runtimes = [e.wall_time_sec for e in report.entries]
    iters = [e.iterations for e in report.entries]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Wall-clock time (s)", "Iterations to convergence"),
        horizontal_spacing=0.14,
    )

    fig.add_trace(
        go.Bar(
            x=names,
            y=runtimes,
            marker_color=colors,
            text=[f"{t:.3f}s" for t in runtimes],
            textposition="outside",
            showlegend=False,
            hovertemplate="%{x}: %{y:.4f} s<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=names,
            y=iters,
            marker_color=colors,
            text=[f"{i:,}" for i in iters],
            textposition="outside",
            showlegend=False,
            hovertemplate="%{x}: %{y:,} iters<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 17, 23, 0.45)",
        font=dict(family="Inter, sans-serif", color="#e2e8f0", size=12),
        margin=dict(l=46, r=20, t=54, b=46),
        height=340,
    )
    fig.update_xaxes(**_GRID_STYLE)
    fig.update_yaxes(**_GRID_STYLE)
    return fig


def build_omega_sensitivity_chart(
    report: BenchmarkReport,
    optimal_omega: float,
) -> go.Figure:
    """Plot SOR iteration count as a function of relaxation factor omega."""
    omegas = [row["omega"] for row in report.omega_sweep]
    iters = [row["iterations"] for row in report.omega_sweep]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=omegas,
            y=iters,
            mode="lines+markers",
            name="SOR iterations",
            line=dict(color="#818cf8", width=2.8),
            marker=dict(size=7, color="#38bdf8", line=dict(color="#0f1117", width=1.5)),
            hovertemplate="ω = %{x:.2f}<br>Iterations: %{y:,}<extra></extra>",
        )
    )
    fig.add_vline(
        x=optimal_omega,
        line_dash="dot",
        line_color="#fbbf24",
        line_width=1.6,
        annotation_text=f"Theoretical ω* ≈ {optimal_omega:.2f}",
        annotation_position="top left",
        annotation_font_color="#fbbf24",
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="SOR relaxation factor (ω) sensitivity", font=dict(size=14)),
        xaxis=dict(title="Relaxation factor ω", **_GRID_STYLE),
        yaxis=dict(title="Iterations to convergence", **_GRID_STYLE),
        height=340,
    )
    return fig


def build_scalability_chart(report: BenchmarkReport) -> go.Figure:
    """Plot wall-clock time scaling as mask unknown count N grows."""
    fig = go.Figure()
    by_solver: dict[str, list[tuple[int, float]]] = {}
    for row in report.scalability_rows:
        solver_name = str(row["solver"])
        by_solver.setdefault(solver_name, []).append(
            (int(row["unknowns_n"]), float(row["wall_time_sec"]))
        )

    for solver_name, pts in by_solver.items():
        pts.sort(key=lambda item: item[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=solver_name,
                line=dict(color=SOLVER_COLORS.get(solver_name, "#38bdf8"), width=2.5),
                marker=dict(size=6),
                hovertemplate=f"{solver_name}<br>N = %{{x:,}}<br>Time = %{{y:.3f}} s<extra></extra>",
            )
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="Scalability across mask sizes (unknowns N)", font=dict(size=14)),
        xaxis=dict(title="Mask unknowns N = |Ω|", type="log", **_GRID_STYLE),
        yaxis=dict(title="Wall-clock time (s, log)", type="log", **_GRID_STYLE),
        height=340,
    )
    return fig


def build_stencil_sparsity_chart(grid_size: int = 5) -> go.Figure:
    """Visualize the banded SPD sparsity pattern of matrix A for a g x g interior mask."""
    g = max(3, min(8, int(grid_size)))
    n = g * g
    mat = np.zeros((n, n), dtype=float)
    for r in range(g):
        for c in range(g):
            idx = r * g + c
            mat[idx, idx] = 4.0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < g and 0 <= nc < g:
                    mat[idx, nr * g + nc] = -1.0

    # Display color-coded sparsity heatmap: -1 (sky), 0 (deep slate), +4 (amber)
    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            colorscale=[
                [0.0, "#38bdf8"],
                [0.2, "#131824"],
                [0.22, "#131824"],
                [1.0, "#fbbf24"],
            ],
            zmin=-1.0,
            zmax=4.0,
            showscale=True,
            colorbar=dict(
                title="A[i,j]",
                tickvals=[-1, 0, 4],
                ticktext=["-1 (neighbor)", "0", "+4 (diag)"],
                thickness=12,
            ),
            hovertemplate="Row %{y}, Col %{x}<br>A[i,j] = %{z:.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 17, 23, 0.45)",
        font=dict(family="Inter, sans-serif", color="#e2e8f0", size=12),
        title=dict(
            text=f"Sparse SPD matrix A for a {g}×{g} interior grid (N = {n}, nnz = {int(np.count_nonzero(mat))})",
            font=dict(size=14),
        ),
        xaxis=dict(title="Unknown column index j", constrain="domain", showgrid=False),
        yaxis=dict(title="Equation row index i", autorange="reversed", scaleanchor="x", showgrid=False),
        margin=dict(l=52, r=24, t=46, b=46),
        height=390,
    )
    return fig
