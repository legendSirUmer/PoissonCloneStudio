"""Page 3: Live Solver Benchmarks Dashboard (Module 4 — Convergence, Timing, ω & Scalability)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from poisson_studio.benchmarking import (
    BenchmarkRunner,
    export_report_csv,
    export_report_json,
    render_matplotlib_residual_figure,
    theoretical_optimal_omega,
)
from poisson_studio.benchmarking.convergence_rate import (
    average_convergence_factor,
    iterations_per_digit,
)
from poisson_studio.contracts import BenchmarkConfig, BenchmarkReport, SolverMethod
from poisson_studio.solvers import list_solvers
from poisson_studio.ui.charts import (
    build_multi_convergence_chart,
    build_omega_sensitivity_chart,
    build_runtime_iterations_chart,
    build_scalability_chart,
)

prepared = st.session_state._current_prepared
diag = prepared.diagnostics

with st.container(horizontal=True, vertical_alignment="center"):
    st.header("Solver benchmarks", icon=":material/analytics:")
    st.badge("Module 4 · Live telemetry", icon=":material/check_circle:", color="green")

st.caption(
    "Evaluate Jacobi, Gauss-Seidel, SOR, and Conjugate Gradient on the identical discrete Poisson "
    "system Ax = b—comparing live residual decay, wall-clock execution time, memory footprint, "
    "relaxation factor (ω) sensitivity, and mask-size scalability."
)

if not diag.is_valid:
    st.warning(
        "No active selection mask yet. Draw or import a mask in **Mask & compose** to run live benchmarks.",
        icon=":material/warning:",
    )
    if st.button("Go to Mask & compose", icon=":material/brush:", type="primary"):
        st.switch_page("app_pages/studio.py")
    st.stop()

active_n = diag.interior_count
opt_omega = theoretical_optimal_omega(active_n)

# ---------------------------------------------------------------------------
# Benchmark Control Strip
# ---------------------------------------------------------------------------
all_solvers = list_solvers()
method_labels = {s.method: s.short_label for s in all_solvers}

with st.container(border=True):
    c1, c2, c3, c4, c5 = st.columns(
        [1.95, 0.85, 0.85, 0.85, 0.95],
        gap="medium",
        vertical_alignment="bottom",
    )

    with c1:
        selected_methods = st.pills(
            "Solvers to benchmark",
            options=[s.method for s in all_solvers],
            default=st.session_state.bench_methods,
            selection_mode="multi",
            format_func=lambda m: method_labels[m],
            key="bench_solver_pills",
        )
        if selected_methods:
            st.session_state.bench_methods = list(selected_methods)

    with c2:
        bench_tol_exp = st.select_slider(
            "Target tolerance",
            options=[-4, -5, -6, -7, -8],
            value=int(st.session_state.bench_tol_exp),
            format_func=lambda e: f"1e{e}",
            key="bench_tol_select",
        )
        st.session_state.bench_tol_exp = bench_tol_exp

    with c3:
        bench_max_iter = st.number_input(
            "Max iterations",
            min_value=200,
            max_value=20000,
            value=int(st.session_state.bench_max_iter),
            step=500,
            key="bench_max_iter_input",
        )
        st.session_state.bench_max_iter = int(bench_max_iter)

    with c4:
        bench_omega = st.slider(
            f"SOR ω (ω*≈{opt_omega:.2f})",
            min_value=1.05,
            max_value=1.97,
            value=float(st.session_state.bench_omega),
            step=0.01,
            key="bench_omega_slider",
        )
        st.session_state.bench_omega = bench_omega

    with c5:
        run_suite = st.button(
            "Run benchmark suite",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
        )

    include_sweeps = st.toggle(
        "Include live 9-point SOR ω-sweep & 5-scale mask-size study",
        value=bool(st.session_state.get("bench_include_sweeps", True)),
        key="bench_sweeps_toggle",
    )
    st.session_state.bench_include_sweeps = include_sweeps

active_methods = tuple(st.session_state.bench_methods or [SolverMethod.CONJUGATE_GRADIENT])
bench_cfg = BenchmarkConfig(
    methods=active_methods,
    tol=10.0 ** int(st.session_state.bench_tol_exp),
    max_iter=int(st.session_state.bench_max_iter),
    sor_omega=float(st.session_state.bench_omega),
)

bench_cache_key = (
    int(st.session_state.get("scene_version", 0)),
    st.session_state.guidance_mode.value,
    tuple(m.value for m in active_methods),
    int(st.session_state.bench_tol_exp),
    int(st.session_state.bench_max_iter),
    round(float(st.session_state.bench_omega), 3),
    bool(include_sweeps),
)

if run_suite or st.session_state.get("cached_bench_key") != bench_cache_key:
    with st.spinner(
        f"Running live benchmarks on N = {active_n:,} unknowns across {len(active_methods)} solver(s)..."
    ):
        runner = BenchmarkRunner()
        live_report = runner.run_comparison(
            prepared,
            bench_cfg,
            guidance_mode=st.session_state.guidance_mode,
            include_omega_sweep=bool(include_sweeps),
            include_scalability=bool(include_sweeps),
        )
        st.session_state.cached_bench_key = bench_cache_key
        st.session_state.cached_bench_report = live_report

report: BenchmarkReport = st.session_state.cached_bench_report

# ---------------------------------------------------------------------------
# KPI Summary Strip
# ---------------------------------------------------------------------------
fastest = min(report.entries, key=lambda e: e.wall_time_sec)
fewest_iter = min(report.entries, key=lambda e: e.iterations)
lowest_res = min(report.entries, key=lambda e: e.final_relative_residual)
lowest_mem = min(report.entries, key=lambda e: e.peak_memory_mb)

k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    with st.container(border=True):
        st.metric("Fastest solver", fastest.display_name, f"{fastest.wall_time_sec:.4f} s")
with k2:
    with st.container(border=True):
        st.metric("Fewest iterations", fewest_iter.display_name, f"{fewest_iter.iterations:,} iters")
with k3:
    with st.container(border=True):
        st.metric(
            "Lowest final residual",
            f"{lowest_res.final_relative_residual:.2e}",
            lowest_res.display_name,
        )
with k4:
    with st.container(border=True):
        st.metric("Lowest peak RAM", f"{lowest_mem.peak_memory_mb:.2f} MB", lowest_mem.display_name)

# ---------------------------------------------------------------------------
# Interactive Plotly Benchmark Grid
# ---------------------------------------------------------------------------
row1_l, row1_r = st.columns(2, gap="medium")
with row1_l:
    with st.container(border=True):
        st.plotly_chart(build_multi_convergence_chart(report), width="stretch", theme=None)
with row1_r:
    with st.container(border=True):
        st.plotly_chart(build_runtime_iterations_chart(report), width="stretch", theme=None)

if report.omega_sweep or report.scalability_rows:
    row2_l, row2_r = st.columns(2, gap="medium")
    with row2_l:
        with st.container(border=True):
            if report.omega_sweep:
                st.plotly_chart(
                    build_omega_sensitivity_chart(report, optimal_omega=opt_omega),
                    width="stretch",
                    theme=None,
                )
    with row2_r:
        with st.container(border=True):
            if report.scalability_rows:
                st.plotly_chart(build_scalability_chart(report), width="stretch", theme=None)

# ---------------------------------------------------------------------------
# Tabular Comparison & Automated Report Export
# ---------------------------------------------------------------------------
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Measured solver comparison table", icon=":material/grid_on:")
        st.badge(f"Live run · N = {report.unknowns_n:,}", color="green")

    df = pd.DataFrame(
        [
            {
                "Solver": e.display_name,
                "Unknowns (N)": e.unknowns_n,
                "Iterations": e.iterations,
                "Wall time (s)": e.wall_time_sec,
                "Peak RAM (MB)": e.peak_memory_mb,
                "Final rel. residual": f"{e.final_relative_residual:.2e}",
                "Converged": e.converged,
                "ω": "—" if e.omega is None else f"{e.omega:.2f}",
                "Convergence factor ρ": average_convergence_factor(
                    e.residual_steps, e.residual_values
                ),
                "Iterations per 10× error drop": iterations_per_digit(
                    average_convergence_factor(e.residual_steps, e.residual_values)
                ),
            }
            for e in report.entries
        ]
    )
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "Unknowns (N)": st.column_config.NumberColumn(format="%d"),
            "Iterations": st.column_config.NumberColumn(format="%d"),
            "Wall time (s)": st.column_config.NumberColumn(format="%.5f"),
            "Peak RAM (MB)": st.column_config.NumberColumn(format="%.2f"),
            "Converged": st.column_config.CheckboxColumn(),
            "Convergence factor ρ": st.column_config.NumberColumn(
                format="%.5f",
                help="Average factor the residual shrinks by per iteration: (r_k / r_0)^(1/k). Smaller is faster.",
            ),
            "Iterations per 10× error drop": st.column_config.NumberColumn(
                format="%.1f",
                help="Iterations needed to make the residual 10 times smaller: −1 / log10(ρ).",
            ),
        },
    )
    st.caption(
        "ρ = (r_k / r_0)^(1/k) is the average factor the residual shrinks by each iteration. "
        "ρ close to 1 (Jacobi, Gauss-Seidel) means slow convergence; a smaller ρ (SOR, CG) means fast."
    )

    mpl_png = render_matplotlib_residual_figure(report)
    exp1, exp2, exp3 = st.columns(3, gap="small")
    exp1.download_button(
        "Export summary CSV",
        data=export_report_csv(report),
        file_name="poisson_benchmark_report.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
    exp2.download_button(
        "Export full telemetry JSON",
        data=export_report_json(report),
        file_name="poisson_benchmark_report.json",
        mime="application/json",
        icon=":material/download:",
        width="stretch",
    )
    exp3.download_button(
        "Download Matplotlib log-residual PNG",
        data=mpl_png,
        file_name="poisson_residual_curves.png",
        mime="image/png",
        icon=":material/image:",
        type="primary",
        width="stretch",
    )
