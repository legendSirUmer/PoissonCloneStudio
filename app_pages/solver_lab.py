"""Page 2: Poisson Solver Lab (Live Module 2 Sparse Assembly + Module 3 Iterative Solvers)."""

from __future__ import annotations

import numpy as np
import streamlit as st

from poisson_studio.benchmarking import (
    compute_gradient_fidelity_rmse,
    compute_seam_gradient_error,
    theoretical_optimal_omega,
)
from poisson_studio.contracts import GuidanceMode, SolverConfig, SolverResult
from poisson_studio.input_masking import (
    array_to_data_uri,
    encode_png_bytes,
    render_boundary_inspection,
)
from poisson_studio.poisson_model import PoissonSystemBuilder, estimate_system_specs
from poisson_studio.solvers import get_solver, list_solvers
from poisson_studio.ui.charts import build_single_convergence_chart
from poisson_studio.ui.components import render_compare_slider

prepared = st.session_state._current_prepared
diag = prepared.diagnostics
est = estimate_system_specs(diag, prepared.mask_bool)

with st.container(horizontal=True, vertical_alignment="center"):
    st.header("Poisson solver lab", icon=":material/tune:")
    st.badge("Modules 2 & 3 · Live PDE solver", icon=":material/check_circle:", color="green")

st.caption(
    "Assemble the 5-point discrete Poisson sparse system Ax = b in CSR format, solve each RGB "
    "channel from scratch with your chosen iterative solver, and compare seamless cloning against naive copy-paste."
)

if not diag.is_valid:
    st.warning(
        "No active selection mask yet. Draw or import a mask in **Mask & compose** first.",
        icon=":material/warning:",
    )
    if st.button("Go to Mask & compose", icon=":material/brush:", type="primary"):
        st.switch_page("app_pages/studio.py")
    st.stop()

# ---------------------------------------------------------------------------
# Left: Solver Configuration & Sparse System Card | Right: Visual Inspector
# ---------------------------------------------------------------------------
cfg_col, vis_col = st.columns([0.95, 1.45], gap="medium")

solvers = list_solvers()
solver_map = {s.method: s for s in solvers}
opt_omega = theoretical_optimal_omega(diag.interior_count)

with cfg_col:
    with st.container(border=True):
        st.subheader("Solver configuration", icon=":material/sliders:")

        guidance_choice = st.segmented_control(
            "Guidance field",
            options=[GuidanceMode.IMPORTING_GRADIENTS, GuidanceMode.MIXING_GRADIENTS],
            default=st.session_state.guidance_mode,
            format_func=lambda g: (
                "Importing gradients" if g == GuidanceMode.IMPORTING_GRADIENTS else "Mixing gradients"
            ),
            key="solver_lab_guidance_ctrl",
        )
        if guidance_choice is not None:
            st.session_state.guidance_mode = guidance_choice

        method_choice = st.selectbox(
            "Iterative numerical solver",
            options=[s.method for s in solvers],
            index=[s.method for s in solvers].index(st.session_state.solver_method),
            format_func=lambda m: solver_map[m].display_name,
            key="solver_lab_method_select",
        )
        st.session_state.solver_method = method_choice
        active_solver = get_solver(method_choice)

        st.latex(active_solver.formula_latex)
        st.caption(active_solver.convergence_note)

        omega_val = st.slider(
            f"SOR relaxation factor ω  (theoretical ω* ≈ {opt_omega:.2f})",
            min_value=1.00,
            max_value=1.99,
            value=float(st.session_state.solver_omega),
            step=0.01,
            disabled=not active_solver.uses_omega,
            key="solver_lab_omega_slider",
        )
        st.session_state.solver_omega = omega_val

        t_col, i_col = st.columns(2, gap="small")
        with t_col:
            tol_exp = st.select_slider(
                "Relative tolerance",
                options=[-3, -4, -5, -6, -7, -8],
                value=int(st.session_state.solver_tol_exp),
                format_func=lambda e: f"1e{e}",
                key="solver_lab_tol_slider",
            )
            st.session_state.solver_tol_exp = tol_exp
        with i_col:
            max_iter = st.number_input(
                "Max iterations",
                min_value=50,
                max_value=25000,
                value=int(st.session_state.solver_max_iter),
                step=250,
                key="solver_lab_max_iter_input",
            )
            st.session_state.solver_max_iter = int(max_iter)

        run_clicked = st.button(
            f"Run {active_solver.short_label} Poisson blend",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
        )

    # Solve automatically whenever scene or solver configuration changes (or Run is clicked)
    rec_step = 1 if not active_solver.uses_omega and method_choice.value == "conjugate_gradient" else max(1, int(max_iter) // 300)
    solver_cfg = SolverConfig(
        method=method_choice,
        max_iter=int(max_iter),
        tol=10.0 ** int(tol_exp),
        omega=float(omega_val),
        record_every=rec_step,
    )
    solve_cache_key = (
        int(st.session_state.get("scene_version", 0)),
        st.session_state.guidance_mode.value,
        method_choice.value,
        round(float(omega_val), 3) if active_solver.uses_omega else 1.0,
        int(tol_exp),
        int(max_iter),
    )

    if run_clicked or st.session_state.get("cached_solver_key") != solve_cache_key:
        with st.spinner(f"Assembling CSR matrix & solving with {active_solver.short_label}..."):
            builder = PoissonSystemBuilder()
            system = builder.build(prepared, mode=st.session_state.guidance_mode)
            live_result = active_solver.solve_rgb(system, solver_cfg, inputs=prepared)
            st.session_state.cached_solver_key = solve_cache_key
            st.session_state.cached_solver_result = live_result
            st.session_state.cached_system_meta = dict(system.metadata)

    result: SolverResult = st.session_state.cached_solver_result
    sys_meta: dict = st.session_state.cached_system_meta or {}
    blended_rgb: np.ndarray = (
        result.blended_rgb_uint8
        if result.blended_rgb_uint8 is not None
        else prepared.naive_composite_uint8
    )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Assembled CSR sparse system", icon=":material/grid_on:")
            st.badge(
                f"Assembled in {sys_meta.get('assembly_time_ms', 0.0):.1f} ms",
                color="green",
            )

        s1, s2 = st.columns(2, gap="small")
        s1.metric("Matrix A shape", f"{est.unknowns_n:,} × {est.unknowns_n:,}")
        s2.metric("Non-zeros nnz(A)", f"{sys_meta.get('nnz', est.estimated_nnz):,}")
        s3, s4 = st.columns(2, gap="small")
        s3.metric("Dirichlet BCs |∂Ω|", f"{est.boundary_pixels:,}")
        s4.metric("CSR + 3 RHS RAM", f"{sys_meta.get('csr_kb', est.estimated_csr_kb):,.1f} KB")

        if st.toggle("Show sparsity pattern of A", value=False, key="show_sparsity_pattern"):
            from poisson_studio.ui.sparsity_view import render_sparsity_section

            render_sparsity_section(
                PoissonSystemBuilder().build(prepared, mode=st.session_state.guidance_mode).matrix_a
            )

# Quantitative seam & gradient comparison
naive_seam_err = compute_seam_gradient_error(
    prepared.naive_composite_uint8,
    prepared.target_rgb,
    prepared.mask_bool,
)
poisson_seam_err = compute_seam_gradient_error(
    blended_rgb,
    prepared.target_rgb,
    prepared.mask_bool,
)
grad_rmse = compute_gradient_fidelity_rmse(
    blended_rgb,
    prepared.source_aligned,
    prepared.mask_bool,
)
seam_reduction_pct = (
    100.0 * (1.0 - poisson_seam_err / naive_seam_err) if naive_seam_err > 1e-6 else 0.0
)

with vis_col:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Visual comparison studio", icon=":material/compare:")
            view_mode = st.segmented_control(
                "Compare mode",
                options=[
                    "Curtain: Naive vs Poisson",
                    "3-up pipeline",
                    "Curtain: Target vs Poisson",
                    "Seam & shift map",
                ],
                default="Curtain: Naive vs Poisson",
                label_visibility="collapsed",
                key="solver_lab_view_mode",
            )

        if view_mode == "Curtain: Naive vs Poisson":
            naive_uri = array_to_data_uri(prepared.naive_composite_uint8, fmt="PNG")
            poisson_uri = array_to_data_uri(blended_rgb, fmt="PNG")
            render_compare_slider(
                left_data_uri=naive_uri,
                right_data_uri=poisson_uri,
                left_label="Naive copy-paste",
                right_label=f"Poisson blend ({active_solver.short_label})",
                key="solver_lab_curtain_naive_poisson",
            )
        elif view_mode == "Curtain: Target vs Poisson":
            tgt_uri = array_to_data_uri(st.session_state.target_asset.rgb_uint8, fmt="PNG")
            poisson_uri = array_to_data_uri(blended_rgb, fmt="PNG")
            render_compare_slider(
                left_data_uri=tgt_uri,
                right_data_uri=poisson_uri,
                left_label="Original target",
                right_label=f"Poisson blend ({active_solver.short_label})",
                key="solver_lab_curtain_tgt_poisson",
            )
        elif view_mode == "Seam & shift map":
            d1, d2 = st.columns(2, gap="small")
            b_img = render_boundary_inspection(blended_rgb, prepared.mask_bool)
            diff_mag = np.linalg.norm(
                blended_rgb.astype(np.float32) - prepared.naive_composite_uint8.astype(np.float32),
                axis=-1,
            )
            max_d = max(1.0, float(np.percentile(diff_mag[prepared.mask_bool], 99)) if np.any(prepared.mask_bool) else 1.0)
            norm_d = np.clip(diff_mag / max_d, 0.0, 1.0)
            heatmap_rgb = np.stack(
                [
                    (norm_d * 56 + (norm_d**2) * 195).astype(np.uint8),
                    (norm_d * 189).astype(np.uint8),
                    (norm_d * 248).astype(np.uint8),
                ],
                axis=-1,
            )
            d1.image(b_img, caption="Blended domain Ω & Dirichlet ring ∂Ω", width="stretch")
            d2.image(
                heatmap_rgb,
                caption="Harmonic illumination shift |Poisson − Naive|",
                width="stretch",
            )
        else:
            c_t, c_n, c_p = st.columns(3, gap="small")
            c_t.image(
                st.session_state.target_asset.rgb_uint8,
                caption="1. Target background",
                width="stretch",
            )
            c_n.image(
                prepared.naive_composite_uint8,
                caption=f"2. Naive copy-paste (seam err {naive_seam_err:.1f})",
                width="stretch",
            )
            c_p.image(
                blended_rgb,
                caption=f"3. Poisson blend · {active_solver.short_label} (seam err {poisson_seam_err:.1f})",
                width="stretch",
            )

        q1, q2, q3 = st.columns(3, gap="small")
        q1.metric("Naive seam jump", f"{naive_seam_err:.2f} RGB")
        q2.metric(
            "Poisson seam jump",
            f"{poisson_seam_err:.2f} RGB",
            delta=f"-{seam_reduction_pct:.1f}% seam jump" if seam_reduction_pct > 0 else None,
        )
        q3.metric("Gradient RMSE (Ω)", f"{grad_rmse:.2f}")

        ex1, ex2 = st.columns(2, gap="small")
        ex1.download_button(
            "Download naive copy-paste (.png)",
            data=encode_png_bytes(prepared.naive_composite_uint8),
            file_name="naive_copy_paste.png",
            mime="image/png",
            icon=":material/download:",
            width="stretch",
        )
        ex2.download_button(
            f"Download {active_solver.short_label} Poisson blend (.png)",
            data=encode_png_bytes(blended_rgb),
            file_name=f"poisson_blend_{method_choice.value}.png",
            mime="image/png",
            icon=":material/download:",
            type="primary",
            width="stretch",
        )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Live convergence trace", icon=":material/analytics:")
            if result.converged:
                st.badge(
                    f"Converged ≤ {solver_cfg.tol:.0e}",
                    icon=":material/check_circle:",
                    color="green",
                )
            else:
                st.badge(
                    f"Stopped at max_iter ({solver_cfg.max_iter:,})",
                    icon=":material/warning:",
                    color="orange",
                )

        if not result.converged:
            st.warning(
                f"{active_solver.short_label} reached `{solver_cfg.max_iter:,}` iterations with "
                f"relative residual `{result.final_relative_residual:.2e}` (target `{solver_cfg.tol:.0e}`). "
                "Increase **Max iterations** or switch to **SOR / Conjugate Gradient** for faster convergence.",
                icon=":material/warning:",
            )

        k1, k2, k3, k4 = st.columns(4, gap="small")
        k1.metric("Iterations (max RGB)", f"{max(result.iterations_per_channel):,}")
        k2.metric("Solve wall time", f"{result.wall_time_sec:.4f} s")
        k3.metric("Peak solver RAM", f"{result.peak_memory_mb:.2f} MB")
        k4.metric("Final rel. residual", f"{result.final_relative_residual:.2e}")

        fig = build_single_convergence_chart(result, solver_cfg.tol)
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption(result.notes)

# ---------------------------------------------------------------------------
# Matrix properties of A (symmetric, diagonally dominant, SPD) — read-only
# ---------------------------------------------------------------------------
from poisson_studio.ui.matrix_properties_panel import render_matrix_properties_panel  # noqa: E402

render_matrix_properties_panel(
    PoissonSystemBuilder().build(prepared, mode=st.session_state.guidance_mode).matrix_a
)
