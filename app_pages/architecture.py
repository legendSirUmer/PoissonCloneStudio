"""Page 4: Mathematical Formulation, 5-Point Stencil Visualizer & System Architecture."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from poisson_studio.input_masking.segmentation import SAMSegmenter
from poisson_studio.solvers import list_solvers
from poisson_studio.ui.charts import build_stencil_sparsity_chart

with st.container(horizontal=True, vertical_alignment="center"):
    st.header("Math & system architecture", icon=":material/functions:")
    st.badge("All 5 modules implemented", icon=":material/check_circle:", color="green")

st.caption(
    "Discrete 2D Poisson PDE formulation, 5-point finite-difference sparse matrix structure, "
    "and architecture reference across Modules 1–5."
)

# ---------------------------------------------------------------------------
# Mathematical Formulation & Live Sparsity Matrix Explorer
# ---------------------------------------------------------------------------
math_col, matrix_col = st.columns([1.15, 1.0], gap="medium")

with math_col:
    with st.container(border=True):
        st.subheader("1. Continuous & discrete Poisson PDE", icon=":material/science:")
        st.markdown(
            "Poisson image editing solves for unknown pixel intensities $f$ inside a selected "
            "region $\\Omega$ whose gradient best matches a guidance field $\\mathbf{v}$ "
            "(derived from source image $g$) subject to Dirichlet boundary conditions from target image $f^*$:"
        )
        st.latex(
            r"\min_{f} \iint_{\Omega} \lVert \nabla f - \mathbf{v} \rVert^2 \, dx \, dy"
            r"\quad \text{subject to} \quad f|_{\partial\Omega} = f^*|_{\partial\Omega}"
        )
        st.markdown(
            "Its Euler–Lagrange equation is the 2D Poisson equation $\\Delta f = \\operatorname{div}\\mathbf{v}$. "
            "Discretizing on a pixel grid with a 5-point finite-difference stencil yields, for every interior pixel $p \\in \\Omega$:"
        )
        st.latex(
            r"4\,f_p - \sum_{q \in N_p \cap \Omega} f_q"
            r"= \sum_{q \in N_p} v_{p,q} + \sum_{q \in N_p \cap \partial\Omega} f^*_q"
        )
        st.markdown(
            "- **Matrix $A \\in \\mathbb{R}^{N \\times N}$:** Sparse, symmetric positive-definite (SPD), "
            "irreducibly diagonally dominant (`+4` on diagonal, `-1` for interior 4-neighbors, stored in SciPy CSR).\n"
            "- **Unknown vector $x \\in \\mathbb{R}^N$:** Unknown intensities $f_p$ solved independently per R, G, B channel.\n"
            "- **Guidance vector $b \\in \\mathbb{R}^N$:** Importing gradients $v_{p,q} = g_p - g_q$ (or Mixing gradients "
            "choosing the stronger of $g_p - g_q$ and $f^*_p - f^*_q$) plus known target boundary values $f^*_q$ on $\\partial\\Omega$."
        )

    with st.container(border=True):
        st.subheader("2. From-scratch iterative linear solvers (Module 3)", icon=":material/speed:")
        for solver in list_solvers():
            st.markdown(f"**{solver.display_name}**")
            st.latex(solver.formula_latex)
            st.caption(solver.convergence_note)

with matrix_col:
    with st.container(border=True):
        st.subheader("Interactive 5-point stencil sparsity", icon=":material/grid_on:")
        grid_g = st.slider(
            "Interior square mask width g (unknowns N = g²)",
            min_value=3,
            max_value=8,
            value=5,
            key="arch_stencil_grid_size",
        )
        fig = build_stencil_sparsity_chart(grid_size=grid_g)
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption(
            "Notice the classic pentadiagonal banded structure: `+4` along the main diagonal and "
            "`-1` on adjacent interior neighbors. Every row has at most 5 non-zero entries regardless of N."
        )

    with st.container(border=True):
        st.subheader("End-to-end data flow contracts", icon=":material/architecture:")
        st.code(
            """# Module 1 -> Module 2
PreparedCompositeInput(source_aligned, target_rgb, mask_bool, ...)

# Module 2 -> Module 3
PoissonSystem(matrix_a: csr_matrix, rhs_channels: (b_R, b_G, b_B), ...)

# Module 3 -> Module 4 & UI
SolverResult(blended_rgb_uint8, residual_history, wall_time_sec, ...)
BenchmarkReport(entries, omega_sweep, scalability_rows)""",
            language="python",
        )

# ---------------------------------------------------------------------------
# Module Distribution & Integration Status Board
# ---------------------------------------------------------------------------
sam_status = "Live (SAM + GrabCut + GMM)" if SAMSegmenter().is_available else "Live (GrabCut + GMM · SAM optional)"
with st.container(border=True):
    st.subheader("Module distribution & implementation summary", icon=":material/hub:")

    modules_df = pd.DataFrame(
        [
            {
                "Module": "1. Image Input & Masking",
                "Package / Entrypoint": "src/poisson_studio/input_masking/",
                "Status": "Implemented & Live",
                "Key APIs": "load_image_rgb, refine_mask, prepare_composite_input, GrabCutSegmenter, SklearnClusterSegmenter",
            },
            {
                "Module": "2. Poisson Model & Sparse System",
                "Package / Entrypoint": "src/poisson_studio/poisson_model/system_builder.py",
                "Status": "Implemented & Live",
                "Key APIs": "PoissonSystemBuilder.build(inputs, mode), reconstruct_image(), estimate_system_specs()",
            },
            {
                "Module": "3. Numerical Solvers",
                "Package / Entrypoint": "src/poisson_studio/solvers/",
                "Status": "Implemented & Live",
                "Key APIs": "JacobiSolver, GaussSeidelSolver, SORSolver, ConjugateGradientSolver (from-scratch CSR)",
            },
            {
                "Module": "4. Benchmarking & Visualization",
                "Package / Entrypoint": "src/poisson_studio/benchmarking/",
                "Status": "Implemented & Live",
                "Key APIs": "BenchmarkRunner, metrics.py, export_report_csv/json, render_matplotlib_residual_figure",
            },
            {
                "Module": "5. App Integration & AI Segmentation",
                "Package / Entrypoint": "streamlit_app.py, app_pages/, ui/, segmentation.py",
                "Status": sam_status,
                "Key APIs": "CCv2 HTML5 canvases, 4-page st.navigation studio, SAMSegmenter",
            },
        ]
    )
    st.dataframe(modules_df, width="stretch", hide_index=True)
