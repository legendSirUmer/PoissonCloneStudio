"""Shared sidebar pipeline status, module badges, and reusable UI helpers."""

from __future__ import annotations

import streamlit as st

from poisson_studio.contracts import PreparedCompositeInput
from poisson_studio.input_masking.segmentation import SAMSegmenter
from poisson_studio.poisson_model import estimate_system_specs


def render_sidebar_studio_status(prepared: PreparedCompositeInput) -> None:
    """Render a concise live pipeline status card inside the Streamlit sidebar."""
    diag = prepared.diagnostics
    est = estimate_system_specs(diag, prepared.mask_bool)
    sam_ready = SAMSegmenter().is_available

    with st.sidebar:
        st.markdown("### :material/layers: Poisson Clone Studio")
        st.caption("Sparse PDE compositing & solver workbench")

        with st.container(border=True):
            st.caption("Active scene")
            st.markdown(
                f"**Source:** `{prepared.source_name}`  \n"
                f"**Target:** `{prepared.target_name}`"
            )
            if diag.is_valid:
                st.badge(
                    f"N = {diag.interior_count:,} unknowns",
                    icon=":material/check_circle:",
                    color="green",
                )
                st.caption(
                    f"Boundary |∂Ω|: {diag.boundary_count:,} px · "
                    f"CSR: {est.estimated_csr_kb:,.1f} KB"
                )
            else:
                st.badge("Mask required", icon=":material/warning:", color="orange")
                st.caption("Draw or upload a mask in Mask & compose.")

        with st.container(border=True):
            st.caption("Module status")
            sam_tag = "SAM + ML live" if sam_ready else "GrabCut + ML live"
            st.markdown(
                ":green-badge[Live] **M1** Image input & masking  \n"
                ":green-badge[Live] **M2** Sparse Poisson system  \n"
                ":green-badge[Live] **M3** Iterative solvers (4)  \n"
                ":green-badge[Live] **M4** Benchmarks & metrics  \n"
                f":green-badge[Live] **M5** Studio UI ({sam_tag})"
            )


def render_preview_notice(module_label: str, detail: str) -> None:
    """Render a secondary informational notice banner."""
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(module_label, icon=":material/info:", color="blue")
        st.caption(detail)
