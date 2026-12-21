"""Streamlit panel that shows the checked properties of matrix A."""

from __future__ import annotations

from scipy import sparse as sp

from poisson_studio.poisson_model.matrix_properties import analyze_matrix


def _yes_no(flag: bool) -> str:
    return "Yes" if flag else "No"


def render_matrix_properties_panel(matrix_a: sp.spmatrix) -> None:
    """Show a table of A's properties and why each one matters. Never raises."""
    import pandas as pd
    import streamlit as st

    try:
        props = analyze_matrix(matrix_a)
    except Exception as exc:  # pragma: no cover - display only, must not break the page
        st.info(f"Matrix properties unavailable: {exc}")
        return

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Matrix properties of A", icon=":material/verified:")
            if props.is_spd:
                st.badge("Symmetric positive-definite", icon=":material/check_circle:", color="green")
            else:
                st.badge("SPD not proved", icon=":material/warning:", color="orange")

        rows = [
            {
                "Property": "Size and sparsity",
                "Result": (
                    f"{props.n:,} × {props.n:,}, {props.nnz:,} non-zeros, "
                    f"{props.zero_percent:.3f}% zeros, ≤ {props.max_nnz_per_row} per row"
                ),
                "Why it matters": "Stored in CSR; each iteration costs O(nnz), not O(N²)",
            },
            {
                "Property": "Symmetric (A = Aᵀ)",
                "Result": _yes_no(props.is_symmetric),
                "Why it matters": "Required by Conjugate Gradient",
            },
            {
                "Property": "Diagonally dominant (|aᵢᵢ| ≥ Σ|aᵢⱼ|)",
                "Result": (
                    f"{_yes_no(props.weakly_diagonally_dominant)} "
                    f"({props.strictly_dominant_rows:,} rows strictly, next to the boundary)"
                ),
                "Why it matters": "Guarantees Jacobi and Gauss-Seidel converge",
            },
            {
                "Property": "Gershgorin eigenvalue bounds",
                "Result": f"all eigenvalues in [{props.gershgorin_min:g}, {props.gershgorin_max:g}]",
                "Why it matters": "No eigenvalue is negative, so A is at least semi-definite",
            },
            {
                "Property": "Every mask piece touches the boundary",
                "Result": (
                    f"{_yes_no(props.every_piece_has_strict_row)} "
                    f"({props.connected_pieces} connected piece(s))"
                ),
                "Why it matters": "Makes A non-singular (Taussky), so 0 is not an eigenvalue",
            },
            {
                "Property": "Positive-definite (xᵀAx > 0)",
                "Result": _yes_no(props.is_spd),
                "Why it matters": "Guarantees CG and SOR (0 < ω < 2) converge",
            },
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            "Proved without computing eigenvalues: Gershgorin puts every eigenvalue in "
            f"[{props.gershgorin_min:g}, {props.gershgorin_max:g}], and diagonal dominance with a "
            "strict row in every connected piece rules out 0. Symmetric + no eigenvalue ≤ 0 = SPD."
        )
