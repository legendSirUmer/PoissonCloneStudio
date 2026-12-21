"""Sparsity-pattern picture of the Poisson matrix A (read-only visualisation).

Draws a dot for every non-zero entry of A so the 5-diagonal band structure
produced by the 5-point stencil is visible. Nothing here changes A, b or any
solver result: it only reads the CSR arrays.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import sparse as sp  # noqa: E402

# Rows/columns shown in the zoomed panel (top-left corner of A)
ZOOM_SIZE = 60


def sparsity_summary(matrix_a: sp.spmatrix) -> dict[str, float | int]:
    """Return simple counts that describe how sparse A is."""
    n_rows, n_cols = matrix_a.shape
    nnz = int(matrix_a.nnz)
    total = int(n_rows) * int(n_cols)
    row_counts = np.diff(sp.csr_matrix(matrix_a).indptr) if n_rows else np.array([0])
    return {
        "n": int(n_rows),
        "nnz": nnz,
        "total_entries": total,
        "zero_percent": 100.0 * (1.0 - nnz / total) if total else 0.0,
        "max_nnz_per_row": int(row_counts.max()) if row_counts.size else 0,
    }


def render_sparsity_png(matrix_a: sp.spmatrix, zoom: int = ZOOM_SIZE) -> bytes:
    """Draw the full sparsity pattern of A next to a zoom of its top-left corner."""
    csr = sp.csr_matrix(matrix_a)
    n = csr.shape[0]
    k = max(1, min(int(zoom), n))

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(10, 4.8), dpi=110)

    # Full matrix: a tiny marker per non-zero so large N stays readable
    marker = max(0.05, min(2.0, 40.0 / max(1, np.sqrt(n))))
    ax_full.spy(csr, markersize=marker, color="#0284c7")
    ax_full.set_title(f"Whole matrix A  ({n:,} × {n:,})", fontsize=11)
    ax_full.set_xlabel("column j")
    ax_full.set_ylabel("row i")

    # Zoomed corner: shows the 5 diagonals (+4 centre, -1 neighbours)
    ax_zoom.spy(csr[:k, :k], markersize=max(2.0, 240.0 / k), color="#0284c7")
    ax_zoom.set_title(f"Zoom: first {k} rows and columns", fontsize=11)
    ax_zoom.set_xlabel("column j")
    ax_zoom.set_ylabel("row i")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def render_sparsity_section(matrix_a: sp.spmatrix) -> None:
    """Streamlit block: sparsity picture + one-line explanation. Never raises."""
    import streamlit as st

    try:
        info = sparsity_summary(matrix_a)
        st.image(render_sparsity_png(matrix_a), width="stretch")
        st.caption(
            f"Each dot is a non-zero entry. A has {info['nnz']:,} non-zeros out of "
            f"{info['total_entries']:,} entries, so {info['zero_percent']:.3f}% of it is zero, "
            f"with at most {info['max_nnz_per_row']} non-zeros per row (the 5-point stencil: "
            "+4 on the diagonal, −1 for each neighbour pixel inside the mask)."
        )
    except Exception as exc:  # pragma: no cover - display only, must not break the page
        st.info(f"Sparsity picture unavailable: {exc}")
