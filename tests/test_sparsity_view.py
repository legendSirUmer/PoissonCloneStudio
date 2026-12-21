"""Tests for the read-only sparsity-pattern picture of matrix A."""

from __future__ import annotations

import numpy as np
from scipy import sparse as sp

from poisson_studio.ui.sparsity_view import render_sparsity_png, sparsity_summary


def _poisson_2d(m: int) -> sp.csr_matrix:
    """Standard 5-point Poisson matrix on an m x m grid (same shape as the app's A)."""
    t = sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(m, m))
    i = sp.identity(m)
    off = sp.diags([-1.0, -1.0], [-1, 1], shape=(m, m))
    return (sp.kron(i, t) + sp.kron(off, i)).tocsr()


def test_sparsity_summary_counts():
    a = _poisson_2d(10)
    info = sparsity_summary(a)
    assert info["n"] == 100
    assert info["nnz"] == a.nnz
    assert info["max_nnz_per_row"] == 5
    assert 90.0 < info["zero_percent"] < 100.0


def test_render_sparsity_png_returns_png_and_does_not_modify_a():
    a = _poisson_2d(12)
    before = a.copy()
    png = render_sparsity_png(a)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert (a != before).nnz == 0
    assert np.array_equal(a.indptr, before.indptr)


def test_render_sparsity_png_small_matrix():
    png = render_sparsity_png(_poisson_2d(2), zoom=60)
    assert png[:4] == b"\x89PNG"


def test_solver_lab_sparsity_toggle_renders_without_exceptions():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=60).run()
    at.switch_page("app_pages/solver_lab.py").run()
    assert not at.exception
    assert not any("Each dot is a non-zero entry" in c.value for c in at.caption)
    at.toggle(key="show_sparsity_pattern").set_value(True).run()
    assert not at.exception
    assert any("Each dot is a non-zero entry" in c.value for c in at.caption)
    assert not any("Sparsity picture unavailable" in i.value for i in at.info)
