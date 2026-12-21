"""Tests for the read-only matrix-properties checks of A."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse as sp

from poisson_studio.poisson_model.matrix_properties import analyze_matrix


def _poisson_2d(m: int) -> sp.csr_matrix:
    """Standard 5-point Poisson matrix on an m x m grid (Dirichlet boundary)."""
    t = sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(m, m))
    off = sp.diags([-1.0, -1.0], [-1, 1], shape=(m, m))
    return (sp.kron(sp.identity(m), t) + sp.kron(off, sp.identity(m))).tocsr()


def test_poisson_matrix_is_proved_spd():
    a = _poisson_2d(8)
    p = analyze_matrix(a)
    assert p.n == 64
    assert p.max_nnz_per_row == 5
    assert p.is_symmetric
    assert p.positive_diagonal
    assert p.weakly_diagonally_dominant
    assert p.strictly_dominant_rows > 0
    assert p.gershgorin_min == 0.0
    assert p.gershgorin_max == 8.0
    assert p.connected_pieces == 1
    assert p.is_spd
    # Cross-check the proof: the true smallest eigenvalue really is positive
    assert np.linalg.eigvalsh(a.toarray()).min() > 0


def test_non_symmetric_matrix_is_not_spd():
    a = sp.csr_matrix(np.array([[4.0, -1.0], [-2.0, 4.0]]))
    p = analyze_matrix(a)
    assert not p.is_symmetric
    assert not p.is_spd


def test_singular_piece_without_strict_row_is_not_spd():
    # Graph Laplacian of a 3-node path: weakly dominant but no strict row -> singular
    a = sp.csr_matrix(np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]]))
    p = analyze_matrix(a)
    assert p.weakly_diagonally_dominant
    assert not p.every_piece_has_strict_row
    assert not p.is_spd


def test_analyze_does_not_modify_matrix():
    a = _poisson_2d(5)
    before = a.copy()
    analyze_matrix(a)
    assert (a != before).nnz == 0


def test_solver_lab_shows_matrix_properties_panel():
    from streamlit.testing.v1 import AppTest

    app = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=60).run()
    at.switch_page("app_pages/solver_lab.py").run()
    assert not at.exception
    assert any(s.value == "Matrix properties of A" for s in at.subheader)
    assert not any("Matrix properties unavailable" in i.value for i in at.info)
