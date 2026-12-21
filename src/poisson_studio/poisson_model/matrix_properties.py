"""Read-only checks of the properties of the Poisson matrix A.

The proposal claims A is sparse, symmetric, diagonally dominant and
positive-definite (SPD). These are exactly the conditions that guarantee
convergence of Jacobi, Gauss-Seidel, SOR (0 < omega < 2) and Conjugate
Gradient. This module checks each claim directly from the CSR arrays.

Positive-definiteness is proved without computing eigenvalues:

1. Gershgorin circle theorem: every eigenvalue of A lies in a disc centred at
   a_ii with radius R_i = sum_{j != i} |a_ij|. For our A (a_ii = 4, R_i <= 4)
   all eigenvalues lie in [0, 8], so a symmetric A is positive SEMI-definite.
2. Each connected piece of the mask touches the boundary, so it has a row with
   fewer than 4 unknown neighbours (strict dominance: 4 > R_i). A weakly
   diagonally dominant matrix that is irreducible with one strict row is
   non-singular (Taussky's theorem), so 0 is not an eigenvalue.
3. Semi-definite + non-singular  =>  positive-definite.

Nothing here changes A; it only reads it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components

_TOL = 1e-12


@dataclass(frozen=True)
class MatrixProperties:
    """Summary of the structural properties of A."""

    n: int
    nnz: int
    zero_percent: float
    max_nnz_per_row: int
    is_symmetric: bool
    positive_diagonal: bool
    weakly_diagonally_dominant: bool
    strictly_dominant_rows: int
    gershgorin_min: float
    gershgorin_max: float
    connected_pieces: int
    every_piece_has_strict_row: bool

    @property
    def is_spd(self) -> bool:
        """True when the Gershgorin + Taussky argument proves A is SPD."""
        return (
            self.is_symmetric
            and self.positive_diagonal
            and self.weakly_diagonally_dominant
            and self.every_piece_has_strict_row
        )


def analyze_matrix(matrix_a: sp.spmatrix) -> MatrixProperties:
    """Check sparsity, symmetry, diagonal dominance and SPD for a square sparse A."""
    a = sp.csr_matrix(matrix_a, dtype=np.float64)
    n_rows, n_cols = a.shape
    if n_rows != n_cols:
        raise ValueError(f"Matrix A must be square, got {a.shape}.")
    n = int(n_rows)
    if n == 0:
        raise ValueError("Matrix A is empty.")

    nnz = int(a.nnz)
    row_counts = np.diff(a.indptr)

    # Symmetry: A - A^T has no entries larger than round-off
    diff = (a - a.T).tocsr()
    is_symmetric = bool(diff.nnz == 0 or np.max(np.abs(diff.data)) <= _TOL)

    # Diagonal dominance and Gershgorin discs
    diag = a.diagonal()
    abs_row_sum = np.asarray(abs(a).sum(axis=1)).ravel()
    radius = abs_row_sum - np.abs(diag)
    weak = bool(np.all(np.abs(diag) >= radius - _TOL))
    strict_mask = np.abs(diag) > radius + _TOL

    # Irreducibility: each connected piece of the matrix graph needs a strict row
    pieces, labels = connected_components(a, directed=False)
    pieces_with_strict = np.unique(labels[strict_mask]).size if np.any(strict_mask) else 0

    return MatrixProperties(
        n=n,
        nnz=nnz,
        zero_percent=100.0 * (1.0 - nnz / float(n * n)),
        max_nnz_per_row=int(row_counts.max()),
        is_symmetric=is_symmetric,
        positive_diagonal=bool(np.all(diag > 0)),
        weakly_diagonally_dominant=weak,
        strictly_dominant_rows=int(np.count_nonzero(strict_mask)),
        gershgorin_min=float(np.min(diag - radius)),
        gershgorin_max=float(np.max(diag + radius)),
        connected_pieces=int(pieces),
        every_piece_has_strict_row=bool(pieces_with_strict == pieces),
    )
