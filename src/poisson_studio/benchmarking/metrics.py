"""Module 4: Numerical accuracy, gradient fidelity, PSNR, and boundary seam metrics."""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse as sp


def compute_relative_residual(
    matrix_a: sp.spmatrix,
    x: np.ndarray,
    rhs_b: np.ndarray,
) -> float:
    """Compute ||A x - b||_2 / ||b||_2."""
    x_vec = np.asarray(x, dtype=np.float64).ravel()
    b_vec = np.asarray(rhs_b, dtype=np.float64).ravel()
    res_norm = float(np.linalg.norm(matrix_a @ x_vec - b_vec))
    b_norm = float(np.linalg.norm(b_vec))
    if b_norm <= 1e-14:
        return res_norm
    return res_norm / b_norm


def compute_seam_gradient_error(
    composite_rgb: np.ndarray,
    target_rgb: np.ndarray,
    mask_bool: np.ndarray,
) -> float:
    """Measure mean cross-boundary RGB jump across all (p in Omega, q in dOmega) edges.

    Compares the step change ``(composite[p] - target[q])`` along the boundary seam
    against the natural target step ``(target[p] - target[q])``. Lower values mean a
    more invisible boundary transition (naive copy-paste typically scores 25-120+,
    while converged Poisson blending typically drops into the single digits).
    """
    comp = np.asarray(composite_rgb, dtype=np.float64)
    tgt = np.asarray(target_rgb, dtype=np.float64)
    mask = np.asarray(mask_bool, dtype=bool).copy()
    if mask.shape[0] < 3 or mask.shape[1] < 3:
        return 0.0

    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return 0.0

    diffs: list[np.ndarray] = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr = rows + dr
        nc = cols + dc
        on_boundary = ~mask[nr, nc]
        if np.any(on_boundary):
            pr = rows[on_boundary]
            pc = cols[on_boundary]
            qr = nr[on_boundary]
            qc = nc[on_boundary]
            comp_step = comp[pr, pc] - tgt[qr, qc]
            tgt_step = tgt[pr, pc] - tgt[qr, qc]
            edge_err = np.mean(np.abs(comp_step - tgt_step), axis=-1)
            diffs.append(edge_err)

    if not diffs:
        return 0.0
    return float(np.mean(np.concatenate(diffs)))


def compute_gradient_fidelity_rmse(
    composite_rgb: np.ndarray,
    source_aligned: np.ndarray,
    mask_bool: np.ndarray,
) -> float:
    """Compute interior discrete-gradient RMSE between composite and source inside Omega."""
    comp = np.asarray(composite_rgb, dtype=np.float64)
    src = np.asarray(source_aligned, dtype=np.float64)
    mask = np.asarray(mask_bool, dtype=bool)

    horiz = mask[:, :-1] & mask[:, 1:]
    vert = mask[:-1, :] & mask[1:, :]

    sq_errors: list[np.ndarray] = []
    if np.any(horiz):
        c_grad_x = comp[:, 1:][horiz] - comp[:, :-1][horiz]
        s_grad_x = src[:, 1:][horiz] - src[:, :-1][horiz]
        sq_errors.append(((c_grad_x - s_grad_x) ** 2).ravel())
    if np.any(vert):
        c_grad_y = comp[1:, :][vert] - comp[:-1, :][vert]
        s_grad_y = src[1:, :][vert] - src[:-1, :][vert]
        sq_errors.append(((c_grad_y - s_grad_y) ** 2).ravel())

    if not sq_errors:
        return 0.0
    return float(math.sqrt(float(np.mean(np.concatenate(sq_errors)))))


def compute_psnr_db(
    reference_rgb: np.ndarray,
    test_rgb: np.ndarray,
    mask_bool: np.ndarray | None = None,
) -> float:
    """Compute Peak Signal-to-Noise Ratio in dB between two RGB images (optionally on Omega)."""
    ref = np.asarray(reference_rgb, dtype=np.float64)
    tst = np.asarray(test_rgb, dtype=np.float64)
    if ref.shape != tst.shape:
        raise ValueError(f"PSNR requires matching shapes, got {ref.shape} vs {tst.shape}.")

    if mask_bool is not None:
        m = np.asarray(mask_bool, dtype=bool)
        if not np.any(m):
            return float("inf")
        diff = ref[m] - tst[m]
    else:
        diff = ref - tst

    mse = float(np.mean(diff * diff))
    if mse <= 1e-15:
        return float("inf")
    return float(10.0 * math.log10((255.0 * 255.0) / mse))
