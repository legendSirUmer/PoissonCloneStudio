"""From-scratch CSR iterative solver kernels accelerated with Numba JIT.

All four algorithms—Jacobi, Gauss-Seidel, SOR, and Conjugate Gradient—operate
directly on raw Compressed Sparse Row (CSR) arrays ``(indptr, indices, data)``
without calling any black-box SciPy linear solvers. Multi-channel RGB sweeps
fuse the three color channels into a single pass over ``(indices, data)`` to
maximize cache locality while keeping all 4 solvers on an identical compiler backend.
"""

from __future__ import annotations

import math
import os
import tempfile

import numpy as np

# Ensure Numba disk cache uses a writable temp folder on read-only cloud containers
os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    os.path.join(tempfile.gettempdir(), "poisson_clone_studio_numba_cache"),
)

try:
    from numba import njit
except ImportError:  # pragma: no cover

    def njit(*_args, **_kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn

        return _wrap


@njit(cache=True, fastmath=True)
def csr_matvec_into(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    x: np.ndarray,
    out: np.ndarray,
) -> None:
    """Compute out = A @ x from scratch using CSR arrays."""
    n = x.shape[0]
    for i in range(n):
        acc = 0.0
        for idx in range(indptr[i], indptr[i + 1]):
            acc += data[idx] * x[indices[idx]]
        out[i] = acc


@njit(cache=True, fastmath=True)
def csr_relative_residual(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    x: np.ndarray,
    b: np.ndarray,
    b_norm: float,
) -> float:
    """Compute ||b - A x||_2 / ||b||_2 directly over CSR rows."""
    n = x.shape[0]
    sq_sum = 0.0
    for i in range(n):
        ax_i = 0.0
        for idx in range(indptr[i], indptr[i + 1]):
            ax_i += data[idx] * x[indices[idx]]
        diff = b[i] - ax_i
        sq_sum += diff * diff
    res_norm = math.sqrt(sq_sum)
    if b_norm <= 1e-14:
        return res_norm
    return res_norm / b_norm


@njit(cache=True, fastmath=True)
def csr_rgb_max_relative_residual(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    x_rgb: np.ndarray,
    b_rgb: np.ndarray,
    b_norms: np.ndarray,
) -> float:
    """Compute max_{c in R,G,B} ||b_c - A x_c||_2 / ||b_c||_2 in a single CSR pass."""
    n = x_rgb.shape[0]
    sq0 = 0.0
    sq1 = 0.0
    sq2 = 0.0
    for i in range(n):
        ax0 = 0.0
        ax1 = 0.0
        ax2 = 0.0
        for idx in range(indptr[i], indptr[i + 1]):
            j = indices[idx]
            val = data[idx]
            ax0 += val * x_rgb[j, 0]
            ax1 += val * x_rgb[j, 1]
            ax2 += val * x_rgb[j, 2]
        d0 = b_rgb[i, 0] - ax0
        d1 = b_rgb[i, 1] - ax1
        d2 = b_rgb[i, 2] - ax2
        sq0 += d0 * d0
        sq1 += d1 * d1
        sq2 += d2 * d2

    r0 = math.sqrt(sq0) if b_norms[0] <= 1e-14 else math.sqrt(sq0) / b_norms[0]
    r1 = math.sqrt(sq1) if b_norms[1] <= 1e-14 else math.sqrt(sq1) / b_norms[1]
    r2 = math.sqrt(sq2) if b_norms[2] <= 1e-14 else math.sqrt(sq2) / b_norms[2]
    m = r0 if r0 >= r1 else r1
    return m if m >= r2 else r2


@njit(cache=True, fastmath=True)
def jacobi_csr_loop(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    b: np.ndarray,
    x_curr: np.ndarray,
    x_next: np.ndarray,
    inv_diag: np.ndarray,
    max_iter: int,
    tol: float,
    record_every: int,
    out_steps: np.ndarray,
    out_res: np.ndarray,
) -> tuple[int, bool]:
    """Single-channel stationary double-buffered Jacobi iteration."""
    n = b.shape[0]
    b_norm = math.sqrt(np.dot(b, b))
    r0 = csr_relative_residual(indptr, indices, data, x_curr, b, b_norm)
    out_steps[0] = 0
    out_res[0] = r0
    count = 1
    if r0 <= tol:
        return count, True

    converged = False
    for k in range(1, max_iter + 1):
        for i in range(n):
            off_sum = 0.0
            for idx in range(indptr[i], indptr[i + 1]):
                j = indices[idx]
                if j != i:
                    off_sum += data[idx] * x_curr[j]
            x_next[i] = (b[i] - off_sum) * inv_diag[i]

        for i in range(n):
            x_curr[i] = x_next[i]

        if (k % record_every == 0) or (k == max_iter):
            rk = csr_relative_residual(indptr, indices, data, x_curr, b, b_norm)
            out_steps[count] = k
            out_res[count] = rk
            count += 1
            if rk <= tol:
                converged = True
                break

    return count, converged


@njit(cache=True, fastmath=True)
def jacobi_rgb_csr_loop(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    b_rgb: np.ndarray,
    x_curr: np.ndarray,
    x_next: np.ndarray,
    inv_diag: np.ndarray,
    max_iter: int,
    tol: float,
    record_every: int,
    out_steps: np.ndarray,
    out_res: np.ndarray,
) -> tuple[int, bool]:
    """Fused 3-channel RGB stationary Jacobi iteration in a single CSR traversal per sweep."""
    n = b_rgb.shape[0]
    b_norms = np.empty(3, dtype=np.float64)
    for c in range(3):
        acc = 0.0
        for i in range(n):
            acc += b_rgb[i, c] * b_rgb[i, c]
        b_norms[c] = math.sqrt(acc)

    r0 = csr_rgb_max_relative_residual(indptr, indices, data, x_curr, b_rgb, b_norms)
    out_steps[0] = 0
    out_res[0] = r0
    count = 1
    if r0 <= tol:
        return count, True

    converged = False
    for k in range(1, max_iter + 1):
        for i in range(n):
            off0 = 0.0
            off1 = 0.0
            off2 = 0.0
            for idx in range(indptr[i], indptr[i + 1]):
                j = indices[idx]
                if j != i:
                    val = data[idx]
                    off0 += val * x_curr[j, 0]
                    off1 += val * x_curr[j, 1]
                    off2 += val * x_curr[j, 2]
            inv_d = inv_diag[i]
            x_next[i, 0] = (b_rgb[i, 0] - off0) * inv_d
            x_next[i, 1] = (b_rgb[i, 1] - off1) * inv_d
            x_next[i, 2] = (b_rgb[i, 2] - off2) * inv_d

        for i in range(n):
            x_curr[i, 0] = x_next[i, 0]
            x_curr[i, 1] = x_next[i, 1]
            x_curr[i, 2] = x_next[i, 2]

        if (k % record_every == 0) or (k == max_iter):
            rk = csr_rgb_max_relative_residual(indptr, indices, data, x_curr, b_rgb, b_norms)
            out_steps[count] = k
            out_res[count] = rk
            count += 1
            if rk <= tol:
                converged = True
                break

    return count, converged


@njit(cache=True, fastmath=True)
def sor_csr_loop(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    omega: float,
    max_iter: int,
    tol: float,
    record_every: int,
    out_steps: np.ndarray,
    out_res: np.ndarray,
) -> tuple[int, bool]:
    """Single-channel in-place Gauss-Seidel (omega=1) and SOR (0 < omega < 2) CSR sweep."""
    n = b.shape[0]
    b_norm = math.sqrt(np.dot(b, b))
    r0 = csr_relative_residual(indptr, indices, data, x, b, b_norm)
    out_steps[0] = 0
    out_res[0] = r0
    count = 1
    if r0 <= tol:
        return count, True

    one_minus_w = 1.0 - omega
    converged = False
    for k in range(1, max_iter + 1):
        for i in range(n):
            diag = 4.0
            off_sum = 0.0
            for idx in range(indptr[i], indptr[i + 1]):
                j = indices[idx]
                val = data[idx]
                if j == i:
                    diag = val
                else:
                    off_sum += val * x[j]
            x[i] = one_minus_w * x[i] + omega * ((b[i] - off_sum) / diag)

        if (k % record_every == 0) or (k == max_iter):
            rk = csr_relative_residual(indptr, indices, data, x, b, b_norm)
            out_steps[count] = k
            out_res[count] = rk
            count += 1
            if rk <= tol:
                converged = True
                break

    return count, converged


@njit(cache=True, fastmath=True)
def sor_rgb_csr_loop(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    b_rgb: np.ndarray,
    x_rgb: np.ndarray,
    omega: float,
    max_iter: int,
    tol: float,
    record_every: int,
    out_steps: np.ndarray,
    out_res: np.ndarray,
) -> tuple[int, bool]:
    """Fused 3-channel RGB in-place Gauss-Seidel / SOR forward sweep."""
    n = b_rgb.shape[0]
    b_norms = np.empty(3, dtype=np.float64)
    for c in range(3):
        acc = 0.0
        for i in range(n):
            acc += b_rgb[i, c] * b_rgb[i, c]
        b_norms[c] = math.sqrt(acc)

    r0 = csr_rgb_max_relative_residual(indptr, indices, data, x_rgb, b_rgb, b_norms)
    out_steps[0] = 0
    out_res[0] = r0
    count = 1
    if r0 <= tol:
        return count, True

    one_minus_w = 1.0 - omega
    converged = False
    for k in range(1, max_iter + 1):
        for i in range(n):
            diag = 4.0
            off0 = 0.0
            off1 = 0.0
            off2 = 0.0
            for idx in range(indptr[i], indptr[i + 1]):
                j = indices[idx]
                val = data[idx]
                if j == i:
                    diag = val
                else:
                    off0 += val * x_rgb[j, 0]
                    off1 += val * x_rgb[j, 1]
                    off2 += val * x_rgb[j, 2]
            w_over_d = omega / diag
            x_rgb[i, 0] = one_minus_w * x_rgb[i, 0] + w_over_d * (b_rgb[i, 0] - off0)
            x_rgb[i, 1] = one_minus_w * x_rgb[i, 1] + w_over_d * (b_rgb[i, 1] - off1)
            x_rgb[i, 2] = one_minus_w * x_rgb[i, 2] + w_over_d * (b_rgb[i, 2] - off2)

        if (k % record_every == 0) or (k == max_iter):
            rk = csr_rgb_max_relative_residual(indptr, indices, data, x_rgb, b_rgb, b_norms)
            out_steps[count] = k
            out_res[count] = rk
            count += 1
            if rk <= tol:
                converged = True
                break

    return count, converged


@njit(cache=True, fastmath=True)
def cg_csr_loop(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    r: np.ndarray,
    p: np.ndarray,
    ap: np.ndarray,
    max_iter: int,
    tol: float,
    record_every: int,
    out_steps: np.ndarray,
    out_res: np.ndarray,
) -> tuple[int, bool]:
    """From-scratch Hestenes-Stiefel Conjugate Gradient loop for SPD CSR matrices."""
    n = b.shape[0]
    b_norm = math.sqrt(np.dot(b, b))

    csr_matvec_into(indptr, indices, data, x, ap)
    rs_old = 0.0
    for i in range(n):
        ri = b[i] - ap[i]
        r[i] = ri
        p[i] = ri
        rs_old += ri * ri

    res_norm = math.sqrt(rs_old)
    r0 = res_norm if b_norm <= 1e-14 else (res_norm / b_norm)
    out_steps[0] = 0
    out_res[0] = r0
    count = 1
    if r0 <= tol:
        return count, True

    converged = False
    for k in range(1, max_iter + 1):
        csr_matvec_into(indptr, indices, data, p, ap)
        p_ap = 0.0
        for i in range(n):
            p_ap += p[i] * ap[i]

        if abs(p_ap) <= 1e-30:
            rk = csr_relative_residual(indptr, indices, data, x, b, b_norm)
            out_steps[count] = k
            out_res[count] = rk
            count += 1
            converged = rk <= tol
            break

        alpha = rs_old / p_ap
        rs_new = 0.0
        for i in range(n):
            x[i] += alpha * p[i]
            ri = r[i] - alpha * ap[i]
            r[i] = ri
            rs_new += ri * ri

        rk = math.sqrt(rs_new) if b_norm <= 1e-14 else (math.sqrt(rs_new) / b_norm)

        if (k % record_every == 0) or (rk <= tol) or (k == max_iter):
            if rk <= tol:
                true_rk = csr_relative_residual(indptr, indices, data, x, b, b_norm)
                out_steps[count] = k
                out_res[count] = true_rk
                count += 1
                if true_rk <= tol:
                    converged = True
                    break
            else:
                out_steps[count] = k
                out_res[count] = rk
                count += 1

        beta = rs_new / rs_old
        for i in range(n):
            p[i] = r[i] + beta * p[i]
        rs_old = rs_new

    return count, converged


_WARMED_UP = False


def warmup_solver_kernels() -> None:
    """Trigger one-time Numba compilation on a 2x2 toy matrix outside timed benchmarks."""
    global _WARMED_UP  # noqa: PLW0603
    if _WARMED_UP:
        return

    indptr = np.array([0, 2, 4], dtype=np.int32)
    indices = np.array([0, 1, 0, 1], dtype=np.int32)
    data = np.array([4.0, -1.0, -1.0, 4.0], dtype=np.float64)
    b = np.array([3.0, 3.0], dtype=np.float64)
    b_rgb = np.ones((2, 3), dtype=np.float64)
    inv_d = np.array([0.25, 0.25], dtype=np.float64)
    steps = np.zeros(4, dtype=np.int32)
    res = np.zeros(4, dtype=np.float64)

    jacobi_csr_loop(indptr, indices, data, b, np.zeros(2), np.zeros(2), inv_d, 1, 1e-6, 1, steps, res)
    jacobi_rgb_csr_loop(
        indptr, indices, data, b_rgb, np.zeros((2, 3)), np.zeros((2, 3)), inv_d, 1, 1e-6, 1, steps, res
    )
    sor_csr_loop(indptr, indices, data, b, np.zeros(2), 1.0, 1, 1e-6, 1, steps, res)
    sor_rgb_csr_loop(indptr, indices, data, b_rgb, np.zeros((2, 3)), 1.0, 1, 1e-6, 1, steps, res)
    cg_csr_loop(
        indptr,
        indices,
        data,
        b,
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        1,
        1e-6,
        1,
        steps,
        res,
    )
    _WARMED_UP = True
