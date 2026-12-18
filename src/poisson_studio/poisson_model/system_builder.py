"""Module 2: Discrete 2D Poisson PDE formulation and CSR sparse matrix assembly.

Mathematical formulation (5-point finite-difference stencil with Dirichlet BCs):
For every interior unknown pixel p in Omega:

    4 * f_p - sum_{q in N_p intersect Omega} f_q
        = sum_{q in N_p} v_{p,q} + sum_{q in N_p intersect dOmega} f*_q

where:
- N_p is the 4-connected neighborhood {up, down, left, right} of p.
- Importing gradients: v_{p,q} = g_p - g_q (source image discrete gradient).
- Mixing gradients:    v_{p,q} = g_p - g_q if |g_p - g_q| >= |f*_p - f*_q| else f*_p - f*_q.
- f*_q is the known target image intensity on the Dirichlet boundary dOmega.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import sparse as sp

from poisson_studio.contracts import (
    GuidanceMode,
    MaskDiagnostics,
    PoissonSystem,
    PreparedCompositeInput,
    SystemEstimate,
)


def estimate_system_specs(
    diagnostics: MaskDiagnostics,
    mask_bool: np.ndarray | None = None,
) -> SystemEstimate:
    """Compute exact or tightly bounded CSR matrix specs from Module 1's mask."""
    n = int(diagnostics.interior_count)
    if n <= 0:
        return SystemEstimate(
            unknowns_n=0,
            matrix_shape=(0, 0),
            estimated_nnz=0,
            estimated_csr_kb=0.0,
            boundary_pixels=0,
            channels=3,
        )

    if mask_bool is not None and mask_bool.ndim == 2:
        m = np.asarray(mask_bool, dtype=bool)
        horiz_pairs = int(np.count_nonzero(m[:, :-1] & m[:, 1:]))
        vert_pairs = int(np.count_nonzero(m[:-1, :] & m[1:, :]))
        nnz = n + 2 * (horiz_pairs + vert_pairs)
    else:
        nnz = max(n, 5 * n - int(diagnostics.boundary_count))

    # CSR memory: data (float64: 8B * nnz) + indices (int32: 4B * nnz) + indptr (int32: 4B * (N+1))
    # plus 3 RHS float64 vectors (3 * 8B * N)
    csr_bytes = nnz * 12 + (n + 1) * 4 + 3 * n * 8
    return SystemEstimate(
        unknowns_n=n,
        matrix_shape=(n, n),
        estimated_nnz=nnz,
        estimated_csr_kb=round(csr_bytes / 1024.0, 2),
        boundary_pixels=int(diagnostics.boundary_count),
        channels=3,
    )


class PoissonSystemBuilder:
    """Vectorized assembler for the 2D 5-point Poisson system Ax = b in CSR format."""

    is_implemented: bool = True

    def build(
        self,
        inputs: PreparedCompositeInput,
        mode: GuidanceMode = GuidanceMode.IMPORTING_GRADIENTS,
    ) -> PoissonSystem:
        """Assemble the sparse SPD matrix A (CSR) and three RGB RHS vectors b.

        Args:
            inputs: Validated Module 1 handoff with aligned float64 arrays and 1px-safe mask.
            mode: Importing gradients vs. mixing gradients guidance field.

        Returns:
            PoissonSystem ready for Module 3 iterative solvers.
        """
        t0 = time.perf_counter()
        mask = np.asarray(inputs.mask_bool, dtype=bool).copy()
        height, width = mask.shape

        # Defensively enforce 1-pixel outer border clearance so all 4 neighbors exist in-bounds
        if height < 3 or width < 3:
            raise ValueError(f"Image dimensions ({height}x{width}) too small for interior Poisson domain.")
        mask[0, :] = False
        mask[-1, :] = False
        mask[:, 0] = False
        mask[:, -1] = False

        rows, cols = np.nonzero(mask)
        n = int(rows.size)
        if n == 0:
            raise ValueError("Cannot assemble Poisson system: selection mask contains 0 interior pixels.")

        src = np.asarray(inputs.source_aligned, dtype=np.float64)
        tgt = np.asarray(inputs.target_rgb, dtype=np.float64)
        if src.shape != (height, width, 3) or tgt.shape != (height, width, 3):
            raise ValueError(
                f"Expected aligned (H, W, 3) RGB arrays matching mask {(height, width)}, "
                f"got source={src.shape}, target={tgt.shape}."
            )

        # Map each (row, col) in Omega to its unknown index 0..N-1 (-1 outside Omega)
        index_map = np.full((height, width), -1, dtype=np.int32)
        unknown_ids = np.arange(n, dtype=np.int32)
        index_map[rows, cols] = unknown_ids

        g_p = src[rows, cols]  # (N, 3)
        f_p = tgt[rows, cols]  # (N, 3)
        rhs_rgb = np.zeros((n, 3), dtype=np.float64)

        coo_rows: list[np.ndarray] = [unknown_ids]
        coo_cols: list[np.ndarray] = [unknown_ids]
        coo_vals: list[np.ndarray] = [np.full(n, 4.0, dtype=np.float64)]

        boundary_edge_count = 0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr = rows + dr
            nc = cols + dc

            g_q = src[nr, nc]
            f_q = tgt[nr, nc]
            grad_src = g_p - g_q

            if mode == GuidanceMode.MIXING_GRADIENTS:
                grad_tgt = f_p - f_q
                v_pq = np.where(np.abs(grad_src) >= np.abs(grad_tgt), grad_src, grad_tgt)
            else:
                v_pq = grad_src

            rhs_rgb += v_pq

            nbr_ids = index_map[nr, nc]
            is_interior = nbr_ids >= 0
            is_boundary = ~is_interior

            if np.any(is_boundary):
                rhs_rgb[is_boundary] += f_q[is_boundary]
                boundary_edge_count += int(np.count_nonzero(is_boundary))

            if np.any(is_interior):
                int_i = unknown_ids[is_interior]
                int_j = nbr_ids[is_interior]
                coo_rows.append(int_i)
                coo_cols.append(int_j)
                coo_vals.append(np.full(int_i.size, -1.0, dtype=np.float64))

        matrix_a = sp.coo_matrix(
            (
                np.concatenate(coo_vals),
                (np.concatenate(coo_rows), np.concatenate(coo_cols)),
            ),
            shape=(n, n),
            dtype=np.float64,
        ).tocsr()
        matrix_a.sum_duplicates()
        matrix_a.sort_indices()

        pixel_coords = np.column_stack((rows.astype(np.int32), cols.astype(np.int32)))
        assembly_ms = (time.perf_counter() - t0) * 1000.0
        csr_bytes = (
            matrix_a.data.nbytes
            + matrix_a.indices.nbytes
            + matrix_a.indptr.nbytes
            + rhs_rgb.nbytes
        )

        return PoissonSystem(
            matrix_a=matrix_a,
            rhs_channels=(
                np.ascontiguousarray(rhs_rgb[:, 0], dtype=np.float64),
                np.ascontiguousarray(rhs_rgb[:, 1], dtype=np.float64),
                np.ascontiguousarray(rhs_rgb[:, 2], dtype=np.float64),
            ),
            pixel_coords=pixel_coords,
            image_shape=(height, width),
            guidance_mode=mode,
            metadata={
                "unknowns_n": n,
                "nnz": int(matrix_a.nnz),
                "csr_kb": round(csr_bytes / 1024.0, 2),
                "boundary_edges": boundary_edge_count,
                "assembly_time_ms": round(assembly_ms, 2),
            },
        )

    def reconstruct_image(
        self,
        inputs: PreparedCompositeInput,
        x_channels: tuple[np.ndarray, np.ndarray, np.ndarray],
        pixel_coords: np.ndarray | None = None,
    ) -> np.ndarray:
        """Scatter solved RGB channel vectors back into the target image and clip to uint8."""
        out = np.asarray(inputs.target_rgb, dtype=np.float64).copy()
        if pixel_coords is not None:
            rows = pixel_coords[:, 0]
            cols = pixel_coords[:, 1]
        else:
            mask = np.asarray(inputs.mask_bool, dtype=bool).copy()
            mask[0, :] = False
            mask[-1, :] = False
            mask[:, 0] = False
            mask[:, -1] = False
            rows, cols = np.nonzero(mask)

        if len(x_channels) != 3:
            raise ValueError(f"Expected 3 RGB solution vectors, got {len(x_channels)}.")

        for ch_idx in range(3):
            vec = np.asarray(x_channels[ch_idx], dtype=np.float64).ravel()
            if vec.size != rows.size:
                raise ValueError(
                    f"Channel {ch_idx} vector length {vec.size} != interior pixel count {rows.size}."
                )
            out[rows, cols, ch_idx] = vec

        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
