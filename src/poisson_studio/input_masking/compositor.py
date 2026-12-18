"""Spatial alignment, 1px Dirichlet border enforcement, naive copy-paste, and overlays."""

from __future__ import annotations

import cv2
import numpy as np

from poisson_studio.contracts import (
    MaskDiagnostics,
    PlacementTransform,
    PreparedCompositeInput,
)
from poisson_studio.input_masking.io_utils import array_to_data_uri
from poisson_studio.input_masking.mask_ops import (
    compute_boundary_mask,
    compute_mask_diagnostics,
)


def enforce_dirichlet_border_clearance(mask_bool: np.ndarray) -> tuple[np.ndarray, int]:
    """Ensure no masked pixel touches the outer 1-pixel image border.

    Every unknown pixel p in Omega then has 4 valid in-bounds neighbors in the
    5-point Poisson stencil without special-casing out-of-frame indices.
    """
    cleaned = np.asarray(mask_bool, dtype=bool).copy()
    if cleaned.shape[0] < 3 or cleaned.shape[1] < 3:
        trimmed = int(np.count_nonzero(cleaned))
        cleaned[:, :] = False
        return cleaned, trimmed

    before = int(np.count_nonzero(cleaned))
    cleaned[0, :] = False
    cleaned[-1, :] = False
    cleaned[:, 0] = False
    cleaned[:, -1] = False
    after = int(np.count_nonzero(cleaned))
    return cleaned, before - after


def compute_default_center_transform(
    source_mask: np.ndarray,
    target_shape: tuple[int, int],
    *,
    scale: float = 1.0,
) -> PlacementTransform:
    """Compute an (offset_x, offset_y) placing the mask centroid at the target center."""
    tgt_h, tgt_w = target_shape
    src_h, src_w = source_mask.shape

    if np.any(source_mask):
        ys, xs = np.nonzero(source_mask)
        mask_cx = 0.5 * (xs.min() + xs.max()) * scale
        mask_cy = 0.5 * (ys.min() + ys.max()) * scale
    else:
        mask_cx = 0.5 * src_w * scale
        mask_cy = 0.5 * src_h * scale

    offset_x = int(round((tgt_w * 0.5) - mask_cx))
    offset_y = int(round((tgt_h * 0.5) - mask_cy))
    return PlacementTransform(offset_x=offset_x, offset_y=offset_y, scale=float(scale))


def _scale_source_and_mask(
    source_rgb: np.ndarray,
    source_mask: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize source RGB and boolean mask cleanly by ``scale``."""
    clamped_scale = float(np.clip(scale, 0.1, 4.0))
    src_h, src_w = source_rgb.shape[:2]
    if abs(clamped_scale - 1.0) < 1e-4:
        return source_rgb, np.asarray(source_mask, dtype=bool)

    new_w = max(4, int(round(src_w * clamped_scale)))
    new_h = max(4, int(round(src_h * clamped_scale)))
    interp = cv2.INTER_AREA if clamped_scale < 1.0 else cv2.INTER_CUBIC
    scaled_rgb = cv2.resize(source_rgb, (new_w, new_h), interpolation=interp)
    scaled_mask = (
        cv2.resize(
            source_mask.astype(np.uint8) * 255,
            (new_w, new_h),
            interpolation=cv2.INTER_NEAREST,
        )
        > 127
    )
    return scaled_rgb, scaled_mask


def prepare_composite_input(
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    source_mask: np.ndarray,
    transform: PlacementTransform,
    *,
    source_name: str = "",
    target_name: str = "",
) -> PreparedCompositeInput:
    """Align source & mask into target coordinates and enforce Module 2 invariants.

    Produces aligned ``(H, W, 3)`` ``float64`` arrays in ``[0.0, 255.0]``,
    a 1-pixel outer-border-safe boolean mask, exact mask diagnostics, and the
    naive copy-paste baseline composite.
    """
    tgt_u8 = np.asarray(target_rgb, dtype=np.uint8)
    tgt_h, tgt_w = tgt_u8.shape[:2]

    src_u8 = np.asarray(source_rgb, dtype=np.uint8)
    mask_src = np.asarray(source_mask, dtype=bool)
    if mask_src.shape != src_u8.shape[:2]:
        mask_src = (
            cv2.resize(
                mask_src.astype(np.uint8) * 255,
                (src_u8.shape[1], src_u8.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 127
        )

    scaled_src, scaled_mask = _scale_source_and_mask(src_u8, mask_src, transform.scale)
    s_h, s_w = scaled_src.shape[:2]

    # Pad scaled source by 1 pixel with edge replication so discrete source gradients
    # (g_p - g_q) remain well-defined on dOmega even when the mask touches the source frame.
    padded_src = cv2.copyMakeBorder(scaled_src, 1, 1, 1, 1, borderType=cv2.BORDER_REPLICATE)
    pad_ox = int(transform.offset_x) - 1
    pad_oy = int(transform.offset_y) - 1
    p_h, p_w = padded_src.shape[:2]

    source_aligned_u8 = tgt_u8.copy()
    mask_placed = np.zeros((tgt_h, tgt_w), dtype=bool)

    # Paste padded source footprint into source_aligned_u8
    dst_x0 = max(0, pad_ox)
    dst_y0 = max(0, pad_oy)
    dst_x1 = min(tgt_w, pad_ox + p_w)
    dst_y1 = min(tgt_h, pad_oy + p_h)
    if dst_x1 > dst_x0 and dst_y1 > dst_y0:
        src_x0 = dst_x0 - pad_ox
        src_y0 = dst_y0 - pad_oy
        source_aligned_u8[dst_y0:dst_y1, dst_x0:dst_x1] = padded_src[
            src_y0 : src_y0 + (dst_y1 - dst_y0),
            src_x0 : src_x0 + (dst_x1 - dst_x0),
        ]

    # Paste exact scaled mask into mask_placed
    ox = int(transform.offset_x)
    oy = int(transform.offset_y)
    mx0 = max(0, ox)
    my0 = max(0, oy)
    mx1 = min(tgt_w, ox + s_w)
    my1 = min(tgt_h, oy + s_h)
    if mx1 > mx0 and my1 > my0:
        sx0 = mx0 - ox
        sy0 = my0 - oy
        mask_placed[my0:my1, mx0:mx1] = scaled_mask[
            sy0 : sy0 + (my1 - my0),
            sx0 : sx0 + (mx1 - mx0),
        ]

    mask_safe, trimmed = enforce_dirichlet_border_clearance(mask_placed)
    diagnostics: MaskDiagnostics = compute_mask_diagnostics(
        mask_safe,
        border_pixels_trimmed=trimmed,
    )

    naive_u8 = tgt_u8.copy()
    if np.any(mask_safe):
        naive_u8[mask_safe] = source_aligned_u8[mask_safe]

    return PreparedCompositeInput(
        source_aligned=source_aligned_u8.astype(np.float64),
        target_rgb=tgt_u8.astype(np.float64),
        mask_bool=mask_safe,
        naive_composite_uint8=naive_u8,
        transform=PlacementTransform(
            offset_x=ox,
            offset_y=oy,
            scale=float(np.clip(transform.scale, 0.1, 4.0)),
        ),
        diagnostics=diagnostics,
        source_name=source_name,
        target_name=target_name,
    )


def render_mask_overlay(
    source_rgb: np.ndarray,
    mask_bool: np.ndarray,
    *,
    tint_rgb: tuple[int, int, int] = (56, 189, 248),
    alpha: float = 0.42,
) -> np.ndarray:
    """Render a translucent mask tint and crisp bright contour onto ``source_rgb``."""
    out = np.asarray(source_rgb, dtype=np.float32).copy()
    mask = np.asarray(mask_bool, dtype=bool)
    if not np.any(mask):
        return out.astype(np.uint8)

    tint = np.asarray(tint_rgb, dtype=np.float32)
    out[mask] = (1.0 - alpha) * out[mask] + alpha * tint

    boundary = compute_boundary_mask(mask)
    out[boundary] = np.array([224, 242, 254], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def render_boundary_inspection(
    target_rgb: np.ndarray,
    mask_bool: np.ndarray,
) -> np.ndarray:
    """Highlight interior region Omega (cyan) and Dirichlet boundary ring dOmega (amber)."""
    out = np.asarray(target_rgb, dtype=np.float32).copy()
    mask = np.asarray(mask_bool, dtype=bool)
    if not np.any(mask):
        return out.astype(np.uint8)

    # Subtle darkening outside Omega to spotlight the region of interest
    outside = ~mask
    out[outside] *= 0.78

    # Interior Omega tint (cyan)
    out[mask] = 0.65 * out[mask] + 0.35 * np.array([56, 189, 248], dtype=np.float32)

    # Exterior Dirichlet boundary ring dOmega (bright amber, dilated slightly for visibility)
    boundary = compute_boundary_mask(mask)
    boundary_vis = cv2.dilate(boundary.astype(np.uint8) * 255, np.ones((2, 2), np.uint8)) > 0
    out[boundary_vis] = np.array([251, 191, 36], dtype=np.float32)

    return np.clip(out, 0, 255).astype(np.uint8)


def render_cutout_rgba(
    source_rgb: np.ndarray,
    mask_bool: np.ndarray,
    *,
    crop_tight: bool = True,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return an RGBA cutout of the masked source object and its (x0, y0, w, h) box."""
    src = np.asarray(source_rgb, dtype=np.uint8)
    mask = np.asarray(mask_bool, dtype=bool)
    h, w = src.shape[:2]

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = src
    rgba[:, :, 3] = np.where(mask, 255, 0).astype(np.uint8)

    if not np.any(mask):
        return np.zeros((1, 1, 4), dtype=np.uint8), (0, 0, 0, 0)

    if not crop_tight:
        return rgba, (0, 0, w, h)

    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return rgba[y0:y1, x0:x1].copy(), (x0, y0, x1 - x0, y1 - y0)


def mask_to_canvas_rgba_data_uri(
    mask_bool: np.ndarray,
    *,
    color_rgba: tuple[int, int, int, int] = (56, 189, 248, 255),
) -> str:
    """Convert a boolean mask to a transparent-background PNG data URI for CCv2 hydration."""
    mask = np.asarray(mask_bool, dtype=bool)
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if np.any(mask):
        rgba[mask] = np.asarray(color_rgba, dtype=np.uint8)
    return array_to_data_uri(rgba, fmt="PNG")
