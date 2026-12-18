"""Binary mask import, geometric creation, morphological refinement, and diagnostics."""

from __future__ import annotations

import io
from typing import Literal, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from poisson_studio.contracts import MaskDiagnostics
from poisson_studio.input_masking.io_utils import encode_png_bytes

# 4-connected neighborhood kernel matching the 5-point Poisson finite-difference stencil.
_FOUR_CONNECTED_KERNEL = np.array(
    [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
    dtype=bool,
)

MaskRefinementOp = Literal[
    "dilate",
    "erode",
    "close_gaps",
    "open_noise",
    "fill_holes",
    "keep_largest",
    "invert",
]


def import_binary_mask(
    raw_bytes: bytes,
    target_shape: tuple[int, int],
    *,
    threshold: int = 127,
    invert: bool = False,
) -> np.ndarray:
    """Parse an uploaded mask image into a boolean (H, W) array matching ``target_shape``."""
    target_h, target_w = target_shape
    pil_img = Image.open(io.BytesIO(raw_bytes))
    if pil_img.size != (target_w, target_h):
        pil_img = pil_img.resize((target_w, target_h), resample=Image.Resampling.NEAREST)

    if "A" in pil_img.getbands():
        alpha = np.asarray(pil_img.getchannel("A"), dtype=np.uint8)
        if np.min(alpha) < 250 and np.max(alpha) > 5:
            mask = alpha >= threshold
            return ~mask if invert else mask

    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    mask = gray >= threshold
    return ~mask if invert else mask


def create_rectangle_mask(
    shape: tuple[int, int],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> np.ndarray:
    """Create a filled rectangular boolean mask clamped to ``shape``."""
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    lx, rx = sorted((int(x0), int(x1)))
    ty, by = sorted((int(y0), int(y1)))
    lx = max(0, min(width, lx))
    rx = max(0, min(width, rx))
    ty = max(0, min(height, ty))
    by = max(0, min(height, by))
    if rx > lx and by > ty:
        mask[ty:by, lx:rx] = True
    return mask


def create_ellipse_mask(
    shape: tuple[int, int],
    cx: float,
    cy: float,
    rx: float,
    ry: float,
) -> np.ndarray:
    """Create a filled elliptical boolean mask."""
    height, width = shape
    if rx <= 0 or ry <= 0:
        return np.zeros((height, width), dtype=bool)
    yy, xx = np.ogrid[:height, :width]
    norm_dist = ((xx - cx) / float(rx)) ** 2 + ((yy - cy) / float(ry)) ** 2
    return norm_dist <= 1.0


def create_polygon_mask(
    shape: tuple[int, int],
    points: Sequence[tuple[float, float]],
) -> np.ndarray:
    """Rasterize a closed polygon of (x, y) vertices into a boolean mask."""
    height, width = shape
    canvas = np.zeros((height, width), dtype=np.uint8)
    if len(points) < 3:
        return canvas.astype(bool)
    pts = np.round(np.asarray(points, dtype=np.float32)).astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(canvas, [pts], color=255)
    return canvas > 0


def refine_mask(
    mask_bool: np.ndarray,
    operation: MaskRefinementOp,
    *,
    radius: int = 3,
) -> np.ndarray:
    """Apply morphological cleanup or topological refinement to a boolean mask."""
    mask = np.asarray(mask_bool, dtype=bool).copy()
    r = max(1, int(radius))

    if operation == "invert":
        return ~mask
    if not np.any(mask):
        return mask

    if operation == "fill_holes":
        return ndimage.binary_fill_holes(mask)

    if operation == "keep_largest":
        labeled, num_features = ndimage.label(mask, structure=_FOUR_CONNECTED_KERNEL)
        if num_features <= 1:
            return mask
        sizes = ndimage.sum(mask, labeled, index=range(1, num_features + 1))
        largest_label = int(np.argmax(sizes)) + 1
        return labeled == largest_label

    ksize = 2 * r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    u8 = (mask.astype(np.uint8)) * 255

    if operation == "dilate":
        out = cv2.dilate(u8, kernel, iterations=1)
    elif operation == "erode":
        out = cv2.erode(u8, kernel, iterations=1)
    elif operation == "close_gaps":
        out = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, kernel)
    elif operation == "open_noise":
        out = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel)
    else:
        raise ValueError(f"Unsupported mask refinement operation: {operation!r}")

    return out > 0


def compute_boundary_mask(mask_bool: np.ndarray) -> np.ndarray:
    """Return boolean mask of 4-connected exterior boundary pixels dOmega."""
    mask = np.asarray(mask_bool, dtype=bool)
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    dilated = ndimage.binary_dilation(mask, structure=_FOUR_CONNECTED_KERNEL)
    return dilated & (~mask)


def compute_mask_diagnostics(
    mask_bool: np.ndarray,
    *,
    border_pixels_trimmed: int = 0,
) -> MaskDiagnostics:
    """Compute interior unknowns N = |Omega|, boundary |dOmega|, bbox, and warnings."""
    mask = np.asarray(mask_bool, dtype=bool)
    height, width = mask.shape
    total_pixels = max(1, height * width)
    interior_count = int(np.count_nonzero(mask))

    if interior_count == 0:
        return MaskDiagnostics(
            interior_count=0,
            boundary_count=0,
            coverage_pct=0.0,
            bbox=None,
            connected_components=0,
            border_pixels_trimmed=border_pixels_trimmed,
            is_valid=False,
            warning_message="Selection mask is empty. Draw a region on the source image or import a binary mask.",
        )

    boundary_mask = compute_boundary_mask(mask)
    boundary_count = int(np.count_nonzero(boundary_mask))

    ys, xs = np.nonzero(mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    _, components = ndimage.label(mask, structure=_FOUR_CONNECTED_KERNEL)

    coverage_pct = 100.0 * (interior_count / float(total_pixels))

    warning: str | None = None
    if interior_count > 120_000:
        warning = (
            f"Large system ({interior_count:,} unknowns). Jacobi and Gauss-Seidel will take "
            "many iterations—consider lower working resolution or Conjugate Gradient."
        )
    elif border_pixels_trimmed > 0:
        warning = (
            f"Trimmed {border_pixels_trimmed:,} pixel(s) touching the outer 1-pixel target border "
            "to guarantee valid 4-neighbor Dirichlet boundary conditions."
        )
    elif components > 1:
        warning = (
            f"Mask contains {components} disconnected regions. Use 'Keep largest' if you only "
            "want a single continuous object."
        )

    return MaskDiagnostics(
        interior_count=interior_count,
        boundary_count=boundary_count,
        coverage_pct=round(coverage_pct, 2),
        bbox=bbox,
        connected_components=int(components),
        border_pixels_trimmed=int(border_pixels_trimmed),
        is_valid=True,
        warning_message=warning,
    )


def export_mask_png(mask_bool: np.ndarray) -> bytes:
    """Serialize a boolean mask as an 8-bit grayscale PNG (0 or 255)."""
    u8 = (np.asarray(mask_bool, dtype=bool).astype(np.uint8)) * 255
    return encode_png_bytes(u8)
