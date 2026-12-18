"""Image I/O, EXIF orientation normalization, safe downscaling, and canvas encoding."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps

from poisson_studio.contracts import ImageAsset


def resize_rgb_preserve_aspect(rgb_uint8: np.ndarray, max_edge: int | None) -> tuple[np.ndarray, bool]:
    """Downscale an RGB image if its longest edge exceeds ``max_edge``."""
    if max_edge is None or max_edge <= 0:
        return rgb_uint8, False

    height, width = rgb_uint8.shape[:2]
    longest = max(height, width)
    if longest <= max_edge:
        return rgb_uint8, False

    scale = max_edge / float(longest)
    new_w = max(16, int(round(width * scale)))
    new_h = max(16, int(round(height * scale)))
    resized = Image.fromarray(rgb_uint8, mode="RGB").resize(
        (new_w, new_h),
        resample=Image.Resampling.LANCZOS,
    )
    return np.asarray(resized, dtype=np.uint8), True


def load_image_rgb(
    source: bytes | bytearray | BinaryIO | str | Path | Image.Image | np.ndarray,
    *,
    name: str = "uploaded_image",
    max_edge: int | None = 768,
) -> ImageAsset:
    """Load an image from bytes, file-like object, path, PIL image, or ndarray into ImageAsset."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB array, received shape {arr.shape}.")
        rgb_orig = np.clip(arr, 0, 255).astype(np.uint8)
        orig_w, orig_h = rgb_orig.shape[1], rgb_orig.shape[0]
    else:
        if isinstance(source, Image.Image):
            pil_img = source
        elif isinstance(source, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(source))
        elif isinstance(source, (str, Path)):
            pil_img = Image.open(source)
        elif hasattr(source, "read"):
            raw = source.read()
            if hasattr(source, "seek"):
                source.seek(0)
            pil_img = Image.open(io.BytesIO(raw))
        else:
            raise TypeError(f"Unsupported image source type: {type(source).__name__}")

        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode in ("RGBA", "LA", "PA"):
            bg = Image.new("RGBA", pil_img.size, (15, 17, 23, 255))
            pil_img = Image.alpha_composite(bg, pil_img.convert("RGBA")).convert("RGB")
        else:
            pil_img = pil_img.convert("RGB")

        orig_w, orig_h = pil_img.size
        rgb_orig = np.asarray(pil_img, dtype=np.uint8)

    rgb_work, was_downscaled = resize_rgb_preserve_aspect(rgb_orig, max_edge)
    work_h, work_w = rgb_work.shape[:2]

    return ImageAsset(
        name=name,
        rgb_uint8=rgb_work,
        original_size=(orig_w, orig_h),
        working_size=(work_w, work_h),
        was_downscaled=was_downscaled,
    )


def encode_png_bytes(image_array: np.ndarray) -> bytes:
    """Encode a 2D (L), 3D (RGB), or 4D (RGBA) uint8 array to PNG bytes."""
    arr = np.asarray(image_array, dtype=np.uint8)
    if arr.ndim == 2:
        mode = "L"
    elif arr.ndim == 3 and arr.shape[2] == 3:
        mode = "RGB"
    elif arr.ndim == 3 and arr.shape[2] == 4:
        mode = "RGBA"
    else:
        raise ValueError(f"Unsupported array shape for PNG encoding: {arr.shape}")

    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def encode_jpeg_bytes(rgb_uint8: np.ndarray, quality: int = 92) -> bytes:
    """Encode an RGB uint8 array to JPEG bytes."""
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb_uint8, dtype=np.uint8), mode="RGB").save(
        buf,
        format="JPEG",
        quality=quality,
    )
    return buf.getvalue()


def array_to_data_uri(image_array: np.ndarray, *, fmt: str = "PNG") -> str:
    """Serialize an RGB/RGBA/L numpy array as a base64 data URI for HTML5 canvases."""
    fmt_upper = fmt.upper()
    if fmt_upper == "JPEG":
        raw = encode_jpeg_bytes(image_array)
        mime = "image/jpeg"
    else:
        raw = encode_png_bytes(image_array)
        mime = "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def decode_mask_data_uri(
    data_uri: str,
    target_shape: tuple[int, int],
    *,
    threshold: int = 64,
) -> np.ndarray:
    """Decode a base64 PNG mask emitted from the HTML5 canvas into a (H, W) bool array."""
    if not data_uri:
        return np.zeros(target_shape, dtype=bool)

    payload = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    raw = base64.b64decode(payload)
    pil_img = Image.open(io.BytesIO(raw))

    target_h, target_w = target_shape
    if pil_img.size != (target_w, target_h):
        pil_img = pil_img.resize((target_w, target_h), resample=Image.Resampling.NEAREST)

    if "A" in pil_img.getbands():
        alpha = np.asarray(pil_img.getchannel("A"), dtype=np.uint8)
        if np.any(alpha < 255):
            return alpha >= threshold

    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    return gray >= threshold
