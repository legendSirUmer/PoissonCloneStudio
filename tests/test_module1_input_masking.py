"""Comprehensive unit tests for Module 1 (Image Input, Masking & Preparation)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from poisson_studio.contracts import PlacementTransform, SegmentationPrompt
from poisson_studio.input_masking import (
    GrabCutSegmenter,
    SAMSegmenter,
    SklearnClusterSegmenter,
    compute_boundary_mask,
    compute_mask_diagnostics,
    create_ellipse_mask,
    create_polygon_mask,
    create_rectangle_mask,
    decode_mask_data_uri,
    encode_png_bytes,
    enforce_dirichlet_border_clearance,
    export_mask_png,
    import_binary_mask,
    list_demo_pairs,
    load_demo_pair,
    load_image_rgb,
    mask_to_canvas_rgba_data_uri,
    prepare_composite_input,
    refine_mask,
    render_boundary_inspection,
    render_cutout_rgba,
    render_mask_overlay,
)


def test_load_image_rgb_downscales_and_normalizes_rgba() -> None:
    rgba = Image.new("RGBA", (1200, 600), (200, 100, 50, 180))
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")

    asset = load_image_rgb(buf.getvalue(), name="wide.png", max_edge=600)
    assert asset.original_size == (1200, 600)
    assert asset.working_size == (600, 300)
    assert asset.was_downscaled is True
    assert asset.rgb_uint8.shape == (300, 600, 3)
    assert asset.rgb_uint8.dtype == np.uint8

    native = load_image_rgb(buf.getvalue(), name="wide.png", max_edge=None)
    assert native.working_size == (1200, 600)
    assert native.was_downscaled is False


def test_mask_data_uri_roundtrip() -> None:
    mask = np.zeros((80, 100), dtype=bool)
    mask[20:60, 30:70] = True
    uri = mask_to_canvas_rgba_data_uri(mask)
    decoded = decode_mask_data_uri(uri, (80, 100))
    assert np.array_equal(decoded, mask)


def test_all_three_demo_pairs_load_valid_assets() -> None:
    catalog = list_demo_pairs()
    assert len(catalog) == 3

    for entry in catalog:
        pair = load_demo_pair(entry["id"], max_edge=512)
        assert pair.source_asset.rgb_uint8.ndim == 3
        assert pair.target_asset.rgb_uint8.ndim == 3
        assert pair.starter_mask.shape == (pair.source_asset.height, pair.source_asset.width)
        assert int(np.count_nonzero(pair.starter_mask)) > 1000

        prepared = prepare_composite_input(
            pair.source_asset.rgb_uint8,
            pair.target_asset.rgb_uint8,
            pair.starter_mask,
            pair.default_transform,
            source_name=pair.source_asset.name,
            target_name=pair.target_asset.name,
        )
        assert prepared.diagnostics.is_valid is True
        assert prepared.diagnostics.interior_count > 500


def test_mask_primitives_import_and_morphological_ops() -> None:
    rect = create_rectangle_mask((64, 64), 10, 12, 30, 32)
    assert int(np.count_nonzero(rect)) == 20 * 20

    ell = create_ellipse_mask((64, 64), 32, 32, 12, 12)
    assert 400 < int(np.count_nonzero(ell)) < 500

    poly = create_polygon_mask((64, 64), [(10, 10), (50, 10), (50, 50), (10, 50)])
    assert int(np.count_nonzero(poly)) >= 40 * 40

    # Punch a hole inside rect and add a tiny disconnected speck
    broken = rect.copy()
    broken[18:22, 18:22] = False
    broken[55:57, 55:57] = True

    filled = refine_mask(broken, "fill_holes")
    assert filled[20, 20]

    largest = refine_mask(filled, "keep_largest")
    assert not largest[56, 56]
    assert largest[15, 15]

    dilated = refine_mask(rect, "dilate", radius=2)
    eroded = refine_mask(rect, "erode", radius=2)
    assert int(np.count_nonzero(dilated)) > int(np.count_nonzero(rect)) > int(np.count_nonzero(eroded))

    inverted = refine_mask(rect, "invert")
    assert np.array_equal(inverted, ~rect)

    # Export and re-import at a different size
    png_bytes = export_mask_png(rect)
    imported = import_binary_mask(png_bytes, (32, 32), threshold=127, invert=False)
    assert imported.shape == (32, 32)
    assert imported.dtype == bool
    assert np.any(imported)


def test_exact_interior_and_4_connected_boundary_counts() -> None:
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:10, 5:10] = True  # 5x5 interior square

    boundary = compute_boundary_mask(mask)
    diag = compute_mask_diagnostics(mask)
    assert diag.interior_count == 25
    assert diag.boundary_count == 20
    assert int(np.count_nonzero(boundary)) == 20
    assert diag.bbox == (5, 5, 9, 9)
    assert diag.connected_components == 1
    assert diag.is_valid is True


def test_prepare_composite_input_enforces_dirichlet_border_and_float64_contract() -> None:
    src = np.full((40, 40, 3), (220, 40, 20), dtype=np.uint8)
    tgt = np.full((60, 80, 3), (10, 30, 90), dtype=np.uint8)
    mask = np.ones((40, 40), dtype=bool)

    # Shift right onto top-left corner so mask intentionally collides with image borders
    prepared = prepare_composite_input(
        src,
        tgt,
        mask,
        PlacementTransform(offset_x=-5, offset_y=-5, scale=1.0),
    )

    assert prepared.source_aligned.shape == (60, 80, 3)
    assert prepared.target_rgb.shape == (60, 80, 3)
    assert prepared.source_aligned.dtype == np.float64
    assert prepared.target_rgb.dtype == np.float64
    assert 0.0 <= prepared.source_aligned.min() and prepared.source_aligned.max() <= 255.0
    assert prepared.mask_bool.shape == (60, 80)
    assert prepared.mask_bool.dtype == bool

    # Strict 1-pixel outer-border clearance invariant
    assert not np.any(prepared.mask_bool[0, :])
    assert not np.any(prepared.mask_bool[-1, :])
    assert not np.any(prepared.mask_bool[:, 0])
    assert not np.any(prepared.mask_bool[:, -1])
    assert prepared.diagnostics.border_pixels_trimmed > 0

    # Exact naive copy-paste pixel fidelity
    assert np.all(prepared.naive_composite_uint8[prepared.mask_bool] == np.array([220, 40, 20]))
    assert np.all(prepared.naive_composite_uint8[~prepared.mask_bool] == np.array([10, 30, 90]))

    # Dragged completely off-canvas should gracefully return empty invalid diagnostics
    off = prepare_composite_input(
        src,
        tgt,
        mask,
        PlacementTransform(offset_x=500, offset_y=500, scale=1.0),
    )
    assert off.diagnostics.is_valid is False
    assert off.diagnostics.interior_count == 0
    assert np.array_equal(off.naive_composite_uint8, tgt)


def test_visual_overlays_and_border_clearance_on_tiny_image() -> None:
    tiny = np.ones((2, 2), dtype=bool)
    cleaned, trimmed = enforce_dirichlet_border_clearance(tiny)
    assert not np.any(cleaned)
    assert trimmed == 4

    pair = load_demo_pair("golden_emblem", max_edge=256)
    overlay = render_mask_overlay(pair.source_asset.rgb_uint8, pair.starter_mask)
    assert overlay.shape == pair.source_asset.rgb_uint8.shape

    boundary_vis = render_boundary_inspection(pair.source_asset.rgb_uint8, pair.starter_mask)
    assert boundary_vis.shape == pair.source_asset.rgb_uint8.shape

    cutout, box = render_cutout_rgba(pair.source_asset.rgb_uint8, pair.starter_mask, crop_tight=True)
    assert cutout.shape[2] == 4
    assert box[2] > 0 and box[3] > 0
    assert len(encode_png_bytes(cutout)) > 100


def test_grabcut_segmenter_and_sam_stub() -> None:
    pair = load_demo_pair("sunset_balloon", max_edge=256)
    seg = GrabCutSegmenter()
    h, w = pair.source_asset.height, pair.source_asset.width

    res_box = seg.segment(
        pair.source_asset.rgb_uint8,
        SegmentationPrompt(bbox=(int(w * 0.2), int(h * 0.1), int(w * 0.6), int(h * 0.8)), iterations=3),
    )
    assert res_box.mask_bool.shape == (h, w)
    assert res_box.mask_bool.dtype == bool
    assert int(np.count_nonzero(res_box.mask_bool)) > 200
    assert res_box.elapsed_ms >= 0.0

    res_mask = seg.segment(
        pair.source_asset.rgb_uint8,
        SegmentationPrompt(rough_mask=pair.starter_mask, iterations=2),
    )
    assert int(np.count_nonzero(res_mask.mask_bool)) > 200

    # Scikit-learn Spatial-Color GMM ML segmenter
    ml_seg = SklearnClusterSegmenter(n_components=4)
    res_ml = ml_seg.segment(
        pair.source_asset.rgb_uint8,
        SegmentationPrompt(bbox=(int(w * 0.2), int(h * 0.1), int(w * 0.6), int(h * 0.8))),
    )
    assert res_ml.mask_bool.shape == (h, w)
    assert res_ml.mask_bool.dtype == bool
    assert int(np.count_nonzero(res_ml.mask_bool)) > 200

    sam = SAMSegmenter()
    if not sam.is_available:
        with pytest.raises(NotImplementedError):
            sam.segment(pair.source_asset.rgb_uint8, SegmentationPrompt())
