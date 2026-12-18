"""Module 1: Image Input, Masking, Positioning, and Preparation."""

from poisson_studio.input_masking.compositor import (
    compute_default_center_transform,
    enforce_dirichlet_border_clearance,
    mask_to_canvas_rgba_data_uri,
    prepare_composite_input,
    render_boundary_inspection,
    render_cutout_rgba,
    render_mask_overlay,
)
from poisson_studio.input_masking.demo_assets import DemoPair, list_demo_pairs, load_demo_pair
from poisson_studio.input_masking.io_utils import (
    array_to_data_uri,
    decode_mask_data_uri,
    encode_jpeg_bytes,
    encode_png_bytes,
    load_image_rgb,
    resize_rgb_preserve_aspect,
)
from poisson_studio.input_masking.mask_ops import (
    compute_boundary_mask,
    compute_mask_diagnostics,
    create_ellipse_mask,
    create_polygon_mask,
    create_rectangle_mask,
    export_mask_png,
    import_binary_mask,
    refine_mask,
)
from poisson_studio.input_masking.segmentation import (
    BaseSegmenter,
    GrabCutSegmenter,
    SAMSegmenter,
    SAMSegmenterStub,
    SklearnClusterSegmenter,
    get_segmenter,
    list_segmenters,
)

__all__ = [
    "BaseSegmenter",
    "DemoPair",
    "GrabCutSegmenter",
    "SAMSegmenter",
    "SAMSegmenterStub",
    "SklearnClusterSegmenter",
    "array_to_data_uri",
    "compute_boundary_mask",
    "compute_default_center_transform",
    "compute_mask_diagnostics",
    "create_ellipse_mask",
    "create_polygon_mask",
    "create_rectangle_mask",
    "decode_mask_data_uri",
    "encode_jpeg_bytes",
    "encode_png_bytes",
    "enforce_dirichlet_border_clearance",
    "export_mask_png",
    "get_segmenter",
    "import_binary_mask",
    "list_demo_pairs",
    "list_segmenters",
    "load_demo_pair",
    "load_image_rgb",
    "mask_to_canvas_rgba_data_uri",
    "prepare_composite_input",
    "refine_mask",
    "render_boundary_inspection",
    "render_cutout_rgba",
    "render_mask_overlay",
    "resize_rgb_preserve_aspect",
]
