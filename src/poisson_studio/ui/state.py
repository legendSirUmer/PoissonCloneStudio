"""Centralized Streamlit session state management shared across all 4 studio pages."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import streamlit as st

from poisson_studio.contracts import (
    GuidanceMode,
    ImageAsset,
    PlacementTransform,
    PreparedCompositeInput,
    SolverMethod,
)
from poisson_studio.input_masking import (
    array_to_data_uri,
    compute_default_center_transform,
    load_demo_pair,
    load_image_rgb,
    prepare_composite_input,
)

DEFAULT_DEMO_ID = "sunset_balloon"
DEFAULT_MAX_EDGE = 768


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:12]


def _extract_component_field(component_state: Any, field: str) -> Any:
    """Safely read a trigger/state field from CCv2 BidiComponentResult or dict."""
    if component_state is None:
        return None
    if isinstance(component_state, dict):
        return component_state.get(field)
    return getattr(component_state, field, None)


def _bump_scene_version() -> None:
    """Increment scene version whenever images, mask, or placement change."""
    st.session_state.scene_version = int(st.session_state.get("scene_version", 0)) + 1


def apply_demo_pair(pair_id: str, max_edge: int | None = None) -> None:
    """Load one of the 3 procedural demo pairs into session state."""
    edge = st.session_state.get("max_working_edge", DEFAULT_MAX_EDGE) if max_edge is None else max_edge
    pair = load_demo_pair(pair_id, max_edge=edge)

    st.session_state.active_demo_id = pair.id
    st.session_state.source_asset = pair.source_asset
    st.session_state.target_asset = pair.target_asset
    st.session_state.source_raw_bytes = None
    st.session_state.target_raw_bytes = None
    st.session_state.source_key = f"demo:{pair.id}:src:{pair.source_asset.width}x{pair.source_asset.height}"
    st.session_state.target_key = f"demo:{pair.id}:tgt:{pair.target_asset.width}x{pair.target_asset.height}"
    st.session_state.source_data_uri = array_to_data_uri(pair.source_asset.rgb_uint8, fmt="PNG")
    st.session_state.target_data_uri = array_to_data_uri(pair.target_asset.rgb_uint8, fmt="PNG")

    st.session_state.starter_mask = pair.starter_mask.copy()
    st.session_state.source_mask = pair.starter_mask.copy()
    st.session_state.mask_undo_history = []
    st.session_state.mask_revision = int(st.session_state.get("mask_revision", 0)) + 1
    st.session_state.cutout_revision = int(st.session_state.get("cutout_revision", 0)) + 1

    st.session_state.transform = pair.default_transform
    st.session_state.offset_x_input = pair.default_transform.offset_x
    st.session_state.offset_y_input = pair.default_transform.offset_y
    st.session_state.scale_input = float(pair.default_transform.scale)
    st.session_state.placement_revision = int(st.session_state.get("placement_revision", 0)) + 1
    st.session_state.last_seg_note = None
    _bump_scene_version()


def set_uploaded_source(raw_bytes: bytes, filename: str) -> None:
    """Load a user-uploaded source image and reset the mask to an empty canvas."""
    sig = f"src:{filename}:{_hash_bytes(raw_bytes)}:{st.session_state.max_working_edge}"
    if st.session_state.get("source_upload_sig") == sig:
        return

    asset: ImageAsset = load_image_rgb(
        raw_bytes,
        name=filename,
        max_edge=st.session_state.max_working_edge,
    )
    st.session_state.source_upload_sig = sig
    st.session_state.source_raw_bytes = raw_bytes
    st.session_state.source_raw_name = filename
    st.session_state.active_demo_id = "custom"
    st.session_state.source_asset = asset
    st.session_state.source_key = f"upload:{sig}:{asset.width}x{asset.height}"
    st.session_state.source_data_uri = array_to_data_uri(asset.rgb_uint8, fmt="PNG")

    empty_mask = np.zeros((asset.height, asset.width), dtype=bool)
    st.session_state.starter_mask = empty_mask.copy()
    st.session_state.source_mask = empty_mask
    st.session_state.mask_undo_history = []
    st.session_state.mask_revision = int(st.session_state.get("mask_revision", 0)) + 1
    st.session_state.cutout_revision = int(st.session_state.get("cutout_revision", 0)) + 1

    tgt: ImageAsset = st.session_state.target_asset
    default_scale = min(1.0, (tgt.width * 0.65) / max(1, asset.width))
    t = compute_default_center_transform(empty_mask, (tgt.height, tgt.width), scale=round(default_scale, 2))
    set_transform(t, bump_placement_rev=True)
    st.session_state.last_seg_note = None
    _bump_scene_version()


def set_uploaded_target(raw_bytes: bytes, filename: str) -> None:
    """Load a user-uploaded target image and recenter the current mask."""
    sig = f"tgt:{filename}:{_hash_bytes(raw_bytes)}:{st.session_state.max_working_edge}"
    if st.session_state.get("target_upload_sig") == sig:
        return

    asset: ImageAsset = load_image_rgb(
        raw_bytes,
        name=filename,
        max_edge=st.session_state.max_working_edge,
    )
    st.session_state.target_upload_sig = sig
    st.session_state.target_raw_bytes = raw_bytes
    st.session_state.target_raw_name = filename
    st.session_state.active_demo_id = "custom"
    st.session_state.target_asset = asset
    st.session_state.target_key = f"upload:{sig}:{asset.width}x{asset.height}"
    st.session_state.target_data_uri = array_to_data_uri(asset.rgb_uint8, fmt="PNG")

    t = compute_default_center_transform(
        st.session_state.source_mask,
        (asset.height, asset.width),
        scale=st.session_state.transform.scale,
    )
    set_transform(t, bump_placement_rev=True)
    _bump_scene_version()


def set_transform(transform: PlacementTransform, *, bump_placement_rev: bool = True) -> None:
    """Update the active placement transform and keep widget shadow values aligned."""
    st.session_state.transform = transform
    st.session_state.offset_x_input = int(transform.offset_x)
    st.session_state.offset_y_input = int(transform.offset_y)
    st.session_state.scale_input = float(round(transform.scale, 2))
    if bump_placement_rev:
        st.session_state.placement_revision = int(st.session_state.get("placement_revision", 0)) + 1
    _bump_scene_version()


def push_mask_update(new_mask: np.ndarray, *, bump_canvas_rev: bool = True) -> None:
    """Replace the active source mask, saving previous state to Python undo history."""
    prev = st.session_state.get("source_mask")
    if prev is not None:
        history: list[np.ndarray] = st.session_state.setdefault("mask_undo_history", [])
        history.append(prev.copy())
        if len(history) > 15:
            history.pop(0)

    st.session_state.source_mask = np.asarray(new_mask, dtype=bool)
    st.session_state.cutout_revision = int(st.session_state.get("cutout_revision", 0)) + 1
    if bump_canvas_rev:
        st.session_state.mask_revision = int(st.session_state.get("mask_revision", 0)) + 1
    _bump_scene_version()


def undo_mask_update() -> bool:
    """Pop the previous mask from Python undo history."""
    history: list[np.ndarray] = st.session_state.get("mask_undo_history", [])
    if not history:
        return False
    st.session_state.source_mask = history.pop()
    st.session_state.mask_revision = int(st.session_state.get("mask_revision", 0)) + 1
    st.session_state.cutout_revision = int(st.session_state.get("cutout_revision", 0)) + 1
    _bump_scene_version()
    return True


def init_studio_state() -> None:
    """Initialize all shared studio session state keys on first visit."""
    if st.session_state.get("_pcs_initialized"):
        return

    st.session_state.max_working_edge = DEFAULT_MAX_EDGE
    st.session_state.scene_version = 0
    st.session_state.mask_revision = 0
    st.session_state.cutout_revision = 0
    st.session_state.placement_revision = 0
    st.session_state.last_mask_seq = -1
    st.session_state.last_box_seq = -1
    st.session_state.last_pos_seq = -1
    st.session_state.source_upload_sig = None
    st.session_state.target_upload_sig = None
    st.session_state.last_seg_note = None
    st.session_state.active_seg_backend = "grabcut"

    # Solver Lab defaults & cached live result
    st.session_state.solver_method = SolverMethod.CONJUGATE_GRADIENT
    st.session_state.guidance_mode = GuidanceMode.IMPORTING_GRADIENTS
    st.session_state.solver_omega = 1.82
    st.session_state.solver_tol_exp = -6
    st.session_state.solver_max_iter = 3500
    st.session_state.cached_solver_key = None
    st.session_state.cached_solver_result = None
    st.session_state.cached_system_meta = None

    # Benchmarks defaults & cached live report
    st.session_state.bench_methods = [
        SolverMethod.JACOBI,
        SolverMethod.GAUSS_SEIDEL,
        SolverMethod.SOR,
        SolverMethod.CONJUGATE_GRADIENT,
    ]
    st.session_state.bench_tol_exp = -6
    st.session_state.bench_max_iter = 2000
    st.session_state.bench_omega = 1.82
    st.session_state.bench_include_sweeps = True
    st.session_state.cached_bench_key = None
    st.session_state.cached_bench_report = None

    apply_demo_pair(DEFAULT_DEMO_ID, max_edge=DEFAULT_MAX_EDGE)
    st.session_state._pcs_initialized = True


def get_prepared_composite() -> PreparedCompositeInput:
    """Compute the live Module 1 -> Module 2 PreparedCompositeInput from current state."""
    source_asset: ImageAsset = st.session_state.source_asset
    target_asset: ImageAsset = st.session_state.target_asset
    mask: np.ndarray = st.session_state.source_mask
    transform: PlacementTransform = st.session_state.transform

    return prepare_composite_input(
        source_asset.rgb_uint8,
        target_asset.rgb_uint8,
        mask,
        transform,
        source_name=source_asset.name,
        target_name=target_asset.name,
    )


def read_component_trigger(component_key: str, field_name: str) -> Any:
    """Public helper for reading CCv2 triggers safely inside callbacks or script body."""
    return _extract_component_field(st.session_state.get(component_key), field_name)
