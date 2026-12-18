"""Page 1: Mask & Compose Studio (Module 1 — Image Input, Masking & Positioning)."""

from __future__ import annotations

import numpy as np
import streamlit as st

from poisson_studio.contracts import PlacementTransform, SegmentationPrompt
from poisson_studio.input_masking import (
    GrabCutSegmenter,
    SAMSegmenter,
    SklearnClusterSegmenter,
    array_to_data_uri,
    compute_default_center_transform,
    decode_mask_data_uri,
    encode_png_bytes,
    export_mask_png,
    get_segmenter,
    import_binary_mask,
    list_demo_pairs,
    mask_to_canvas_rgba_data_uri,
    refine_mask,
    render_boundary_inspection,
    render_cutout_rgba,
)
from poisson_studio.poisson_model import estimate_system_specs
from poisson_studio.ui.components import (
    render_compare_slider,
    render_mask_canvas,
    render_placement_canvas,
)
from poisson_studio.ui.state import (
    apply_demo_pair,
    get_prepared_composite,
    push_mask_update,
    read_component_trigger,
    set_transform,
    set_uploaded_source,
    set_uploaded_target,
    undo_mask_update,
)

# ---------------------------------------------------------------------------
# Callbacks (run BEFORE script body so widget state stays conflict-free)
# ---------------------------------------------------------------------------


def _on_mask_canvas_applied() -> None:
    payload = read_component_trigger("source_mask_canvas", "mask_applied")
    if not isinstance(payload, dict):
        return
    seq = int(payload.get("seq", -1))
    if seq == st.session_state.get("last_mask_seq", -1):
        return
    st.session_state.last_mask_seq = seq
    data_url = payload.get("dataUrl", "")
    src = st.session_state.source_asset
    decoded = decode_mask_data_uri(data_url, (src.height, src.width))
    push_mask_update(decoded, bump_canvas_rev=False)


def _on_mask_canvas_segment_box() -> None:
    payload = read_component_trigger("source_mask_canvas", "segment_box")
    if not isinstance(payload, dict):
        return
    seq = int(payload.get("seq", -1))
    if seq == st.session_state.get("last_box_seq", -1):
        return
    st.session_state.last_box_seq = seq
    bbox = payload.get("bbox")
    if not bbox or len(bbox) != 4:
        return

    src = st.session_state.source_asset
    backend_id = st.session_state.get("active_seg_backend", "grabcut")
    seg = get_segmenter(backend_id)
    if not seg.is_available:
        seg = GrabCutSegmenter()

    result = seg.segment(
        src.rgb_uint8,
        SegmentationPrompt(
            bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
            iterations=5,
            fill_holes=True,
            keep_largest_component=True,
        ),
    )
    push_mask_update(result.mask_bool, bump_canvas_rev=True)
    st.session_state.last_seg_note = (
        f"{result.backend_name} finished in {result.elapsed_ms:.0f} ms · {result.notes}"
    )


def _on_placement_canvas_drag() -> None:
    payload = read_component_trigger("target_placement_canvas", "position")
    if not isinstance(payload, dict):
        return
    seq = int(payload.get("seq", -1))
    if seq == st.session_state.get("last_pos_seq", -1):
        return
    st.session_state.last_pos_seq = seq
    new_t = PlacementTransform(
        offset_x=int(payload.get("offset_x", 0)),
        offset_y=int(payload.get("offset_y", 0)),
        scale=float(st.session_state.transform.scale),
    )
    set_transform(new_t, bump_placement_rev=False)


def _on_numeric_transform_change() -> None:
    new_t = PlacementTransform(
        offset_x=int(st.session_state.offset_x_input),
        offset_y=int(st.session_state.offset_y_input),
        scale=float(st.session_state.scale_input),
    )
    set_transform(new_t, bump_placement_rev=True)


def _on_center_target() -> None:
    tgt = st.session_state.target_asset
    centered = compute_default_center_transform(
        st.session_state.source_mask,
        (tgt.height, tgt.width),
        scale=float(st.session_state.transform.scale),
    )
    set_transform(centered, bump_placement_rev=True)


def _on_reset_scale() -> None:
    tgt = st.session_state.target_asset
    reset_t = compute_default_center_transform(
        st.session_state.source_mask,
        (tgt.height, tgt.width),
        scale=1.0,
    )
    set_transform(reset_t, bump_placement_rev=True)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
with st.container(horizontal=True, vertical_alignment="center"):
    st.header("Mask & compose studio", icon=":material/brush:")
    st.badge("Module 1 · Live", icon=":material/check_circle:", color="green")

st.caption(
    "Load source and target imagery, paint or AI/ML-extract the selection region Ω, "
    "position the cutout on the target canvas, and inspect the Dirichlet handoff contract."
)

# ---------------------------------------------------------------------------
# Asset Input & Resolution Controls
# ---------------------------------------------------------------------------
demo_catalog = list_demo_pairs()
demo_ids = [item["id"] for item in demo_catalog]
demo_titles = {item["id"]: item["title"] for item in demo_catalog}

with st.container(border=True):
    top_left, top_mid, top_right = st.columns([1.4, 0.85, 1.35], gap="medium")

    with top_left:
        st.caption("Built-in demo presets")
        current_demo = st.session_state.active_demo_id
        default_idx = demo_ids.index(current_demo) if current_demo in demo_ids else 0
        c_sel, c_btn = st.columns([2.2, 1.0], gap="small")
        with c_sel:
            chosen_demo = st.selectbox(
                "Demo image pair",
                options=demo_ids,
                index=default_idx,
                format_func=lambda pid: demo_titles[pid],
                label_visibility="collapsed",
                key="demo_preset_select",
            )
        with c_btn:
            if st.button("Load preset", icon=":material/photo_library:", width="stretch"):
                apply_demo_pair(chosen_demo, max_edge=st.session_state.max_working_edge)
                st.toast(f"Loaded preset: {demo_titles[chosen_demo]}", icon=":material/check_circle:")
                st.rerun()

    with top_mid:
        st.caption("Working resolution (max edge)")
        res_options = {
            "512 px": 512,
            "768 px": 768,
            "1024 px": 1024,
            "Native": None,
        }
        cur_edge = st.session_state.max_working_edge
        cur_res_label = next((k for k, v in res_options.items() if v == cur_edge), "768 px")
        selected_res = st.segmented_control(
            "Working resolution",
            options=list(res_options.keys()),
            default=cur_res_label,
            label_visibility="collapsed",
            key="working_res_control",
        )
        if selected_res is not None and res_options[selected_res] != cur_edge:
            st.session_state.max_working_edge = res_options[selected_res]
            if st.session_state.active_demo_id in demo_ids:
                apply_demo_pair(st.session_state.active_demo_id, max_edge=res_options[selected_res])
            else:
                if st.session_state.get("source_raw_bytes") is not None:
                    set_uploaded_source(
                        st.session_state.source_raw_bytes,
                        st.session_state.get("source_raw_name", "source.png"),
                    )
                if st.session_state.get("target_raw_bytes") is not None:
                    set_uploaded_target(
                        st.session_state.target_raw_bytes,
                        st.session_state.get("target_raw_name", "target.png"),
                    )
            st.rerun()

    with top_right:
        st.caption("Upload custom source & target images")
        u_src, u_tgt = st.columns(2, gap="small")
        with u_src:
            src_file = st.file_uploader(
                "Source image",
                type=["png", "jpg", "jpeg", "webp"],
                label_visibility="collapsed",
                key="upload_source_file",
            )
            if src_file is not None:
                set_uploaded_source(src_file.getvalue(), src_file.name)
        with u_tgt:
            tgt_file = st.file_uploader(
                "Target image",
                type=["png", "jpg", "jpeg", "webp"],
                label_visibility="collapsed",
                key="upload_target_file",
            )
            if tgt_file is not None:
                set_uploaded_target(tgt_file.getvalue(), tgt_file.name)

prepared = get_prepared_composite()
src_asset = st.session_state.source_asset
tgt_asset = st.session_state.target_asset
src_mask: np.ndarray = st.session_state.source_mask
transform: PlacementTransform = st.session_state.transform

# ---------------------------------------------------------------------------
# Dual-Canvas Interactive Workspace
# ---------------------------------------------------------------------------
col_src, col_tgt = st.columns([1, 1], gap="medium")

with col_src:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("1. Source object selection", icon=":material/draw:")
            src_px = int(np.count_nonzero(src_mask))
            st.badge(
                f"{src_asset.width}×{src_asset.height} · {src_px:,} px selected",
                color="blue" if src_px > 0 else "gray",
            )

        mask_uri = mask_to_canvas_rgba_data_uri(src_mask)
        render_mask_canvas(
            source_data_uri=st.session_state.source_data_uri,
            mask_data_uri=mask_uri,
            width=src_asset.width,
            height=src_asset.height,
            source_key=st.session_state.source_key,
            mask_revision=st.session_state.mask_revision,
            key="source_mask_canvas",
            on_mask_applied_change=_on_mask_canvas_applied,
            on_segment_box_change=_on_mask_canvas_segment_box,
        )

        tab_refine, tab_ai, tab_io = st.tabs(
            [
                ":material/cleaning_services: Mask refinement",
                ":material/auto_fix_high: Auto-select & AI",
                ":material/upload: Import / export mask",
            ]
        )

        with tab_refine:
            r_col1, r_col2 = st.columns([1.2, 2.2], vertical_alignment="center")
            with r_col1:
                morph_radius = st.slider(
                    "Kernel radius (px)",
                    min_value=1,
                    max_value=15,
                    value=3,
                    key="morph_radius_slider",
                )
            with r_col2:
                st.caption(
                    "Smooth ragged brush edges, fill interior holes, or isolate a single region."
                )

            b1, b2, b3, b4 = st.columns(4, gap="small")
            if b1.button("Dilate", width="stretch"):
                push_mask_update(refine_mask(src_mask, "dilate", radius=morph_radius))
                st.rerun()
            if b2.button("Erode", width="stretch"):
                push_mask_update(refine_mask(src_mask, "erode", radius=morph_radius))
                st.rerun()
            if b3.button("Close gaps", width="stretch"):
                push_mask_update(refine_mask(src_mask, "close_gaps", radius=morph_radius))
                st.rerun()
            if b4.button("Fill holes", width="stretch"):
                push_mask_update(refine_mask(src_mask, "fill_holes"))
                st.rerun()

            b5, b6, b7, b8 = st.columns(4, gap="small")
            if b5.button("Keep largest", width="stretch"):
                push_mask_update(refine_mask(src_mask, "keep_largest"))
                st.rerun()
            if b6.button("Invert", icon=":material/invert_colors:", width="stretch"):
                push_mask_update(refine_mask(src_mask, "invert"))
                st.rerun()
            if b7.button(
                "Undo op",
                icon=":material/undo:",
                width="stretch",
                disabled=len(st.session_state.get("mask_undo_history", [])) == 0,
            ):
                undo_mask_update()
                st.rerun()
            if b8.button("Reset mask", icon=":material/refresh:", width="stretch"):
                push_mask_update(st.session_state.starter_mask.copy())
                st.rerun()

        with tab_ai:
            backend_options = {
                "grabcut": "GrabCut (OpenCV)",
                "sklearn_ml": "GMM ML (Scikit-learn)",
                "sam": "SAM (Transformers)",
            }
            cur_backend = st.session_state.get("active_seg_backend", "grabcut")
            chosen_backend = st.segmented_control(
                "Segmentation backend",
                options=list(backend_options.keys()),
                default=cur_backend if cur_backend in backend_options else "grabcut",
                format_func=lambda k: backend_options[k],
                key="seg_backend_select",
            )
            if chosen_backend is not None:
                st.session_state.active_seg_backend = chosen_backend
            active_backend_id = st.session_state.active_seg_backend

            if active_backend_id in ("grabcut", "sklearn_ml"):
                seg_obj = (
                    GrabCutSegmenter()
                    if active_backend_id == "grabcut"
                    else SklearnClusterSegmenter()
                )
                st.caption(
                    f"**{seg_obj.display_name}**: Draw an **Auto-box** directly on the canvas above, "
                    "or trigger 1-click extraction below."
                )
                ai_c1, ai_c2 = st.columns(2, gap="small")
                if ai_c1.button(
                    "Refine current mask",
                    icon=":material/auto_fix_high:",
                    type="primary",
                    width="stretch",
                    disabled=not np.any(src_mask),
                ):
                    res = seg_obj.segment(
                        src_asset.rgb_uint8,
                        SegmentationPrompt(rough_mask=src_mask, iterations=5),
                    )
                    push_mask_update(res.mask_bool, bump_canvas_rev=True)
                    st.session_state.last_seg_note = (
                        f"{res.backend_name} finished in {res.elapsed_ms:.0f} ms · {res.notes}"
                    )
                    st.rerun()
                if ai_c2.button(
                    "Auto-extract centered object",
                    icon=":material/crop_free:",
                    width="stretch",
                ):
                    res = seg_obj.segment(
                        src_asset.rgb_uint8,
                        SegmentationPrompt(iterations=5),
                    )
                    push_mask_update(res.mask_bool, bump_canvas_rev=True)
                    st.session_state.last_seg_note = (
                        f"{res.backend_name} finished in {res.elapsed_ms:.0f} ms · {res.notes}"
                    )
                    st.rerun()

                if st.session_state.get("last_seg_note"):
                    st.caption(f":material/check_circle: {st.session_state.last_seg_note}")
            else:
                sam_seg = SAMSegmenter()
                if sam_seg.is_available:
                    st.badge("HuggingFace SAM ready", icon=":material/check_circle:", color="green")
                    st.caption(
                        f"Draw an **Auto-box** on the canvas above or click below to segment using `{sam_seg.checkpoint_id}`."
                    )
                    if st.button(
                        "Run SAM center-point segmentation",
                        icon=":material/auto_fix_high:",
                        type="primary",
                        width="stretch",
                    ):
                        with st.spinner("Running Segment Anything Model..."):
                            res = sam_seg.segment(src_asset.rgb_uint8, SegmentationPrompt())
                        push_mask_update(res.mask_bool, bump_canvas_rev=True)
                        st.session_state.last_seg_note = (
                            f"{res.backend_name} finished in {res.elapsed_ms:.0f} ms · {res.notes}"
                        )
                        st.rerun()
                else:
                    st.badge("Optional deep-learning add-on", icon=":material/info:", color="blue")
                    st.caption(
                        f"`SAMSegmenter` (`{sam_seg.checkpoint_id}`) is implemented and ready. "
                        "To enable deep-learning SAM weights inside `.venv`, run "
                        "`uv pip install torch transformers` (GrabCut & Scikit-learn GMM ML work offline out-of-the-box)."
                    )

        with tab_io:
            io_c1, io_c2 = st.columns([1.4, 1.0], gap="small")
            with io_c1:
                mask_upload = st.file_uploader(
                    "Import binary mask image",
                    type=["png", "jpg", "jpeg", "bmp", "webp"],
                    key="binary_mask_uploader",
                )
            with io_c2:
                mask_thresh = st.slider("Threshold", 1, 254, 127, key="mask_import_thresh")
                mask_inv = st.checkbox("Invert on import", value=False, key="mask_import_invert")

            act_c1, act_c2 = st.columns(2, gap="small")
            with act_c1:
                if st.button(
                    "Apply imported mask",
                    icon=":material/upload:",
                    width="stretch",
                    disabled=mask_upload is None,
                ):
                    parsed = import_binary_mask(
                        mask_upload.getvalue(),
                        (src_asset.height, src_asset.width),
                        threshold=mask_thresh,
                        invert=mask_inv,
                    )
                    push_mask_update(parsed, bump_canvas_rev=True)
                    st.toast("Binary mask imported.", icon=":material/check_circle:")
                    st.rerun()
            with act_c2:
                st.download_button(
                    "Export mask (.png)",
                    data=export_mask_png(src_mask),
                    file_name="selection_mask.png",
                    mime="image/png",
                    icon=":material/download:",
                    width="stretch",
                    disabled=not np.any(src_mask),
                )

with col_tgt:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("2. Target positioning", icon=":material/open_with:")
            st.badge(
                f"{tgt_asset.width}×{tgt_asset.height} · ({transform.offset_x}, {transform.offset_y}) · {transform.scale:.2f}×",
                color="violet",
            )

        has_src_mask = bool(np.any(src_mask))
        cutout_rgba, cutout_box = render_cutout_rgba(src_asset.rgb_uint8, src_mask, crop_tight=True)
        cutout_uri = array_to_data_uri(cutout_rgba, fmt="PNG") if has_src_mask else ""
        cutout_key = f"{st.session_state.source_key}:cut:{st.session_state.cutout_revision}"

        render_placement_canvas(
            target_data_uri=st.session_state.target_data_uri,
            cutout_data_uri=cutout_uri,
            target_width=tgt_asset.width,
            target_height=tgt_asset.height,
            cutout_box=cutout_box,
            has_mask=has_src_mask,
            offset_x=transform.offset_x,
            offset_y=transform.offset_y,
            scale=transform.scale,
            target_key=st.session_state.target_key,
            cutout_key=cutout_key,
            placement_revision=st.session_state.placement_revision,
            key="target_placement_canvas",
            on_position_change=_on_placement_canvas_drag,
        )

        st.caption("Fine-tune placement coordinates and scale")
        p1, p2, p3 = st.columns(3, gap="small")
        with p1:
            st.number_input(
                "Offset X (px)",
                min_value=-tgt_asset.width,
                max_value=tgt_asset.width,
                step=5,
                key="offset_x_input",
                on_change=_on_numeric_transform_change,
            )
        with p2:
            st.number_input(
                "Offset Y (px)",
                min_value=-tgt_asset.height,
                max_value=tgt_asset.height,
                step=5,
                key="offset_y_input",
                on_change=_on_numeric_transform_change,
            )
        with p3:
            st.slider(
                "Scale factor",
                min_value=0.20,
                max_value=2.00,
                step=0.02,
                key="scale_input",
                on_change=_on_numeric_transform_change,
            )

        q1, q2 = st.columns(2, gap="small")
        q1.button(
            "Center on target",
            icon=":material/crop_free:",
            width="stretch",
            on_click=_on_center_target,
        )
        q2.button(
            "Reset scale (1.0×)",
            icon=":material/refresh:",
            width="stretch",
            on_click=_on_reset_scale,
        )

# ---------------------------------------------------------------------------
# Bottom Deck: Live Naive Composite Preview & Module 1 -> Module 2 Handoff
# ---------------------------------------------------------------------------
st.space("small")
col_vis, col_handoff = st.columns([1.35, 1.0], gap="medium")

with col_vis:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Live composite inspection", icon=":material/compare:")
            inspect_mode = st.segmented_control(
                "Inspection view",
                options=["Curtain slider", "Boundary (Ω / ∂Ω)", "Side-by-side"],
                default="Curtain slider",
                label_visibility="collapsed",
                key="studio_inspect_mode",
            )

        if inspect_mode == "Boundary (Ω / ∂Ω)":
            boundary_img = render_boundary_inspection(
                tgt_asset.rgb_uint8,
                prepared.mask_bool,
            )
            st.image(
                boundary_img,
                caption="Cyan: interior unknowns Ω · Amber: 4-connected Dirichlet boundary ∂Ω",
                width="stretch",
            )
        elif inspect_mode == "Side-by-side":
            s1, s2 = st.columns(2, gap="small")
            s1.image(tgt_asset.rgb_uint8, caption="Target image", width="stretch")
            s2.image(
                prepared.naive_composite_uint8,
                caption="Naive copy-paste baseline (Module 1)",
                width="stretch",
            )
        else:
            naive_uri = array_to_data_uri(prepared.naive_composite_uint8, fmt="PNG")
            render_compare_slider(
                left_data_uri=st.session_state.target_data_uri,
                right_data_uri=naive_uri,
                left_label="Target image",
                right_label="Naive copy-paste",
                key="studio_curtain_compare",
            )
            st.caption(
                "Drag the divider left or right to inspect the hard lighting seam that "
                "Poisson gradient blending eliminates in Solver lab."
            )

with col_handoff:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Module 1 → 2 handoff", icon=":material/grid_on:")
            if prepared.diagnostics.is_valid:
                st.badge("Ready for Ax = b", icon=":material/check_circle:", color="green")
            else:
                st.badge("Incomplete", icon=":material/warning:", color="orange")

        diag = prepared.diagnostics
        est = estimate_system_specs(diag, prepared.mask_bool)

        m1, m2 = st.columns(2, gap="small")
        m1.metric("Unknowns N = |Ω|", f"{diag.interior_count:,}")
        m2.metric("Boundary |∂Ω|", f"{diag.boundary_count:,}")

        m3, m4 = st.columns(2, gap="small")
        m3.metric("Exact nnz(A)", f"{est.estimated_nnz:,}")
        m4.metric("CSR + RHS RAM", f"{est.estimated_csr_kb:,.1f} KB")

        st.markdown(
            f"- **Aligned arrays:** `{prepared.source_aligned.shape}` `{prepared.source_aligned.dtype}` in `[0.0, 255.0]`  \n"
            f"- **Dirichlet border rule:** 1 px outer clearance enforced (`{diag.border_pixels_trimmed}` px trimmed)  \n"
            f"- **Coverage / components:** `{diag.coverage_pct:.2f}%` of target · `{diag.connected_components}` region(s)"
        )

        if diag.warning_message:
            st.warning(diag.warning_message, icon=":material/warning:")

        dl_c, go_c = st.columns(2, gap="small")
        with dl_c:
            st.download_button(
                "Naive PNG",
                data=encode_png_bytes(prepared.naive_composite_uint8),
                file_name="naive_copy_paste.png",
                mime="image/png",
                icon=":material/download:",
                width="stretch",
                disabled=not diag.is_valid,
            )
        with go_c:
            if st.button(
                "Blend in solver lab",
                icon=":material/tune:",
                type="primary",
                width="stretch",
            ):
                st.switch_page("app_pages/solver_lab.py")
