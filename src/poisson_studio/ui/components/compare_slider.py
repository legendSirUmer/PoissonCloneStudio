"""Interactive Before/After Curtain Comparison Slider built with Streamlit Components v2."""

from __future__ import annotations

from typing import Any

import streamlit as st

_COMPARE_HTML = """
<div class="pcs-cmp-shell">
  <div class="pcs-cmp-stage" id="pcs-cmp-stage">
    <img id="pcs-cmp-right" class="pcs-cmp-img" alt="After view" draggable="false" />
    <div class="pcs-cmp-left-wrap" id="pcs-cmp-left-wrap">
      <img id="pcs-cmp-left" class="pcs-cmp-img" alt="Before view" draggable="false" />
    </div>
    <div class="pcs-cmp-divider" id="pcs-cmp-divider">
      <div class="pcs-cmp-knob">&#8596;</div>
    </div>
    <span class="pcs-cmp-badge pcs-cmp-badge-left" id="pcs-cmp-label-left">Before</span>
    <span class="pcs-cmp-badge pcs-cmp-badge-right" id="pcs-cmp-label-right">After</span>
  </div>
</div>
"""

_COMPARE_CSS = """
.pcs-cmp-shell {
  background: var(--st-secondary-background-color, #171b24);
  border: 1px solid var(--st-border-color, #272e3f);
  border-radius: var(--st-base-radius, 8px);
  padding: 8px;
  font-family: var(--st-font, Inter, system-ui, sans-serif);
  user-select: none;
}

.pcs-cmp-stage {
  position: relative;
  width: 100%;
  overflow: hidden;
  border-radius: 6px;
  background: #0b0e14;
  cursor: ew-resize;
  touch-action: none;
  line-height: 0;
}

.pcs-cmp-img {
  display: block;
  width: 100%;
  height: auto;
  max-height: 440px;
  object-fit: contain;
  pointer-events: none;
}

.pcs-cmp-left-wrap {
  position: absolute;
  inset: 0;
  overflow: hidden;
  clip-path: inset(0 50% 0 0);
}

.pcs-cmp-divider {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 50%;
  width: 2px;
  background: #38bdf8;
  box-shadow: 0 0 10px rgba(56, 189, 248, 0.7);
  pointer-events: none;
  transform: translateX(-1px);
}

.pcs-cmp-knob {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  width: 30px;
  height: 30px;
  border-radius: 999px;
  background: #0284c7;
  border: 2px solid #e0f2fe;
  color: #ffffff;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 13px;
  font-weight: 700;
  line-height: 1;
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.55);
}

.pcs-cmp-badge {
  position: absolute;
  top: 10px;
  background: rgba(11, 14, 20, 0.84);
  border: 1px solid rgba(148, 163, 184, 0.28);
  color: #f1f5f9;
  font-size: 11px;
  font-weight: 600;
  padding: 4px 8px;
  border-radius: 5px;
  line-height: 1.2;
  pointer-events: none;
}

.pcs-cmp-badge-left {
  left: 10px;
}

.pcs-cmp-badge-right {
  right: 10px;
  border-color: rgba(56, 189, 248, 0.45);
}
"""

_COMPARE_JS = """
const CMP_INSTANCES = new WeakMap();

export default function (component) {
  const { parentElement, data } = component;
  if (!parentElement || !data) return;

  let state = CMP_INSTANCES.get(parentElement);
  if (!state) {
    const stage = parentElement.querySelector("#pcs-cmp-stage");
    const leftImg = parentElement.querySelector("#pcs-cmp-left");
    const rightImg = parentElement.querySelector("#pcs-cmp-right");
    const leftWrap = parentElement.querySelector("#pcs-cmp-left-wrap");
    const divider = parentElement.querySelector("#pcs-cmp-divider");
    const labelLeft = parentElement.querySelector("#pcs-cmp-label-left");
    const labelRight = parentElement.querySelector("#pcs-cmp-label-right");
    if (!stage || !leftImg || !rightImg) return;

    state = {
      stage,
      leftImg,
      rightImg,
      leftWrap,
      divider,
      labelLeft,
      labelRight,
      ratio: 0.5,
      dragging: false,
    };
    CMP_INSTANCES.set(parentElement, state);

    const applyRatio = (r) => {
      state.ratio = Math.max(0.02, Math.min(0.98, r));
      const pct = state.ratio * 100;
      state.leftWrap.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
      state.divider.style.left = `${pct}%`;
    };

    const updateFromPointer = (e) => {
      const rect = state.stage.getBoundingClientRect();
      if (!rect.width) return;
      applyRatio((e.clientX - rect.left) / rect.width);
    };

    stage.addEventListener("pointerdown", (e) => {
      stage.setPointerCapture(e.pointerId);
      state.dragging = true;
      updateFromPointer(e);
    });

    stage.addEventListener("pointermove", (e) => {
      if (!state.dragging) return;
      updateFromPointer(e);
    });

    const stop = () => { state.dragging = false; };
    stage.addEventListener("pointerup", stop);
    stage.addEventListener("pointercancel", stop);

    applyRatio(0.5);
  }

  if (data.leftDataUri && state.leftImg.src !== data.leftDataUri) {
    state.leftImg.src = data.leftDataUri;
  }
  if (data.rightDataUri && state.rightImg.src !== data.rightDataUri) {
    state.rightImg.src = data.rightDataUri;
  }
  state.labelLeft.textContent = data.leftLabel || "Before";
  state.labelRight.textContent = data.rightLabel || "After";
}
"""

_COMPARE_COMPONENT = st.components.v2.component(
    "poisson_studio_compare_slider",
    html=_COMPARE_HTML,
    css=_COMPARE_CSS,
    js=_COMPARE_JS,
    isolate_styles=True,
)


def render_compare_slider(
    *,
    left_data_uri: str,
    right_data_uri: str,
    left_label: str = "Target",
    right_label: str = "Naive copy-paste",
    key: str = "compare_slider",
) -> Any:
    """Mount a smooth client-side before/after curtain comparison slider."""
    return _COMPARE_COMPONENT(
        key=key,
        data={
            "leftDataUri": left_data_uri,
            "rightDataUri": right_data_uri,
            "leftLabel": left_label,
            "rightLabel": right_label,
        },
    )
