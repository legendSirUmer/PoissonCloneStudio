"""Interactive HTML5 Target Placement Studio built with Streamlit Components v2.

Allows users to drag-and-drop the masked source cutout directly over the target
image, inspect the 1px Dirichlet outer-border safety zone, micro-nudge with
arrow keys, and sync (offset_x, offset_y) bidirectionally with Python controls.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

_PLACEMENT_HTML = """
<div class="pcs-place-shell" tabindex="0">
  <div class="pcs-place-bar">
    <div class="pcs-place-group">
      <button type="button" class="pcs-pbtn active" data-mode="solid">Solid cutout</button>
      <button type="button" class="pcs-pbtn" data-mode="ghost">Ghost 65%</button>
      <button type="button" class="pcs-pbtn" data-mode="outline">Bounds only</button>
    </div>
    <div class="pcs-place-group">
      <label class="pcs-pcheck">
        <input type="checkbox" id="pcs-safe-guide" checked />
        <span>Dirichlet border guide</span>
      </label>
      <button type="button" class="pcs-pbtn" id="pcs-center-btn">Center</button>
    </div>
  </div>

  <div class="pcs-place-stage">
    <canvas id="pcs-place-canvas"></canvas>
    <div class="pcs-place-hud" id="pcs-place-hud">Drag cutout to position · Arrow keys nudge 1px</div>
  </div>
</div>
"""

_PLACEMENT_CSS = """
.pcs-place-shell {
  display: flex;
  flex-direction: column;
  gap: 8px;
  background: var(--st-secondary-background-color, #171b24);
  border: 1px solid var(--st-border-color, #272e3f);
  border-radius: var(--st-base-radius, 8px);
  padding: 10px;
  color: var(--st-text-color, #f1f5f9);
  font-family: var(--st-font, Inter, system-ui, sans-serif);
  font-size: 12.5px;
  outline: none;
  user-select: none;
}

.pcs-place-shell:focus-visible {
  border-color: var(--st-link-color, #38bdf8);
}

.pcs-place-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.pcs-place-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}

.pcs-pbtn {
  appearance: none;
  border: 1px solid var(--st-border-color, #2b3347);
  background: var(--st-background-color, #0f1117);
  color: var(--st-text-color, #e2e8f0);
  border-radius: 6px;
  padding: 5px 9px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
}

.pcs-pbtn:hover {
  border-color: var(--st-link-color, #38bdf8);
  background: #1c2433;
}

.pcs-pbtn.active {
  background: var(--st-primary-color, #0284c7);
  border-color: var(--st-link-color, #38bdf8);
  color: #ffffff;
}

.pcs-pcheck {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: #cbd5e1;
  cursor: pointer;
  margin-right: 4px;
}

.pcs-pcheck input {
  accent-color: var(--st-link-color, #38bdf8);
}

.pcs-place-stage {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  background:
    radial-gradient(circle at 1px 1px, rgba(148, 163, 184, 0.14) 1px, transparent 0) 0 0 / 16px 16px,
    #0b0e14;
  border: 1px solid var(--st-border-color, #232a3a);
  border-radius: 6px;
  overflow: hidden;
  min-height: 260px;
}

#pcs-place-canvas {
  display: block;
  max-width: 100%;
  max-height: 460px;
  width: auto;
  height: auto;
  cursor: grab;
  touch-action: none;
}

#pcs-place-canvas.dragging {
  cursor: grabbing;
}

.pcs-place-hud {
  position: absolute;
  bottom: 8px;
  left: 8px;
  background: rgba(11, 14, 20, 0.84);
  border: 1px solid rgba(56, 189, 248, 0.3);
  border-radius: 5px;
  padding: 3px 8px;
  font-family: var(--st-code-font, monospace);
  font-size: 11px;
  color: #e2e8f0;
  pointer-events: none;
}
"""

_PLACEMENT_JS = """
const PLACE_INSTANCES = new WeakMap();

export default function (component) {
  const { parentElement, data, setTriggerValue } = component;
  if (!parentElement || !data) return;

  let state = PLACE_INSTANCES.get(parentElement);
  if (!state) {
    const shell = parentElement.querySelector(".pcs-place-shell");
    const canvas = parentElement.querySelector("#pcs-place-canvas");
    const hud = parentElement.querySelector("#pcs-place-hud");
    const guideEl = parentElement.querySelector("#pcs-safe-guide");
    const centerBtn = parentElement.querySelector("#pcs-center-btn");
    const modeBtns = Array.from(parentElement.querySelectorAll("[data-mode]"));
    if (!canvas) return;

    state = {
      shell,
      canvas,
      ctx: canvas.getContext("2d"),
      hud,
      guideEl,
      modeBtns,
      setTriggerValue,
      mode: "solid",
      targetW: 1,
      targetH: 1,
      offsetX: 0,
      offsetY: 0,
      scale: 1.0,
      cutoutBox: [0, 0, 0, 0], // [x0, y0, w, h] in unscaled source coordinates
      hasMask: false,
      targetImg: null,
      cutoutImg: null,
      lastTargetKey: null,
      lastCutoutKey: null,
      lastPlacementRev: -1,
      dragging: false,
      dragStartPt: null,
      dragStartOffset: null,
      seq: 0,
    };
    PLACE_INSTANCES.set(parentElement, state);

    const getPt = (e) => {
      const rect = state.canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return { x: 0, y: 0 };
      return {
        x: ((e.clientX - rect.left) * state.targetW) / rect.width,
        y: ((e.clientY - rect.top) * state.targetH) / rect.height,
      };
    };

    const render = () => {
      const { ctx, targetW, targetH, targetImg, cutoutImg, scale, offsetX, offsetY } = state;
      if (!ctx || !targetW || !targetH) return;
      ctx.clearRect(0, 0, targetW, targetH);

      if (targetImg && targetImg.complete && targetImg.naturalWidth > 0) {
        ctx.drawImage(targetImg, 0, 0, targetW, targetH);
      }

      if (state.hasMask && cutoutImg && cutoutImg.complete && cutoutImg.naturalWidth > 0) {
        const [bx, by, bw, bh] = state.cutoutBox;
        const drawX = offsetX + bx * scale;
        const drawY = offsetY + by * scale;
        const drawW = bw * scale;
        const drawH = bh * scale;

        ctx.save();
        if (state.mode === "solid") {
          ctx.globalAlpha = 1.0;
          ctx.drawImage(cutoutImg, drawX, drawY, drawW, drawH);
        } else if (state.mode === "ghost") {
          ctx.globalAlpha = 0.65;
          ctx.drawImage(cutoutImg, drawX, drawY, drawW, drawH);
        }
        ctx.restore();

        // Crisp cyan placement frame around the masked object
        ctx.save();
        ctx.strokeStyle = state.dragging ? "#fbbf24" : "#38bdf8";
        ctx.lineWidth = state.dragging ? 2.2 : 1.6;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(drawX, drawY, drawW, drawH);

        // Corner handles
        ctx.setLineDash([]);
        ctx.fillStyle = state.dragging ? "#fbbf24" : "#38bdf8";
        const corners = [
          [drawX, drawY],
          [drawX + drawW, drawY],
          [drawX, drawY + drawH],
          [drawX + drawW, drawY + drawH],
        ];
        corners.forEach(([cx, cy]) => {
          ctx.fillRect(cx - 3, cy - 3, 6, 6);
        });
        ctx.restore();
      }

      // 1-pixel Dirichlet outer border safety frame
      if (state.guideEl && state.guideEl.checked) {
        ctx.save();
        ctx.strokeStyle = "rgba(251, 191, 36, 0.55)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(2, 2, Math.max(0, targetW - 4), Math.max(0, targetH - 4));
        ctx.restore();
      }

      if (state.hud) {
        if (!state.hasMask) {
          state.hud.textContent = "Draw or import a mask on the source image first";
        } else {
          state.hud.textContent = `offset (${Math.round(offsetX)}, ${Math.round(offsetY)}) · scale ${scale.toFixed(2)}×`;
        }
      }
    };

    const emitPosition = () => {
      state.seq += 1;
      state.setTriggerValue("position", {
        offset_x: Math.round(state.offsetX),
        offset_y: Math.round(state.offsetY),
        seq: state.seq,
      });
    };

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mode = btn.dataset.mode;
        modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
        render();
      });
    });

    guideEl.addEventListener("change", render);

    centerBtn.addEventListener("click", () => {
      if (!state.hasMask) return;
      const [bx, by, bw, bh] = state.cutoutBox;
      const cx = (bx + bw / 2) * state.scale;
      const cy = (by + bh / 2) * state.scale;
      state.offsetX = Math.round(state.targetW / 2 - cx);
      state.offsetY = Math.round(state.targetH / 2 - cy);
      render();
      emitPosition();
    });

    canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || !state.hasMask) return;
      shell.focus({ preventScroll: true });
      canvas.setPointerCapture(e.pointerId);
      canvas.classList.add("dragging");
      state.dragging = true;
      state.dragStartPt = getPt(e);
      state.dragStartOffset = { x: state.offsetX, y: state.offsetY };
      render();
    });

    canvas.addEventListener("pointermove", (e) => {
      if (!state.dragging) return;
      const pt = getPt(e);
      state.offsetX = Math.round(state.dragStartOffset.x + (pt.x - state.dragStartPt.x));
      state.offsetY = Math.round(state.dragStartOffset.y + (pt.y - state.dragStartPt.y));
      render();
    });

    const endDrag = () => {
      if (!state.dragging) return;
      state.dragging = false;
      canvas.classList.remove("dragging");
      render();
      emitPosition();
    };

    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    shell.addEventListener("keydown", (e) => {
      if (!state.hasMask) return;
      const step = e.shiftKey ? 10 : 1;
      let moved = false;
      if (e.key === "ArrowLeft") { state.offsetX -= step; moved = true; }
      else if (e.key === "ArrowRight") { state.offsetX += step; moved = true; }
      else if (e.key === "ArrowUp") { state.offsetY -= step; moved = true; }
      else if (e.key === "ArrowDown") { state.offsetY += step; moved = true; }
      if (moved) {
        e.preventDefault();
        render();
        emitPosition();
      }
    });

    state.render = render;
  }

  state.setTriggerValue = setTriggerValue;
  state.scale = Number(data.scale || 1.0);
  state.hasMask = Boolean(data.hasMask);
  state.cutoutBox = Array.isArray(data.cutoutBox) ? data.cutoutBox : [0, 0, 0, 0];

  if (data.placementRevision !== state.lastPlacementRev) {
    state.lastPlacementRev = data.placementRevision;
    state.offsetX = Number(data.offsetX || 0);
    state.offsetY = Number(data.offsetY || 0);
  }

  if (data.targetKey !== state.lastTargetKey) {
    state.lastTargetKey = data.targetKey;
    state.targetW = Math.max(1, Number(data.targetWidth || 1));
    state.targetH = Math.max(1, Number(data.targetHeight || 1));
    state.canvas.width = state.targetW;
    state.canvas.height = state.targetH;

    const tImg = new Image();
    tImg.onload = () => {
      state.targetImg = tImg;
      state.render();
    };
    tImg.src = data.targetDataUri;
  }

  if (data.cutoutKey !== state.lastCutoutKey) {
    state.lastCutoutKey = data.cutoutKey;
    if (data.hasMask && data.cutoutDataUri) {
      const cImg = new Image();
      cImg.onload = () => {
        state.cutoutImg = cImg;
        state.render();
      };
      cImg.src = data.cutoutDataUri;
    } else {
      state.cutoutImg = null;
      state.render();
    }
  } else {
    state.render();
  }
}
"""

_PLACEMENT_COMPONENT = st.components.v2.component(
    "poisson_studio_placement_canvas",
    html=_PLACEMENT_HTML,
    css=_PLACEMENT_CSS,
    js=_PLACEMENT_JS,
    isolate_styles=True,
)


def render_placement_canvas(
    *,
    target_data_uri: str,
    cutout_data_uri: str,
    target_width: int,
    target_height: int,
    cutout_box: tuple[int, int, int, int],
    has_mask: bool,
    offset_x: int,
    offset_y: int,
    scale: float,
    target_key: str,
    cutout_key: str,
    placement_revision: int,
    key: str = "target_placement_canvas",
    on_position_change: Callable[[], None] | None = None,
) -> Any:
    """Mount the interactive drag-and-drop Target Placement Studio CCv2 canvas."""
    if on_position_change is None:
        on_position_change = lambda: None  # noqa: E731

    return _PLACEMENT_COMPONENT(
        key=key,
        data={
            "targetDataUri": target_data_uri,
            "cutoutDataUri": cutout_data_uri,
            "targetWidth": int(target_width),
            "targetHeight": int(target_height),
            "cutoutBox": [int(v) for v in cutout_box],
            "hasMask": bool(has_mask),
            "offsetX": int(offset_x),
            "offsetY": int(offset_y),
            "scale": float(scale),
            "targetKey": target_key,
            "cutoutKey": cutout_key,
            "placementRevision": int(placement_revision),
        },
        on_position_change=on_position_change,
    )
