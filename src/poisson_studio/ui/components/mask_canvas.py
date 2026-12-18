"""Interactive HTML5 Source Mask Studio built with Streamlit Components v2.

Supports freehand brush, eraser, polygon lasso, rectangle, ellipse, and
GrabCut/SAM auto-select box prompting, with per-instance WeakMap state,
25-step undo/redo history, and flicker-free bidirectional Python sync.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

_MASK_CANVAS_HTML = """
<div class="pcs-shell" tabindex="0">
  <div class="pcs-toolbar">
    <div class="pcs-tool-group" role="group" aria-label="Mask drawing tools">
      <button type="button" class="pcs-btn active" data-tool="brush" title="Freehand brush (B)">Brush</button>
      <button type="button" class="pcs-btn" data-tool="eraser" title="Erase mask (E)">Eraser</button>
      <button type="button" class="pcs-btn" data-tool="lasso" title="Polygon lasso: click points, double-click or Enter to fill (L)">Lasso</button>
      <button type="button" class="pcs-btn" data-tool="rect" title="Filled rectangle (R)">Rect</button>
      <button type="button" class="pcs-btn" data-tool="ellipse" title="Filled ellipse (O)">Ellipse</button>
      <button type="button" class="pcs-btn pcs-btn-accent" data-tool="autobox" title="Draw bounding box to trigger auto-segmentation">Auto-box</button>
    </div>
    <div class="pcs-controls">
      <label class="pcs-slider-wrap" title="Brush & eraser radius">
        <span>Size</span>
        <input id="pcs-brush-size" type="range" min="4" max="72" value="24" />
        <code id="pcs-brush-val">24px</code>
      </label>
      <div class="pcs-tool-group">
        <button type="button" class="pcs-btn" id="pcs-undo" title="Undo (Ctrl+Z)">Undo</button>
        <button type="button" class="pcs-btn" id="pcs-redo" title="Redo (Ctrl+Y)">Redo</button>
        <button type="button" class="pcs-btn" id="pcs-invert" title="Invert mask">Invert</button>
        <button type="button" class="pcs-btn pcs-btn-danger" id="pcs-clear" title="Clear mask">Clear</button>
      </div>
    </div>
  </div>

  <div class="pcs-stage">
    <canvas id="pcs-display"></canvas>
    <div class="pcs-hint" id="pcs-hint">Drag on image to paint selection mask</div>
  </div>

  <div class="pcs-footer">
    <span class="pcs-meta" id="pcs-coords">Ready</span>
    <div class="pcs-footer-right">
      <label class="pcs-check">
        <input type="checkbox" id="pcs-autosync" checked />
        <span>Live sync</span>
      </label>
      <button type="button" class="pcs-btn pcs-btn-primary" id="pcs-apply">Apply mask</button>
    </div>
  </div>
</div>
"""

_MASK_CANVAS_CSS = """
.pcs-shell {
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

.pcs-shell:focus-visible {
  border-color: var(--st-link-color, #38bdf8);
}

.pcs-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.pcs-tool-group {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.pcs-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}

.pcs-btn {
  appearance: none;
  border: 1px solid var(--st-border-color, #2b3347);
  background: var(--st-background-color, #0f1117);
  color: var(--st-text-color, #e2e8f0);
  border-radius: 6px;
  padding: 5px 9px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
}

.pcs-btn:hover {
  border-color: var(--st-link-color, #38bdf8);
  background: #1c2433;
}

.pcs-btn.active {
  background: var(--st-primary-color, #0284c7);
  border-color: var(--st-link-color, #38bdf8);
  color: #ffffff;
}

.pcs-btn-accent {
  border-color: rgba(251, 191, 36, 0.45);
  color: #fde68a;
}

.pcs-btn-accent.active {
  background: #b45309;
  border-color: #fbbf24;
  color: #ffffff;
}

.pcs-btn-primary {
  background: var(--st-primary-color, #0284c7);
  border-color: var(--st-link-color, #38bdf8);
  color: #ffffff;
  font-weight: 600;
}

.pcs-btn-primary:hover {
  background: #0369a1;
}

.pcs-btn-danger:hover {
  border-color: #f87171;
  color: #fecaca;
}

.pcs-slider-wrap {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: #cbd5e1;
}

.pcs-slider-wrap input[type="range"] {
  width: 78px;
  accent-color: var(--st-link-color, #38bdf8);
  cursor: pointer;
}

.pcs-slider-wrap code {
  font-family: var(--st-code-font, monospace);
  font-size: 11px;
  color: #94a3b8;
  min-width: 32px;
}

.pcs-stage {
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

#pcs-display {
  display: block;
  max-width: 100%;
  max-height: 460px;
  width: auto;
  height: auto;
  cursor: crosshair;
  touch-action: none;
}

.pcs-hint {
  position: absolute;
  bottom: 8px;
  left: 8px;
  background: rgba(11, 14, 20, 0.82);
  border: 1px solid rgba(56, 189, 248, 0.25);
  border-radius: 5px;
  padding: 3px 8px;
  font-size: 11px;
  color: #cbd5e1;
  pointer-events: none;
}

.pcs-footer {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.pcs-meta {
  font-family: var(--st-code-font, monospace);
  font-size: 11.5px;
  color: #94a3b8;
}

.pcs-footer-right {
  display: flex;
  align-items: center;
  gap: 10px;
}

.pcs-check {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: #cbd5e1;
  cursor: pointer;
}

.pcs-check input {
  accent-color: var(--st-link-color, #38bdf8);
}
"""

_MASK_CANVAS_JS = """
const INSTANCES = new WeakMap();

const TOOL_HINTS = {
  brush: "Drag to paint mask interior (Omega)",
  eraser: "Drag to erase pixels from mask",
  lasso: "Click to add polygon vertices · double-click or press Enter to close",
  rect: "Drag to add a rectangular mask region",
  ellipse: "Drag to add an elliptical mask region",
  autobox: "Drag a tight box around the object to run GrabCut auto-selection",
};

export default function (component) {
  const { parentElement, data, setTriggerValue } = component;
  if (!parentElement || !data) return;

  let state = INSTANCES.get(parentElement);
  if (!state) {
    const shell = parentElement.querySelector(".pcs-shell");
    const displayCanvas = parentElement.querySelector("#pcs-display");
    const hintEl = parentElement.querySelector("#pcs-hint");
    const coordsEl = parentElement.querySelector("#pcs-coords");
    const brushInput = parentElement.querySelector("#pcs-brush-size");
    const brushVal = parentElement.querySelector("#pcs-brush-val");
    const autoSyncEl = parentElement.querySelector("#pcs-autosync");
    const undoBtn = parentElement.querySelector("#pcs-undo");
    const redoBtn = parentElement.querySelector("#pcs-redo");
    const invertBtn = parentElement.querySelector("#pcs-invert");
    const clearBtn = parentElement.querySelector("#pcs-clear");
    const applyBtn = parentElement.querySelector("#pcs-apply");
    const toolBtns = Array.from(parentElement.querySelectorAll("[data-tool]"));

    if (!displayCanvas) return;

    const maskCanvas = document.createElement("canvas");
    const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
    const displayCtx = displayCanvas.getContext("2d");

    state = {
      shell,
      displayCanvas,
      displayCtx,
      maskCanvas,
      maskCtx,
      hintEl,
      coordsEl,
      brushInput,
      brushVal,
      autoSyncEl,
      toolBtns,
      setTriggerValue,
      tool: "brush",
      brushSize: 24,
      imgW: 1,
      imgH: 1,
      sourceImg: null,
      lastSourceKey: null,
      lastMaskRevision: -1,
      drawing: false,
      startPt: null,
      lastPt: null,
      hoverPt: null,
      lassoPoints: [],
      undoStack: [],
      redoStack: [],
      seq: 0,
    };
    INSTANCES.set(parentElement, state);

    const setTool = (nextTool) => {
      state.tool = nextTool;
      state.lassoPoints = [];
      state.drawing = false;
      state.toolBtns.forEach((b) => b.classList.toggle("active", b.dataset.tool === nextTool));
      if (state.hintEl) state.hintEl.textContent = TOOL_HINTS[nextTool] || "";
      render();
    };

    const pushHistory = () => {
      try {
        const snap = state.maskCtx.getImageData(0, 0, state.imgW, state.imgH);
        state.undoStack.push(snap);
        if (state.undoStack.length > 25) state.undoStack.shift();
        state.redoStack = [];
      } catch (_err) {
        // Ignore if canvas has zero dimensions before image load
      }
    };

    const emitMask = () => {
      if (!state.imgW || !state.imgH) return;
      state.seq += 1;
      const dataUrl = state.maskCanvas.toDataURL("image/png");
      state.setTriggerValue("mask_applied", {
        dataUrl,
        seq: state.seq,
      });
    };

    const getCanvasPoint = (e) => {
      const rect = state.displayCanvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return { x: 0, y: 0 };
      const x = ((e.clientX - rect.left) * state.imgW) / rect.width;
      const y = ((e.clientY - rect.top) * state.imgH) / rect.height;
      return {
        x: Math.max(0, Math.min(state.imgW - 1, x)),
        y: Math.max(0, Math.min(state.imgH - 1, y)),
      };
    };

    const render = () => {
      const { displayCtx: ctx, imgW, imgH, sourceImg, maskCanvas: mc } = state;
      if (!ctx || !imgW || !imgH) return;
      ctx.clearRect(0, 0, imgW, imgH);

      if (sourceImg && sourceImg.complete && sourceImg.naturalWidth > 0) {
        ctx.drawImage(sourceImg, 0, 0, imgW, imgH);
      }

      // Translucent cyan mask overlay
      ctx.save();
      ctx.globalAlpha = 0.44;
      ctx.drawImage(mc, 0, 0, imgW, imgH);
      ctx.restore();

      // Active drag shape preview
      if (state.drawing && state.startPt && state.lastPt) {
        const x0 = Math.min(state.startPt.x, state.lastPt.x);
        const y0 = Math.min(state.startPt.y, state.lastPt.y);
        const w = Math.abs(state.lastPt.x - state.startPt.x);
        const h = Math.abs(state.lastPt.y - state.startPt.y);

        ctx.save();
        if (state.tool === "rect") {
          ctx.fillStyle = "rgba(56, 189, 248, 0.35)";
          ctx.strokeStyle = "#e0f2fe";
          ctx.lineWidth = 2;
          ctx.setLineDash([6, 4]);
          ctx.fillRect(x0, y0, w, h);
          ctx.strokeRect(x0, y0, w, h);
        } else if (state.tool === "ellipse") {
          ctx.fillStyle = "rgba(56, 189, 248, 0.35)";
          ctx.strokeStyle = "#e0f2fe";
          ctx.lineWidth = 2;
          ctx.setLineDash([6, 4]);
          ctx.beginPath();
          ctx.ellipse(x0 + w / 2, y0 + h / 2, Math.max(1, w / 2), Math.max(1, h / 2), 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        } else if (state.tool === "autobox") {
          ctx.fillStyle = "rgba(251, 191, 36, 0.16)";
          ctx.strokeStyle = "#fbbf24";
          ctx.lineWidth = 2.5;
          ctx.setLineDash([8, 4]);
          ctx.fillRect(x0, y0, w, h);
          ctx.strokeRect(x0, y0, w, h);
        }
        ctx.restore();
      }

      // Active polygon lasso preview
      if (state.tool === "lasso" && state.lassoPoints.length > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(state.lassoPoints[0].x, state.lassoPoints[0].y);
        for (let i = 1; i < state.lassoPoints.length; i += 1) {
          ctx.lineTo(state.lassoPoints[i].x, state.lassoPoints[i].y);
        }
        if (state.hoverPt) {
          ctx.lineTo(state.hoverPt.x, state.hoverPt.y);
        }
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.stroke();

        state.lassoPoints.forEach((pt, idx) => {
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, idx === 0 ? 5.5 : 3.5, 0, Math.PI * 2);
          ctx.fillStyle = idx === 0 ? "#fbbf24" : "#e0f2fe";
          ctx.fill();
        });
        ctx.restore();
      }

      // Live brush/eraser reticle
      if ((state.tool === "brush" || state.tool === "eraser") && state.hoverPt) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(state.hoverPt.x, state.hoverPt.y, state.brushSize / 2, 0, Math.PI * 2);
        ctx.strokeStyle = state.tool === "eraser" ? "#f87171" : "#e0f2fe";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      }
    };

    const drawBrushSegment = (p1, p2) => {
      const mctx = state.maskCtx;
      mctx.save();
      mctx.lineCap = "round";
      mctx.lineJoin = "round";
      mctx.lineWidth = state.brushSize;
      if (state.tool === "eraser") {
        mctx.globalCompositeOperation = "destination-out";
        mctx.strokeStyle = "rgba(0,0,0,1)";
        mctx.fillStyle = "rgba(0,0,0,1)";
      } else {
        mctx.globalCompositeOperation = "source-over";
        mctx.strokeStyle = "#38bdf8";
        mctx.fillStyle = "#38bdf8";
      }
      mctx.beginPath();
      mctx.moveTo(p1.x, p1.y);
      mctx.lineTo(p2.x, p2.y);
      mctx.stroke();
      mctx.beginPath();
      mctx.arc(p2.x, p2.y, state.brushSize / 2, 0, Math.PI * 2);
      mctx.fill();
      mctx.restore();
    };

    const closeLassoPolygon = () => {
      if (state.lassoPoints.length < 3) {
        state.lassoPoints = [];
        render();
        return;
      }
      pushHistory();
      const mctx = state.maskCtx;
      mctx.save();
      mctx.globalCompositeOperation = "source-over";
      mctx.fillStyle = "#38bdf8";
      mctx.beginPath();
      mctx.moveTo(state.lassoPoints[0].x, state.lassoPoints[0].y);
      for (let i = 1; i < state.lassoPoints.length; i += 1) {
        mctx.lineTo(state.lassoPoints[i].x, state.lassoPoints[i].y);
      }
      mctx.closePath();
      mctx.fill();
      mctx.restore();
      state.lassoPoints = [];
      render();
      if (state.autoSyncEl && state.autoSyncEl.checked) emitMask();
    };

    // Toolbar listeners
    state.toolBtns.forEach((btn) => {
      btn.addEventListener("click", () => setTool(btn.dataset.tool));
    });

    brushInput.addEventListener("input", () => {
      state.brushSize = Number(brushInput.value);
      brushVal.textContent = `${state.brushSize}px`;
      render();
    });

    undoBtn.addEventListener("click", () => {
      if (!state.undoStack.length) return;
      const cur = state.maskCtx.getImageData(0, 0, state.imgW, state.imgH);
      state.redoStack.push(cur);
      const prev = state.undoStack.pop();
      state.maskCtx.putImageData(prev, 0, 0);
      render();
      if (state.autoSyncEl && state.autoSyncEl.checked) emitMask();
    });

    redoBtn.addEventListener("click", () => {
      if (!state.redoStack.length) return;
      const cur = state.maskCtx.getImageData(0, 0, state.imgW, state.imgH);
      state.undoStack.push(cur);
      const next = state.redoStack.pop();
      state.maskCtx.putImageData(next, 0, 0);
      render();
      if (state.autoSyncEl && state.autoSyncEl.checked) emitMask();
    });

    invertBtn.addEventListener("click", () => {
      pushHistory();
      const imgData = state.maskCtx.getImageData(0, 0, state.imgW, state.imgH);
      const d = imgData.data;
      for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] > 64) {
          d[i + 3] = 0;
        } else {
          d[i] = 56;
          d[i + 1] = 189;
          d[i + 2] = 248;
          d[i + 3] = 255;
        }
      }
      state.maskCtx.putImageData(imgData, 0, 0);
      render();
      if (state.autoSyncEl && state.autoSyncEl.checked) emitMask();
    });

    clearBtn.addEventListener("click", () => {
      pushHistory();
      state.maskCtx.clearRect(0, 0, state.imgW, state.imgH);
      state.lassoPoints = [];
      render();
      if (state.autoSyncEl && state.autoSyncEl.checked) emitMask();
    });

    applyBtn.addEventListener("click", () => {
      if (state.tool === "lasso" && state.lassoPoints.length >= 3) {
        closeLassoPolygon();
      } else {
        emitMask();
      }
    });

    // Pointer listeners on canvas
    displayCanvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      shell.focus({ preventScroll: true });
      const pt = getCanvasPoint(e);

      if (state.tool === "lasso") {
        if (state.lassoPoints.length >= 3) {
          const first = state.lassoPoints[0];
          const dist = Math.hypot(pt.x - first.x, pt.y - first.y);
          if (dist < 12) {
            closeLassoPolygon();
            return;
          }
        }
        state.lassoPoints.push(pt);
        render();
        return;
      }

      displayCanvas.setPointerCapture(e.pointerId);
      state.drawing = true;
      state.startPt = pt;
      state.lastPt = pt;

      if (state.tool === "brush" || state.tool === "eraser") {
        pushHistory();
        drawBrushSegment(pt, pt);
      }
      render();
    });

    displayCanvas.addEventListener("pointermove", (e) => {
      const pt = getCanvasPoint(e);
      state.hoverPt = pt;
      if (coordsEl) {
        coordsEl.textContent = `x: ${Math.round(pt.x)}, y: ${Math.round(pt.y)} · ${state.imgW}×${state.imgH}px`;
      }
      if (state.drawing) {
        if (state.tool === "brush" || state.tool === "eraser") {
          drawBrushSegment(state.lastPt, pt);
        }
        state.lastPt = pt;
      }
      render();
    });

    displayCanvas.addEventListener("pointerleave", () => {
      state.hoverPt = null;
      render();
    });

    const finishPointer = (e) => {
      if (!state.drawing) return;
      const pt = getCanvasPoint(e);
      state.lastPt = pt;
      state.drawing = false;

      if (state.tool === "rect" || state.tool === "ellipse") {
        const x0 = Math.min(state.startPt.x, pt.x);
        const y0 = Math.min(state.startPt.y, pt.y);
        const w = Math.abs(pt.x - state.startPt.x);
        const h = Math.abs(pt.y - state.startPt.y);
        if (w >= 3 && h >= 3) {
          pushHistory();
          const mctx = state.maskCtx;
          mctx.save();
          mctx.globalCompositeOperation = "source-over";
          mctx.fillStyle = "#38bdf8";
          if (state.tool === "rect") {
            mctx.fillRect(x0, y0, w, h);
          } else {
            mctx.beginPath();
            mctx.ellipse(x0 + w / 2, y0 + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2);
            mctx.fill();
          }
          mctx.restore();
          render();
          if (state.autoSyncEl && state.autoSyncEl.checked) emitMask();
        }
      } else if (state.tool === "autobox") {
        const x0 = Math.round(Math.min(state.startPt.x, pt.x));
        const y0 = Math.round(Math.min(state.startPt.y, pt.y));
        const w = Math.round(Math.abs(pt.x - state.startPt.x));
        const h = Math.round(Math.abs(pt.y - state.startPt.y));
        render();
        if (w >= 8 && h >= 8) {
          state.seq += 1;
          state.setTriggerValue("segment_box", {
            bbox: [x0, y0, w, h],
            seq: state.seq,
          });
        }
      } else if (state.tool === "brush" || state.tool === "eraser") {
        render();
        if (state.autoSyncEl && state.autoSyncEl.checked) emitMask();
      }
    };

    displayCanvas.addEventListener("pointerup", finishPointer);
    displayCanvas.addEventListener("dblclick", () => {
      if (state.tool === "lasso") closeLassoPolygon();
    });

    shell.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && state.tool === "lasso") {
        e.preventDefault();
        closeLassoPolygon();
      } else if (e.key === "Escape" && state.tool === "lasso") {
        state.lassoPoints = [];
        render();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undoBtn.click();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redoBtn.click();
      }
    });

    state.render = render;
  }

  // Always refresh trigger callback reference on each Streamlit rerun
  state.setTriggerValue = setTriggerValue;

  const hydrateMask = (maskDataUri) => {
    state.maskCtx.clearRect(0, 0, state.imgW, state.imgH);
    if (!maskDataUri) {
      state.render();
      return;
    }
    const mImg = new Image();
    mImg.onload = () => {
      state.maskCtx.clearRect(0, 0, state.imgW, state.imgH);
      state.maskCtx.drawImage(mImg, 0, 0, state.imgW, state.imgH);
      state.render();
    };
    mImg.src = maskDataUri;
  };

  // Re-hydrate source image if switched or resized
  if (data.sourceKey !== state.lastSourceKey) {
    state.lastSourceKey = data.sourceKey;
    state.lastMaskRevision = data.maskRevision;
    state.imgW = Math.max(1, Number(data.width || 1));
    state.imgH = Math.max(1, Number(data.height || 1));
    state.displayCanvas.width = state.imgW;
    state.displayCanvas.height = state.imgH;
    state.maskCanvas.width = state.imgW;
    state.maskCanvas.height = state.imgH;
    state.undoStack = [];
    state.redoStack = [];
    state.lassoPoints = [];

    const img = new Image();
    img.onload = () => {
      state.sourceImg = img;
      hydrateMask(data.maskDataUri);
    };
    img.src = data.sourceDataUri;
    if (state.coordsEl) {
      state.coordsEl.textContent = `${state.imgW}×${state.imgH}px · Ready`;
    }
  } else if (data.maskRevision !== state.lastMaskRevision) {
    // Python externally modified the mask (import, GrabCut, morphological op, preset reset)
    state.lastMaskRevision = data.maskRevision;
    hydrateMask(data.maskDataUri);
  }
}
"""

_MASK_CANVAS_COMPONENT = st.components.v2.component(
    "poisson_studio_mask_canvas",
    html=_MASK_CANVAS_HTML,
    css=_MASK_CANVAS_CSS,
    js=_MASK_CANVAS_JS,
    isolate_styles=True,
)


def render_mask_canvas(
    *,
    source_data_uri: str,
    mask_data_uri: str,
    width: int,
    height: int,
    source_key: str,
    mask_revision: int,
    key: str = "source_mask_canvas",
    on_mask_applied_change: Callable[[], None] | None = None,
    on_segment_box_change: Callable[[], None] | None = None,
) -> Any:
    """Mount the interactive Source Mask Studio CCv2 canvas."""
    if on_mask_applied_change is None:
        on_mask_applied_change = lambda: None  # noqa: E731
    if on_segment_box_change is None:
        on_segment_box_change = lambda: None  # noqa: E731

    return _MASK_CANVAS_COMPONENT(
        key=key,
        data={
            "sourceDataUri": source_data_uri,
            "maskDataUri": mask_data_uri,
            "width": int(width),
            "height": int(height),
            "sourceKey": source_key,
            "maskRevision": int(mask_revision),
        },
        on_mask_applied_change=on_mask_applied_change,
        on_segment_box_change=on_segment_box_change,
    )
