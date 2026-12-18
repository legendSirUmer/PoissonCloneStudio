"""Pluggable object segmentation backends: OpenCV GrabCut, Scikit-learn GMM ML, and optional SAM."""

from __future__ import annotations

import importlib.util
import time
from abc import ABC, abstractmethod
from typing import Any

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture

from poisson_studio.contracts import SegmentationPrompt, SegmentationResult
from poisson_studio.input_masking.mask_ops import refine_mask


def _has_sam_dependencies() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


class BaseSegmenter(ABC):
    """Abstract contract for automatic/AI-assisted foreground mask extraction."""

    backend_id: str
    display_name: str
    is_available: bool
    status_label: str

    @abstractmethod
    def segment(
        self,
        image_rgb: np.ndarray,
        prompt: SegmentationPrompt,
    ) -> SegmentationResult:
        """Produce a binary foreground mask from ``image_rgb`` and ``prompt``."""


class GrabCutSegmenter(BaseSegmenter):
    """Fast, zero-download graph-cut foreground extractor using OpenCV GrabCut."""

    backend_id = "grabcut"
    display_name = "GrabCut graph-cut (OpenCV)"
    is_available = True
    status_label = "Live · OpenCV"

    def segment(
        self,
        image_rgb: np.ndarray,
        prompt: SegmentationPrompt,
    ) -> SegmentationResult:
        t0 = time.perf_counter()
        rgb = np.asarray(image_rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        gc_mask = np.zeros((height, width), dtype=np.uint8)
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        iters = max(1, min(12, int(prompt.iterations)))

        mode_note = ""
        if prompt.bbox is not None:
            bx, by, bw, bh = prompt.bbox
            x = max(1, min(width - 3, int(bx)))
            y = max(1, min(height - 3, int(by)))
            w = max(2, min(width - x - 1, int(bw)))
            h = max(2, min(height - y - 1, int(bh)))
            cv2.grabCut(
                bgr,
                gc_mask,
                (x, y, w, h),
                bgd_model,
                fgd_model,
                iters,
                cv2.GC_INIT_WITH_RECT,
            )
            mode_note = f"Box prompt ({x}, {y}, {w}x{h})"
        elif prompt.rough_mask is not None and np.any(prompt.rough_mask):
            rough = np.asarray(prompt.rough_mask, dtype=bool)
            if rough.shape != (height, width):
                rough = (
                    cv2.resize(
                        rough.astype(np.uint8) * 255,
                        (width, height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 127
                )
            gc_mask[:, :] = cv2.GC_PR_BGD
            gc_mask[rough] = cv2.GC_PR_FGD
            gc_mask[0, :] = cv2.GC_BGD
            gc_mask[-1, :] = cv2.GC_BGD
            gc_mask[:, 0] = cv2.GC_BGD
            gc_mask[:, -1] = cv2.GC_BGD
            core = refine_mask(rough, "erode", radius=4)
            if np.any(core):
                gc_mask[core] = cv2.GC_FGD
            cv2.grabCut(
                bgr,
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                iters,
                cv2.GC_INIT_WITH_MASK,
            )
            mode_note = "Refined from existing selection mask"
        else:
            margin_x = max(2, int(width * 0.12))
            margin_y = max(2, int(height * 0.12))
            rect = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)
            cv2.grabCut(
                bgr,
                gc_mask,
                rect,
                bgd_model,
                fgd_model,
                iters,
                cv2.GC_INIT_WITH_RECT,
            )
            mode_note = "Auto-centered foreground box"

        fg_mask = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
        if np.any(fg_mask):
            if prompt.fill_holes:
                fg_mask = refine_mask(fg_mask, "fill_holes")
            if prompt.keep_largest_component:
                fg_mask = refine_mask(fg_mask, "keep_largest")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            mask_bool=fg_mask,
            backend_name=self.display_name,
            elapsed_ms=round(elapsed_ms, 1),
            notes=mode_note,
        )


class SklearnClusterSegmenter(BaseSegmenter):
    """Unsupervised CIE-Lab + spatial Gaussian Mixture ML segmentation via Scikit-learn."""

    backend_id = "sklearn_ml"
    display_name = "Spatial-Color GMM (Scikit-learn ML)"
    is_available = True
    status_label = "Live · Scikit-learn ML"

    def __init__(self, n_components: int = 5) -> None:
        self.n_components = max(2, min(8, int(n_components)))

    def segment(
        self,
        image_rgb: np.ndarray,
        prompt: SegmentationPrompt,
    ) -> SegmentationResult:
        t0 = time.perf_counter()
        rgb = np.asarray(image_rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]

        # Build perceptual CIE Lab + mildly weighted normalized spatial (x, y) features in float64
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float64) / 255.0
        yy, xx = np.mgrid[:height, :width]
        feat = np.stack(
            [
                lab[:, :, 0] * 1.1,
                lab[:, :, 1] * 1.4,
                lab[:, :, 2] * 1.4,
                (xx.astype(np.float64) / max(1.0, float(width))) * 0.45,
                (yy.astype(np.float64) / max(1.0, float(height))) * 0.45,
            ],
            axis=-1,
        )
        flat_feat = feat.reshape(-1, 5)

        # Subsample up to 6,000 pixels for fast EM fitting, then predict full image
        rng = np.random.default_rng(42)
        total_px = flat_feat.shape[0]
        sample_size = min(6000, total_px)
        sample_idx = rng.choice(total_px, size=sample_size, replace=False)

        try:
            gmm = GaussianMixture(
                n_components=self.n_components,
                covariance_type="diag",
                reg_covar=1e-3,
                max_iter=80,
                random_state=42,
            )
            gmm.fit(flat_feat[sample_idx])
            labels = gmm.predict(flat_feat).reshape(height, width)
        except ValueError:
            km = MiniBatchKMeans(
                n_clusters=self.n_components,
                batch_size=1024,
                n_init=3,
                random_state=42,
            )
            km.fit(flat_feat[sample_idx])
            labels = km.predict(flat_feat).reshape(height, width)

        # Define foreground region-of-interest and background outer frame
        roi = np.zeros((height, width), dtype=bool)
        if prompt.bbox is not None:
            bx, by, bw, bh = prompt.bbox
            x0 = max(0, min(width - 2, int(bx)))
            y0 = max(0, min(height - 2, int(by)))
            x1 = max(x0 + 1, min(width, x0 + int(bw)))
            y1 = max(y0 + 1, min(height, y0 + int(bh)))
            roi[y0:y1, x0:x1] = True
            mode_note = f"GMM ({self.n_components} components) inside box ({x0},{y0},{x1 - x0}x{y1 - y0})"
        elif prompt.rough_mask is not None and np.any(prompt.rough_mask):
            rough = np.asarray(prompt.rough_mask, dtype=bool)
            if rough.shape != (height, width):
                rough = (
                    cv2.resize(
                        rough.astype(np.uint8) * 255,
                        (width, height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 127
                )
            roi = rough
            mode_note = f"GMM ({self.n_components} components) guided by active mask"
        else:
            mx = max(2, int(width * 0.16))
            my = max(2, int(height * 0.16))
            roi[my : height - my, mx : width - mx] = True
            mode_note = f"GMM ({self.n_components} components) auto-centered prior"

        bg_ring = ~roi
        if not np.any(bg_ring):
            bg_ring = np.zeros((height, width), dtype=bool)
            border = max(2, min(height, width) // 16)
            bg_ring[:border, :] = True
            bg_ring[-border:, :] = True
            bg_ring[:, :border] = True
            bg_ring[:, -border:] = True

        # Select clusters strongly enriched inside ROI compared to exterior background
        fg_mask = np.zeros((height, width), dtype=bool)
        cluster_scores: list[tuple[float, int]] = []
        roi_total = max(1, int(np.count_nonzero(roi)))
        bg_total = max(1, int(np.count_nonzero(bg_ring)))

        for k in range(self.n_components):
            c_mask = labels == k
            in_frac = int(np.count_nonzero(c_mask & roi)) / float(roi_total)
            out_frac = int(np.count_nonzero(c_mask & bg_ring)) / float(bg_total)
            # Contrast ratio penalizing clusters that spill onto the background frame
            score = in_frac - 1.65 * out_frac
            cluster_scores.append((score, k))
            if score > 0.03:
                fg_mask |= c_mask & roi

        if not np.any(fg_mask):
            best_k = max(cluster_scores, key=lambda item: item[0])[1]
            fg_mask = (labels == best_k) & roi

        fg_mask = refine_mask(fg_mask, "close_gaps", radius=3)
        if prompt.fill_holes:
            fg_mask = refine_mask(fg_mask, "fill_holes")
        if prompt.keep_largest_component:
            fg_mask = refine_mask(fg_mask, "keep_largest")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            mask_bool=fg_mask,
            backend_name=self.display_name,
            elapsed_ms=round(elapsed_ms, 1),
            notes=mode_note,
        )


_SAM_CACHE: dict[str, tuple[Any, Any]] = {}


class SAMSegmenter(BaseSegmenter):
    """Optional Segment Anything Model (SAM) backend powered by HuggingFace Transformers."""

    backend_id = "sam"
    display_name = "Segment Anything Model (SAM)"

    def __init__(self, checkpoint_id: str = "facebook/sam-vit-base") -> None:
        self.checkpoint_id = checkpoint_id
        self.is_available = _has_sam_dependencies()
        self.status_label = (
            "Available · HuggingFace SAM"
            if self.is_available
            else "Optional · install torch & transformers"
        )

    def _load_model(self) -> tuple[Any, Any]:
        if self.checkpoint_id in _SAM_CACHE:
            return _SAM_CACHE[self.checkpoint_id]

        from transformers import SamModel, SamProcessor  # type: ignore[import-not-found]

        processor = SamProcessor.from_pretrained(self.checkpoint_id)
        model = SamModel.from_pretrained(self.checkpoint_id)
        model.eval()
        _SAM_CACHE[self.checkpoint_id] = (processor, model)
        return processor, model

    def segment(
        self,
        image_rgb: np.ndarray,
        prompt: SegmentationPrompt,
    ) -> SegmentationResult:
        if not self.is_available:
            raise NotImplementedError(
                "Optional SAM dependencies ('torch' and 'transformers') are not installed in this "
                "virtual environment. Install with `uv pip install torch transformers` or use the "
                "built-in GrabCut (OpenCV) and Spatial-Color GMM (Scikit-learn) segmenters."
            )

        import torch  # type: ignore[import-not-found]
        from PIL import Image

        t0 = time.perf_counter()
        rgb = np.asarray(image_rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        pil_img = Image.fromarray(rgb, mode="RGB")
        processor, model = self._load_model()

        kwargs: dict[str, Any] = {}
        if prompt.bbox is not None:
            bx, by, bw, bh = prompt.bbox
            x0 = float(max(0, bx))
            y0 = float(max(0, by))
            x1 = float(min(width - 1, bx + bw))
            y1 = float(min(height - 1, by + bh))
            kwargs["input_boxes"] = [[[x0, y0, x1, y1]]]
            note = f"SAM box prompt ({int(x0)},{int(y0)})->({int(x1)},{int(y1)})"
        elif prompt.positive_points:
            pts = [[list(pt) for pt in prompt.positive_points]]
            lbls = [[1] * len(prompt.positive_points)]
            kwargs["input_points"] = [pts[0]]
            kwargs["input_labels"] = [lbls[0]]
            note = f"SAM {len(prompt.positive_points)} point prompt(s)"
        else:
            # Default center positive point prompt
            kwargs["input_points"] = [[[float(width) * 0.5, float(height) * 0.5]]]
            kwargs["input_labels"] = [[1]]
            note = "SAM center point prompt"

        inputs = processor(pil_img, return_tensors="pt", **kwargs)
        with torch.no_grad():
            outputs = model(**inputs)

        masks = processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]  # shape (1, 3, H, W)
        scores = outputs.iou_scores.cpu().numpy()[0, 0]
        best_idx = int(np.argmax(scores))
        fg_mask = masks[0, best_idx].numpy().astype(bool)

        if np.any(fg_mask):
            if prompt.fill_holes:
                fg_mask = refine_mask(fg_mask, "fill_holes")
            if prompt.keep_largest_component:
                fg_mask = refine_mask(fg_mask, "keep_largest")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SegmentationResult(
            mask_bool=fg_mask,
            backend_name=f"{self.display_name} ({self.checkpoint_id})",
            elapsed_ms=round(elapsed_ms, 1),
            notes=f"{note} · IoU {float(scores[best_idx]):.2f}",
        )


# Backwards-compatible alias
SAMSegmenterStub = SAMSegmenter


def list_segmenters() -> list[BaseSegmenter]:
    """Return all registered segmentation backends in UI display order."""
    return [GrabCutSegmenter(), SklearnClusterSegmenter(), SAMSegmenter()]


def get_segmenter(backend_id: str) -> BaseSegmenter:
    """Look up a registered segmentation backend by id."""
    for seg in list_segmenters():
        if seg.backend_id == backend_id:
            return seg
    raise ValueError(f"Unknown segmentation backend: {backend_id!r}")
