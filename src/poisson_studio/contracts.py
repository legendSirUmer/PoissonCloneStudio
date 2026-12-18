"""Strongly-typed inter-module data contracts for Poisson Clone Studio.

Every module boundary (Modules 1 through 5) exchanges instances of the dataclasses
and enums defined here so teams can implement Modules 2–5 independently without
breaking UI wiring or Module 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from scipy import sparse as sp


class GuidanceMode(str, Enum):
    """Poisson guidance vector field formulation."""

    IMPORTING_GRADIENTS = "importing_gradients"
    MIXING_GRADIENTS = "mixing_gradients"


class SolverMethod(str, Enum):
    """Iterative linear solvers benchmarked in Poisson Clone Studio."""

    JACOBI = "jacobi"
    GAUSS_SEIDEL = "gauss_seidel"
    SOR = "sor"
    CONJUGATE_GRADIENT = "conjugate_gradient"


@dataclass(frozen=True)
class ImageAsset:
    """Loaded and normalized RGB image managed by Module 1."""

    name: str
    rgb_uint8: np.ndarray  # shape (H, W, 3), dtype uint8
    original_size: tuple[int, int]  # (width, height) before optional downscaling
    working_size: tuple[int, int]  # (width, height) after optional downscaling
    was_downscaled: bool = False

    @property
    def height(self) -> int:
        return int(self.rgb_uint8.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb_uint8.shape[1])


@dataclass(frozen=True)
class PlacementTransform:
    """Spatial placement of the masked source region onto target coordinates."""

    offset_x: int = 0
    offset_y: int = 0
    scale: float = 1.0


@dataclass(frozen=True)
class MaskDiagnostics:
    """Quantitative inspection of the prepared selection mask Omega."""

    interior_count: int  # N = |Omega| (unknowns per RGB channel)
    boundary_count: int  # |dOmega| (4-connected exterior Dirichlet boundary pixels)
    coverage_pct: float  # % of target canvas covered by Omega
    bbox: tuple[int, int, int, int] | None  # (x_min, y_min, x_max, y_max) inclusive
    connected_components: int
    border_pixels_trimmed: int
    is_valid: bool
    warning_message: str | None = None


@dataclass(frozen=True)
class PreparedCompositeInput:
    """Canonical Module 1 -> Module 2 handoff contract.

    Invariants enforced by Module 1:
    - ``source_aligned`` and ``target_rgb`` have identical shape ``(H, W, 3)``,
      dtype ``float64``, and values in ``[0.0, 255.0]``.
    - ``mask_bool`` has shape ``(H, W)``, dtype ``bool``, and strictly clears the
      outer 1-pixel image border so every pixel in Omega has 4 valid in-bounds
      Dirichlet neighbors.
    - ``naive_composite_uint8`` has shape ``(H, W, 3)``, dtype ``uint8``.
    """

    source_aligned: np.ndarray
    target_rgb: np.ndarray
    mask_bool: np.ndarray
    naive_composite_uint8: np.ndarray
    transform: PlacementTransform
    diagnostics: MaskDiagnostics
    source_name: str = ""
    target_name: str = ""


@dataclass(frozen=True)
class SystemEstimate:
    """Theoretical sparse system footprint derived from Module 1 diagnostics."""

    unknowns_n: int
    matrix_shape: tuple[int, int]
    estimated_nnz: int
    estimated_csr_kb: float
    boundary_pixels: int
    channels: int = 3


@dataclass
class PoissonSystem:
    """Module 2 -> Module 3 handoff: sparse 5-point Poisson system Ax = b."""

    matrix_a: sp.csr_matrix  # (N, N) symmetric positive-definite CSR matrix
    rhs_channels: tuple[np.ndarray, np.ndarray, np.ndarray]  # 3 x (N,) float64
    pixel_coords: np.ndarray  # (N, 2) int32 (row, col) for each unknown i in 0..N-1
    image_shape: tuple[int, int]  # (H, W)
    guidance_mode: GuidanceMode
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SolverConfig:
    """Configuration shared across all iterative solvers in Module 3."""

    method: SolverMethod = SolverMethod.CONJUGATE_GRADIENT
    max_iter: int = 2000
    tol: float = 1e-6
    omega: float = 1.75  # Used by SOR (1.0 < omega < 2.0)
    record_every: int = 1


@dataclass
class SolverResult:
    """Module 3 -> Module 4 & UI handoff: iterative solver solution and trace."""

    method: SolverMethod
    blended_rgb_uint8: np.ndarray | None
    x_channels: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    iterations_per_channel: tuple[int, int, int]
    residual_history: list[float]  # Mean or max relative residual per recorded step
    iteration_steps: list[int]
    wall_time_sec: float
    peak_memory_mb: float
    converged: bool
    final_relative_residual: float
    is_preview_mock: bool = False
    notes: str = ""


@dataclass(frozen=True)
class BenchmarkConfig:
    """Module 4 benchmark suite configuration."""

    methods: tuple[SolverMethod, ...] = (
        SolverMethod.JACOBI,
        SolverMethod.GAUSS_SEIDEL,
        SolverMethod.SOR,
        SolverMethod.CONJUGATE_GRADIENT,
    )
    tol: float = 1e-6
    max_iter: int = 3000
    sor_omega: float = 1.75
    omega_sweep_values: tuple[float, ...] = (
        1.0,
        1.25,
        1.45,
        1.6,
        1.72,
        1.8,
        1.86,
        1.92,
        1.96,
    )
    scalability_mask_sizes: tuple[int, ...] = (1000, 2500, 5000, 10000, 18000)


@dataclass(frozen=True)
class BenchmarkEntry:
    """Single solver run summary inside a BenchmarkReport."""

    method: SolverMethod
    display_name: str
    unknowns_n: int
    iterations: int
    wall_time_sec: float
    peak_memory_mb: float
    final_relative_residual: float
    converged: bool
    omega: float | None = None
    residual_steps: tuple[int, ...] = ()
    residual_values: tuple[float, ...] = ()


@dataclass
class BenchmarkReport:
    """Aggregated Module 4 comparison report across solvers, omega, and mask sizes."""

    unknowns_n: int
    tol: float
    entries: list[BenchmarkEntry]
    omega_sweep: list[dict[str, float | int]] = field(default_factory=list)
    scalability_rows: list[dict[str, float | int | str]] = field(default_factory=list)
    is_preview_mock: bool = False


@dataclass(frozen=True)
class SegmentationPrompt:
    """Prompt payload passed to a BaseSegmenter (GrabCut or Module 5 SAM)."""

    bbox: tuple[int, int, int, int] | None = None  # (x, y, width, height)
    rough_mask: np.ndarray | None = None  # optional (H, W) bool seed
    positive_points: tuple[tuple[int, int], ...] = ()
    negative_points: tuple[tuple[int, int], ...] = ()
    iterations: int = 5
    fill_holes: bool = True
    keep_largest_component: bool = True


@dataclass(frozen=True)
class SegmentationResult:
    """Output returned by a BaseSegmenter implementation."""

    mask_bool: np.ndarray
    backend_name: str
    elapsed_ms: float
    notes: str = ""
