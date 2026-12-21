"""Tests for the average convergence factor column on the Benchmarks page."""

from __future__ import annotations

import math
from pathlib import Path

from poisson_studio.benchmarking.convergence_rate import (
    average_convergence_factor,
    iterations_per_digit,
)


def test_factor_from_known_geometric_decay():
    # Residual halves every iteration: r_k = 0.5^k
    steps = [0, 1, 2, 3, 4]
    res = [0.5**k for k in steps]
    assert math.isclose(average_convergence_factor(steps, res), 0.5)


def test_factor_uses_first_and_last_recorded_points():
    # Recorded every 10 iterations; residual falls 1 -> 1e-6 over 100 iterations
    rho = average_convergence_factor([0, 10, 100], [1.0, 0.1, 1e-6])
    assert math.isclose(rho, 1e-6 ** (1 / 100))


def test_iterations_per_digit():
    assert math.isclose(iterations_per_digit(0.1), 1.0)
    assert math.isclose(iterations_per_digit(10 ** (-1 / 50)), 50.0)


def test_invalid_inputs_return_none():
    assert average_convergence_factor([], []) is None
    assert average_convergence_factor([0], [1.0]) is None
    assert average_convergence_factor([0, 5], [1.0, 0.0]) is None
    assert average_convergence_factor([3, 3], [1.0, 0.5]) is None
    assert iterations_per_digit(None) is None
    assert iterations_per_digit(1.0) is None


def test_benchmarks_page_shows_convergence_columns_with_expected_order():
    from streamlit.testing.v1 import AppTest

    app = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=120).run()
    at.switch_page("app_pages/benchmarks.py").run()
    assert not at.exception

    table = next(d.value for d in at.dataframe if "Convergence factor ρ" in d.value.columns)
    rho = dict(zip(table["Solver"], table["Convergence factor ρ"]))
    assert all(0.0 < v < 1.0 for v in rho.values())
    # Theory: CG and SOR shrink the residual faster per iteration than Jacobi
    jacobi = next(v for k, v in rho.items() if "Jacobi" in k)
    cg = next(v for k, v in rho.items() if "Conjugate" in k)
    assert cg < jacobi
