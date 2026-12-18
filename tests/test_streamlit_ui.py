"""Headless Streamlit AppTest verification across all 4 live studio pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_ENTRYPOINT = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_studio_page_boots_with_default_demo_and_no_exceptions() -> None:
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=30).run()
    assert not at.exception
    assert at.session_state["active_demo_id"] == "sunset_balloon"
    prepared = at.session_state["_current_prepared"]
    assert prepared.diagnostics.is_valid is True
    assert prepared.diagnostics.interior_count > 1000


def test_switch_across_all_four_live_pages_without_exceptions() -> None:
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=45).run()
    assert not at.exception

    # Page 2: Solver Lab solves live Poisson blend automatically
    at.switch_page("app_pages/solver_lab.py").run()
    assert not at.exception
    solver_res = at.session_state["cached_solver_result"]
    assert solver_res is not None
    assert solver_res.is_preview_mock is False
    assert solver_res.converged is True
    assert solver_res.blended_rgb_uint8 is not None

    # Page 3: Benchmarks runs live multi-solver comparison & sweeps
    at.switch_page("app_pages/benchmarks.py").run()
    assert not at.exception
    bench_rep = at.session_state["cached_bench_report"]
    assert bench_rep is not None
    assert bench_rep.is_preview_mock is False
    assert len(bench_rep.entries) == 4
    assert len(at.dataframe) >= 1

    # Page 4: Math & Architecture
    at.switch_page("app_pages/architecture.py").run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    at.slider(key="arch_stencil_grid_size").set_value(6).run()
    assert not at.exception


def test_studio_refinement_ml_segmentation_and_preset_switching() -> None:
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=30).run()
    assert not at.exception

    # Switch preset to Golden Medallion -> Cyan Blueprint
    at.selectbox(key="demo_preset_select").select("golden_emblem").run()
    load_btn = next(b for b in at.button if b.label == "Load preset")
    load_btn.click().run()
    assert not at.exception
    assert at.session_state["active_demo_id"] == "golden_emblem"

    # Exercise Dilate morphological button
    before_count = int(at.session_state["source_mask"].sum())
    dilate_btn = next(b for b in at.button if b.label == "Dilate")
    dilate_btn.click().run()
    assert not at.exception
    after_count = int(at.session_state["source_mask"].sum())
    assert after_count > before_count

    # Switch segmentation backend to Scikit-learn GMM ML and auto-extract
    at.segmented_control(key="seg_backend_select").select("sklearn_ml").run()
    assert not at.exception
    ml_btn = next(b for b in at.button if b.label == "Auto-extract centered object")
    ml_btn.click().run()
    assert not at.exception
    assert "Scikit-learn" in (at.session_state["last_seg_note"] or "")

    # Exercise target centering & reset scale buttons
    center_btn = next(b for b in at.button if b.label == "Center on target")
    center_btn.click().run()
    assert not at.exception

    reset_scale_btn = next(b for b in at.button if b.label == "Reset scale (1.0×)")
    reset_scale_btn.click().run()
    assert not at.exception
    assert abs(at.session_state["transform"].scale - 1.0) < 1e-6


def test_solver_lab_sor_and_mixing_gradients_live_run() -> None:
    at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=30).run()
    assert not at.exception

    at.switch_page("app_pages/solver_lab.py").run()
    assert not at.exception

    # Switch solver to SOR and run explicit blend
    from poisson_studio.contracts import GuidanceMode, SolverMethod

    at.segmented_control(key="solver_lab_guidance_ctrl").select(GuidanceMode.MIXING_GRADIENTS).run()
    at.selectbox(key="solver_lab_method_select").select(SolverMethod.SOR).run()
    assert not at.exception

    run_btn = next(b for b in at.button if "Poisson blend" in b.label)
    run_btn.click().run()
    assert not at.exception

    res = at.session_state["cached_solver_result"]
    assert res.method == SolverMethod.SOR
    assert res.is_preview_mock is False
    assert res.blended_rgb_uint8 is not None
