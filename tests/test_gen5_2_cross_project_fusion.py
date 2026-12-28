"""Deterministic offline unit tests for Gen 5.2 Cross-Project Fusion & Changepoints."""

from __future__ import annotations

import numpy as np
import pandas as pd

from physquant.data.gen5_2_cross_project_fusion import (
    compute_kuramoto_panel_synchronization,
    detect_l2_changepoints_exact,
    run_fusion_epa_ev_era5_grid_matrix,
)


def test_exact_l2_changepoint_detects_step_shift() -> None:
    rng = np.random.default_rng(11)
    y = np.concatenate([rng.normal(0.0, 0.2, 60), rng.normal(3.0, 0.2, 60)])
    res = detect_l2_changepoints_exact(y, max_breaks=3, min_seg=20)
    assert res["n_breaks"] >= 1
    assert any(52 <= cp <= 68 for cp in res["changepoints"])
    assert res["segment_means"][-1] > res["segment_means"][0] + 2.0


def test_kuramoto_panel_synchronization_separates_locked_from_noise() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(160, dtype=float)
    common = np.cumsum(np.sin(2 * np.pi * t / 24.0))
    locked = pd.DataFrame({f"hub_{i}": common + rng.normal(0, 0.05, size=160) for i in range(6)})
    res = compute_kuramoto_panel_synchronization(locked, n_surrogates=20, seed=7)
    assert res["ok"] is True
    assert res["observed_mean_R"] > 0.85
    assert res["z_vs_null"] > 2.0


def test_epa_ev_era5_grid_matrix_cold_penalty_monotonic(tmp_path) -> None:
    out = run_fusion_epa_ev_era5_grid_matrix(
        era5_dir=tmp_path,
        epa_summary_path=tmp_path / "missing.json",
        gen5_0_path=tmp_path / "missing50.json",
        gen5_1_path=tmp_path / "missing51.json",
    )
    assert out["ok"] is True
    rows = out["grid_breakeven_matrix"]
    assert len(rows) >= 6
    cold_row = next(r for r in rows if "20F" in r["grid"])
    assert cold_row["cold_energy_mult"] > 1.50
    assert cold_row["bev_wtw_gco2_mi_winter"] > cold_row["bev_wtw_gco2_mi_mild"]
