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


def test_sec_edgar_xbrl_prefers_latest_tag_across_asc606_migration() -> None:
    """Verify both XBRL helpers choose the newest 10-K filing across all candidate tags."""
    from unittest.mock import MagicMock, patch

    from physquant.data.chokepoints_and_open_apis import fetch_sec_edgar_energy_fundamentals
    from physquant.data.gen5_2_cross_project_fusion import fetch_cross_sector_edgar_moat_vs_energy

    payload = {
        "facts": {
            "us-gaap": {
                "Assets": {"units": {"USD": [{"form": "10-K", "fp": "FY", "end": "2025-12-31", "filed": "2026-02-20", "val": 58e9}]}},
                "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [{"form": "10-K", "fp": "FY", "end": "2025-12-31", "filed": "2026-02-20", "val": 5.83e9}]}},
                "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": [{"form": "10-K", "fp": "FY", "end": "2017-12-31", "filed": "2018-02-28", "val": 1.35e9}]}},
                "PaymentsToAcquireProductiveAssets": {"units": {"USD": [{"form": "10-K", "fp": "FY", "end": "2025-12-31", "filed": "2026-02-20", "val": 2.10e9}]}},
                "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [{"form": "10-K", "fp": "FY", "end": "2025-12-31", "filed": "2026-02-20", "val": 129.0e9}]}},
            }
        }
    }
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload

    with patch("physquant.data.chokepoints_and_open_apis.requests.get", return_value=resp):
        r44 = fetch_sec_edgar_energy_fundamentals(cache_dir=None)
    assert r44["peers"]["VLO"]["latest_fy_end"] == "2025-12-31"
    assert r44["peers"]["VLO"]["capex_usd_bn"] == 2.1
    assert r44["peers"]["VLO"]["revenue_usd_bn"] == 129.0

    with patch("physquant.data.gen5_2_cross_project_fusion.requests.get", return_value=resp):
        r52 = fetch_cross_sector_edgar_moat_vs_energy()
    assert r52["peers"]["VLO"]["fy_end"] == "2025-12-31"
    assert r52["peers"]["VLO"]["capex_to_ocf_pct"] == round(100.0 * 2.10 / 5.83, 1)


def test_dashboard_json_key_contract_matches_live_reports() -> None:
    """Prevent silent 0.0 KPI / missing-chart key-mismatch regressions in app/desk_dashboard.py."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "app" / "desk_dashboard.py").read_text(encoding="utf-8")
    for bad in (
        'float(v) / 1000.0',
        'west_congestion_hac_regression',
        'mean_hou_minus_west_usd_mwh',
        'negative_west_hours_pct',
        "rte50.get('nuclear_availability')",
        "active_outages",
        '"rt_bess_4h_usd_kw_yr"',
        '"bess_4h_eur_kw_yr"',
        '"ccgt_500mw_de_clean_spark"',
        "'itm_share_pct'",
        '"dunkelflaute_regime"',
    ):
        assert bad not in src, f"Stale broken dashboard expression found: {bad}"
    for good in (
        'hac_net_load_regression',
        'houston_minus_west_congestion_basis',
        'nuclear_fleet_availability_pct',
        'active_events',
        'rt_bess_4h_usd_per_kw_yr',
        'bess_4h_eur_per_kw_yr',
        'de_500mw_ccgt_clean_spark',
        'in_the_money_cf_pct',
        'germany_dunkelflaute_regime',
        'dunkelflaute_premium_eur_mwh',
    ):
        assert good in src, f"Expected live JSON key missing from dashboard: {good}"
