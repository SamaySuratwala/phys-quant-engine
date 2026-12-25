"""Integration tests verifying real PIT DuckDB lake integrity (skipped cleanly on CI)."""

from __future__ import annotations

import duckdb
import pytest

from physquant.config import Paths


@pytest.mark.skipif(not Paths().lake_db.exists(), reason="Local public DuckDB lake not built")
def test_public_lake_pit_invariants_and_negative_oil_guard() -> None:
    con = duckdb.connect(str(Paths().lake_db), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        expected = {
            "eia_ngs",
            "eia_wpsr",
            "eia_lng_exports",
            "eia_grid_daily",
            "cftc_disagg",
            "noaa_degree_days",
            "world_bank_monthly",
            "fred_series",
            "yahoo_futures_unadj",
            "noaa_teleconnections_daily",
            "noaa_enso_oni_monthly",
        }
        assert expected.issubset(tables)

        for tbl in expected:
            bad_tier = con.execute(
                f"SELECT COUNT(*) FROM {tbl} WHERE data_tier != 'public' OR NOT redistributable"
            ).fetchone()[0]
            assert bad_tier == 0, f"License leak in {tbl}!"

            lookahead = con.execute(
                f"SELECT COUNT(*) FROM {tbl} WHERE tradable_date < observation_date"
            ).fetchone()[0]
            assert lookahead == 0, f"Impossible tradable_date < observation_date in {tbl}!"

        # EIA NGS must lag at least 4 days (Thanksgiving Wed = +5d, normal Thu = +6d)
        min_ngs_lag = con.execute(
            "SELECT MIN(CAST(tradable_date AS DATE) - CAST(observation_date AS DATE)) FROM eia_ngs"
        ).fetchone()[0]
        assert min_ngs_lag >= 4

        # CFTC COT must lag at least 5 days (Wednesday-shifted holiday snapshot -> Fri 15:30 ET -> Mon close,
        # e.g. 2007-01-03 Gerald Ford mourning week & 2026-12-16; normal Tue -> Mon is 6 days)
        min_cot_lag = con.execute(
            "SELECT MIN(CAST(tradable_date AS DATE) - CAST(observation_date AS DATE)) FROM cftc_disagg"
        ).fetchone()[0]
        assert min_cot_lag >= 5

        # Negative WTI oil on 2020-04-20 must be flagged and have NaN log return (not crash)
        neg_cnt = con.execute(
            "SELECT COUNT(*) FROM yahoo_futures_unadj "
            "WHERE ticker = 'CL=F' AND negative_price_flag AND unadj_log_ret IS NULL"
        ).fetchone()[0]
        assert neg_cnt >= 1
    finally:
        con.close()
