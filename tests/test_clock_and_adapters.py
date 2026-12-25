"""Unit tests for PIT release-lag clocks and institutional license firewall."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from physquant.adapters.institutional import (
    assert_public_only,
    load_institutional_source,
)
from physquant.clock import (
    cftc_cot_release_utc,
    eia_ngs_release_utc,
    eia_wpsr_release_utc,
    first_tradable_date,
    world_bank_pink_sheet_release_utc,
)

ET = ZoneInfo("America/New_York")


def test_eia_ngs_standard_and_thanksgiving_shift() -> None:
    # Normal week: Fri 2025-10-10 -> Thu 2025-10-16 10:30 EDT (tradable Thu close)
    rel = eia_ngs_release_utc(date(2025, 10, 10))
    assert rel.astimezone(ET).date() == date(2025, 10, 16)
    assert rel.astimezone(ET).hour == 10
    assert rel.astimezone(ET).minute == 30
    assert first_tradable_date(rel) == date(2025, 10, 16)

    # Thanksgiving week 2025: Fri 2025-11-21 -> Thu 2025-11-27 is Thanksgiving -> Wed 2025-11-26 12:00 EST
    tg = eia_ngs_release_utc(date(2025, 11, 21))
    assert tg.astimezone(ET).date() == date(2025, 11, 26)
    assert tg.astimezone(ET).hour == 12
    assert first_tradable_date(tg) == date(2025, 11, 26)


def test_eia_wpsr_standard_and_monday_holiday_shift() -> None:
    # Normal week: Fri 2025-10-17 -> Wed 2025-10-22 10:30 EDT
    rel = eia_wpsr_release_utc(date(2025, 10, 17))
    assert rel.astimezone(ET).date() == date(2025, 10, 22)
    assert rel.astimezone(ET).hour == 10

    # Labor Day week 2025: Mon 2025-09-01 is holiday -> Thu 2025-09-04 11:00 EDT
    ld = eia_wpsr_release_utc(date(2025, 8, 29))
    assert ld.astimezone(ET).date() == date(2025, 9, 4)
    assert ld.astimezone(ET).hour == 11
    assert first_tradable_date(ld) == date(2025, 9, 4)


def test_cftc_cot_after_nymex_settlement_rolls_to_monday() -> None:
    # Tue 2025-10-14 -> Fri 2025-10-17 15:30 EDT (> 14:30 settlement) -> Mon 2025-10-20
    rel = cftc_cot_release_utc(date(2025, 10, 14))
    assert rel.astimezone(ET).date() == date(2025, 10, 17)
    assert rel.astimezone(ET).hour == 15
    assert first_tradable_date(rel) == date(2025, 10, 20)

    # Holiday Monday: Tue 2025-08-26 -> Fri 2025-08-29 15:30 EDT -> Tue 2025-09-02 (skips Labor Day)
    rel_ld = cftc_cot_release_utc(date(2025, 8, 26))
    assert first_tradable_date(rel_ld) == date(2025, 9, 2)

    # Tuesday-holiday week: snapshot shifted to Mon 2006-07-03 -> STILL releases Fri 2006-07-07 15:30 EDT -> Mon 2006-07-10
    rel_jul4 = cftc_cot_release_utc(date(2006, 7, 3))
    assert rel_jul4.astimezone(ET).date() == date(2006, 7, 7)
    assert first_tradable_date(rel_jul4) == date(2006, 7, 10)


def test_world_bank_pink_sheet_next_month_b2() -> None:
    # Jan 2025 -> 2nd business day of Feb 2025 (Mon Feb 3 is b1, Tue Feb 4 is b2)
    rel = world_bank_pink_sheet_release_utc(date(2025, 1, 1))
    assert rel.astimezone(ET).date() == date(2025, 2, 4)
    assert rel.astimezone(ET) > datetime(2025, 2, 1, 0, 0, tzinfo=ET)


def test_institutional_adapter_missing_returns_none_and_firewall_blocks(tmp_path: Path) -> None:
    assert load_institutional_source("bloomberg_curves", base_dir=tmp_path) is None

    bbg_dir = tmp_path / "bloomberg"
    bbg_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "trade_date": ["2025-01-02", "2025-01-02"],
            "commodity": ["CL", "CL"],
            "contract_month": ["2025-02", "2025-03"],
            "tenor_rank": [1, 2],
            "settle": [73.13, 72.58],
        }
    ).to_csv(bbg_dir / "bbg_futures_curves.csv", index=False)

    df = load_institutional_source("bloomberg_curves", base_dir=tmp_path)
    assert df is not None
    assert (df["data_tier"] == "institutional").all()
    assert (~df["redistributable"]).all()

    with pytest.raises(PermissionError, match="LICENSE FIREWALL"):
        assert_public_only(df, context="unit_test")


def test_institutional_adapter_rejects_bad_schema(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datastream"
    ds_dir.mkdir(parents=True)
    pd.DataFrame({"wrong_col": [1]}).to_csv(ds_dir / "bad.csv", index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_institutional_source("wrds_datastream", base_dir=tmp_path)
