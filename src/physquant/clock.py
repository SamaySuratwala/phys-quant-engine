"""Point-in-Time (PIT) release-lag clocks and exchange settlement alignment.

Every macro, inventory, positioning, and weather record in the lake receives:
  1. ``observation_date``  — the economic/physical period end date (e.g. EIA week-ending Friday).
  2. ``available_at_utc``  — DST-aware UTC timestamp when the public release actually hit the tape.
  3. ``tradable_date``     — first NYMEX/CME daily settlement date (14:30 America/New_York close)
                             strictly AFTER ``available_at_utc``.

This eliminates lookahead bias by construction across every downstream model, ML nowcast,
real-option valuation, and systematic backtest.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

# NYMEX core energy daily settlement cutoff (conservative earliest energy pit close: 14:30 ET)
NYMEX_SETTLEMENT_ET = time(14, 30)


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """Return nth (1-indexed) occurrence of weekday (Mon=0..Sun=6) in (year, month)."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _observed_fixed(year: int, month: int, day: int) -> date:
    d = date(year, month, day)
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def us_federal_holidays(year: int) -> set[date]:
    """US Federal holidays affecting EIA / CFTC release schedules."""
    hols = {
        _observed_fixed(year, 1, 1),  # New Year's Day
        _nth_weekday_of_month(year, 1, 0, 3),  # MLK Jr. Day
        _nth_weekday_of_month(year, 2, 0, 3),  # Presidents' Day
        _last_weekday_of_month(year, 5, 0),  # Memorial Day
        _observed_fixed(year, 7, 4),  # Independence Day
        _nth_weekday_of_month(year, 9, 0, 1),  # Labor Day
        _nth_weekday_of_month(year, 10, 0, 2),  # Columbus Day
        _observed_fixed(year, 11, 11),  # Veterans Day
        _nth_weekday_of_month(year, 11, 3, 4),  # Thanksgiving Day
        _observed_fixed(year, 12, 25),  # Christmas Day
    }
    if year >= 2021:
        hols.add(_observed_fixed(year, 6, 19))  # Juneteenth
    return hols


def _is_federal_holiday(d: date) -> bool:
    return d in us_federal_holidays(d.year)


def _is_business_day(d: date) -> bool:
    return d.weekday() < 5 and not _is_federal_holiday(d)


def next_business_day(d: date) -> date:
    cur = d + timedelta(days=1)
    while not _is_business_day(cur):
        cur += timedelta(days=1)
    return cur


def _et_to_utc(d: date, t: time) -> datetime:
    return datetime.combine(d, t, tzinfo=ET).astimezone(UTC)


def first_tradable_date(available_at_utc: datetime, cutoff_et: time = NYMEX_SETTLEMENT_ET) -> date:
    """Return first business date whose NYMEX settlement occurs strictly after release.

    Example:
      - EIA NGS Thu 10:30 ET < 14:30 ET -> tradable Thu close.
      - CFTC COT Fri 15:30 ET > 14:30 ET -> tradable Monday close (or Tuesday if Mon holiday).
    """
    local_dt = available_at_utc.astimezone(ET)
    d = local_dt.date()
    if _is_business_day(d) and local_dt.time() < cutoff_et:
        return d
    return next_business_day(d)


def eia_ngs_release_utc(week_ending_friday: date) -> datetime:
    """EIA Weekly Natural Gas Storage release clock.

    Standard: Thursday 10:30 AM ET (6 days after Friday report-week close).
    Holiday shift: If Thursday is a US federal holiday (Thanksgiving/Christmas/Juneteenth),
    shifts earlier to Wednesday 12:00 PM ET (or prior business day).
    """
    release_day = week_ending_friday + timedelta(days=6)
    release_time = time(10, 30)
    if not _is_business_day(release_day):
        while not _is_business_day(release_day):
            release_day -= timedelta(days=1)
        release_time = time(12, 0)
    return _et_to_utc(release_day, release_time)


def eia_wpsr_release_utc(week_ending_friday: date) -> datetime:
    """EIA Weekly Petroleum Status Report release clock.

    Standard: Wednesday 10:30 AM ET (5 days after Friday report-week close).
    Holiday shift: If Monday, Tuesday, or Wednesday of release week is a federal holiday,
    shifts later to Thursday 11:00 AM ET (or next business day).
    """
    mon = week_ending_friday + timedelta(days=3)
    tue = week_ending_friday + timedelta(days=4)
    wed = week_ending_friday + timedelta(days=5)
    if _is_federal_holiday(mon) or _is_federal_holiday(tue) or _is_federal_holiday(wed):
        release_day = week_ending_friday + timedelta(days=6)
        while not _is_business_day(release_day):
            release_day += timedelta(days=1)
        return _et_to_utc(release_day, time(11, 0))
    return _et_to_utc(wed, time(10, 30))


def cftc_cot_release_utc(as_of_date: date) -> datetime:
    """CFTC Disaggregated COT release clock.

    Standard: Positions measured Tuesday close, released Friday 3:30 PM ET.
    Holiday weeks (e.g. July 4 / Christmas on Tuesday): CFTC shifts the snapshot
    to Monday, yet STILL releases on Friday 3:30 PM ET of that same week (or next
    business day if Friday itself is a federal holiday).
    """
    days_to_friday = (4 - as_of_date.weekday()) % 7
    if as_of_date.weekday() > 4:
        days_to_friday = 4 - as_of_date.weekday() + 7
    release_day = as_of_date + timedelta(days=days_to_friday)
    while not _is_business_day(release_day):
        release_day += timedelta(days=1)
    return _et_to_utc(release_day, time(15, 30))


def noaa_daily_release_utc(obs_date: date) -> datetime:
    """NOAA CPC daily pop-weighted HDD/CDD: available next morning 08:00 AM ET."""
    return _et_to_utc(obs_date + timedelta(days=1), time(8, 0))


def fred_daily_release_utc(obs_date: date) -> datetime:
    """Conservative FRED daily market/spot series availability: next business day 16:30 ET.

    Note: Some EIA spot series on FRED publish on a weekly lag; downstream spot-vs-futures
    signals should enforce an explicit buffer where intraday timing matters.
    """
    return _et_to_utc(next_business_day(obs_date), time(16, 30))


def world_bank_pink_sheet_release_utc(month_date: date) -> datetime:
    """World Bank Pink Sheet monthly averages: 2nd business day of following month, 12:00 ET."""
    if month_date.month == 12:
        nxt_first = date(month_date.year + 1, 1, 1)
    else:
        nxt_first = date(month_date.year, month_date.month + 1, 1)
    b1 = nxt_first if _is_business_day(nxt_first) else next_business_day(nxt_first)
    b2 = next_business_day(b1)
    return _et_to_utc(b2, time(12, 0))


def monthly_macro_release_utc(month_date: date, lag_business_days: int = 3) -> datetime:
    """Conservative release clock for monthly climate indices (AO/NAO/ONI)."""
    if month_date.month == 12:
        d = date(month_date.year + 1, 1, 1)
    else:
        d = date(month_date.year, month_date.month + 1, 1)
    count = 0
    while True:
        if _is_business_day(d):
            count += 1
            if count >= lag_business_days:
                return _et_to_utc(d, time(12, 0))
        d += timedelta(days=1)


def futures_eod_release_utc(trade_date: date) -> datetime:
    """Exchange daily settlement known at 14:30 ET on trade_date."""
    return _et_to_utc(trade_date, NYMEX_SETTLEMENT_ET)


def eia_grid_daily_release_utc(obs_date: date) -> datetime:
    """EIA-930 daily balancing-authority fuel-type generation: available next day 12:00 ET."""
    return _et_to_utc(obs_date + timedelta(days=1), time(12, 0))


def eia_ng_monthly_release_utc(month_date: date) -> datetime:
    """EIA Natural Gas Monthly (LNG & pipeline exports): conservative ~60-day lag.

    Released on roughly the last business day of ``month + 2`` (e.g., Sep 2026 published
    late Nov 2026), preventing lookahead on monthly trade-balance features.
    """
    yr = month_date.year
    mo = month_date.month + 2
    while mo > 12:
        mo -= 12
        yr += 1
    return _et_to_utc(_last_weekday_of_month(yr, mo, 4), time(12, 0))
