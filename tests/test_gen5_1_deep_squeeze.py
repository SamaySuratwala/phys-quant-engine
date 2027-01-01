"""Offline deterministic unit tests for Gen 5.1 deep squeeze modules."""

from __future__ import annotations

import socket
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from physquant.data.gen5_1_deep_squeeze import (
    _DOH_IP_CACHE,
    FAS_COUNTRY_LABELS,
    FLAGSHIP_NEM_BATTERIES,
    MISO_8_HUBS,
    fetch_uk_gas_sap_and_usda_fas_esr,
    persist_openwaters_global_ais_history,
    resolve_host_ipv4_with_doh,
    run_openelectricity_flagship_batteries_and_merit_order,
)


def test_doh_fallback_resolves_when_os_dns_fails() -> None:
    _DOH_IP_CACHE.pop("test-pjm.example", None)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"Answer": [{"type": 1, "data": "156.154.121.141"}]}
    with (
        patch("physquant.data.gen5_1_deep_squeeze.socket.getaddrinfo", side_effect=socket.gaierror("SERVFAIL")),
        patch("physquant.data.gen5_1_deep_squeeze.requests.get", return_value=mock_resp),
    ):
        ip = resolve_host_ipv4_with_doh("test-pjm.example")
    assert ip == "156.154.121.141"
    _DOH_IP_CACHE.pop("test-pjm.example", None)


def test_uk_gas_sap_smp_and_usda_fas_esr_parsing(monkeypatch) -> None:
    monkeypatch.setenv("API_DATA_GOV_KEY", "dummy_key")
    uk_csv = (
        "Applicable At,Applicable For,Data Item,Value,Generated Time,Quality Indicator\n"
        "28/12/2026 05:00:00,28/12/2026,\"SAP, actual\",4.80,28/12/2026 05:00:00,\n"
        "28/12/2026 05:00:00,28/12/2026,\"SMP Buy, actual\",4.95,28/12/2026 05:00:00,\n"
        "28/12/2026 05:00:00,28/12/2026,\"SMP Sell, actual\",4.65,28/12/2026 05:00:00,\n"
        "28/12/2026 05:00:00,28/12/2026,\"Demand Forecast, NTS, D-5\",240.5,28/12/2026 05:00:00,\n"
    )
    esr_rows = [
        {"weekEndingDate": "2026-12-17T00:00:00", "countryCode": 5700, "weeklyExports": 800000, "accumulatedExports": 12000000, "outstandingSales": 4000000},
        {"weekEndingDate": "2026-12-17T00:00:00", "countryCode": 2010, "weeklyExports": 200000, "accumulatedExports": 3000000, "outstandingSales": 1000000},
    ]
    psd_rows = [{"attributeId": 125, "value": 400000}, {"attributeId": 176, "value": 100000}]

    def _fake_get(url: str, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if "nationalgas.com" in url:
            resp.text = uk_csv
        elif "/api/esr/" in url:
            resp.json.return_value = esr_rows
        elif "/api/psd/" in url:
            resp.json.return_value = psd_rows
        return resp

    with patch("physquant.data.gen5_1_deep_squeeze.requests.get", side_effect=_fake_get):
        res = fetch_uk_gas_sap_and_usda_fas_esr(days_uk=7)

    uk = res["uk_national_gas_physical"]
    assert uk["ok"] is True
    assert uk["sap_latest_p_kwh"] == 4.8
    assert uk["smp_imbalance_spread_mean_p_kwh"] == 0.3
    assert uk["nts_demand_forecast_mean_mcm"] == 240.5

    fas = res["usda_fas_esr_and_psd"]
    assert fas["ok"] is True
    assert fas["esr_weekly_sales"]["Soybeans"]["world_total_commitments_mmt"] == 20.0
    assert fas["esr_weekly_sales"]["Soybeans"]["by_destination"]["China"]["share_of_world_pct"] == 80.0
    assert fas["psd_6crop_stu"]["Soybeans"]["stocks_to_use_pct"] == 25.0


def test_flagship_nem_batteries_spread_calculation(monkeypatch) -> None:
    monkeypatch.setenv("OPENELECTRICITY_API_KEY", "dummy_oe")
    hours = [f"2026-12-20T{h:02d}:00:00+10:00" for h in range(24)]
    fac_payload = {
        "data": [
            {
                "metric": "power",
                "results": [
                    {"name": "power_HPRG1", "data": [[ts, 50.0] for ts in hours]},
                    {"name": "power_HPRL1", "data": [[ts, 50.0] for ts in hours]},
                ],
            },
            {
                "metric": "market_value",
                "results": [
                    {"name": "market_value_HPRG1", "data": [[ts, 12500.0] for ts in hours]},  # 250 AUD/MWh
                    {"name": "market_value_HPRL1", "data": [[ts, 2500.0] for ts in hours]},   # 50 AUD/MWh
                ],
            },
        ]
    }
    def _fake_get(url: str, **kwargs):
        resp = MagicMock()
        if "/facilities/NEM" in url:
            resp.status_code = 200
            resp.json.return_value = fac_payload
        else:
            resp.status_code = 404
        return resp

    with patch("physquant.data.gen5_1_deep_squeeze.requests.get", side_effect=_fake_get):
        out = run_openelectricity_flagship_batteries_and_merit_order()

    assert out["ok"] is True
    hpr = out["flagship_batteries"]["HORNSDPR"]
    assert hpr["realized_discharge_aud_mwh"] == 250.0
    assert hpr["realized_charge_aud_mwh"] == 50.0
    assert hpr["realized_capture_spread_aud_mwh"] == 200.0


def test_openwaters_parquet_persistence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENWATERS_API_KEY", "dummy_ow")
    fake_sse = [
        'data: {"mmsi": 123456789, "ship_type": 80, "sog": 11.2, "nav_status": 0}',
        'data: {"mmsi": 987654321, "ship_type": 70, "sog": 0.1, "nav_status": 1}',
    ]
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.iter_lines.side_effect = lambda **kw: iter(fake_sse)
    pq = tmp_path / "ais_hist.parquet"
    with (
        patch("physquant.data.gen5_1_deep_squeeze.requests.get", return_value=mock_resp),
        patch("physquant.data.gen5_1_deep_squeeze.datetime") as mock_dt,
    ):
        mock_dt.now.return_value.strftime.return_value = "2026-12-30T13:00:00Z"
        r1 = persist_openwaters_global_ais_history(pq)
        r2 = persist_openwaters_global_ais_history(pq)  # Same timestamp -> deduplicates idempotently
        mock_dt.now.return_value.strftime.return_value = "2026-12-31T13:00:00Z"
        r3 = persist_openwaters_global_ais_history(pq)  # New timestamp -> appends cleanly
    assert r1["ok"] is True and r2["ok"] is True and r3["ok"] is True
    assert pq.exists()
    df = pd.read_parquet(pq)
    assert r2["history_rows_total"] == r1["chokepoints_logged"]
    assert len(df) == r3["history_rows_total"] == 2 * r1["chokepoints_logged"]
    assert len(MISO_8_HUBS) == 8 and len(FLAGSHIP_NEM_BATTERIES) == 4 and 5700 in FAS_COUNTRY_LABELS
    assert np.isfinite(df["unique_vessels"].sum())


def test_era5_cds_v2_zip_bundle_merge(tmp_path: Path) -> None:
    """Verify read_era5_netcdf_to_hub_df merges CDS v2 instant + accum NetCDF files inside a ZIP."""
    import zipfile

    from scipy.io import netcdf_file

    from physquant.data.era5_weather import read_era5_netcdf_to_hub_df

    inst_p = tmp_path / "data_stream-oper_stepType-instant.nc"
    acc_p = tmp_path / "data_stream-oper_stepType-accum.nc"
    with netcdf_file(str(inst_p), "w") as nc:
        nc.createDimension("valid_time", 4)
        nc.createDimension("lat", 2)
        t = nc.createVariable("valid_time", "i", ("valid_time",))
        t[:] = np.array([1765152000 + i * 3600 for i in range(4)], dtype=np.int32)
        for nm, val in (("u100", 8.0), ("v100", 6.0), ("t2m", 275.15)):
            v = nc.createVariable(nm, "f", ("valid_time", "lat"))
            v[:] = np.full((4, 2), val, dtype=np.float32)
    with netcdf_file(str(acc_p), "w") as nc:
        nc.createDimension("valid_time", 4)
        nc.createDimension("lat", 2)
        t = nc.createVariable("valid_time", "i", ("valid_time",))
        t[:] = np.array([1765152000 + i * 3600 for i in range(4)], dtype=np.int32)
        v = nc.createVariable("ssrd", "f", ("valid_time", "lat"))
        v[:] = np.full((4, 2), 360000.0, dtype=np.float32)  # 100 W/m2

    zp = tmp_path / "era5_bundle.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.write(inst_p, inst_p.name)
        zf.write(acc_p, acc_p.name)

    df, summ = read_era5_netcdf_to_hub_df(zp)
    assert len(df) == 4
    assert summ["mean_wind_100m_ms"] == 10.0
    assert summ["mean_solar_wm2"] == 100.0
    assert summ["mean_hdd65"] is not None and summ["mean_hdd65"] > 20.0
