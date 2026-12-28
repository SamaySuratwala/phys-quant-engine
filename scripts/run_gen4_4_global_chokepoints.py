"""Gen 4.4 Global Physical Chokepoints, Causal vs. Perfect-Foresight BESS, Net-Load & Open API Suite.

Runs live across ALL 9 zero-key open physical APIs plus all newly unlocked endpoints in our existing
keys:
  1. Rhine River Kaub Gauge (WSV PEGELONLINE, CC0) & Mississippi River Gauges (NOAA NWPS)
  2. Live Settled European Day-Ahead Power (DE, DK1, DK2 via Energinet) + Great Britain Balancing
     Imbalance Prices (Elexon BMRS) -> REAL Settled European 4h BESS LP today!
  3. Baltic Sea Live IMO Tankers (Finnish Digitraffic AIS, CC BY 4.0)
  4. NASA POWER Global Hub Weather (US Public Domain), Open-Meteo 7D Forecasts & NOAA NHC Hurricanes
  5. SEC EDGAR XBRL Live Energy Major/Refiner/LNG/Metals Fundamentals (7 public peers)
  6. 3-ISO Causal Rolling-Forecast vs. Perfect-Foresight BESS Capture Ratio (ERCO, CISO, PJM)
  7. ERCOT True Net-Load (Load - Wind - Solar) Forecast Error -> RT Scarcity & HB_HOUSTON - HB_WEST Basis
  8. EIA Regional Gas Storage (South Central Salt vs Nonsalt) + PADD 1-3 Crude/Distillate Stocks
  9. FRED Extended Macro/FX/Rail + UN Comtrade Monthly HS-271111 LNG + GIE IIP Capacity + Academic EM Deep

Outputs:
  - outputs/reports/gen4_4_summary.json
  - outputs/figures/fig_23_chokepoints_rivers_uk_dk_baltic.png
  - outputs/figures/fig_24_causal_bess_netload_eia_padd_edgar.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from physquant.config import Paths  # noqa: E402
from physquant.data.chokepoints_and_open_apis import (  # noqa: E402
    fetch_digitraffic_baltic_ais_tankers,
    fetch_elexon_uk_imbalance_prices,
    fetch_energinet_eu_power_and_co2,
    fetch_fingrid_nordic_power,
    fetch_mississippi_river_gauges,
    fetch_nasa_power_hub_weather,
    fetch_noaa_nhc_hurricanes,
    fetch_open_meteo_hub_forecasts,
    fetch_openelectricity_australia_nem,
    fetch_ree_esios_european_spot,
    fetch_rhine_kaub_water_level,
    fetch_rte_france_nuclear_flows_wholesale,
    fetch_sec_edgar_energy_fundamentals,
    fetch_watttime_caiso_moer,
)
from physquant.data.live_physical_feeds import (  # noqa: E402
    fetch_eia_regional_gas_and_padd_stocks,
    fetch_electricity_maps_academic_deep,
    fetch_fred_extended_macro_fx_rail,
    fetch_gie_iip_capacity_outages,
    fetch_gridstatus_ercot_load_and_west_hub,
    fetch_gridstatus_ercot_rt_and_as,
    fetch_gridstatus_ercot_wind_solar_forecast,
    fetch_gridstatus_hub_lmp,
    fetch_un_comtrade_monthly_lng,
    load_dotenv_if_present,
)
from physquant.options.bess_arb import (  # noqa: E402
    BESSSpec,
    analyze_ercot_net_load_forecast_error_scarcity,
    optimize_bess_causal_forecast_dispatch,
    optimize_bess_dispatch,
)


def _plot_fig23(
    kaub: dict[str, Any],
    miss: dict[str, Any],
    eu_bess: dict[str, Any],
    baltic: dict[str, Any],
    comtrade_lng: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0), dpi=180)
    fig.patch.set_facecolor("white")

    # (0,0) Live Settled European 4h BESS LP (Energinet DE/DK1/DK2 + Elexon UK Imbalance)
    ax = axes[0, 0]
    zones = list(eu_bess.keys())
    vals = [eu_bess[z]["revenue_per_kw_yr"] for z in zones]
    cols = ["#1B365D", "#0E7C7B", "#2B6CB0", "#C04B2D"][: len(zones)]
    bars = ax.bar(zones, vals, color=cols, width=0.52)
    for b, z in zip(bars, zones, strict=True):
        unit = eu_bess[z]["currency"]
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{unit} {b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("Live Settled European 4h BESS LP (Energinet DE/DK + Elexon UK)", fontsize=9.8, fontweight="bold", color="#1B365D")
    ax.set_ylabel("Annualized Net Revenue (EUR or GBP / kW-yr)", fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)

    # (0,1) UN Comtrade Monthly US LNG Exports (HS 271111, 2024)
    ax = axes[0, 1]
    m_rows = comtrade_lng.get("monthly") or []
    if m_rows:
        labels = [r["period"][4:] for r in m_rows]
        mmt = [r["weight_mmt"] for r in m_rows]
        ax.bar(labels, mmt, color="#0E7C7B", width=0.6)
        ax.axhline(float(np.mean(mmt)), color="#C04B2D", ls="--", lw=1.1, label=f"2024 Mean ({np.mean(mmt):.2f} MMT/mo)")
        ax.legend(frameon=False, fontsize=8.2)
    ax.set_title("UN Comtrade Monthly US LNG Exports (HS 271111, 2024)", fontsize=9.8, fontweight="bold", color="#1B365D")
    ax.set_ylabel("Physical LNG Exported (MMT / Month)", fontsize=8.8)
    ax.set_xlabel("Month (2024)", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # (1,0) Physical Barge Chokepoints: Rhine Kaub (cm) & Mississippi Memphis (ft)
    ax = axes[1, 0]
    k_cur = kaub.get("current_cm") or 0.0
    k_min = kaub.get("hist_30d_min_cm") or 0.0
    k_max = kaub.get("hist_30d_max_cm") or 0.0
    ax.barh(["Rhine Kaub 30d Max", "Rhine Kaub Current", "Rhine Kaub 30d Min", "Barge Crisis Cutoff"], [k_max, k_cur, k_min, 80.0], color=["#94A3B8", "#0E7C7B", "#1B365D", "#C04B2D"], height=0.52)
    for idx, v in enumerate([k_max, k_cur, k_min, 80.0]):
        ax.text(v + 3.0, idx, f"{v:.0f} cm", va="center", fontsize=8.5, fontweight="bold")
    mem = (miss.get("gauges") or {}).get("MEMT1") or {}
    mem_txt = f" | Memphis MS: {mem.get('observed_ft')} ft" if mem.get("observed_ft") is not None else ""
    ax.set_title(f"Physical River Barge Chokepoints (CC0 WSV + NWPS){mem_txt}", fontsize=9.4, fontweight="bold", color="#1B365D")
    ax.set_xlabel("Water Level (cm)", fontsize=8.8)
    ax.grid(axis="x", alpha=0.25)

    # (1,1) Baltic Sea Live IMO Tankers (Finnish Digitraffic AIS, CC BY 4.0)
    ax = axes[1, 1]
    t_und = baltic.get("tankers_underway", 0)
    t_anc = baltic.get("tankers_anchored", 0)
    t_oth = max(0, baltic.get("tankers_total", 0) - t_und - t_anc)
    ax.bar(["Underway (>=2kt)", "Anchored/Moored", "Maneuvering"], [t_und, t_anc, t_oth], color=["#0E7C7B", "#C04B2D", "#64748B"], width=0.5)
    for i, v in enumerate([t_und, t_anc, t_oth]):
        ax.text(i, v + 1.0, str(v), ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_title(f"Baltic Sea Live IMO Tankers (Digitraffic CC BY 4.0, n={baltic.get('tankers_total', 0)})", fontsize=9.6, fontweight="bold", color="#1B365D")
    ax.set_ylabel("Active Tanker Count", fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_fig24(
    causal_bess: dict[str, Any],
    eia_reg: dict[str, Any],
    edgar: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: Causal Rolling-Forecast vs Perfect-Foresight BESS Capture Ratio (3 US ISOs)
    ax = axes[0]
    isos = [k for k in ("ERCO", "CISO", "PJM") if k in causal_bess]
    x = np.arange(len(isos))
    pf_v = [causal_bess[k]["perfect_foresight_24h_usd_per_kw_yr"] for k in isos]
    ca_v = [causal_bess[k]["causal_forecast_usd_per_kw_yr"] for k in isos]
    ax.bar(x - 0.18, pf_v, width=0.35, color="#1B365D", label="Perfect Foresight (24h)")
    ax.bar(x + 0.18, ca_v, width=0.35, color="#0E7C7B", label="Causal Rolling Forecast")
    for i, k in enumerate(isos):
        cap = causal_bess[k]["causal_capture_ratio_pct"]
        ax.text(i + 0.18, ca_v[i] + 1.5, f"{cap:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0E7C7B")
    ax.set_xticks(x)
    ax.set_xticklabels(isos, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Annualized Net Revenue ($/kW-yr)", fontsize=8.8)
    ax.set_title("BESS Causal Forecast Capture Ratio (%)", fontsize=9.8, fontweight="bold", color="#1B365D")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.0)

    # Middle: EIA Weekly Regional Underground Gas Storage (Salt vs Nonsalt + Regions)
    ax = axes[1]
    ng_r = eia_reg.get("natgas_regional_storage") or {}
    r_keys = [
        ("East", ng_r.get("East_Bcf", 0.0)),
        ("Midwest", ng_r.get("Midwest_Bcf", 0.0)),
        ("SC Nonsalt", ng_r.get("South_Central_Nonsalt_Bcf", 0.0)),
        ("SC Salt", ng_r.get("South_Central_Salt_Bcf", 0.0)),
        ("Pacific", ng_r.get("Pacific_Bcf", 0.0)),
        ("Mountain", ng_r.get("Mountain_Bcf", 0.0)),
    ]
    lbls = [k for k, _ in r_keys]
    vals = [v for _, v in r_keys]
    bar_cols = ["#1B365D", "#1B365D", "#64748B", "#C04B2D", "#0E7C7B", "#0E7C7B"]
    ax.barh(lbls[::-1], vals[::-1], color=bar_cols[::-1], height=0.58)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 15.0, i, f"{v:,.0f}", va="center", fontsize=8.0, fontweight="bold")
    ax.set_title(f"EIA Regional Gas Storage ({eia_reg.get('natgas_regional_period', '')})", fontsize=9.8, fontweight="bold", color="#1B365D")
    ax.set_xlabel("Working Gas (Bcf)", fontsize=8.8)
    ax.grid(axis="x", alpha=0.25)

    # Right: SEC EDGAR XBRL Capex / OCF Discipline Across Physical Peers
    ax = axes[2]
    peers = edgar.get("peers") or {}
    p_items = [(t, d["capex_to_ocf_ratio"]) for t, d in peers.items() if d.get("capex_to_ocf_ratio") is not None]
    if p_items:
        p_items.sort(key=lambda kv: kv[1])
        ax.barh([t for t, _ in p_items], [v for _, v in p_items], color="#0E7C7B", height=0.55)
        for i, (_, v) in enumerate(p_items):
            ax.text(v + 0.02, i, f"{v:.2f}x", va="center", fontsize=8.3, fontweight="bold")
    ax.set_title("SEC EDGAR Live 10-K Capex / OCF Discipline", fontsize=9.8, fontweight="bold", color="#1B365D")
    ax.set_xlabel("Capex / Operating Cash Flow Ratio", fontsize=8.8)
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> int:
    load_dotenv_if_present()
    p = Paths()
    cache_dir = p.raw_public / "live_feeds"
    cache_dir.mkdir(parents=True, exist_ok=True)
    spec = BESSSpec(power_mw=100.0, duration_hours=4.0, degradation_usd_mwh=10.0)

    print("[1/5] Pulling Zero-Key Chokepoints (Rhine Kaub, Mississippi NWPS, Baltic AIS, NHC Hurricanes)...")
    kaub = fetch_rhine_kaub_water_level(cache_dir=cache_dir)
    miss = fetch_mississippi_river_gauges(cache_dir=cache_dir)
    baltic = fetch_digitraffic_baltic_ais_tankers()
    nhc = fetch_noaa_nhc_hurricanes()

    print("[2/5] Pulling Live European Power (Energinet DE/DK1/DK2 + Elexon UK Imbalance) & Running EU BESS LP...")
    eu_zones, energinet_meta = fetch_energinet_eu_power_and_co2(days=14, cache_dir=cache_dir)
    uk_df, uk_meta = fetch_elexon_uk_imbalance_prices(days=7, cache_dir=cache_dir)
    eu_bess: dict[str, Any] = {}
    for z in ("DE", "DK1", "DK2"):
        if z in eu_zones and len(eu_zones[z]) >= 48:
            lp = optimize_bess_dispatch(eu_zones[z]["price_eur_mwh"].to_numpy(dtype=float), spec, dt_hours=1.0)
            eu_bess[f"{z}_DA"] = {
                "currency": "EUR",
                "n_hours": int(len(eu_zones[z])),
                "revenue_per_kw_yr": lp["revenue_usd_per_kw_yr"],
                "capture_spread": lp["capture_spread_usd_mwh"],
            }
    if len(uk_df) >= 96:
        uk_lp = optimize_bess_dispatch(uk_df["ssp_gbp_mwh"].to_numpy(dtype=float), spec, dt_hours=0.5)
        eu_bess["GB_Imbalance"] = {
            "currency": "GBP",
            "n_half_hours": int(len(uk_df)),
            "revenue_per_kw_yr": uk_lp["revenue_usd_per_kw_yr"],
            "capture_spread": uk_lp["capture_spread_usd_mwh"],
        }

    print("[3/5] Running 3-ISO Causal Forecast vs. Perfect-Foresight BESS & ERCOT Net-Load / HB_WEST Basis...")
    start_iso = "2026-06-25T00:00:00Z"
    end_iso = "2026-12-22T00:00:00Z"
    erco_da, _ = fetch_gridstatus_hub_lmp("ERCO", start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    ciso_da, _ = fetch_gridstatus_hub_lmp("CISO", start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    pjm_da, _ = fetch_gridstatus_hub_lmp("PJM", start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    causal_bess = {
        "ERCO": optimize_bess_causal_forecast_dispatch(erco_da["lmp_usd_mwh"].to_numpy(dtype=float), spec),
        "CISO": optimize_bess_causal_forecast_dispatch(ciso_da["lmp_usd_mwh"].to_numpy(dtype=float), spec),
        "PJM": optimize_bess_causal_forecast_dispatch(pjm_da["lmp_usd_mwh"].to_numpy(dtype=float), spec),
    }

    erco_rt, _ = fetch_gridstatus_ercot_rt_and_as(start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    erco_wind, erco_solar = fetch_gridstatus_ercot_wind_solar_forecast(start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    erco_load_act, erco_load_fcst, erco_west_da = fetch_gridstatus_ercot_load_and_west_hub(start_time=start_iso, end_time=end_iso, cache_dir=cache_dir)
    ercot_net_load = analyze_ercot_net_load_forecast_error_scarcity(
        erco_da, erco_rt, erco_load_act, erco_load_fcst, erco_wind, erco_solar, west_da_df=erco_west_da
    )

    print("[4/5] Pulling Untapped Existing-Key Feeds (EIA Salt/PADD, FRED Ext, Comtrade Monthly LNG, GIE IIP Cap, EM Deep)...")
    eia_reg = fetch_eia_regional_gas_and_padd_stocks(cache_dir=cache_dir)
    fred_ext = fetch_fred_extended_macro_fx_rail(cache_dir=cache_dir)
    comtrade_lng = fetch_un_comtrade_monthly_lng(year=2024, cache_dir=cache_dir)
    gie_iip_cap = fetch_gie_iip_capacity_outages()
    em_deep = fetch_electricity_maps_academic_deep(cache_dir=cache_dir)

    print("[5/5] Pulling NASA POWER, Open-Meteo, SEC EDGAR, RTE France, Fingrid, ESIOS, OpenElectricity & Plotting...")
    nasa = fetch_nasa_power_hub_weather(days=30, cache_dir=cache_dir)
    open_meteo = fetch_open_meteo_hub_forecasts(forecast_days=7)
    edgar = fetch_sec_edgar_energy_fundamentals(cache_dir=cache_dir)
    rte_fr = fetch_rte_france_nuclear_flows_wholesale()
    fingrid_fi = fetch_fingrid_nordic_power()
    esios_eu = fetch_ree_esios_european_spot()
    openelec_au = fetch_openelectricity_australia_nem()
    watttime_ca = fetch_watttime_caiso_moer()

    f23 = p.figures / "fig_23_chokepoints_rivers_uk_dk_baltic.png"
    f24 = p.figures / "fig_24_causal_bess_netload_eia_padd_edgar.png"
    _plot_fig23(kaub, miss, eu_bess, baltic, comtrade_lng, f23)
    _plot_fig24(causal_bess, eia_reg, edgar, f24)

    summary = {
        "edition": "Gen 4.5 Global Physical Chokepoints, European/Australian TSO Stack & Causal BESS",
        "rhine_kaub_chokepoint": kaub,
        "mississippi_river_gauges": miss,
        "baltic_sea_digitraffic_ais": baltic,
        "noaa_nhc_hurricanes": nhc,
        "europe_live_power_and_bess": {"energinet": energinet_meta, "elexon_uk": uk_meta, "bess_4h_live_eu_uk": eu_bess},
        "rte_france_nuclear_flows_wholesale": rte_fr,
        "fingrid_nordic_power": fingrid_fi,
        "ree_esios_6country_eu_spot": esios_eu,
        "openelectricity_australia_nem_academic": openelec_au,
        "watttime_caiso_moer": watttime_ca,
        "us_3iso_causal_vs_perfect_bess": causal_bess,
        "ercot_net_load_and_west_congestion": ercot_net_load,
        "eia_regional_salt_and_padd": eia_reg,
        "fred_extended_macro_fx_rail": fred_ext,
        "un_comtrade_monthly_lng_2024": comtrade_lng,
        "gie_iip_capacity_outages": gie_iip_cap,
        "academic_electricity_maps_deep": em_deep,
        "nasa_power_public_weather": nasa,
        "open_meteo_7d_forecasts": open_meteo,
        "sec_edgar_energy_fundamentals": edgar,
        "figures": [f23.name, f24.name],
    }
    out_json = p.reports / "gen4_4_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Gen 4.4] Complete! Summary -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
