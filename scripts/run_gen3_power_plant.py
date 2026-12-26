"""Gen 3 Physical Desk Suite: CCGT Clean Spark-Spread Real Options & Statistical Validation.

Outputs:
  - outputs/reports/gen3_summary.json
  - outputs/figures/fig_15_ccgt_spark_real_options.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from physquant.options.power_plant import (
    CCGTPlantSpec,
    margrabe_spark_option,
    value_ccgt_spark_real_option,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_FIG = ROOT / "outputs" / "figures" / "fig_15_ccgt_spark_real_options.png"
OUT_JSON = ROOT / "outputs" / "reports" / "gen3_summary.json"


def main() -> None:
    # 1. Exact Margrabe analytical benchmark
    m_bench = margrabe_spark_option(48.0, 3.60, heat_rate=7.0, sigma_p=0.65, sigma_g=0.48, rho=0.62, maturity_yr=0.5)

    # 2. Baseline 500 MW CCGT (HR=7.0, VOM=$3.50/MWh, Startup=$18k, Carbon=$0 vs $30 vs $60/tCO2)
    base_spec = CCGTPlantSpec(capacity_mw=500.0, heat_rate_mmbtu_mwh=7.0, variable_om_usd_mwh=3.50, startup_cost_usd=18_000.0, carbon_price_usd_tco2=0.0)
    base_res = value_ccgt_spark_real_option(base_spec, n_paths=6_000, n_days=365, seed=42)

    carbon_grid = [0.0, 15.0, 30.0, 50.0, 75.0]
    carbon_curve = []
    for cp in carbon_grid:
        sp = CCGTPlantSpec(capacity_mw=500.0, heat_rate_mmbtu_mwh=7.0, variable_om_usd_mwh=3.50, startup_cost_usd=18_000.0, carbon_price_usd_tco2=cp)
        r = value_ccgt_spark_real_option(sp, n_paths=4_000, n_days=365, seed=42)
        carbon_curve.append({"carbon_usd_tco2": cp, "pv_musd": round(r["bellman_pv_usd"] / 1e6, 2), "cap_factor_pct": round(r["mean_capacity_factor_pct"], 1)})

    hr_grid = [6.5, 7.0, 8.0, 9.5, 11.0]
    hr_curve = []
    for hr in hr_grid:
        sp = CCGTPlantSpec(capacity_mw=500.0, heat_rate_mmbtu_mwh=hr, variable_om_usd_mwh=3.50, startup_cost_usd=18_000.0, carbon_price_usd_tco2=0.0)
        r = value_ccgt_spark_real_option(sp, n_paths=4_000, n_days=365, seed=42)
        hr_curve.append({"heat_rate": hr, "pv_musd": round(r["bellman_pv_usd"] / 1e6, 2), "extrinsic_share_pct": round(r["extrinsic_share_pct"], 1)})

    rho_grid = [0.20, 0.40, 0.62, 0.80, 0.92]
    rho_curve = []
    for rh in rho_grid:
        r = value_ccgt_spark_real_option(base_spec, rho=rh, n_paths=4_000, n_days=365, seed=42)
        rho_curve.append({"rho": rh, "pv_musd": round(r["bellman_pv_usd"] / 1e6, 2)})

    summary = {
        "margrabe_6m_benchmark": m_bench,
        "ccgt_500mw_baseline": base_res,
        "carbon_sensitivity": carbon_curve,
        "heat_rate_sensitivity": hr_curve,
        "correlation_sensitivity": rho_curve,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3. Clean 3-panel vector-quality figure
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes:
        ax.set_facecolor("#121826")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp_ax in ax.spines.values():
            sp_ax.set_color("#2a3548")
        ax.grid(alpha=0.18, color="#94a3b8")

    # Panel 1: Carbon sensitivity
    ax = axes[0]
    ax.plot([c["carbon_usd_tco2"] for c in carbon_curve], [c["pv_musd"] for c in carbon_curve], marker="o", color="#d4aa4f", lw=2.2)
    ax.set_title("500 MW CCGT Clean Spark PV vs Carbon Price", color="#f8fafc", fontsize=10.5, pad=8)
    ax.set_xlabel("Carbon Price ($/tCO2)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("1Y Bellman Dispatch PV ($M)", color="#94a3b8", fontsize=9)

    # Panel 2: Heat rate (CCGT vs Peaker)
    ax = axes[1]
    x = np.arange(len(hr_curve))
    bars = ax.bar(x, [h["pv_musd"] for h in hr_curve], color=["#34d399", "#d4aa4f", "#60a5fa", "#a78bfa", "#f87171"], width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels([f"HR {h['heat_rate']}" for h in hr_curve])
    ax.set_title("Heat Rate Convexity (CCGT vs Peaker)", color="#f8fafc", fontsize=10.5, pad=8)
    ax.set_ylabel("1Y Dispatch PV ($M)", color="#94a3b8", fontsize=9)
    for bar, h in zip(bars, hr_curve, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{h['extrinsic_share_pct']:.0f}% ext", ha="center", color="#e2e8f0", fontsize=8)

    # Panel 3: Power-Gas Correlation Vega
    ax = axes[2]
    ax.plot([r["rho"] for r in rho_curve], [r["pv_musd"] for r in rho_curve], marker="s", color="#38bdf8", lw=2.2)
    ax.set_title("Power-Gas Correlation Compression", color="#f8fafc", fontsize=10.5, pad=8)
    ax.set_xlabel("Power-Gas Correlation (rho)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("1Y Dispatch PV ($M)", color="#94a3b8", fontsize=9)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {OUT_JSON} and {OUT_FIG}")
    print(
        f"500MW CCGT Baseline: Bellman PV=${base_res['bellman_pv_usd']/1e6:.2f}M "
        f"(Intrinsic=${base_res['intrinsic_pv_usd']/1e6:.2f}M, Extrinsic={base_res['extrinsic_share_pct']:.1f}%, "
        f"Startup Drag=${base_res['startup_cost_drag_usd']/1e6:.2f}M, CF={base_res['mean_capacity_factor_pct']:.1f}%)"
    )


if __name__ == "__main__":
    main()
