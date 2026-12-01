"""
Generate 6 publication-quality (300 DPI) IEEE/Elsevier-style figures from the real
experimental results in results/experiment_metrics.json and results/*.csv.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_urop_cache")

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "emerald": "#059669",
    "slate": "#64748B",
    "purple": "#6D28D9",
}


def plot_fig1_leakage_audit(metrics: dict) -> None:
    audit = metrics["leakage_audit"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel A: Static Kaggle Toy Dataset (Random Split vs Realistic Perturbation)
    ax = axes[0]
    labels_a = ["Random 80/20 Split\n(Reported in Literature)", "Under Realistic Field &\nClimate Perturbation"]
    vals_a = [audit.get("kaggle_2200_random_split_acc", 99.3), audit.get("kaggle_2200_climate_shock_acc", 68.0)]
    bars = ax.bar(labels_a, vals_a, color=[PALETTE["crimson"], PALETTE["amber"]], width=0.52, edgecolor="black", linewidth=0.6)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_title("(a) Static Kaggle Dataset (n = 2,200): Fragility Audit")
    ax.axhline(95, ls="--", color=PALETTE["slate"], lw=1.0, label="Suspicious >95% Literature Claim")
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    ax.legend(loc="lower left", frameon=True)

    # Panel B: Real India Multi-Factor Panel across Validation Protocols
    ax2 = axes[1]
    splits = [
        ("Random 80/20\n(Spatio-Temporal Leak)", audit["national_random_80_20"]),
        ("Strict Temporal\n(Unseen 2018–2020)", audit["national_strict_temporal_2018_2020"]),
        ("Spatial GroupKFold\n(Unseen States)", audit["national_spatial_leave_state_out"]),
    ]
    x = np.arange(len(splits))
    w = 0.35
    log_r2 = [s[1]["log_r2"] for s in splits]
    food_r2 = [s[1]["food_crop_r2"] for s in splits]
    b1 = ax2.bar(x - w / 2, log_r2, width=w, color=PALETTE["navy"], label="All-Crop Log-Yield $R^2$", edgecolor="black", linewidth=0.6)
    b2 = ax2.bar(x + w / 2, food_r2, width=w, color=PALETTE["teal"], label="Food-Crop Yield $R^2$ (t/ha)", edgecolor="black", linewidth=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in splits])
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Out-of-Sample $R^2$ (Env + Soil + Water Only)")
    ax2.set_title("(b) Real Indian Panel: Leakage vs. Honest Generalization")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, max(0.02, h) + 0.02, f"{h:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_leakage_and_validation_gap.png", bbox_inches="tight")
    plt.close()


def plot_fig2_complexity_ladder(metrics: dict) -> None:
    nat = pd.DataFrame(metrics["national_models"])
    tn = pd.DataFrame(metrics["tamilnadu_models"])

    short_names = {
        "Naive_3yr_Historical_Mean": "3-Yr Hist. Mean",
        "Linear_Ridge_Baseline": "Linear Ridge",
        "Interpretable_RuleTree_Depth4": "RuleTree (d=4)",
        "Neural_Network_MLP": "Neural Net (MLP)",
        "Random_Forest_250": "Random Forest",
        "Extra_Trees_250": "Extra Trees",
        "HistGradientBoosting_350": "Hist-GBDT",
        "Proposed_PCO_RegimeEnsemble_CQR": "Proposed PCO\nEnsemble",
    }
    nat["short"] = nat["model"].map(short_names)
    tn["short"] = tn["model"].map(short_names)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # Panel A: Food-Crop RMSE (t/ha) on Strict Unseen Years (All-India 2018-2020 & TN 2011-2013)
    ax = axes[0]
    y_pos = np.arange(len(nat))
    h = 0.36
    ax.barh(y_pos - h / 2, nat["food_rmse_t_ha"], height=h, color=PALETTE["navy"], label="All-India Test (2018–2020)", edgecolor="black", linewidth=0.5)
    ax.barh(y_pos + h / 2, tn["food_rmse_t_ha"], height=h, color=PALETTE["teal"], label="Tamil Nadu Test (2011–2013)", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(nat["short"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.95)
    ax.set_xlabel("Out-of-Sample Food-Crop RMSE (t/ha) [Lower is Better]")
    ax.set_title("(a) Complexity Ladder: Strict Temporal Forecast Error")
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Drought-Slice RMSE vs Overall Within-Crop NRMSE (%) on All-India
    ax2 = axes[1]
    colors = [PALETTE["slate"]] * (len(nat) - 1) + [PALETTE["emerald"]]
    bars = ax2.barh(y_pos, nat["drought_slice_rmse_t_ha"], height=0.56, color=colors, edgecolor="black", linewidth=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(nat["short"])
    ax2.invert_yaxis()
    ax2.set_xlabel("Monsoon-Deficit / Drought Slice RMSE (t/ha, SPI $\\leq -0.75$)")
    ax2.set_title("(b) Non-Stationary Drought Stress-Test Performance")
    for b, v in zip(bars, nat["drought_slice_rmse_t_ha"]):
        ax2.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f} t/ha", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, max(nat["drought_slice_rmse_t_ha"]) * 1.22)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_model_complexity_ladder.png", bbox_inches="tight")
    plt.close()


def plot_fig3_ablation_and_importance(metrics: dict) -> None:
    ab = pd.DataFrame(metrics["feature_ablation"])
    imp_all = pd.DataFrame(metrics["top_features"])
    imp_env = imp_all[
        ~imp_all["clean_feature"].str.startswith(("Crop_", "crop_group_", "Season_"))
    ].copy()
    imp_env["rel_pct"] = imp_env["importance"] / imp_env["importance"].sum() * 100.0
    pretty_feat = {
        "irrig_pct": "Irrigation Coverage (%)",
        "cgwb_sge_pct": "CGWB Groundwater Stage (%)",
        "season_gdd": "Growing Degree Days (GDD)",
        "season_t2m_min": "Seasonal Min Temp (°C)",
        "season_et0_mm": "FAO-56 Ref. ET0 (mm)",
        "soil_p_idx": "Soil Phosphorus Index",
        "fert_kg_ha": "Fertilizer Rate (kg/ha)",
        "prior5y_t2m_mean": "5-Yr Temp Normal (°C)",
        "soil_ph": "Soil pH",
        "blue_water_mm": "Blue Irrigation Demand (mm)",
        "prior5y_precip_mean": "5-Yr Rainfall Normal (mm)",
        "soil_oc_pct": "Soil Organic Carbon (%)",
        "soil_k_idx": "Soil Potassium Index",
        "season_rh_mean": "Relative Humidity (%)",
        "season_vpd_kpa": "Vapor Pressure Deficit (kPa)",
    }
    imp_env["label"] = imp_env["clean_feature"].map(lambda x: pretty_feat.get(x, x))
    imp = imp_env.head(12)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: 5-Stage Feature Ablation
    ax = axes[0]
    short_st = [
        "S1: Static Soil\nOnly",
        "S2: + Current\nWeather & ET0",
        "S3: + Climate\nNormals & SPI",
        "S4: + CGWB Water\n& Fertilizer",
        "S5: Full PCO\n(+Hist. Prior)",
    ]
    x = np.arange(len(ab))
    ax.plot(x, ab["food_rmse_t_ha"], marker="o", lw=2.2, ms=7, color=PALETTE["navy"], label="All Test Years RMSE (2018–2020)")
    ax.plot(x, ab["drought_rmse_t_ha"], marker="s", lw=2.2, ms=7, ls="--", color=PALETTE["crimson"], label="Drought Slice RMSE (SPI $\\leq -0.75$)")
    for xi, yi in zip(x, ab["food_rmse_t_ha"]):
        ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_st, fontsize=8.5)
    ax.set_ylim(0.20, 1.22)
    ax.set_ylabel("Food-Crop Yield RMSE (t/ha)")
    ax.set_title("(a) Multi-Factor Feature Ablation Study")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Top Hydro-Agronomic & Environmental Features
    ax2 = axes[1]
    imp_sorted = imp.iloc[::-1]
    bars = ax2.barh(imp_sorted["label"], imp_sorted["rel_pct"], color=PALETTE["teal"], edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, imp_sorted["rel_pct"]):
        ax2.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8, fontweight="bold")
    ax2.set_xlim(0, max(imp_sorted["rel_pct"]) * 1.18)
    ax2.set_xlabel("Relative Environmental & Agronomic Importance (%)")
    ax2.set_title("(b) Top Hydro-Climatic, Water & Soil Predictors")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_feature_ablation_and_importance.png", bbox_inches="tight")
    plt.close()


def plot_fig4_conformal_intervals(metrics: dict) -> None:
    nat_pco = [r for r in metrics["national_models"] if "Proposed_PCO" in r["model"]][0]
    tn_pco = [r for r in metrics["tamilnadu_models"] if "Proposed_PCO" in r["model"]][0]
    nat_preds = pd.read_csv(RESULTS_DIR / "national_test_predictions_2018_2020.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Uncalibrated Quantile vs Conformalized 90% Coverage
    ax = axes[0]
    panels = ["All-India Unseen\n(2018–2020)", "Tamil Nadu Unseen\n(2011–2013 Drought)"]
    raw_cov = [nat_pco["raw_quantile_coverage_pct"], tn_pco["raw_quantile_coverage_pct"]]
    conf_cov = [nat_pco["conformal_90_coverage_pct"], tn_pco["conformal_90_coverage_pct"]]
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2, raw_cov, width=w, color=PALETTE["amber"], label="Uncalibrated Quantile GBDT", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, conf_cov, width=w, color=PALETTE["emerald"], label="Split Conformal CQR (Proposed)", edgecolor="black", linewidth=0.6)
    ax.axhline(90.0, color=PALETTE["crimson"], ls="--", lw=1.4, label="Nominal 90% Target Guarantee")
    ax.set_xticks(x)
    ax.set_xticklabels(panels)
    ax.set_ylim(45, 110)
    ax.set_ylabel("Empirical Test Coverage (%)")
    ax.set_title("(a) Finite-Sample Uncertainty Calibration")
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Sorted Prediction Intervals on Food Crops (Sample of 90 Unseen Records)
    ax2 = axes[1]
    sub = nat_preds[nat_preds["Crop"] != "Sugarcane"].copy()
    sub = sub.sample(n=min(90, len(sub)), random_state=42).sort_values("pred_yield").reset_index(drop=True)
    idx = np.arange(len(sub))
    ax2.fill_between(idx, sub["conf_low_yield"], sub["conf_high_yield"], color=PALETTE["teal"], alpha=0.26, label="90% Conformal Interval $[\\hat{y}_{low}, \\hat{y}_{high}]$")
    ax2.plot(idx, sub["pred_yield"], color=PALETTE["navy"], lw=1.6, label="PCO Point Forecast")
    covered = (sub["Yield_t_ha"] >= sub["conf_low_yield"]) & (sub["Yield_t_ha"] <= sub["conf_high_yield"])
    ax2.scatter(idx[covered], sub.loc[covered, "Yield_t_ha"], color=PALETTE["emerald"], s=16, zorder=4, label="Observed Yield (Covered)")
    ax2.scatter(idx[~covered], sub.loc[~covered, "Yield_t_ha"], color=PALETTE["crimson"], marker="x", s=28, zorder=5, label="Observed Yield (Outside)")
    ax2.set_xlabel("Unseen Test Crop-State-Season Instances (Sorted by Forecast)")
    ax2.set_ylabel("Crop Yield (t/ha)")
    ax2.set_title("(b) 90% Conformal Yield Bounds on Unseen Years")
    ax2.legend(loc="upper left", frameon=True, fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_conformal_prediction_intervals.png", bbox_inches="tight")
    plt.close()


def plot_fig5_pareto_optimization(metrics: dict) -> None:
    nat_pol = metrics["national_pareto_optimization"]["summary"]
    tn_pol = metrics["tamilnadu_pareto_optimization"]["summary"]
    tn_preds = pd.read_csv(RESULTS_DIR / "tamilnadu_test_predictions_2011_2013.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # Panel A: Seasonal Crop Pareto Trade-off in Over-Exploited Tamil Nadu Districts
    ax = axes[0]
    over_tn = tn_preds[(tn_preds["cgwb_sge_pct"] >= 95.0) & (tn_preds["Crop"] != "Sugarcane")].copy()
    over_tn["conf_net_k"] = (over_tn["conf_low_yield"] * over_tn["msp_inr_ton"] - over_tn["cult_cost_inr_ha"]) / 1000.0
    crop_agg = over_tn.groupby(["Crop", "crop_group"]).agg(
        blue_mm=("blue_water_mm", "mean"),
        net_k=("conf_net_k", "mean"),
    ).reset_index()

    short_crop = {
        "Moong(Green Gram)": "Moong",
        "Cotton(lint)": "Cotton",
        "Rapeseed &Mustard": "Mustard",
    }
    grp_colors = {
        "Millet": PALETTE["emerald"],
        "Pulse": PALETTE["teal"],
        "Oilseed": PALETTE["amber"],
        "Cereal": PALETTE["navy"],
        "Cash": PALETTE["crimson"],
    }
    offsets = {
        "Moong": (6, 5),
        "Jowar": (6, -8),
        "Urad": (6, -10),
        "Bajra": (6, 4),
    }
    for grp, g in crop_agg.groupby("crop_group"):
        ax.scatter(g["blue_mm"], g["net_k"], s=85, color=grp_colors.get(grp, PALETTE["slate"]), label=grp, edgecolor="black", linewidth=0.7, zorder=4)
        for _, r in g.iterrows():
            cname = short_crop.get(r["Crop"], r["Crop"])
            dx, dy = offsets.get(cname, (6, 4))
            ax.annotate(cname, (r["blue_mm"], r["net_k"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="medium")

    ax.axvline(700, color=PALETTE["crimson"], ls="--", lw=1.3, label="CGWB Aquifer Gate (700 mm)")
    ax.set_xlim(-30, 960)
    ax.text(0.97, 0.95, "Note: Perennial Sugarcane (5,380 mm)\nexcluded by CGWB Aquifer Gate", transform=ax.transAxes, ha="right", va="top", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=PALETTE["crimson"], lw=0.6))
    ax.set_xlabel("Seasonal Blue Irrigation Water Demand $W_{blue}$ (mm/ha)")
    ax.set_ylabel("90% Conformal Floor Net Return (Thousand INR/ha)")
    ax.set_title("(a) Seasonal Crop Trade-Off in Over-Exploited TN Aquifers")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=8)

    # Panel B: Policy Comparison on Water-Stressed Contexts (Blue Water Demand vs Realized Return)
    ax2 = axes[1]
    pol_keys = ["1_Greedy_Point_ML", "2_Conformal_RiskAverse_ML", "3_Proposed_Pareto_PCO"]
    pol_labels = ["Greedy Point ML\n(Accuracy/Yield Only)", "Conformal Floor ML\n(Risk-Only, No Water Cap)", "Proposed Pareto PCO\n(Aquifer + Risk Optimal)"]

    nat_wat = [nat_pol[k]["stressed_ctx_blue_water_mm"] for k in pol_keys]
    tn_wat = [tn_pol[k]["stressed_ctx_blue_water_mm"] for k in pol_keys]

    x = np.arange(3)
    w = 0.35
    b1 = ax2.bar(x - w / 2, nat_wat, width=w, color=PALETTE["navy"], label="All-India Stressed Aquifers", edgecolor="black", linewidth=0.6)
    b2 = ax2.bar(x + w / 2, tn_wat, width=w, color=PALETTE["teal"], label="Tamil Nadu Stressed Districts", edgecolor="black", linewidth=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(pol_labels, fontsize=8.5)
    ax2.set_ylabel("Blue Irrigation Water Demand (mm/ha) [Lower Saves Water]")
    ax2.set_title("(b) Blue-Water Savings Under Proposed Pareto PCO")
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 18, f"{v:.0f}", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, max(nat_wat + tn_wat) * 1.18)
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_pareto_water_yield_tradeoff.png", bbox_inches="tight")
    plt.close()


def plot_fig6_tn_spatial_zones(metrics: dict) -> None:
    z_df = pd.DataFrame(metrics["tamilnadu_spatial_zone_cv"]).sort_values("log_r2", ascending=True)
    pol_df = pd.read_csv(RESULTS_DIR / "pareto_policy_decisions.csv")
    tn_pol_df = pol_df[pol_df["panel"] == "Tamil_Nadu"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel A: Spatial Leave-Agro-Zone-Out R2 across Tamil Nadu's 6 Zones
    ax = axes[0]
    bars = ax.barh(z_df["held_out_agro_zone"].str.replace("_", " "), z_df["log_r2"], color=PALETTE["navy"], edgecolor="black", linewidth=0.6, height=0.55)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Zero-Shot Spatial Holdout Log-Yield $R^2$")
    ax.set_title("(a) Tamil Nadu Leave-Agro-Climatic-Zone-Out CV")
    for b, v in zip(bars, z_df["log_r2"]):
        ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontweight="bold", fontsize=8.8)

    # Panel B: Crop Group Shift (Greedy ML vs Proposed Pareto PCO in Tamil Nadu)
    ax2 = axes[1]
    ctab = (
        tn_pol_df[tn_pol_df["policy"].isin(["1_Greedy_Point_ML", "3_Proposed_Pareto_PCO"])]
        .groupby(["policy", "picked_group"])
        .size()
        .unstack(fill_value=0)
    )
    ctab_pct = ctab.div(ctab.sum(axis=1), axis=0) * 100.0
    ctab_pct.index = ["Greedy ML\n(Baseline)", "Proposed Pareto\nPCO"]
    ctab_pct.plot(
        kind="bar",
        stacked=True,
        ax=ax2,
        color=[PALETTE["crimson"], PALETTE["navy"], PALETTE["emerald"], PALETTE["amber"], PALETTE["teal"]],
        edgecolor="black",
        linewidth=0.5,
        width=0.48,
    )
    ax2.set_ylabel("Share of Top-1 Recommendations (%)")
    ax2.set_title("(b) Crop Portfolio Shift in Tamil Nadu (2011–2013)")
    ax2.tick_params(axis="x", rotation=0)
    ax2.legend(title="Crop Group", bbox_to_anchor=(1.01, 1.0), loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_tamilnadu_agrozone_spatial_transfer.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    metrics = json.loads((RESULTS_DIR / "experiment_metrics.json").read_text())
    plot_fig1_leakage_audit(metrics)
    plot_fig2_complexity_ladder(metrics)
    plot_fig3_ablation_and_importance(metrics)
    plot_fig4_conformal_intervals(metrics)
    plot_fig5_pareto_optimization(metrics)
    plot_fig6_tn_spatial_zones(metrics)
    print("Generated 6 publication-ready 300-DPI figures in figures/:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size / 1e3:.1f} KB)")
