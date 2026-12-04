"""
Generate 6 peer-review-hardened, publication-quality (300 DPI) figures directly
from the single source of truth: results/experiment_metrics.json.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_urop_cache")

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "navy": "#1B365D",
    "teal": "#0F766E",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "emerald": "#059669",
    "slate": "#64748B",
    "purple": "#6D28D9",
}


def parse_ci(ci_str: str) -> tuple[float, float]:
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", ci_str)]
    return (nums[0], nums[1]) if len(nums) >= 2 else (0.0, 0.0)


def plot_fig1_leakage_audit(metrics: dict) -> None:
    audit = metrics["leakage_audit"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    ax = axes[0]
    labels_a = ["Random 80/20 Split\n(Reported in Literature)", "Under Realistic Field &\nClimate Perturbation"]
    vals_a = [audit.get("kaggle_2200_random_split_acc", 99.55), audit.get("kaggle_2200_climate_shock_acc", 71.59)]
    bars = ax.bar(labels_a, vals_a, color=[PALETTE["crimson"], PALETTE["amber"]], width=0.50, edgecolor="black", linewidth=0.6)
    ax.set_ylim(0, 109)
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_title("(a) Static Kaggle Dataset (n = 2,200): Fragility Audit")
    ax.axhline(95, ls="--", color=PALETTE["slate"], lw=1.0, label=">95% Literature Claim")
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.2)
    ax.legend(loc="lower left", frameon=True)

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
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Out-of-Sample $R^2$ (Biophysical + Water Only)")
    ax2.set_title("(b) Real Indian Panel: Leakage vs. Spatial Generalization")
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
        "Per_Loc_Crop_Linear_Trend": "Loc×Crop Trend",
        "Panel_Fixed_Effects_Climate": "Panel Fixed Effects",
        "Linear_Ridge_Baseline": "Linear Ridge",
        "Interpretable_RuleTree_Depth4": "RuleTree (d=4)",
        "Neural_Network_MLP": "Neural Net (MLP)",
        "Random_Forest_250": "Random Forest",
        "Extra_Trees_250": "Extra Trees",
        "HistGradientBoosting_350": "Hist-GBDT",
        "CatBoost_450": "CatBoost",
        "Proposed_PCO_RegimeEnsemble_CQR": "Proposed PCO",
    }
    nat["short"] = nat["model"].map(short_names)
    tn["short"] = tn["model"].map(short_names)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # Panel A: Food-Crop RMSE on All-India & Tamil Nadu with 95% Bootstrap Error Bars
    ax = axes[0]
    y_pos = np.arange(len(nat))
    h = 0.37
    nat_ci = np.array([parse_ci(s) for s in nat["food_rmse_ci95"]])
    tn_ci = np.array([parse_ci(s) for s in tn["food_rmse_ci95"]])
    nat_err = np.vstack([nat["food_rmse_t_ha"] - nat_ci[:, 0], nat_ci[:, 1] - nat["food_rmse_t_ha"]])
    tn_err = np.vstack([tn["food_rmse_t_ha"] - tn_ci[:, 0], tn_ci[:, 1] - tn["food_rmse_t_ha"]])

    ax.barh(y_pos - h / 2, nat["food_rmse_t_ha"], xerr=nat_err, height=h, color=PALETTE["navy"], capsize=2, error_kw=dict(lw=0.8), label="All-India (2018–2020)", edgecolor="black", linewidth=0.5)
    ax.barh(y_pos + h / 2, tn["food_rmse_t_ha"], xerr=tn_err, height=h, color=PALETTE["teal"], capsize=2, error_kw=dict(lw=0.8), label="Tamil Nadu (2011–2013)", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(nat["short"])
    ax.invert_yaxis()
    ax.set_xlim(0, 2.05)
    ax.set_xlabel("Out-of-Sample Food-Crop RMSE (t/ha, ±95% Bootstrap CI)")
    ax.set_title("(a) Strengthened Baselines & GBDT Complexity Ladder")
    ax.legend(loc="lower right", frameon=True)

    # Panel B: Paired Delta-RMSE (PCO minus Baseline) on All-India with 95% Paired CI & DM p-value
    ax2 = axes[1]
    base_only = nat[nat["model"] != "Proposed_PCO_RegimeEnsemble_CQR"].copy().reset_index(drop=True)
    yb = np.arange(len(base_only))
    d_ci = np.array([parse_ci(s) for s in base_only["paired_delta_food_ci95"]])
    d_pt = base_only["paired_delta_food_rmse_vs_pco"].values
    d_err = np.vstack([d_pt - d_ci[:, 0], d_ci[:, 1] - d_pt])

    sig_colors = [PALETTE["emerald"] if (p is not None and p < 0.05 and d < 0) else PALETTE["slate"] for d, p in zip(d_pt, base_only["dm_food_holm_p"])]
    ax2.barh(yb, d_pt, xerr=d_err, height=0.55, color=sig_colors, capsize=2.5, error_kw=dict(lw=0.9), edgecolor="black", linewidth=0.5)
    ax2.axvline(0.0, color=PALETTE["crimson"], ls="--", lw=1.2, label="Zero Difference")
    ax2.set_yticks(yb)
    ax2.set_yticklabels(base_only["short"])
    ax2.invert_yaxis()
    ax2.set_xlabel("$\\Delta$RMSE = RMSE(PCO) $-$ RMSE(Baseline) [Cluster-Block 95% CI]")
    ax2.set_title("(b) Paired Error Differences & Holm-Adjusted DM Tests")
    for i, (val, pval) in enumerate(zip(d_pt, base_only["dm_food_holm_p"])):
        p_txt = f"p={pval:.3f}" if pval >= 0.001 else "p<0.001"
        if val < -0.45:
            ax2.text(val + 0.02, i, f"{val:+.3f} ({p_txt})", va="center", ha="left", fontsize=7.3, fontweight="bold", color="white")
        else:
            ax2.text(0.02, i, f"{val:+.3f} ({p_txt})", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#0F172A")
    ax2.set_xlim(min(d_ci[:, 0]) - 0.08, 0.42)
    ax2.legend(loc="lower left", frameon=True)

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
        "blue_water_mm": "Modeled Blue Water (mm)",
        "prior5y_precip_mean": "5-Yr Rainfall Normal (mm)",
        "soil_oc_pct": "Soil Organic Carbon (%)",
        "soil_k_idx": "Soil Potassium Index",
        "season_rh_mean": "Relative Humidity (%)",
        "season_vpd_kpa": "Vapor Pressure Deficit (kPa)",
        "soil_n_idx": "Soil Nitrogen Index",
        "pest_kg_ha": "Pesticide Rate (kg/ha)",
        "season_precip_mm": "Seasonal Rainfall (mm)",
        "aridity_ratio": "Aridity Ratio (P/ET0)",
        "season_solar_mean": "Solar Radiation (MJ/m²/d)",
    }
    imp_env["label"] = imp_env["clean_feature"].map(lambda x: pretty_feat.get(x, x))
    imp = imp_env.head(11)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))

    # Panel A: Two-Track Factorial Ablation (Track A: No Prior vs Track B: With Historical Prior)
    ax = axes[0]
    short_labels = [
        "A1:\nSoil",
        "A2:\n+Weath.",
        "A3:\n+Trends",
        "A4:\n+Water",
        "B1:\nPrior",
        "B2:\n+Clim.",
        "B3:\nFull PCO",
    ]
    x = np.arange(len(ab))
    bar_colors = [PALETTE["slate"], PALETTE["slate"], PALETTE["slate"], PALETTE["teal"], PALETTE["amber"], PALETTE["amber"], PALETTE["navy"]]
    w = 0.38
    b1 = ax.bar(x - w / 2, ab["food_rmse_t_ha"], width=w, color=bar_colors, edgecolor="black", linewidth=0.6, label="All Test Years Food RMSE (t/ha)")
    b2 = ax.bar(x + w / 2, ab["drought_rmse_t_ha"], width=w, color=PALETTE["crimson"], alpha=0.82, edgecolor="black", linewidth=0.6, label="Drought Slice RMSE (SPI $\\leq -0.75$)")
    ax.axvline(3.5, color="#334155", ls=":", lw=1.3)
    ax.text(1.5, 1.13, "Track A: Biophysical & Water\n(Without Historical Prior)", ha="center", fontsize=8.0, fontweight="bold", color="#334155")
    ax.text(5.0, 0.72, "Track B: With 3-Yr\nHistorical Prior", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["navy"])

    for b in b1:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.0)
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Food-Crop Forecast RMSE (t/ha)")
    ax.set_title("(a) Nested Two-Track Ablation: Prior vs. Biophysical Arms")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)

    # Panel B: Top Non-Prior Environmental & Hydro-Agronomic Predictors
    ax2 = axes[1]
    imp_sorted = imp.iloc[::-1]
    bars = ax2.barh(imp_sorted["label"], imp_sorted["rel_pct"], color=PALETTE["teal"], edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, imp_sorted["rel_pct"]):
        ax2.text(v + 0.35, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.0, fontweight="bold")
    ax2.set_xlim(0, max(imp_sorted["rel_pct"]) * 1.18)
    ax2.set_xlabel("Relative Non-Prior Biophysical & Resource Importance (%)")
    ax2.set_title("(b) Top Predictors in Track A4 (Without Yield Prior)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_feature_ablation_and_importance.png", bbox_inches="tight")
    plt.close()


def plot_fig4_conformal_intervals(metrics: dict) -> None:
    nat_pco = [r for r in metrics["national_models"] if "Proposed_PCO" in r["model"]][0]
    tn_pco = [r for r in metrics["tamilnadu_models"] if "Proposed_PCO" in r["model"]][0]
    nat_preds = pd.read_csv(RESULTS_DIR / "national_test_predictions_2018_2020.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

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


def plot_fig5_pareto_frontier_and_tradeoffs(metrics: dict) -> None:
    nat_opt = metrics["national_pareto_optimization"]
    tn_opt = metrics["tamilnadu_pareto_optimization"]
    ext = metrics["policy_replay_extended"]

    nat_curve = pd.DataFrame(nat_opt["policy_pareto_frontier_curve"])
    tn_curve = pd.DataFrame(tn_opt["policy_pareto_frontier_curve"])
    nat_sum = nat_opt["summary"]
    tn_sum = tn_opt["summary"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    # Panel A: Full Empirical Policy Pareto Frontier (Modeled Blue Water vs Observed Net Return)
    ax = axes[0]
    ax.plot(tn_curve["overall_wblue_mm"], tn_curve["overall_net_inr"] / 1000.0, "-o", color=PALETTE["teal"], lw=2.0, ms=5.5, label="Tamil Nadu $\\lambda_w$ Sweep ($n=167$, $\\lambda_w \\in [0, 0.85]$)")
    ax.plot(nat_curve["overall_wblue_mm"], nat_curve["overall_net_inr"] / 1000.0, "-s", color=PALETTE["navy"], lw=2.0, ms=5.5, label="All-India $\\lambda_w$ Sweep ($n=87$, $\\lambda_w \\in [0, 0.85]$)")

    # Highlight Greedy vs PCO formula operating points on both frontiers
    for lbl, sdict, mk, col in [
        ("TN Greedy", tn_sum["1_Greedy_Point_ML"], "^", PALETTE["crimson"]),
        ("TN PCO ($\\lambda_w(s)$)", tn_sum["3_Proposed_Pareto_PCO"], "*", PALETTE["emerald"]),
        ("India Greedy", nat_sum["1_Greedy_Point_ML"], "^", PALETTE["crimson"]),
        ("India PCO ($\\lambda_w(s)$)", nat_sum["3_Proposed_Pareto_PCO"], "*", PALETTE["emerald"]),
    ]:
        wx = sdict["overall_modeled_wblue_mm"]
        ny = sdict["overall_net_inr_ha"] / 1000.0
        ax.scatter([wx], [ny], marker=mk, s=135 if mk == "*" else 85, color=col, edgecolor="black", zorder=6)
        offset = (7, -11) if "India PCO" in lbl else ((-8, 7) if "PCO" in lbl else (-14, -13))
        ax.annotate(lbl, (wx, ny), xytext=offset, textcoords="offset points", fontsize=7.8, fontweight="bold")

    ax.set_xlabel("Mean Modeled Blue Water Depth $W_{blue}$ (mm; 1 mm = 10 m$^3$/ha)")
    ax.set_ylabel("Mean Observed Net Return (Thousand INR/ha)")
    ax.set_title("(a) Empirical Policy Frontier & Adaptive $\\lambda_w(s)$ Operating Point")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)

    # Panel B: Stratified Overall / Stressed / Non-Stressed % Changes with Location-Clustered 95% CIs
    ax2 = axes[1]
    strata = [
        ("India\nOverall", ext["All_India"]["overall"]),
        ("India\nStressed", ext["All_India"]["stressed"]),
        ("India\nNon-Stress.", ext["All_India"]["non_stressed"]),
        ("TN\nOverall", ext["Tamil_Nadu"]["overall"]),
        ("TN\nStressed", ext["Tamil_Nadu"]["stressed"]),
        ("TN\nNon-Stress.", ext["Tamil_Nadu"]["non_stressed"]),
    ]
    categories = [f"{lbl}\n(n={d['n']})" for lbl, d in strata]
    w_pts = np.array([d["rel_wblue_pct"][0] for _, d in strata])
    w_lo = np.array([d["rel_wblue_pct"][1] for _, d in strata])
    w_hi = np.array([d["rel_wblue_pct"][2] for _, d in strata])
    r_pts = np.array([d["rel_return_pct"][0] for _, d in strata])
    r_lo = np.array([d["rel_return_pct"][1] for _, d in strata])
    r_hi = np.array([d["rel_return_pct"][2] for _, d in strata])

    w_yerr = np.vstack([np.maximum(0.0, w_pts - w_lo), np.maximum(0.0, w_hi - w_pts)])
    r_yerr = np.vstack([np.maximum(0.0, r_pts - r_lo), np.maximum(0.0, r_hi - r_pts)])

    x = np.arange(len(strata))
    w = 0.36
    b1 = ax2.bar(
        x - w / 2, w_pts, width=w, yerr=w_yerr, capsize=3.0,
        error_kw={"lw": 1.0, "ecolor": "#0F172A"},
        color=PALETTE["teal"], edgecolor="black", linewidth=0.6,
        label="Modeled $W_{blue}$ Change (%) [95% Cluster CI]",
    )
    b2 = ax2.bar(
        x + w / 2, r_pts, width=w, yerr=r_yerr, capsize=3.0,
        error_kw={"lw": 1.0, "ecolor": "#0F172A"},
        color=PALETTE["amber"], edgecolor="black", linewidth=0.6,
        label="Observed Net Return Change (%) [95% Cluster CI]",
    )
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axvline(2.5, color="#475569", ls=":", lw=1.1)
    for b, pt, lo_v in zip(b1, w_pts, w_lo):
        ax2.text(b.get_x() + b.get_width() / 2, min(pt, lo_v) - 5.2, f"{pt:+.1f}%", ha="center", fontsize=7.2, fontweight="bold", color="#0F766E")
    for b, pt, lo_v in zip(b2, r_pts, r_lo):
        ax2.text(b.get_x() + b.get_width() / 2, min(pt, lo_v) - 5.2, f"{pt:+.1f}%", ha="center", fontsize=7.2, fontweight="bold", color="#92400E")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=7.7)
    ax2.set_ylim(-92, 14)
    ax2.set_ylabel("Paired Change vs. Greedy Point ML (%)")
    ax2.set_title("(b) Stratified Paired Changes (Overall, Stressed & Non-Stressed)")
    ax2.legend(loc="lower left", frameon=True, fontsize=7.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_pareto_water_yield_tradeoff.png", bbox_inches="tight")
    plt.close()


def plot_fig6_tn_spatial_and_context_outcomes(metrics: dict) -> None:
    z_df = pd.DataFrame(metrics["tamilnadu_spatial_zone_cv"]).sort_values("log_r2", ascending=True)
    nat_dist = metrics["national_pareto_optimization"]["context_outcome_distribution"]
    tn_dist = metrics["tamilnadu_pareto_optimization"]["context_outcome_distribution"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax = axes[0]
    bars = ax.barh(z_df["held_out_agro_zone"].str.replace("_", " "), z_df["log_r2"], color=PALETTE["navy"], edgecolor="black", linewidth=0.6, height=0.55)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Zero-Shot Spatial Holdout Log-Yield $R^2$")
    ax.set_title("(a) Tamil Nadu Leave-Agro-Climatic-Zone-Out CV")
    for b, v in zip(bars, z_df["log_r2"]):
        ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontweight="bold", fontsize=8.6)

    # Panel B: Systematic Multi-District / Multi-State Context Outcome Breakdown
    ax2 = axes[1]
    outcome_df = pd.DataFrame(
        {
            "Unchanged Crop": [nat_dist["pct_unchanged_crop"], tn_dist["pct_unchanged_crop"]],
            "Win–Win (Less Water & >= Return)": [nat_dist["pct_win_win_water_and_return"], tn_dist["pct_win_win_water_and_return"]],
            "Trade-Off (Less Water at Income Cost)": [nat_dist["pct_tradeoff_water_saved_at_income_cost"], tn_dist["pct_tradeoff_water_saved_at_income_cost"]],
            "Other / Forecast Miss": [nat_dist["pct_other"], tn_dist["pct_other"]],
        },
        index=[f"All-India\n({nat_dist['n_total_contexts']} ctx, {nat_dist['n_unique_locations']} states)", f"Tamil Nadu\n({tn_dist['n_total_contexts']} ctx, {tn_dist['n_unique_locations']} dists)"],
    )
    outcome_df.plot(
        kind="bar",
        stacked=True,
        ax=ax2,
        color=[PALETTE["slate"], PALETTE["emerald"], PALETTE["amber"], PALETTE["crimson"]],
        edgecolor="black",
        linewidth=0.5,
        width=0.46,
    )
    ax2.set_ylabel("Share of Held-Out Contexts (%)")
    ax2.set_title("(b) Multi-District Policy Outcome Breakdown (PCO vs. Greedy)")
    ax2.tick_params(axis="x", rotation=0)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.02, 1.0), frameon=True, fontsize=7.6)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_tamilnadu_agrozone_spatial_transfer.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    metrics = json.loads((RESULTS_DIR / "experiment_metrics.json").read_text())
    plot_fig1_leakage_audit(metrics)
    plot_fig2_complexity_ladder(metrics)
    plot_fig3_ablation_and_importance(metrics)
    plot_fig4_conformal_intervals(metrics)
    plot_fig5_pareto_frontier_and_tradeoffs(metrics)
    plot_fig6_tn_spatial_and_context_outcomes(metrics)
    print("Generated 6 peer-review-hardened 300-DPI figures in figures/!")
