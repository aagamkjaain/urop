"""
Interactive Streamlit Decision-Support Dashboard for the Predict-Conformalize-Optimize (PCO)
Climate-Smart Crop Planning System.

Launch command:
  .venv/bin/streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_and_evaluate_pco import PCOYieldEnsemble, pareto_front_indices  # noqa: E402
setattr(sys.modules["__main__"], "PCOYieldEnsemble", PCOYieldEnsemble)

PROC_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"

st.set_page_config(
    page_title="AgriPlan-India | PCO Climate-Smart Crop Planner",
    page_icon="🌾",
    layout="wide",
)


@st.cache_resource
def load_models() -> tuple[PCOYieldEnsemble, PCOYieldEnsemble]:
    tn_m = joblib.load(MODELS_DIR / "pco_tamilnadu_model.joblib")
    nat_m = joblib.load(MODELS_DIR / "pco_national_model.joblib")
    return tn_m, nat_m


@st.cache_data
def load_panels_and_metrics() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    tn_df = pd.read_csv(PROC_DIR / "agriplan_tamilnadu_panel.csv")
    nat_df = pd.read_csv(PROC_DIR / "agriplan_india_panel.csv")
    metrics = json.loads((RESULTS_DIR / "experiment_metrics.json").read_text())
    return tn_df, nat_df, metrics


def cgwb_status_label(sge: float) -> str:
    if sge >= 100.0:
        return f"Over-Exploited ({sge:.1f}%)"
    if sge >= 90.0:
        return f"Critical ({sge:.1f}%)"
    if sge >= 70.0:
        return f"Semi-Critical ({sge:.1f}%)"
    return f"Safe ({sge:.1f}%)"


def run_pco_simulation(
    panel: pd.DataFrame,
    model: PCOYieldEnsemble,
    loc_col: str,
    location: str,
    season: str,
    rain_mult: float,
    temp_delta: float,
    spi_override: float | None,
) -> pd.DataFrame:
    sub = panel[(panel[loc_col] == location) & (panel["Season"] == season)].copy()
    latest = sub.sort_values("Crop_Year").groupby("Crop", as_index=False).tail(1).copy().reset_index(drop=True)

    # Apply interactive climate perturbation
    latest["season_precip_mm"] = latest["season_precip_mm"] * rain_mult
    latest["season_t2m_mean"] = latest["season_t2m_mean"] + temp_delta
    latest["season_t2m_max"] = latest["season_t2m_max"] + 1.25 * temp_delta
    latest["temp_anomaly_c"] = latest["temp_anomaly_c"] + temp_delta
    if spi_override is not None:
        latest["spi_season"] = spi_override
    if rain_mult < 1.0:
        wet_scale = max(0.55, rain_mult ** 0.65)
        latest["season_soil_wetness"] *= wet_scale
        latest["sowing_soil_wetness"] *= wet_scale
    if temp_delta > 0:
        latest["season_et0_mm"] *= (1.0 + 0.045 * temp_delta)

    # Recompute FAO-56 effective green & blue irrigation water under scenario
    p = latest["season_precip_mm"]
    p_eff = np.where(p < 250.0, p * (1250.0 - 0.8 * p) / 1250.0, 125.0 + 0.55 * p)
    duration_scale = np.clip(latest["duration_days"] / 135.0, 0.55, 2.20)
    percol = np.where(latest["Crop"] == "Rice", 220.0, np.where(latest["Crop"] == "Sugarcane", 180.0, 0.0))
    latest["crop_etc_mm"] = latest["kc_season"] * latest["season_et0_mm"] * duration_scale + percol
    green = np.minimum(latest["crop_etc_mm"], p_eff + 60.0 * latest["sowing_soil_wetness"])
    latest["blue_water_mm"] = np.maximum(0.0, latest["crop_etc_mm"] - green)

    pred_y, conf_lo, conf_hi, _, _ = model.predict_yield_with_intervals(latest)
    latest["pred_yield_t_ha"] = pred_y
    latest["conf90_low_t_ha"] = conf_lo
    latest["conf90_high_t_ha"] = conf_hi
    latest["expected_net_inr_ha"] = pred_y * latest["msp_inr_ton"] - latest["cult_cost_inr_ha"]
    latest["conf90_floor_net_inr_ha"] = conf_lo * latest["msp_inr_ton"] - latest["cult_cost_inr_ha"]

    sge = float(latest["cgwb_sge_pct"].iloc[0])
    irrig = float(latest["irrig_pct"].iloc[0])
    spi = float(latest["spi_season"].iloc[0])
    unc_ratio = (conf_hi - conf_lo) / np.maximum(0.1, pred_y)
    resilience = latest["drought_tol"].values - 0.25 * unc_ratio

    def norm01(arr: np.ndarray) -> np.ndarray:
        rng_v = np.ptp(arr)
        return (arr - np.min(arr)) / rng_v if rng_v > 1e-9 else np.ones_like(arr)

    o1 = norm01(latest["conf90_floor_net_inr_ha"].values)
    o2 = norm01(-latest["blue_water_mm"].values)
    o3 = norm01(resilience)
    pf_mask = pareto_front_indices(np.column_stack([o1, o2, o3]))

    water_stress = float(
        np.clip(
            np.clip((sge - 60.0) / 60.0, 0.0, 1.0)
            + (0.35 if spi <= -0.6 else 0.0)
            + (0.25 if irrig < 45.0 else 0.0),
            0.0,
            1.0,
        )
    )
    lambda_w = 0.16 + 0.24 * water_stress
    w_wat = lambda_w
    w_res = 0.15 * lambda_w
    w_ret = max(0.0, 1.0 - w_wat - w_res)
    pco_score = w_ret * o1 + w_wat * o2 + w_res * o3
    if lambda_w > 0.05 and (sge >= 90.0 or (irrig < 40.0 and spi < -0.5)):
        pco_score -= np.where(latest["blue_water_mm"].values > 700.0, 0.45 * min(1.0, lambda_w / 0.35), 0.0)

    latest["pareto_optimal"] = pf_mask
    latest["pco_score"] = np.where(pf_mask, pco_score, pco_score - 0.15 * min(1.0, lambda_w / 0.35))
    return latest.sort_values("pco_score", ascending=False).reset_index(drop=True)


def main() -> None:
    tn_model, nat_model = load_models()
    tn_df, nat_df, metrics = load_panels_and_metrics()

    st.title("🌾 AgriPlan-India: Predict–Conformalize–Optimize (PCO) DSS")
    st.caption(
        "Aquifer-Constrained, Spatio-Temporally Validated Machine Learning for Climate-Smart Crop Planning "
        "(Modeled FAO-56 W_blue vs. Conformal Floor Return | UROP ID: UR2627CI016)"
    )

    with st.sidebar:
        st.header("⚙️ Pre-Sowing Field Context")
        scale_label = st.radio(
            "Geographic Scale",
            ["Tamil Nadu District (30 Districts)", "All-India State (19 States)"],
            index=0,
        )
        if scale_label.startswith("Tamil"):
            active_df, active_model, loc_col = tn_df, tn_model, "District_Name"
            locs = sorted(active_df[loc_col].unique().tolist())
            default_idx = locs.index("DHARMAPURI") if "DHARMAPURI" in locs else 0
        else:
            active_df, active_model, loc_col = nat_df, nat_model, "State"
            locs = sorted(active_df[loc_col].unique().tolist())
            default_idx = locs.index("Punjab") if "Punjab" in locs else 0

        location = st.selectbox("Select District / State", locs, index=default_idx)
        avail_seasons = sorted(active_df[active_df[loc_col] == location]["Season"].unique().tolist())
        default_s = avail_seasons.index("Kharif") if "Kharif" in avail_seasons else 0
        season = st.selectbox("Cropping Season", avail_seasons, index=default_s)

        st.divider()
        st.subheader("🌦️ Monsoon & Climate Scenario")
        preset = st.selectbox(
            "Climate Stress Preset",
            [
                "Severe Monsoon Drought + Heatwave",
                "Moderate Monsoon Deficit",
                "Normal Historical Baseline",
                "Custom Sliders",
            ],
            index=0,
        )
        if preset == "Severe Monsoon Drought + Heatwave":
            rain_mult, temp_delta, spi_val = 0.72, 0.90, -1.35
        elif preset == "Moderate Monsoon Deficit":
            rain_mult, temp_delta, spi_val = 0.85, 0.45, -0.80
        elif preset == "Normal Historical Baseline":
            rain_mult, temp_delta, spi_val = 1.00, 0.00, None
        else:
            rain_mult = st.slider("Seasonal Rainfall Multiplier", 0.50, 1.40, 0.78, 0.02)
            temp_delta = st.slider("Temperature Anomaly (+°C)", -0.5, 2.5, 0.8, 0.1)
            spi_val = st.slider("Seasonal SPI Drought Index", -2.5, 2.0, -1.1, 0.1)

    tab1, tab2, tab3 = st.tabs([
        "🎯 Live Pre-Sowing PCO Planner",
        "📈 Paper Experiments & Validation",
        "🔍 Realized Tamil Nadu Counterfactuals",
    ])

    with tab1:
        portfolio = run_pco_simulation(
            active_df, active_model, loc_col, location, season, rain_mult, temp_delta, spi_val
        )
        top1 = portfolio.iloc[0]
        greedy1 = portfolio.sort_values("expected_net_inr_ha", ascending=False).iloc[0]
        sge = float(top1["cgwb_sge_pct"])
        spi_now = float(top1["spi_season"])
        water_saved = float(greedy1["blue_water_mm"] - top1["blue_water_mm"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Top-1 PCO Climate-Smart Crop",
            f"{top1['Crop']}",
            f"{top1['crop_group']} • Score {top1['pco_score']:.2f}",
        )
        c2.metric(
            "90% Conformal Yield Bound",
            f"{top1['pred_yield_t_ha']:.2f} t/ha",
            f"[{top1['conf90_low_t_ha']:.2f}, {top1['conf90_high_t_ha']:.2f}] t/ha (90% CI)",
            delta_color="off",
        )
        c3.metric(
            "Blue Irrigation Depth",
            f"{top1['blue_water_mm']:.0f} mm",
            f"{-water_saved:+.0f} mm ({-water_saved*10:+,.0f} m³/ha) vs Greedy ({greedy1['Crop']})" if water_saved != 0 else "Matches Greedy Minimum",
            delta_color="inverse",
        )
        c4.metric(
            "CGWB Aquifer Status",
            cgwb_status_label(sge),
            f"SPI: {spi_now:+.2f} | Irrig: {top1['irrig_pct']:.0f}%",
            delta_color="off",
        )

        if top1["Crop"] != greedy1["Crop"]:
            st.success(
                f"**Actionable Counterfactual Advisory:** PCO recommends **{top1['Crop']} ({top1['crop_group']})** "
                f"instead of revenue-greedy **{greedy1['Crop']}** because **{location}** has a CGWB groundwater "
                f"extraction stage of **{sge:.1f}%** and seasonal **SPI = {spi_now:+.2f}**. Switching saves "
                f"Switching saves **{water_saved:,.0f} mm ({water_saved*10:,.0f} m³/ha)** of modeled blue irrigation water and "
                f"**{greedy1['n_req_kg_ha'] - top1['n_req_kg_ha']:+.0f} kg/ha** of synthetic nitrogen while protecting a "
                f"90%-confidence floor yield of **{top1['conf90_low_t_ha']:.2f} t/ha**."
            )
        else:
            st.info(
                f"**Balanced Optimal Choice:** **{top1['Crop']}** simultaneously maximizes expected return and satisfies "
                f"regional water and 90% conformal downside safety bounds in **{location} ({season})**."
            )

        col_l, col_r = st.columns(2)
        with col_l:
            plot_df = portfolio[portfolio["Crop"] != "Sugarcane"].copy() if len(portfolio) > 3 else portfolio.copy()
            plot_df["Pareto Status"] = np.where(plot_df["pareto_optimal"], "Pareto-Optimal Front", "Dominated Option")
            fig_p = px.scatter(
                plot_df,
                x="blue_water_mm",
                y="conf90_floor_net_inr_ha",
                color="crop_group",
                symbol="Pareto Status",
                text="Crop",
                size=np.maximum(12, plot_df["pco_score"] * 28),
                labels={
                    "blue_water_mm": "Blue Irrigation Demand W_blue (mm/ha)",
                    "conf90_floor_net_inr_ha": "90% Conformal Floor Net Return (INR/ha)",
                    "crop_group": "Crop Group",
                },
                title=f"Multi-Objective Water–Return Pareto Front ({location}, {season})",
            )
            fig_p.update_traces(textposition="top center")
            fig_p.add_vline(x=700, line_dash="dash", line_color="crimson", annotation_text="CGWB 700mm Gate")
            fig_p.update_layout(height=420)
            st.plotly_chart(fig_p, width="stretch")

        with col_r:
            ci_df = portfolio[portfolio["Crop"] != "Sugarcane"].copy() if len(portfolio) > 3 else portfolio.copy()
            fig_ci = go.Figure()
            fig_ci.add_trace(
                go.Bar(
                    x=ci_df["Crop"],
                    y=ci_df["pred_yield_t_ha"],
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=ci_df["conf90_high_t_ha"] - ci_df["pred_yield_t_ha"],
                        arrayminus=ci_df["pred_yield_t_ha"] - ci_df["conf90_low_t_ha"],
                        thickness=1.8,
                        width=6,
                    ),
                    marker_color="#0F766E",
                    name="Predicted Yield ± 90% CQR Bound",
                )
            )
            fig_ci.update_layout(
                title="Split Conformal 90% Yield Prediction Intervals (t/ha)",
                xaxis_title="Candidate Crop",
                yaxis_title="Yield (t/ha)",
                height=420,
            )
            st.plotly_chart(fig_ci, width="stretch")

        st.subheader("📋 Ranked Candidate Crop Portfolio & Resource Prescriptions")
        disp_cols = [
            "Crop", "crop_group", "pareto_optimal", "pco_score",
            "pred_yield_t_ha", "conf90_low_t_ha", "conf90_high_t_ha",
            "blue_water_mm", "green_water_mm", "n_req_kg_ha",
            "expected_net_inr_ha", "conf90_floor_net_inr_ha",
        ]
        st.dataframe(
            portfolio[disp_cols].style.format({
                "pco_score": "{:.3f}",
                "pred_yield_t_ha": "{:.2f}",
                "conf90_low_t_ha": "{:.2f}",
                "conf90_high_t_ha": "{:.2f}",
                "blue_water_mm": "{:.0f}",
                "green_water_mm": "{:.0f}",
                "n_req_kg_ha": "{:.0f}",
                "expected_net_inr_ha": "₹{:,.0f}",
                "conf90_floor_net_inr_ha": "₹{:,.0f}",
            }),
            width="stretch",
        )
        st.download_button(
            "⬇️ Download Portfolio CSV Report",
            data=portfolio[disp_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"PCO_Recommendation_{location}_{season}.csv",
            mime="text/csv",
        )

    with tab2:
        st.subheader("Reproducible Empirical Benchmarks (Unseen Temporal & Spatial Splits)")
        st.image(str(FIG_DIR / "fig0_pco_architecture.png"), caption="Proposed 4-Stage PCO System Architecture")
        g1, g2 = st.columns(2)
        g1.image(str(FIG_DIR / "fig1_leakage_and_validation_gap.png"), caption="Experiment 1: Perturbation Fragility & Spatial CV Audit")
        g2.image(str(FIG_DIR / "fig2_model_complexity_ladder.png"), caption="Experiment 2: 10-Baseline Ladder & Holm-Adjusted Cluster-DM Tests")
        g3, g4 = st.columns(2)
        g3.image(str(FIG_DIR / "fig3_feature_ablation_and_importance.png"), caption="Experiment 3: Nested Two-Track Feature Ablation")
        g4.image(str(FIG_DIR / "fig4_conformal_prediction_intervals.png"), caption="Experiment 4: Split Conformal CQR Calibration")
        g5, g6 = st.columns(2)
        g5.image(str(FIG_DIR / "fig5_pareto_water_yield_tradeoff.png"), caption="Experiment 5: Policy Frontier & Stratified Paired 95% CIs")
        g6.image(str(FIG_DIR / "fig6_tamilnadu_agrozone_spatial_transfer.png"), caption="Tamil Nadu Agro-Climatic Zone Spatial Transfer & Outcome Shares")

    with tab3:
        st.subheader("All 167 Unseen Tamil Nadu District–Season Replay Contexts (2011–2013 Drought Window)")
        dist_stats = metrics["tamilnadu_pareto_optimization"]["context_outcome_distribution"]
        tn_tail = metrics["policy_replay_extended"]["Tamil_Nadu"]["loss_distribution_all_contexts"]
        st.info(
            f"**Multi-District Distribution ({dist_stats['n_unique_locations']} Tamil Nadu districts, "
            f"n={dist_stats['n_total_contexts']} contexts):** {dist_stats['pct_unchanged_crop']}% Unchanged Crop | "
            f"{dist_stats['pct_win_win_water_and_return']}% Win–Win (Less Water & >= Return) | "
            f"{dist_stats['pct_tradeoff_water_saved_at_income_cost']}% Explicit Trade-Off | "
            f"{dist_stats['pct_other']}% Forecast Miss | "
            f"Loss > ₹50k/ha: {tn_tail['share_loss_gt_50k_pct']}% (p90 loss ₹{tn_tail['p90_loss_inr']:,.0f}/ha, worst ₹{tn_tail['worst_case_loss_inr']:,.0f}/ha)"
        )
        cf_df = pd.DataFrame(metrics["tamilnadu_pareto_optimization"]["all_context_comparisons"])
        st.dataframe(cf_df, width="stretch")


if __name__ == "__main__":
    main()
