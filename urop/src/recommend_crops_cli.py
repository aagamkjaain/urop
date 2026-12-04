"""
Interactive / Reproducible Inference Engine for the Predict-Conformalize-Optimize (PCO)
Climate-Smart Crop Planning System.

Usage examples:
  .venv/bin/python src/recommend_crops_cli.py --scale tamilnadu --location DHARMAPURI --season Kharif --scenario drought
  .venv/bin/python src/recommend_crops_cli.py --scale national --location Punjab --season Kharif --scenario normal
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

# Import PCOYieldEnsemble and ensure __main__ binding for universal joblib unpickling
from train_and_evaluate_pco import PCOYieldEnsemble, pareto_front_indices  # noqa: F401
from build_agriplan_dataset import CROP_AGRONOMY
setattr(sys.modules["__main__"], "PCOYieldEnsemble", PCOYieldEnsemble)

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


def generate_portfolio(scale: str, location: str, season: str, scenario: str = "normal") -> pd.DataFrame:
    if scale == "tamilnadu":
        panel = pd.read_csv(PROC_DIR / "agriplan_tamilnadu_panel.csv")
        model: PCOYieldEnsemble = joblib.load(MODELS_DIR / "pco_tamilnadu_model.joblib")
        loc_col = "District_Name"
        loc_val = location.upper()
    else:
        panel = pd.read_csv(PROC_DIR / "agriplan_india_panel.csv")
        model = joblib.load(MODELS_DIR / "pco_national_model.joblib")
        loc_col = "State"
        loc_val = location

    sub = panel[(panel[loc_col].str.lower() == loc_val.lower()) & (panel["Season"].str.lower() == season.lower())].copy()
    if sub.empty:
        avail_locs = sorted(panel[loc_col].unique().tolist())
        raise ValueError(f"No historical template found for {location} ({season}). Available: {avail_locs[:10]}...")

    # Take the most recent observed baseline row per candidate crop in this location-season
    latest = sub.sort_values("Crop_Year").groupby("Crop", as_index=False).tail(1).copy().reset_index(drop=True)

    # Apply climate scenario stress perturbation if requested
    if scenario == "drought":
        latest["season_precip_mm"] *= 0.72
        latest["spi_season"] = -1.35
        latest["temp_anomaly_c"] += 0.85
        latest["season_t2m_mean"] += 0.85
        latest["season_t2m_max"] += 1.20
        latest["season_soil_wetness"] *= 0.80
        latest["sowing_soil_wetness"] *= 0.82
        latest["season_et0_mm"] *= 1.07
        # Recompute FAO-56 effective green & blue water under drought
        p = latest["season_precip_mm"]
        p_eff = np.where(p < 250.0, p * (1250.0 - 0.8 * p) / 1250.0, 125.0 + 0.55 * p)
        green = np.minimum(latest["crop_etc_mm"], p_eff + 60.0 * latest["sowing_soil_wetness"])
        latest["blue_water_mm"] = np.maximum(0.0, latest["crop_etc_mm"] - green)

    pred_y, conf_lo, conf_hi, _, _ = model.predict_yield_with_intervals(latest)
    latest["pred_yield_t_ha"] = pred_y
    latest["conf90_low_t_ha"] = conf_lo
    latest["conf90_high_t_ha"] = conf_hi
    latest["expected_net_inr_ha"] = pred_y * latest["msp_inr_ton"] - latest["cult_cost_inr_ha"]
    latest["conf90_floor_net_inr_ha"] = conf_lo * latest["msp_inr_ton"] - latest["cult_cost_inr_ha"]

    # Compute Pareto Front & PCO Climate-Smart Score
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

    water_stress = float(np.clip(
        np.clip((sge - 60.0) / 60.0, 0.0, 1.0) + (0.35 if spi <= -0.6 else 0.0) + (0.25 if irrig < 45.0 else 0.0),
        0.0, 1.0
    ))
    lambda_w = 0.16 + 0.24 * water_stress
    w_wat = lambda_w
    w_res = 0.15 * lambda_w
    w_ret = max(0.0, 1.0 - w_wat - w_res)
    pco_score = w_ret * o1 + w_wat * o2 + w_res * o3
    if lambda_w > 0.05 and (sge >= 90.0 or (irrig < 40.0 and spi < -0.5)):
        pco_score -= np.where(latest["blue_water_mm"].values > 700.0, 0.45 * min(1.0, lambda_w / 0.35), 0.0)

    latest["pareto_optimal"] = pf_mask
    latest["pco_score"] = np.where(pf_mask, pco_score, pco_score - 0.15 * min(1.0, lambda_w / 0.35))
    latest = latest.sort_values("pco_score", ascending=False).reset_index(drop=True)
    return latest


def main() -> None:
    parser = argparse.ArgumentParser(description="AgriPlan-India PCO Crop Recommendation CLI")
    parser.add_argument("--scale", choices=["tamilnadu", "national"], default="tamilnadu")
    parser.add_argument("--location", default="DHARMAPURI")
    parser.add_argument("--season", default="Kharif")
    parser.add_argument("--scenario", choices=["normal", "drought"], default="drought")
    args = parser.parse_args()

    out = generate_portfolio(args.scale, args.location, args.season, args.scenario)
    sge = out["cgwb_sge_pct"].iloc[0]
    spi = out["spi_season"].iloc[0]
    print(f"\n================================================================================")
    print(f" PCO CLIMATE-SMART CROP RECOMMENDATION | {args.location} ({args.season}, {args.scenario.upper()})")
    print(f" CGWB Groundwater Extraction Stage: {sge:.1f}% | Seasonal SPI: {spi:+.2f}")
    print(f"================================================================================")
    cols = [
        "Crop", "crop_group", "pred_yield_t_ha", "conf90_low_t_ha", "conf90_high_t_ha",
        "blue_water_mm", "n_req_kg_ha", "conf90_floor_net_inr_ha", "pareto_optimal", "pco_score"
    ]
    disp = out[cols].head(6).copy()
    for c in ["pred_yield_t_ha", "conf90_low_t_ha", "conf90_high_t_ha", "pco_score"]:
        disp[c] = disp[c].round(2)
    disp["blue_water_mm"] = disp["blue_water_mm"].round(0)
    disp["conf90_floor_net_inr_ha"] = disp["conf90_floor_net_inr_ha"].round(0)
    print(disp.to_string(index=False))

    top1 = out.iloc[0]
    greedy1 = out.sort_values("expected_net_inr_ha", ascending=False).iloc[0]
    if top1["Crop"] != greedy1["Crop"]:
        saved_w = greedy1["blue_water_mm"] - top1["blue_water_mm"]
        print(f"\n[Counterfactual Explanation]:")
        print(
            f"  Recommended '{top1['Crop']}' ({top1['crop_group']}) over revenue-greedy '{greedy1['Crop']}' "
            f"because regional groundwater extraction is {sge:.1f}% and SPI={spi:+.2f}. "
            f"Switching saves {saved_w:.0f} mm/ha of blue irrigation water while guaranteeing "
            f"a 90%-confidence floor yield of {top1['conf90_low_t_ha']:.2f} t/ha."
        )


if __name__ == "__main__":
    main()
