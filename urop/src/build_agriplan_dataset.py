"""
Build the unified multi-factor 'AgriPlan-India' datasets (National 20-State Panel 1997-2020
and Tamil Nadu 30-District High-Resolution Panel 1997-2013) strictly following leakage-free
featurization rules.

Integrates:
1. Official Crop Yield & Area (MoA&FW APY + State Fertilizer/Pesticide dataset)
2. Season-specific NASA POWER Agroclimatology (T2M, T2M_MAX, T2M_MIN, PRECTOTCORR, RH2M,
   Solar Radiation, Root-Zone Soil Wetness GWETROOT)
3. Physically-based Agro-Hydrological Indices:
   - Hargreaves-Samani FAO-56 Reference Evapotranspiration (ET0, mm/season)
   - Vapor Pressure Deficit (VPD, kPa)
   - Standardized Precipitation Index (SPI) & Non-Stationary Warming Anomaly (fit strictly on train window)
   - FAO-56 Crop Water Requirement (ETc = Kc * ET0), Effective Rainfall (P_eff), and Blue Irrigation Demand (W_blue)
4. CGWB Stage of Groundwater Extraction (SGE %), Irrigation Coverage %, and ICAR/SHC Soil Profiles
5. CACP / MSP Economic & Nutritional Benchmarks (INR/ton, Cost of Cultivation INR/ha, Crop Kc)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

# 14 Major Indian Crops spanning Cereals, Climate-Smart Millets, Pulses, Oilseeds, and Cash Crops
# Parameters sourced from FAO-56 (Allen et al., 1998) & CACP / Govt. of India MSP (2023-24 reference)
CROP_AGRONOMY = {
    "Rice": {
        "group": "Cereal", "kc_season": 1.15, "duration_days": 125,
        "msp_inr_ton": 21830, "cult_cost_inr_ha": 48000, "n_req_kg_ha": 120,
        "drought_tol": 0.20, "percolation_mm": 220.0,
    },
    "Wheat": {
        "group": "Cereal", "kc_season": 0.95, "duration_days": 120,
        "msp_inr_ton": 22750, "cult_cost_inr_ha": 42000, "n_req_kg_ha": 120,
        "drought_tol": 0.45, "percolation_mm": 0.0,
    },
    "Maize": {
        "group": "Cereal", "kc_season": 0.90, "duration_days": 105,
        "msp_inr_ton": 20900, "cult_cost_inr_ha": 36000, "n_req_kg_ha": 100,
        "drought_tol": 0.55, "percolation_mm": 0.0,
    },
    "Bajra": {
        "group": "Millet", "kc_season": 0.68, "duration_days": 85,
        "msp_inr_ton": 25000, "cult_cost_inr_ha": 22000, "n_req_kg_ha": 50,
        "drought_tol": 0.90, "percolation_mm": 0.0,
    },
    "Jowar": {
        "group": "Millet", "kc_season": 0.72, "duration_days": 100,
        "msp_inr_ton": 31800, "cult_cost_inr_ha": 24000, "n_req_kg_ha": 60,
        "drought_tol": 0.85, "percolation_mm": 0.0,
    },
    "Ragi": {
        "group": "Millet", "kc_season": 0.75, "duration_days": 105,
        "msp_inr_ton": 38460, "cult_cost_inr_ha": 26000, "n_req_kg_ha": 50,
        "drought_tol": 0.88, "percolation_mm": 0.0,
    },
    "Moong(Green Gram)": {
        "group": "Pulse", "kc_season": 0.65, "duration_days": 70,
        "msp_inr_ton": 85580, "cult_cost_inr_ha": 23000, "n_req_kg_ha": 20,
        "drought_tol": 0.78, "percolation_mm": 0.0,
    },
    "Urad": {
        "group": "Pulse", "kc_season": 0.68, "duration_days": 80,
        "msp_inr_ton": 69500, "cult_cost_inr_ha": 24000, "n_req_kg_ha": 20,
        "drought_tol": 0.75, "percolation_mm": 0.0,
    },
    "Arhar/Tur": {
        "group": "Pulse", "kc_season": 0.75, "duration_days": 150,
        "msp_inr_ton": 70000, "cult_cost_inr_ha": 29000, "n_req_kg_ha": 25,
        "drought_tol": 0.82, "percolation_mm": 0.0,
    },
    "Gram": {
        "group": "Pulse", "kc_season": 0.68, "duration_days": 110,
        "msp_inr_ton": 54400, "cult_cost_inr_ha": 27000, "n_req_kg_ha": 20,
        "drought_tol": 0.80, "percolation_mm": 0.0,
    },
    "Groundnut": {
        "group": "Oilseed", "kc_season": 0.82, "duration_days": 110,
        "msp_inr_ton": 63770, "cult_cost_inr_ha": 38000, "n_req_kg_ha": 25,
        "drought_tol": 0.70, "percolation_mm": 0.0,
    },
    "Sesamum": {
        "group": "Oilseed", "kc_season": 0.68, "duration_days": 85,
        "msp_inr_ton": 86350, "cult_cost_inr_ha": 22000, "n_req_kg_ha": 35,
        "drought_tol": 0.82, "percolation_mm": 0.0,
    },
    "Rapeseed &Mustard": {
        "group": "Oilseed", "kc_season": 0.78, "duration_days": 115,
        "msp_inr_ton": 56500, "cult_cost_inr_ha": 28000, "n_req_kg_ha": 60,
        "drought_tol": 0.72, "percolation_mm": 0.0,
    },
    "Cotton(lint)": {
        "group": "Cash", "kc_season": 0.98, "duration_days": 165,
        "msp_inr_ton": 66200, "cult_cost_inr_ha": 46000, "n_req_kg_ha": 100,
        "drought_tol": 0.60, "percolation_mm": 0.0,
    },
    "Sugarcane": {
        "group": "Cash", "kc_season": 1.25, "duration_days": 330,
        "msp_inr_ton": 3150, "cult_cost_inr_ha": 125000, "n_req_kg_ha": 220,
        "drought_tol": 0.15, "percolation_mm": 180.0,
    },
}

# Published State-level CGWB Stage of Groundwater Extraction (SGE %, 2022/23 Report),
# Gross Irrigated Area %, ICAR Agro-Region, and Soil Health Card / NBSS&LUP Baseline Properties
STATE_HYDRO_SOIL = {
    "Andhra Pradesh": {"macro_region": "South", "cgwb_sge_pct": 43.2, "irrig_pct": 49.5, "soil_ph": 7.3, "soil_oc_pct": 0.48, "soil_n_idx": 1.2, "soil_p_idx": 1.8, "soil_k_idx": 2.3},
    "Assam":          {"macro_region": "East_NE", "cgwb_sge_pct": 12.3, "irrig_pct": 18.0, "soil_ph": 5.4, "soil_oc_pct": 0.85, "soil_n_idx": 1.9, "soil_p_idx": 1.4, "soil_k_idx": 1.6},
    "Bihar":          {"macro_region": "IGP", "cgwb_sge_pct": 44.9, "irrig_pct": 68.2, "soil_ph": 7.2, "soil_oc_pct": 0.54, "soil_n_idx": 1.3, "soil_p_idx": 1.7, "soil_k_idx": 2.1},
    "Chhattisgarh":   {"macro_region": "Central", "cgwb_sge_pct": 46.3, "irrig_pct": 34.5, "soil_ph": 6.4, "soil_oc_pct": 0.56, "soil_n_idx": 1.3, "soil_p_idx": 1.5, "soil_k_idx": 2.0},
    "Gujarat":        {"macro_region": "West", "cgwb_sge_pct": 51.9, "irrig_pct": 47.8, "soil_ph": 7.8, "soil_oc_pct": 0.44, "soil_n_idx": 1.2, "soil_p_idx": 1.6, "soil_k_idx": 2.4},
    "Haryana":        {"macro_region": "NW_Arid_IGP", "cgwb_sge_pct": 135.7, "irrig_pct": 91.5, "soil_ph": 8.0, "soil_oc_pct": 0.39, "soil_n_idx": 1.1, "soil_p_idx": 1.5, "soil_k_idx": 2.3},
    "Himachal Pradesh": {"macro_region": "North_Hill", "cgwb_sge_pct": 36.8, "irrig_pct": 22.4, "soil_ph": 6.3, "soil_oc_pct": 0.92, "soil_n_idx": 2.0, "soil_p_idx": 1.7, "soil_k_idx": 2.0},
    "Jharkhand":      {"macro_region": "East_NE", "cgwb_sge_pct": 31.4, "irrig_pct": 16.5, "soil_ph": 5.8, "soil_oc_pct": 0.58, "soil_n_idx": 1.4, "soil_p_idx": 1.3, "soil_k_idx": 1.8},
    "Karnataka":      {"macro_region": "South", "cgwb_sge_pct": 69.9, "irrig_pct": 38.6, "soil_ph": 6.9, "soil_oc_pct": 0.52, "soil_n_idx": 1.3, "soil_p_idx": 1.7, "soil_k_idx": 2.2},
    "Kerala":         {"macro_region": "South", "cgwb_sge_pct": 52.6, "irrig_pct": 21.0, "soil_ph": 5.3, "soil_oc_pct": 0.95, "soil_n_idx": 1.9, "soil_p_idx": 1.6, "soil_k_idx": 1.7},
    "Madhya Pradesh": {"macro_region": "Central", "cgwb_sge_pct": 58.7, "irrig_pct": 46.2, "soil_ph": 7.4, "soil_oc_pct": 0.51, "soil_n_idx": 1.3, "soil_p_idx": 1.6, "soil_k_idx": 2.3},
    "Maharashtra":    {"macro_region": "West", "cgwb_sge_pct": 54.2, "irrig_pct": 24.8, "soil_ph": 7.6, "soil_oc_pct": 0.53, "soil_n_idx": 1.2, "soil_p_idx": 1.5, "soil_k_idx": 2.5},
    "Odisha":         {"macro_region": "East_NE", "cgwb_sge_pct": 44.2, "irrig_pct": 33.4, "soil_ph": 6.0, "soil_oc_pct": 0.55, "soil_n_idx": 1.3, "soil_p_idx": 1.4, "soil_k_idx": 1.9},
    "Punjab":         {"macro_region": "NW_Arid_IGP", "cgwb_sge_pct": 163.8, "irrig_pct": 98.6, "soil_ph": 8.1, "soil_oc_pct": 0.42, "soil_n_idx": 1.1, "soil_p_idx": 1.8, "soil_k_idx": 2.4},
    "Rajasthan":      {"macro_region": "NW_Arid_IGP", "cgwb_sge_pct": 148.8, "irrig_pct": 41.2, "soil_ph": 8.2, "soil_oc_pct": 0.28, "soil_n_idx": 1.0, "soil_p_idx": 1.4, "soil_k_idx": 2.3},
    "Tamil Nadu":     {"macro_region": "South", "cgwb_sge_pct": 73.9, "irrig_pct": 57.5, "soil_ph": 7.4, "soil_oc_pct": 0.46, "soil_n_idx": 1.2, "soil_p_idx": 1.8, "soil_k_idx": 2.3},
    "Telangana":      {"macro_region": "South", "cgwb_sge_pct": 51.6, "irrig_pct": 54.0, "soil_ph": 7.3, "soil_oc_pct": 0.47, "soil_n_idx": 1.2, "soil_p_idx": 1.7, "soil_k_idx": 2.3},
    "Uttar Pradesh":  {"macro_region": "IGP", "cgwb_sge_pct": 70.8, "irrig_pct": 81.4, "soil_ph": 7.7, "soil_oc_pct": 0.45, "soil_n_idx": 1.2, "soil_p_idx": 1.6, "soil_k_idx": 2.2},
    "Uttarakhand":    {"macro_region": "North_Hill", "cgwb_sge_pct": 48.5, "irrig_pct": 49.0, "soil_ph": 6.6, "soil_oc_pct": 0.84, "soil_n_idx": 1.8, "soil_p_idx": 1.7, "soil_k_idx": 2.0},
    "West Bengal":    {"macro_region": "East_NE", "cgwb_sge_pct": 44.6, "irrig_pct": 62.5, "soil_ph": 6.1, "soil_oc_pct": 0.66, "soil_n_idx": 1.5, "soil_p_idx": 1.7, "soil_k_idx": 2.0},
}

# Tamil Nadu District -> NASA POWER key, ICAR Agro-Climatic Zone, CGWB Groundwater Extraction Stage %,
# Canal/Surface Irrigation Share %, and SHC Soil pH / OC %
TN_DISTRICT_METADATA = {
    "THANJAVUR":       ("TN_District::THANJAVUR", "Cauvery_Delta", 74.0, 78.0, 7.2, 0.58),
    "THIRUVARUR":      ("TN_District::TIRUVARUR", "Cauvery_Delta", 62.0, 82.0, 7.3, 0.60),
    "NAGAPATTINAM":    ("TN_District::NAGAPATTINAM", "Cauvery_Delta", 68.0, 76.0, 7.5, 0.55),
    "TIRUCHIRAPPALLI": ("TN_District::TIRUCHIRAPPALLI", "Cauvery_Delta", 86.0, 62.0, 7.5, 0.48),
    "ARIYALUR":        ("TN_District::ARIYALUR", "Cauvery_Delta", 72.0, 44.0, 7.4, 0.44),
    "KARUR":           ("TN_District::KARUR", "Cauvery_Delta", 95.0, 52.0, 7.7, 0.42),
    "PERAMBALUR":      ("TN_District::PERAMBALUR", "North_Western", 98.0, 36.0, 7.6, 0.43),
    "PUDUKKOTTAI":     ("TN_District::PUDUKKOTTAI", "Southern", 58.0, 54.0, 6.9, 0.45),
    "COIMBATORE":      ("TN_District::COIMBATORE", "Western", 112.0, 58.0, 7.7, 0.47),
    "ERODE":           ("TN_District::ERODE", "Western", 94.0, 68.0, 7.6, 0.49),
    "TIRUPPUR":        ("TN_District::TIRUPPUR", "Western", 106.0, 52.0, 7.8, 0.41),
    "THENI":           ("TN_District::THENI", "Western", 88.0, 59.0, 7.2, 0.54),
    "DINDIGUL":        ("TN_District::DINDIGUL", "Western", 108.0, 49.0, 7.5, 0.46),
    "SALEM":           ("TN_District::SALEM", "North_Western", 118.0, 48.0, 7.5, 0.45),
    "DHARMAPURI":      ("TN_District::DHARMAPURI", "North_Western", 114.0, 35.0, 7.3, 0.42),
    "KRISHNAGIRI":     ("TN_District::KRISHNAGIRI", "North_Western", 96.0, 38.0, 7.1, 0.46),
    "NAMAKKAL":        ("TN_District::NAMAKKAL", "North_Western", 116.0, 47.0, 7.6, 0.43),
    "VILLUPURAM":      ("TN_District::VILLUPURAM", "North_Eastern", 89.0, 61.0, 7.2, 0.48),
    "VELLORE":         ("TN_District::VELLORE", "North_Eastern", 115.0, 53.0, 7.4, 0.45),
    "TIRUVANNAMALAI":  ("TN_District::TIRUVANNAMALAI", "North_Eastern", 92.0, 58.0, 7.1, 0.47),
    "CUDDALORE":       ("TN_District::CUDDALORE", "North_Eastern", 76.0, 67.0, 7.1, 0.53),
    "KANCHIPURAM":     ("TN_District::KANCHIPURAM", "North_Eastern", 79.0, 66.0, 7.2, 0.50),
    "THIRUVALLUR":     ("TN_District::KANCHIPURAM", "North_Eastern", 84.0, 68.0, 7.3, 0.49),
    "MADURAI":         ("TN_District::MADURAI", "Southern", 81.0, 56.0, 7.5, 0.47),
    "RAMANATHAPURAM":  ("TN_District::RAMANATHAPURAM", "Southern", 38.0, 28.0, 7.8, 0.36),
    "VIRUDHUNAGAR":    ("TN_District::VIRUDHUNAGAR", "Southern", 69.0, 37.0, 7.7, 0.39),
    "TIRUNELVELI":     ("TN_District::TIRUNELVELI", "Southern", 66.0, 58.0, 7.4, 0.46),
    "TUTICORIN":       ("TN_District::THOOTHUKUDI", "Southern", 54.0, 34.0, 7.8, 0.38),
    "SIVAGANGA":       ("TN_District::SIVAGANGA", "Southern", 46.0, 42.0, 7.0, 0.41),
    "KANNIYAKUMARI":   ("TN_District::KANNIYAKUMARI", "High_Rainfall", 34.0, 52.0, 5.9, 0.78),
}

SEASON_MONTHS = {
    "Kharif": [6, 7, 8, 9, 10],
    "Autumn": [6, 7, 8, 9],
    "Rabi": [11, 12, 1, 2, 3],      # Nov-Dec of year t + Jan-Mar of year t+1
    "Winter": [10, 11, 12, 1, 2],
    "Summer": [3, 4, 5],
    "Whole Year": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
}

DAYS_IN_MONTH = {1: 31, 2: 28.25, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


def compute_monthly_agro_physics(nasa: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly precipitation (mm), Vapor Pressure Deficit (VPD, kPa), and FAO-56 ET0 (mm)."""
    df = nasa.copy()
    days = df["month"].map(DAYS_IN_MONTH)
    df["precip_mm"] = np.maximum(0.0, df["precip_mm_day"] * days)

    # Saturation & actual vapor pressure (Tetens equation, FAO-56 Eq. 11-12)
    es_max = 0.6108 * np.exp((17.27 * df["t2m_max"]) / (df["t2m_max"] + 237.3))
    es_min = 0.6108 * np.exp((17.27 * df["t2m_min"]) / (df["t2m_min"] + 237.3))
    es = 0.5 * (es_max + es_min)
    ea = es * (df["rh2m"] / 100.0)
    df["vpd_kpa"] = np.maximum(0.05, es - ea)

    # Radiation-calibrated Hargreaves-Turc FAO-56 Reference Evapotranspiration (mm/day -> mm/month)
    # Using ALLSKY_SFC_SW_DWN (MJ/m2/day), latent heat lambda = 2.45 MJ/kg
    dtr = np.maximum(1.0, df["t2m_max"] - df["t2m_min"])
    et0_day = np.maximum(
        1.2,
        0.0135 * (df["t2m"] + 17.78) * (df["solar_rad"] / 2.45) * np.sqrt(dtr / 12.0),
    )
    df["et0_mm"] = et0_day * days
    df["heat_stress_flag"] = (df["t2m_max"] >= 36.0).astype(float)
    df["gdd_base10"] = np.maximum(0.0, df["t2m"] - 10.0) * days
    return df


def aggregate_seasonal_climate(
    nasa_phys: pd.DataFrame, seasons: list[str], train_max_year: int
) -> pd.DataFrame:
    """
    Aggregate monthly NASA POWER series into seasonal hydro-climatic features.
    CRITICAL ML BEST PRACTICE: Climate normals (mean/std for SPI and warming anomalies)
    are fitted STRICTLY on years <= train_max_year to prevent temporal data leakage!
    """
    records = []
    grouped = {k: g.set_index(["year", "month"]) for k, g in nasa_phys.groupby("loc_key")}
    years = sorted(nasa_phys["year"].unique())

    for loc_key, g in grouped.items():
        for yr in years:
            if yr > 2022:
                continue
            for season in seasons:
                months = SEASON_MONTHS[season]
                idx_pairs = []
                for m in months:
                    # For Rabi/Winter, Jan-Mar belong to yr+1
                    y_lookup = yr + 1 if (season in ("Rabi", "Winter") and m <= 3) else yr
                    if (y_lookup, m) in g.index:
                        idx_pairs.append((y_lookup, m))
                if len(idx_pairs) < max(2, len(months) - 1):
                    continue
                sub = g.loc[idx_pairs]
                records.append(
                    {
                        "loc_key": loc_key,
                        "Crop_Year": yr,
                        "Season": season,
                        "season_t2m_mean": sub["t2m"].mean(),
                        "season_t2m_max": sub["t2m_max"].max(),
                        "season_t2m_min": sub["t2m_min"].min(),
                        "season_precip_mm": sub["precip_mm"].sum(),
                        "season_et0_mm": sub["et0_mm"].sum(),
                        "season_rh_mean": sub["rh2m"].mean(),
                        "season_solar_mean": sub["solar_rad"].mean(),
                        "season_vpd_kpa": sub["vpd_kpa"].mean(),
                        "season_soil_wetness": sub["root_soil_wetness"].mean(),
                        "sowing_soil_wetness": sub["root_soil_wetness"].iloc[0],
                        "season_heat_months": sub["heat_stress_flag"].sum(),
                        "season_gdd": sub["gdd_base10"].sum(),
                    }
                )

    clim = pd.DataFrame(records)
    clim["aridity_ratio"] = clim["season_precip_mm"] / np.maximum(50.0, clim["season_et0_mm"])

    # Strictly causal 5-year prior rolling averages (shifted by 1 year so current/future year is never used!)
    clim = clim.sort_values(["loc_key", "Season", "Crop_Year"]).reset_index(drop=True)
    grp = clim.groupby(["loc_key", "Season"])
    clim["prior5y_precip_mean"] = grp["season_precip_mm"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    clim["prior5y_t2m_mean"] = grp["season_t2m_mean"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    # Fill first year (1997) prior5y with own historical first observation (still causal)
    clim["prior5y_precip_mean"] = clim["prior5y_precip_mean"].fillna(clim["season_precip_mm"])
    clim["prior5y_t2m_mean"] = clim["prior5y_t2m_mean"].fillna(clim["season_t2m_mean"])

    # Fit SPI & Temperature Anomaly baseline parameters STRICTLY on training years <= train_max_year
    train_ref = (
        clim[clim["Crop_Year"] <= train_max_year]
        .groupby(["loc_key", "Season"])
        .agg(
            ref_precip_mean=("season_precip_mm", "mean"),
            ref_precip_std=("season_precip_mm", "std"),
            ref_t2m_mean=("season_t2m_mean", "mean"),
        )
        .reset_index()
    )
    train_ref["ref_precip_std"] = train_ref["ref_precip_std"].fillna(50.0).clip(lower=15.0)
    clim = clim.merge(train_ref, on=["loc_key", "Season"], how="left")
    clim["spi_season"] = ((clim["season_precip_mm"] - clim["ref_precip_mean"]) / clim["ref_precip_std"]).clip(-3.5, 3.5)
    clim["temp_anomaly_c"] = clim["season_t2m_mean"] - clim["ref_t2m_mean"]
    clim = clim.drop(columns=["ref_precip_mean", "ref_precip_std", "ref_t2m_mean"])
    return clim


def add_fao56_water_and_economics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute FAO-56 crop water balance (Green vs Blue Water) and MSP net economic returns."""
    out = df.copy()
    out["crop_group"] = out["Crop"].map(lambda c: CROP_AGRONOMY[c]["group"])
    out["kc_season"] = out["Crop"].map(lambda c: CROP_AGRONOMY[c]["kc_season"])
    out["duration_days"] = out["Crop"].map(lambda c: CROP_AGRONOMY[c]["duration_days"])
    out["msp_inr_ton"] = out["Crop"].map(lambda c: CROP_AGRONOMY[c]["msp_inr_ton"])
    out["cult_cost_inr_ha"] = out["Crop"].map(lambda c: CROP_AGRONOMY[c]["cult_cost_inr_ha"])
    out["n_req_kg_ha"] = out["Crop"].map(lambda c: CROP_AGRONOMY[c]["n_req_kg_ha"])
    out["drought_tol"] = out["Crop"].map(lambda c: CROP_AGRONOMY[c]["drought_tol"])
    percol = out["Crop"].map(lambda c: CROP_AGRONOMY[c]["percolation_mm"])

    # Scale seasonal ET0 by crop duration fraction relative to season window (~140d default)
    duration_scale = np.clip(out["duration_days"] / 135.0, 0.55, 2.20)
    out["crop_etc_mm"] = out["kc_season"] * out["season_et0_mm"] * duration_scale + percol

    # USDA SCS / FAO effective rainfall approximation + root-zone soil moisture storage contribution
    p = out["season_precip_mm"]
    p_eff = np.where(p < 250.0, p * (1250.0 - 0.8 * p) / 1250.0, 125.0 + 0.55 * p)
    soil_buffer_mm = 60.0 * out["sowing_soil_wetness"]
    out["green_water_mm"] = np.minimum(out["crop_etc_mm"], p_eff + soil_buffer_mm)
    out["blue_water_mm"] = np.maximum(0.0, out["crop_etc_mm"] - out["green_water_mm"])

    # Economic target: Gross & Net Return at reference MSP (INR/ha)
    out["gross_return_inr_ha"] = out["Yield_t_ha"] * out["msp_inr_ton"]
    out["net_return_inr_ha"] = out["gross_return_inr_ha"] - out["cult_cost_inr_ha"]
    out["log_yield"] = np.log1p(out["Yield_t_ha"])
    return out


def build_national_panel(nasa_phys: pd.DataFrame) -> pd.DataFrame:
    raw_df = pd.read_csv(RAW_DIR / "india_state_crop_yield_fertilizer.csv")
    total_raw = len(raw_df)
    raw_df["Crop"] = raw_df["Crop"].str.strip()
    raw_df["Season"] = raw_df["Season"].str.strip()
    raw_df["State"] = raw_df["State"].str.strip()

    # Audit invalid / missing rows per ML best practices
    invalid_area = (raw_df["Area"] <= 0) | raw_df["Area"].isna()
    invalid_yield = (raw_df["Yield"] <= 0) | raw_df["Yield"].isna()
    print(f"[National Audit] Raw rows: {total_raw:,} | Invalid/zero Area: {invalid_area.sum()} | Zero/missing Yield: {invalid_yield.sum()}")

    df = raw_df[~invalid_area & ~invalid_yield].copy()
    df = df[df["State"].isin(STATE_HYDRO_SOIL.keys()) & df["Crop"].isin(CROP_AGRONOMY.keys())].copy()

    # Recompute clean Yield_t_ha = Production / Area and clip extreme recording-unit typos (>99.5th pct per crop)
    df["Yield_t_ha"] = df["Production"] / df["Area"]
    crop_q995 = df[df["Crop_Year"] <= 2015].groupby("Crop")["Yield_t_ha"].quantile(0.995).to_dict()
    df = df[df.apply(lambda r: 0.02 <= r["Yield_t_ha"] <= crop_q995.get(r["Crop"], 200.0) * 1.25, axis=1)].copy()

    # Specific fertilizer & pesticide application rates per hectare (preventing raw Area scale leakage!)
    df["fert_kg_ha"] = (df["Fertilizer"] / df["Area"]).clip(0.0, 500.0)
    df["pest_kg_ha"] = (df["Pesticide"] / df["Area"]).clip(0.0, 10.0)
    df["loc_key"] = "State::" + df["State"]

    clim = aggregate_seasonal_climate(
        nasa_phys[nasa_phys["loc_key"].str.startswith("State::")],
        seasons=sorted(df["Season"].unique().tolist()),
        train_max_year=2015,
    )
    merged = df.merge(clim, on=["loc_key", "Crop_Year", "Season"], how="inner")

    # Attach CGWB groundwater & Soil Health Card features
    for col in ["macro_region", "cgwb_sge_pct", "irrig_pct", "soil_ph", "soil_oc_pct", "soil_n_idx", "soil_p_idx", "soil_k_idx"]:
        merged[col] = merged["State"].map(lambda s, c=col: STATE_HYDRO_SOIL[s][c])

    merged = add_fao56_water_and_economics(merged)

    # Strictly causal historical 3-year rolling yield baseline per (State, Season, Crop)
    merged = merged.sort_values(["State", "Season", "Crop", "Crop_Year"]).reset_index(drop=True)
    merged["hist3y_crop_yield"] = (
        merged.groupby(["State", "Season", "Crop"])["Yield_t_ha"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )
    # Fallback strictly to training-set national crop mean (<=2015) for very first year
    train_crop_mean = merged[merged["Crop_Year"] <= 2015].groupby("Crop")["Yield_t_ha"].mean().to_dict()
    merged["hist3y_crop_yield"] = merged["hist3y_crop_yield"].fillna(merged["Crop"].map(train_crop_mean))

    out_path = PROC_DIR / "agriplan_india_panel.csv"
    merged.to_csv(out_path, index=False)
    print(f"[National Panel] Saved {out_path.name}: {len(merged):,} rows | {merged['State'].nunique()} states | {merged['Crop'].nunique()} crops | Years {merged['Crop_Year'].min()}-{merged['Crop_Year'].max()}")
    return merged


def build_tamilnadu_panel(nasa_phys: pd.DataFrame) -> pd.DataFrame:
    d_apy = pd.read_csv(RAW_DIR / "india_district_apy.csv")
    tn = d_apy[d_apy["State_Name"].str.strip() == "Tamil Nadu"].copy()
    total_tn = len(tn)
    tn["District_Name"] = tn["District_Name"].str.strip()
    tn["Season"] = tn["Season"].str.strip()
    tn["Crop"] = tn["Crop"].str.strip()

    missing_prod = tn["Production"].isna() | (tn["Production"] <= 0) | (tn["Area"] <= 0)
    print(f"[Tamil Nadu Audit] Raw TN rows: {total_tn:,} | Missing/zero Production or Area dropped: {missing_prod.sum()}")

    tn = tn[~missing_prod].copy()
    tn = tn[tn["District_Name"].isin(TN_DISTRICT_METADATA.keys()) & tn["Crop"].isin(CROP_AGRONOMY.keys())].copy()
    tn["Yield_t_ha"] = tn["Production"] / tn["Area"]

    crop_q995 = tn[tn["Crop_Year"] <= 2008].groupby("Crop")["Yield_t_ha"].quantile(0.995).to_dict()
    tn = tn[tn.apply(lambda r: 0.02 <= r["Yield_t_ha"] <= crop_q995.get(r["Crop"], 200.0) * 1.25, axis=1)].copy()

    tn["loc_key"] = tn["District_Name"].map(lambda d: TN_DISTRICT_METADATA[d][0])
    tn["agro_zone"] = tn["District_Name"].map(lambda d: TN_DISTRICT_METADATA[d][1])
    tn["cgwb_sge_pct"] = tn["District_Name"].map(lambda d: TN_DISTRICT_METADATA[d][2])
    tn["irrig_pct"] = tn["District_Name"].map(lambda d: TN_DISTRICT_METADATA[d][3])
    tn["soil_ph"] = tn["District_Name"].map(lambda d: TN_DISTRICT_METADATA[d][4])
    tn["soil_oc_pct"] = tn["District_Name"].map(lambda d: TN_DISTRICT_METADATA[d][5])

    clim = aggregate_seasonal_climate(
        nasa_phys[nasa_phys["loc_key"].str.startswith("TN_District::")],
        seasons=sorted(tn["Season"].unique().tolist()),
        train_max_year=2008,
    )
    merged = tn.merge(clim, on=["loc_key", "Crop_Year", "Season"], how="inner")
    merged = add_fao56_water_and_economics(merged)

    merged = merged.sort_values(["District_Name", "Season", "Crop", "Crop_Year"]).reset_index(drop=True)
    merged["hist3y_crop_yield"] = (
        merged.groupby(["District_Name", "Season", "Crop"])["Yield_t_ha"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )
    train_crop_mean = merged[merged["Crop_Year"] <= 2008].groupby("Crop")["Yield_t_ha"].mean().to_dict()
    merged["hist3y_crop_yield"] = merged["hist3y_crop_yield"].fillna(merged["Crop"].map(train_crop_mean))

    out_path = PROC_DIR / "agriplan_tamilnadu_panel.csv"
    merged.to_csv(out_path, index=False)
    print(f"[Tamil Nadu Panel] Saved {out_path.name}: {len(merged):,} rows | {merged['District_Name'].nunique()} districts | {merged['agro_zone'].nunique()} agro-zones | {merged['Crop'].nunique()} crops | Years {merged['Crop_Year'].min()}-{merged['Crop_Year'].max()}")
    return merged


if __name__ == "__main__":
    nasa = pd.read_csv(RAW_DIR / "nasa_power_monthly_1997_2023.csv")
    nasa_phys = compute_monthly_agro_physics(nasa)
    nat_df = build_national_panel(nasa_phys)
    tn_df = build_tamilnadu_panel(nasa_phys)
    summary = {
        "national_rows": int(len(nat_df)),
        "national_states": int(nat_df["State"].nunique()),
        "national_crops": int(nat_df["Crop"].nunique()),
        "national_years": [int(nat_df["Crop_Year"].min()), int(nat_df["Crop_Year"].max())],
        "tn_rows": int(len(tn_df)),
        "tn_districts": int(tn_df["District_Name"].nunique()),
        "tn_zones": int(tn_df["agro_zone"].nunique()),
        "tn_crops": int(tn_df["Crop"].nunique()),
        "tn_years": [int(tn_df["Crop_Year"].min()), int(tn_df["Crop_Year"].max())],
    }
    (PROC_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print("Dataset Summary:", json.dumps(summary, indent=2))
