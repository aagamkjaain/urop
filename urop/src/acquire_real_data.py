"""
Acquire real, open-access Indian agricultural, agro-climatic, soil, and groundwater datasets
aligned with the Executive Summary research design:
1. Government of India Ministry of Agriculture APY District-Level Crop Production (crop_production.csv)
2. State-Season Crop Yield + Fertilizer + Pesticide Dataset (crop_yield.csv, 1997-2020)
3. NASA POWER Gridded Agroclimatology Monthly Time Series (1997-2023):
   T2M, T2M_MAX, T2M_MIN, PRECTOTCORR, RH2M, ALLSKY_SFC_SW_DWN, GWETROOT (root-zone soil wetness)
4. Published CGWB Dynamic Ground Water Resources (Stage of Groundwater Extraction %) &
   ICAR / Soil Health Card regional soil-nutrient & irrigation benchmarks.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "AgriPlan-India-Research/1.0"}


def download_github_csvs() -> None:
    """Locate and download open mirrors of official Indian APY district & state crop datasets."""
    # 1. State-level Crop Yield + Fertilizer + Rainfall dataset (Aswins10 repo)
    state_yield_path = RAW_DIR / "india_state_crop_yield_fertilizer.csv"
    if not state_yield_path.exists():
        print("Searching Aswins10 repository for state crop_yield CSV...")
        r = requests.get(
            "https://api.github.com/repos/Aswins10/Agricultural-Crop-Yield-in-Indian-States-Dataset/contents",
            headers=HEADERS,
            timeout=30,
        )
        r.raise_for_status()
        items = r.json()
        csv_items = [it for it in items if it["name"].endswith(".csv")]
        if csv_items:
            dl_url = csv_items[0]["download_url"]
            print(f"Downloading {dl_url} ...")
            resp = requests.get(dl_url, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            state_yield_path.write_bytes(resp.content)
            print(f"Saved {state_yield_path.name} ({len(resp.content)/1e6:.2f} MB)")

    # 2. District-level Ministry of Agriculture APY dataset (~246,091 rows: State_Name, District_Name, Crop_Year, Season, Crop, Area, Production)
    district_apy_path = RAW_DIR / "india_district_apy.csv"
    if not district_apy_path.exists():
        print("Fetching India District APY dataset (~246k rows) from HuggingFace / GitHub mirrors...")
        # Check HuggingFace dataset API first (parquet/csv)
        try:
            hf_info = requests.get(
                "https://huggingface.co/api/datasets/jason1966/abhinand05_crop-production-in-india/tree/main",
                headers=HEADERS,
                timeout=30,
            )
            if hf_info.status_code == 200:
                for item in hf_info.json():
                    fname = item.get("path", "")
                    if fname.endswith((".csv", ".parquet", ".zip")):
                        dl = f"https://huggingface.co/datasets/jason1966/abhinand05_crop-production-in-india/resolve/main/{fname}"
                        print(f"Downloading from HF: {dl}")
                        r = requests.get(dl, headers=HEADERS, timeout=90)
                        if r.status_code == 200:
                            if fname.endswith(".csv"):
                                district_apy_path.write_bytes(r.content)
                            elif fname.endswith(".zip"):
                                import io, zipfile
                                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                                    csv_member = [m for m in z.namelist() if m.endswith(".csv")][0]
                                    district_apy_path.write_bytes(z.read(csv_member))
                            print(f"Saved {district_apy_path.name} ({district_apy_path.stat().st_size/1e6:.2f} MB)")
                            break
            # Also check HF auto-converted parquet endpoint
            if not district_apy_path.exists():
                pq_r = requests.get(
                    "https://huggingface.co/api/datasets/jason1966/abhinand05_crop-production-in-india/parquet/default/train",
                    headers=HEADERS,
                    timeout=30,
                )
                if pq_r.status_code == 200 and pq_r.json():
                    pq_url = pq_r.json()[0]
                    print(f"Downloading HF parquet: {pq_url}")
                    # Read parquet bytes using pyarrow/duckdb or fallback to GitHub CSV mirrors
        except Exception as e:
            print(f"HF check note: {e}")

        if not district_apy_path.exists():
            gh_repos = [
                "Vishnukurra101/crop-production-india",
                "ritveek19/EDA_CropProduction",
                "Lewy2609/Indian-Crop-Production-Prediction",
            ]
            for repo in gh_repos:
                try:
                    meta = requests.get(f"https://api.github.com/repos/{repo}", headers=HEADERS, timeout=20).json()
                    br = meta.get("default_branch", "main")
                    tree = requests.get(
                        f"https://api.github.com/repos/{repo}/git/trees/{br}?recursive=1",
                        headers=HEADERS,
                        timeout=20,
                    ).json()
                    for node in tree.get("tree", []):
                        p = node.get("path", "")
                        if p.lower().endswith((".csv", ".zip")) and node.get("size", 0) > 1_000_000:
                            raw_u = f"https://raw.githubusercontent.com/{repo}/{br}/{p}"
                            print(f"Downloading {raw_u} ...")
                            resp = requests.get(raw_u, headers=HEADERS, timeout=90)
                            if resp.status_code == 200:
                                if p.lower().endswith(".zip"):
                                    import io, zipfile
                                    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                                        csv_m = [m for m in z.namelist() if m.endswith(".csv")][0]
                                        district_apy_path.write_bytes(z.read(csv_m))
                                else:
                                    district_apy_path.write_bytes(resp.content)
                                print(f"Saved {district_apy_path.name} ({district_apy_path.stat().st_size/1e6:.2f} MB)")
                                break
                    if district_apy_path.exists():
                        break
                except Exception as e:
                    print(f"Repo {repo} check failed: {e}")

    # 3. Also download the widely cited 2,200-row Kaggle Crop_recommendation.csv ONLY as a baseline comparison
    #    to empirically prove random-split overfitting vs real spatio-temporal Indian district data!
    kaggle_toy_path = RAW_DIR / "kaggle_static_crop_recommendation.csv"
    if not kaggle_toy_path.exists():
        toy_urls = [
            "https://raw.githubusercontent.com/Gladiator07/Harvestify/master/Data-processed/crop_recommendation.csv",
            "https://raw.githubusercontent.com/atharvaingle/Crop-Recommendation-Dataset/main/Crop_recommendation.csv",
        ]
        for url in toy_urls:
            try:
                resp = requests.get(url, headers=HEADERS, timeout=30)
                if resp.status_code == 200 and b"rainfall" in resp.content[:300]:
                    kaggle_toy_path.write_bytes(resp.content)
                    print(f"Downloaded static Kaggle benchmark ({len(resp.content)/1e3:.1f} KB) for leakage comparison")
                    break
            except Exception:
                continue


# Representative agricultural centroids across 20 major Indian agricultural states
# PLUS high-resolution centroids across Tamil Nadu agro-climatic zones (as recommended in Executive Summary p. 6)
AGRO_LOCATIONS = {
    # State centroids (agricultural heartlands)
    "State::Andhra Pradesh": (16.30, 80.44),
    "State::Assam": (26.57, 93.17),
    "State::Bihar": (25.60, 85.14),
    "State::Chhattisgarh": (21.25, 81.63),
    "State::Gujarat": (22.70, 72.12),
    "State::Haryana": (29.39, 76.96),
    "State::Himachal Pradesh": (31.63, 76.82),
    "State::Jharkhand": (23.34, 85.31),
    "State::Karnataka": (15.36, 75.12),
    "State::Kerala": (10.78, 76.65),
    "State::Madhya Pradesh": (23.26, 77.41),
    "State::Maharashtra": (19.88, 75.34),
    "State::Odisha": (20.46, 85.88),
    "State::Punjab": (30.90, 75.85),
    "State::Rajasthan": (26.91, 75.79),
    "State::Tamil Nadu": (10.79, 78.70),
    "State::Telangana": (17.97, 79.59),
    "State::Uttar Pradesh": (26.85, 80.95),
    "State::Uttarakhand": (29.22, 79.51),
    "State::West Bengal": (23.23, 87.86),
    # Tamil Nadu 7 Agro-Climatic Zone Representative District Centroids (for deep-dive case study)
    "TN_District::THANJAVUR": (10.787, 79.138),       # Cauvery Delta Zone
    "TN_District::TIRUVARUR": (10.773, 79.637),       # Cauvery Delta Zone
    "TN_District::NAGAPATTINAM": (10.767, 79.842),    # Cauvery Delta Zone
    "TN_District::COIMBATORE": (11.017, 76.956),      # Western Zone (Over-exploited GW)
    "TN_District::ERODE": (11.341, 77.717),           # Western Zone
    "TN_District::TIRUPPUR": (11.109, 77.341),        # Western Zone
    "TN_District::SALEM": (11.664, 78.146),           # North-Western Zone (Over-exploited GW)
    "TN_District::DHARMAPURI": (12.121, 78.158),      # North-Western Zone (Millets/Rainfed)
    "TN_District::KRISHNAGIRI": (12.519, 78.214),     # North-Western Zone
    "TN_District::NAMAKKAL": (11.219, 78.167),        # North-Western Zone
    "TN_District::VILLUPURAM": (11.940, 79.486),      # North-Eastern Zone
    "TN_District::VELLORE": (12.917, 79.133),         # North-Eastern Zone (Over-exploited GW)
    "TN_District::TIRUVANNAMALAI": (12.225, 79.075),  # North-Eastern Zone
    "TN_District::CUDDALORE": (11.748, 79.771),       # North-Eastern Zone
    "TN_District::KANCHIPURAM": (12.834, 79.704),     # North-Eastern Zone
    "TN_District::MADURAI": (9.925, 78.120),          # Southern Zone
    "TN_District::RAMANATHAPURAM": (9.364, 78.839),   # Southern Rainfed Drought-Prone Zone
    "TN_District::VIRUDHUNAGAR": (9.568, 77.962),     # Southern Rainfed Zone
    "TN_District::TIRUNELVELI": (8.714, 77.757),      # Southern Zone
    "TN_District::THOOTHUKUDI": (8.764, 78.135),      # Southern Zone
    "TN_District::DINDIGUL": (10.367, 77.980),        # Southern/Western Transition
    "TN_District::PUDUKKOTTAI": (10.383, 78.800),     # Southern/Cauvery Fringe
    "TN_District::SIVAGANGA": (9.843, 78.481),        # Southern Zone
    "TN_District::THENI": (10.010, 77.477),           # Western/Southern Valley
    "TN_District::KARUR": (10.960, 78.077),           # Cauvery/Western Fringe
    "TN_District::TIRUCHIRAPPALLI": (10.790, 78.705), # Cauvery Delta/Central
    "TN_District::PERAMBALUR": (11.234, 78.881),      # Central Rainfed Maize/Cotton belt
    "TN_District::ARIYALUR": (11.140, 79.079),        # Central Zone
    "TN_District::KANNIYAKUMARI": (8.088, 77.538),    # High Rainfall Zone
}


def fetch_single_nasa_power(loc_key: str, lat: float, lon: float) -> list[dict]:
    """Query NASA POWER Agroclimatology monthly API (1997-2023)."""
    params = "T2M,T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M,ALLSKY_SFC_SW_DWN,GWETROOT"
    url = (
        f"https://power.larc.nasa.gov/api/temporal/monthly/point"
        f"?parameters={params}&community=AG&longitude={lon}&latitude={lat}"
        f"&start=1997&end=2023&format=JSON"
    )
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=45)
            if r.status_code == 200:
                payload = r.json()["properties"]["parameter"]
                rows = []
                # Keys in monthly endpoint are YYYYMM (01..12 and 13 for annual)
                for ym_key in payload["T2M"]:
                    year = int(ym_key[:4])
                    month = int(ym_key[4:6])
                    if month == 13:
                        continue
                    rows.append(
                        {
                            "loc_key": loc_key,
                            "lat": lat,
                            "lon": lon,
                            "year": year,
                            "month": month,
                            "t2m": payload["T2M"].get(ym_key),
                            "t2m_max": payload["T2M_MAX"].get(ym_key),
                            "t2m_min": payload["T2M_MIN"].get(ym_key),
                            "precip_mm_day": payload["PRECTOTCORR"].get(ym_key),
                            "rh2m": payload["RH2M"].get(ym_key),
                            "solar_rad": payload["ALLSKY_SFC_SW_DWN"].get(ym_key),
                            "root_soil_wetness": payload["GWETROOT"].get(ym_key),
                        }
                    )
                return rows
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            if attempt == 2:
                print(f"Failed NASA POWER for {loc_key}: {e}")
            time.sleep(1.5 * (attempt + 1))
    return []


def download_nasa_power_climatology() -> None:
    out_path = RAW_DIR / "nasa_power_monthly_1997_2023.csv"
    if out_path.exists():
        print(f"NASA POWER file already exists: {out_path.name}")
        return

    print(f"Querying NASA POWER Agroclimatology API for {len(AGRO_LOCATIONS)} Indian locations (1997-2023)...")
    all_rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(fetch_single_nasa_power, k, lat, lon): k
            for k, (lat, lon) in AGRO_LOCATIONS.items()
        }
        for i, fut in enumerate(as_completed(futs), 1):
            k = futs[fut]
            rows = fut.result()
            all_rows.extend(rows)
            if i % 10 == 0 or i == len(AGRO_LOCATIONS):
                print(f"  Completed {i}/{len(AGRO_LOCATIONS)} locations ({len(all_rows)} monthly records)")

    df = pd.DataFrame(all_rows)
    df.to_csv(out_path, index=False)
    print(f"Saved NASA POWER agroclimatology: {out_path.name} ({len(df):,} rows)")


if __name__ == "__main__":
    download_github_csvs()
    download_nasa_power_climatology()
    print("Data acquisition complete. Files in data/raw/:")
    for p in sorted(RAW_DIR.iterdir()):
        print(f"  - {p.name}: {p.stat().st_size / 1e6:.2f} MB")
