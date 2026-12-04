"""
Extended policy-replay analysis (isuees.txt item C), computed from the saved per-context
PCO-vs-Greedy comparisons in results/experiment_metrics.json (no retraining).

Outputs (merged into results/experiment_metrics.json under 'policy_replay_extended'):
  1. Stressed vs non-stressed split for BOTH panels (n, mean dW_blue, mean dReturn, relative %)
  2. Paired-difference 95% CIs (location-clustered bootstrap, 2000 draws) for
       dW_blue = W_blue(Greedy) - W_blue(PCO)   [positive = water saved]
       dReturn = Return(PCO) - Return(Greedy)   [negative = income foregone]
     and relative changes (sum of diffs / sum of Greedy levels).
  3. Heavy-tail loss distribution of per-context return change (p10/p50/p90, worst case,
     share of contexts losing > INR 50k and > 80k per ha) and the full outcome-category split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
METRICS = BASE_DIR / "results" / "experiment_metrics.json"
N_BOOT = 2000
SEED = 42


def clustered_boot(df: pd.DataFrame, stat_fn, n_boot: int = N_BOOT, seed: int = SEED):
    """Resample whole locations (districts/states) with replacement; return (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("location")]
    k = len(groups)
    point = float(stat_fn(df))
    if k < 3:
        return point, point, point
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        vals[b] = stat_fn(pd.concat([groups[i] for i in pick], ignore_index=True))
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summarize_subset(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {"n": 0}
    df = df.copy()
    df["exact_water_saved_mm"] = df["greedy_blue_mm"] - df["pco_blue_mm"]
    water = clustered_boot(df, lambda d: d["exact_water_saved_mm"].mean())
    ret = clustered_boot(df, lambda d: d["net_return_change_inr"].mean())
    rel_w = clustered_boot(df, lambda d: -100.0 * d["exact_water_saved_mm"].sum() / d["greedy_blue_mm"].sum())
    rel_r = clustered_boot(df, lambda d: 100.0 * d["net_return_change_inr"].sum() / d["greedy_net_inr"].sum())
    return {
        "n": int(len(df)),
        "n_locations": int(df["location"].nunique()),
        "greedy_mean_wblue_mm": round(float(df["greedy_blue_mm"].mean()), 1),
        "pco_mean_wblue_mm": round(float(df["pco_blue_mm"].mean()), 1),
        "delta_wblue_saved_mm": [round(water[0], 1), round(water[1], 1), round(water[2], 1)],
        "delta_return_inr_ha": [round(ret[0], 0), round(ret[1], 0), round(ret[2], 0)],
        "rel_wblue_pct": [round(rel_w[0], 1), round(rel_w[1], 1), round(rel_w[2], 1)],
        "rel_return_pct": [round(rel_r[0], 1), round(rel_r[1], 1), round(rel_r[2], 1)],
    }


def loss_distribution(df: pd.DataFrame) -> dict:
    d = df["net_return_change_inr"].values
    losses = -d[d < 0]
    return {
        "n": int(len(d)),
        "share_gain_pct": round(100.0 * float(np.mean(d > 0)), 1),
        "share_unchanged_pct": round(100.0 * float(np.mean(d == 0)), 1),
        "share_loss_pct": round(100.0 * float(np.mean(d < 0)), 1),
        "share_loss_gt_50k_pct": round(100.0 * float(np.mean(d < -50000)), 1),
        "share_loss_gt_80k_pct": round(100.0 * float(np.mean(d < -80000)), 1),
        "mean_change_inr": round(float(d.mean()), 0),
        "p10_change_inr": round(float(np.percentile(d, 10)), 0),
        "median_change_inr": round(float(np.median(d)), 0),
        "p90_loss_inr": round(float(np.percentile(-d, 90)), 0),
        "p95_loss_inr": round(float(np.percentile(-d, 95)), 0),
        "worst_case_loss_inr": round(float(-d.min()), 0),
        "mean_loss_given_loss_inr": round(float(losses.mean()), 0) if len(losses) else 0.0,
    }


def main() -> None:
    m = json.loads(METRICS.read_text())
    out = {}
    for key, label in [("national_pareto_optimization", "All_India"), ("tamilnadu_pareto_optimization", "Tamil_Nadu")]:
        comp = pd.DataFrame(m[key]["all_context_comparisons"])
        stressed = comp[comp["water_stressed_ctx"] == 1]
        non_st = comp[comp["water_stressed_ctx"] == 0]
        aquifer = comp[comp["cgwb_sge_pct"] >= 85.0]
        rain_only = comp[(comp["spi_season"] <= -0.6) & (comp["cgwb_sge_pct"] < 85.0)]
        non_st_no_sc = non_st[non_st["greedy_crop"] != "Sugarcane"]
        sc_ctx = non_st[non_st["greedy_crop"] == "Sugarcane"]
        cats = comp["outcome_category"].value_counts(normalize=True).mul(100).round(1).to_dict()
        cat_counts = {k: int(v) for k, v in comp["outcome_category"].value_counts().to_dict().items()}
        out[label] = {
            "overall": summarize_subset(comp),
            "stressed": summarize_subset(stressed),
            "non_stressed": summarize_subset(non_st),
            "aquifer_stressed_sge_ge_85": summarize_subset(aquifer),
            "rainfall_stressed_only_sge_lt_85": summarize_subset(rain_only),
            "non_stressed_excl_sugarcane_greedy": summarize_subset(non_st_no_sc),
            "non_stressed_sugarcane_greedy_only": summarize_subset(sc_ctx),
            "loss_distribution_all_contexts": loss_distribution(comp),
            "loss_distribution_switched_only": loss_distribution(comp[comp["outcome_category"] != "Unchanged_Crop"]),
            "outcome_category_pct": cats,
            "outcome_category_counts": cat_counts,
        }
        print(f"\n=== {label} ===")
        for part in ("overall", "stressed", "non_stressed", "aquifer_stressed_sge_ge_85",
                     "rainfall_stressed_only_sge_lt_85", "non_stressed_excl_sugarcane_greedy",
                     "non_stressed_sugarcane_greedy_only"):
            print(part, json.dumps(out[label][part]))
        print("loss(all):", json.dumps(out[label]["loss_distribution_all_contexts"]))
        print("categories:", cats)

    m["policy_replay_extended"] = out
    METRICS.write_text(json.dumps(m, indent=2))
    (BASE_DIR / "results" / "policy_replay_extended.json").write_text(json.dumps(out, indent=2))
    print("\nSaved policy_replay_extended into experiment_metrics.json")


if __name__ == "__main__":
    main()
