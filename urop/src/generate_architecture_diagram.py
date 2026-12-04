"""
Generate a crisp, publication-grade 300-DPI 4-stage System Architecture Figure
(figures/fig0_pco_architecture.png) for the IEEE/Elsevier manuscript.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_urop_cache")

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, items, header_color, body_fc="#F8FAFC", border_ec="#1E293B"):
    # Outer container
    outer = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        fc=body_fc, ec=border_ec, lw=1.3, zorder=2
    )
    ax.add_patch(outer)

    # Header bar
    hh = 0.13
    header = FancyBboxPatch(
        (x, y + h - hh), w, hh,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        fc=header_color, ec=border_ec, lw=1.1, zorder=3
    )
    ax.add_patch(header)
    ax.text(
        x + w / 2, y + h - hh / 2, title,
        ha="center", va="center", color="white",
        fontsize=9.3, fontweight="bold", zorder=4
    )

    # Bullet sub-cards inside box
    n = len(items)
    avail_h = h - hh - 0.05
    step = avail_h / n
    for i, (sub_t, sub_d) in enumerate(items):
        cy = y + h - hh - 0.035 - (i + 0.5) * step
        sub_box = FancyBboxPatch(
            (x + 0.014, cy - step * 0.40), w - 0.028, step * 0.80,
            boxstyle="round,pad=0.006,rounding_size=0.010",
            fc="white", ec="#CBD5E1", lw=0.85, zorder=3
        )
        ax.add_patch(sub_box)
        ax.text(
            x + w / 2, cy + step * 0.14, sub_t,
            ha="center", va="center", color="#0F172A",
            fontsize=8.1, fontweight="bold", zorder=4
        )
        ax.text(
            x + w / 2, cy - step * 0.17, sub_d,
            ha="center", va="center", color="#475569",
            fontsize=7.3, zorder=4
        )


def draw_arrow(ax, x1, y1, x2, y2, color="#1E293B"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        mutation_scale=1.2, lw=1.8, color=color, zorder=5
    )
    ax.add_patch(arr)


def main() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 4.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title banner text
    ax.text(
        0.50, 0.965,
        "Proposed Predict–Conformalize–Optimize (PCO) Climate-Smart Crop Planning Architecture",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A"
    )

    w = 0.215
    h = 0.78
    y0 = 0.12
    xs = [0.015, 0.267, 0.519, 0.771]

    draw_box(
        ax, xs[0], y0, w, h,
        "1. Multi-Source Data Fusion",
        [
            ("MoA APY + Fert/Pest Records", "19 States (n=7,280) & 30 TN Dists (n=5,806)"),
            ("NASA POWER Agroclimatology", "T2M, Precip, Solar Rs, Root Wetness"),
            ("FAO-56 Agro-Hydrology", "ET0, VPD, Green & Blue Water (W_blue)"),
            ("CGWB & Soil Health Card", "Aquifer Extraction (SGE%), Irrig%, pH, OC"),
        ],
        header_color="#1B365D",
    )

    draw_box(
        ax, xs[1], y0, w, h,
        "2. Predict: Regime Ensemble",
        [
            ("Leakage-Free Validation", "Strict Temporal & Leave-Zone-Out Splits"),
            ("Lagged Climate Normals", "Lagged 5-Yr Baselines, SPI & Warming"),
            ("Regime Sample Weighting", "Upweights Drought & Hot-Dry Extremes"),
            ("Heterogeneous Tree Stack", "CatBoost + HistGBR + ET + RF -> Ridge"),
        ],
        header_color="#0F766E",
    )

    draw_box(
        ax, xs[2], y0, w, h,
        "3. Conformalize: Split CQR",
        [
            ("Quantile Base Boosters", "Conditional Quantiles q_0.05 & q_0.95"),
            ("Chronological Calibration", "Non-Conformity Scores E_i on D_cal"),
            ("Split CQR Bounds", "Distribution-Free [y_low, y_high] (t/ha)"),
            ("Downside Floor Return", "MSP * y_low - Cultivation Cost (INR/ha)"),
        ],
        header_color="#B45309",
    )

    draw_box(
        ax, xs[3], y0, w, h,
        "4. Optimize: Pareto & Replay",
        [
            ("3-Objective Utility", "Floor Return | -Modeled W_blue | Resilience"),
            ("CGWB Sustainability Gate", "Penalizes >700 mm if SGE>=90% / Dry Rainfed"),
            ("Adaptive Water Weight", "Hand-Set Formula lambda_w = 0.16 + 0.24*s"),
            ("Co-Cultivated Replay", "Oracle Timing: Modeled W_blue vs. Net Return"),
        ],
        header_color="#047857",
    )

    mid_y = y0 + h / 2 - 0.04
    for i in range(3):
        draw_arrow(ax, xs[i] + w + 0.004, mid_y, xs[i + 1] - 0.004, mid_y)

    # Bottom summary ribbon (strict like-for-like denominators, modeled W_blue, no unsupported SDG 2 claim)
    ribbon = FancyBboxPatch(
        (0.015, 0.018), 0.97, 0.062,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        fc="#ECFDF5", ec="#059669", lw=1.0, zorder=2
    )
    ax.add_patch(ribbon)
    ax.text(
        0.50, 0.049,
        "Zero-IoT Smallholder DSS  |  Modeled W_blue Change (PCO vs. Greedy): -47.0% India / -56.9% TN Overall; -20.5% / -66.9% Stressed; -57.3% / -8.3% Non-Stressed",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#065F46"
    )

    out_file = FIG_DIR / "fig0_pco_architecture.png"
    plt.savefig(out_file, bbox_inches="tight", pad_inches=0.08)
    plt.close()
    print(f"Saved {out_file.name} ({out_file.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
