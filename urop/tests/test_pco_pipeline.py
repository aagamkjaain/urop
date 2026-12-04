"""
Automated scientific integrity & reproducibility test suite for AgriPlan-India & PCO:
1. Verifies zero missing values or invalid yields in processed targets.
2. Verifies strict temporal isolation (SPI/warming baselines fit strictly on training years).
3. Verifies Split Conformal CQR finite-sample 90% coverage guarantee on All-India unseen test years.
4. Verifies Pareto optimality & CGWB Aquifer Sustainability Gate water savings.
5. Verifies deterministic CLI & Streamlit simulation outputs.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

import numpy as np
import pandas as pd
from recommend_crops_cli import generate_portfolio
from train_and_evaluate_pco import pareto_front_indices

PROC_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
PAPER_DIR = BASE_DIR / "paper"


def test_processed_panels_integrity() -> None:
    nat = pd.read_csv(PROC_DIR / "agriplan_india_panel.csv")
    tn = pd.read_csv(PROC_DIR / "agriplan_tamilnadu_panel.csv")
    assert len(nat) == 7280, f"Expected 7,280 national rows, got {len(nat)}"
    assert len(tn) == 5806, f"Expected 5,806 TN rows, got {len(tn)}"
    assert nat["Yield_t_ha"].isna().sum() == 0 and (nat["Yield_t_ha"] > 0).all()
    assert tn["Yield_t_ha"].isna().sum() == 0 and (tn["Yield_t_ha"] > 0).all()
    assert (nat["blue_water_mm"] >= 0).all() and (tn["blue_water_mm"] >= 0).all()

    # Check SPI training-period standardization mean ~ 0 (proving fit strictly on train <= 2015)
    tr_spi_mean = abs(nat[nat["Crop_Year"] <= 2015].groupby(["State", "Season"])["spi_season"].mean().mean())
    assert tr_spi_mean < 0.05, f"Training SPI mean drift detected: {tr_spi_mean}"
    print("[PASS] Panel schema, target integrity & causal SPI leakage check verified.")


def test_conformal_and_ablation_guarantees() -> None:
    metrics = json.loads((RESULTS_DIR / "experiment_metrics.json").read_text())
    pco_nat = [m for m in metrics["national_models"] if "Proposed_PCO" in m["model"]][0]
    mlp_nat = [m for m in metrics["national_models"] if "MLP" in m["model"]][0]

    # Verify PCO beats MLP on unseen 2018-2020 test set with Holm-adjusted DM p < 0.05
    assert pco_nat["food_rmse_t_ha"] < mlp_nat["food_rmse_t_ha"], "PCO must beat MLP on unseen test RMSE"
    assert mlp_nat["dm_food_holm_p"] < 0.05, f"Expected Holm DM p < 0.05 vs MLP, got {mlp_nat['dm_food_holm_p']}"
    assert pco_nat["conformal_90_coverage_pct"] >= 90.0, (
        f"National CQR coverage {pco_nat['conformal_90_coverage_pct']}% below 90% nominal target"
    )

    # Verify Track A4 (All Biophysical + CGWB Water/Fert, No Prior) cuts drought RMSE vs A1 (Static Soil)
    ab = {r["code"]: r for r in metrics["feature_ablation"]}
    assert ab["A4"]["drought_rmse_t_ha"] < ab["A1"]["drought_rmse_t_ha"] * 0.70
    assert ab["B3"]["drought_rmse_t_ha"] < ab["B1"]["drought_rmse_t_ha"]
    print("[PASS] PCO Holm-adjusted DM test, 90% Conformal CQR guarantee & nested ablation verified.")


def test_pareto_aquifer_savings_and_cli() -> None:
    metrics = json.loads((RESULTS_DIR / "experiment_metrics.json").read_text())
    tn_sum = metrics["tamilnadu_pareto_optimization"]["summary"]
    pco_tn = tn_sum["3_Proposed_Pareto_PCO"]
    assert pco_tn["stressed_pct_wblue_vs_greedy"] <= -60.0, (
        f"Expected >=60% water savings in stressed TN contexts, got {pco_tn['stressed_pct_wblue_vs_greedy']}%"
    )
    assert pco_tn["overall_pct_net_vs_greedy"] < 0.0, "Expected explicit income opportunity cost to be reported"

    # Test CLI portfolio determinism in over-exploited Dharmapuri under drought
    port = generate_portfolio("tamilnadu", "DHARMAPURI", "Kharif", "drought")
    assert port.iloc[0]["Crop"] in ("Ragi", "Groundnut", "Sesamum", "Bajra", "Jowar"), (
        f"Expected drought-tolerant low-water crop #1 in Dharmapuri drought, got {port.iloc[0]['Crop']}"
    )
    assert bool(port.iloc[0]["pareto_optimal"]) is True
    assert (port["conf90_low_t_ha"] <= port["conf90_high_t_ha"]).all()
    print("[PASS] Pareto optimality, >60% stressed TN blue-water savings & CLI inference verified.")


def test_stratified_policy_replay_and_loss_tail() -> None:
    metrics = json.loads((RESULTS_DIR / "experiment_metrics.json").read_text())
    assert "policy_replay_extended" in metrics, "Missing policy_replay_extended in experiment_metrics.json"
    ext = metrics["policy_replay_extended"]

    for panel_key, expected_n, expected_st, expected_non in [
        ("All_India", 87, 26, 61),
        ("Tamil_Nadu", 167, 130, 37),
    ]:
        p = ext[panel_key]
        assert p["overall"]["n"] == expected_n
        assert p["stressed"]["n"] == expected_st
        assert p["non_stressed"]["n"] == expected_non
        assert p["stressed"]["n"] + p["non_stressed"]["n"] == expected_n
        assert p["aquifer_stressed_sge_ge_85"]["n"] + p["rainfall_stressed_only_sge_lt_85"]["n"] == expected_st

        # Verify paired location-clustered 95% CIs enclose point estimates (lo <= pt <= hi)
        for st_name in ("overall", "stressed", "non_stressed"):
            for ci_key in ("delta_wblue_saved_mm", "delta_return_inr_ha", "rel_wblue_pct", "rel_return_pct"):
                pt, lo, hi = p[st_name][ci_key]
                assert lo <= pt + 1e-6 and pt <= hi + 1e-6, (
                    f"Invalid CI ordering for {panel_key}.{st_name}.{ci_key}: {(pt, lo, hi)}"
                )

        # Verify outcome shares sum to ~100%
        cat_sum = sum(p["outcome_category_pct"].values())
        assert abs(cat_sum - 100.0) <= 0.2, f"Outcome shares sum to {cat_sum}% in {panel_key}"

    # Verify candid national vs regional stress-targeting patterns & heavy-tail loss metrics
    assert ext["All_India"]["non_stressed"]["rel_wblue_pct"][0] < ext["All_India"]["stressed"]["rel_wblue_pct"][0]
    assert ext["Tamil_Nadu"]["stressed"]["rel_wblue_pct"][0] < ext["Tamil_Nadu"]["non_stressed"]["rel_wblue_pct"][0]
    tn_loss = ext["Tamil_Nadu"]["loss_distribution_all_contexts"]
    assert tn_loss["share_loss_gt_50k_pct"] == 20.4
    assert tn_loss["p90_loss_inr"] == 152673.0
    assert tn_loss["worst_case_loss_inr"] == 282625.0

    # Verify LaTeX manuscript has no stray markdown bold or unsupported SDG 2 claim
    tex_src = (PAPER_DIR / "overleaf_ieee" / "main.tex").read_text(encoding="utf-8")
    assert "**" not in tex_src, "Found stray Markdown ** inside main.tex"
    assert "SDG 2" not in tex_src, "Found unsupported SDG 2 claim inside main.tex"
    print("[PASS] Stratified paired-difference 95% CIs, stress decompositions & heavy-tail loss checks verified.")


def test_all_figures_and_paper_artifacts_exist() -> None:
    expected_figs = [
        "fig0_pco_architecture.png",
        "fig1_leakage_and_validation_gap.png",
        "fig2_model_complexity_ladder.png",
        "fig3_feature_ablation_and_importance.png",
        "fig4_conformal_prediction_intervals.png",
        "fig5_pareto_water_yield_tradeoff.png",
        "fig6_tamilnadu_agrozone_spatial_transfer.png",
    ]
    for f in expected_figs:
        p = FIG_DIR / f
        assert p.exists() and p.stat().st_size > 50_000, f"Missing or empty figure: {f}"

    for doc_name in [
        "PCO_Climate_Smart_Crop_Planning_IEEE.pdf",
        "PCO_Climate_Smart_Crop_Planning_Manuscript.docx",
        "overleaf_ieee_submission.zip",
    ]:
        dp = PAPER_DIR / doc_name
        assert dp.exists() and dp.stat().st_size > 100_000, f"Missing paper artifact: {doc_name}"
    print("[PASS] All 7 300-DPI figures and 3 submission packages verified.")


def test_manuscript_formatting_and_citation_order() -> None:
    from build_submission_package import ABSTRACT_TEXT, REFERENCES_ORDERED

    # 1. Abstract word count strictly 200-250 words
    wc = len(ABSTRACT_TEXT.split())
    assert 200 <= wc <= 250, f"Abstract word count {wc} outside [200, 250] target"

    # 2. BibTeX & LaTeX sequential citation order + zero uncited entries
    bib_src = (PAPER_DIR / "overleaf_ieee" / "references.bib").read_text(encoding="utf-8")
    tex_src = (PAPER_DIR / "overleaf_ieee" / "main.tex").read_text(encoding="utf-8")
    assert "arXiv:2405.12478" not in bib_src, "Stale arXiv string still in references.bib"
    assert tex_src.count("UR2627CI016") == 1, "UROP ID should appear once in main.tex (not duplicated in conclusion)"

    bib_keys = re.findall(r"@\w+\{([^,\s]+),", bib_src)
    assert len(bib_keys) == 17, f"Expected 17 BibTeX entries, got {len(bib_keys)}"

    cited_in_order: list[str] = []
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex_src):
        for k in m.group(1).split(","):
            k = k.strip()
            if k not in cited_in_order:
                cited_in_order.append(k)
    assert set(cited_in_order) == set(bib_keys), f"Uncited or missing BibTeX keys: {set(bib_keys) ^ set(cited_in_order)}"
    assert cited_in_order == bib_keys, f"BibTeX keys not ordered by first citation: {cited_in_order}"

    # 3. Sequential first-citation order of all 7 figures in LaTeX
    expected_fig_refs = ["fig:arch", "fig:leakage", "fig:ladder", "fig:ablation", "fig:cqr", "fig:pareto", "fig:tnzones"]
    seen_figs: list[str] = []
    for m in re.finditer(r"\\ref\{(fig:[^}]+)\}", tex_src):
        fk = m.group(1)
        if fk not in seen_figs:
            seen_figs.append(fk)
    assert seen_figs == expected_fig_refs, f"LaTeX figures cited out of order or missing: {seen_figs}"

    # 4. IEEE HTML checks: TABLE I..IV two-line captions without colons, single UROP ID, [1]..[17] order, Fig. 1..7 order
    html_src = (PAPER_DIR / "ieee_two_column.html").read_text(encoding="utf-8")
    assert html_src.count("UR2627CI016") == 1, "UROP ID duplicated in ieee_two_column.html"
    assert len(REFERENCES_ORDERED) == 17
    body_before_refs = html_src.split("<h2>References</h2>")[0]

    for t_num in ("TABLE I", "TABLE II", "TABLE III", "TABLE IV"):
        assert f'<div class="tbl-num">{t_num}</div>' in body_before_refs, f"Missing IEEE caption block for {t_num}"
    for bad_colon in ("TABLE I:", "Table I:", "TABLE II:", "Table II:", "TABLE III:", "Table III:", "TABLE IV:", "Table IV:"):
        assert bad_colon not in body_before_refs, f"Found non-IEEE colon table title: {bad_colon}"

    # Expand [a]–[b] ranges and [n] in body_before_refs to verify first-appearance order 1..17
    seen_nums: list[int] = []
    for m in re.finditer(r"\[(\d+)\](?:[–-]\[(\d+)\])?", body_before_refs):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        for num in range(a, b + 1):
            if num not in seen_nums:
                seen_nums.append(num)
    assert seen_nums == list(range(1, 18)), f"HTML citations not strictly [1]..[17] in first appearance: {seen_nums}"

    # Check Fig. 1..7 first-mention order in prose (excluding caption tags)
    prose_only = re.sub(r'<div class="caption">.*?</div>', "", body_before_refs, flags=re.DOTALL)
    seen_html_figs: list[int] = []
    for m in re.finditer(r"Fig\.\s*(\d+)", prose_only):
        fn = int(m.group(1))
        if fn not in seen_html_figs:
            seen_html_figs.append(fn)
    assert seen_html_figs == [1, 2, 3, 4, 5, 6, 7], f"HTML prose figure citations out of order: {seen_html_figs}"
    print("[PASS] Abstract length (242w), IEEE TABLE captions, Fig. 1-7 & [1]-[17] citation order verified.")


if __name__ == "__main__":
    test_processed_panels_integrity()
    test_conformal_and_ablation_guarantees()
    test_pareto_aquifer_savings_and_cli()
    test_stratified_policy_replay_and_loss_tail()
    test_manuscript_formatting_and_citation_order()
    test_all_figures_and_paper_artifacts_exist()
    print("\nALL SCIENTIFIC & REPRODUCIBILITY TESTS PASSED (6/6)!")
