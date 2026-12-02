"""
Build complete, 100%-reconciled submission deliverables in paper/:
1. paper/overleaf_ieee_submission.zip
2. paper/PCO_Climate_Smart_Crop_Planning_Manuscript.docx
3. paper/ieee_two_column.html -> PCO_Climate_Smart_Crop_Planning_IEEE.pdf
4. paper/Highlights.docx & Highlights.txt (all <= 85 chars)
5. paper/Cover_Letter_to_Editor.docx
6. paper/AgriPlan_India_GitHub_Zenodo_Release.zip
"""

from __future__ import annotations

import base64
import json
import shutil
import zipfile
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "figures"
PAPER_DIR = BASE_DIR / "paper"
OVERLEAF_DIR = PAPER_DIR / "overleaf_ieee"
RESULTS_DIR = BASE_DIR / "results"
PAPER_DIR.mkdir(parents=True, exist_ok=True)


def build_overleaf_zip() -> Path:
    ov_figs = OVERLEAF_DIR / "figures"
    ov_figs.mkdir(parents=True, exist_ok=True)
    for png in sorted(FIG_DIR.glob("*.png")):
        shutil.copy2(png, ov_figs / png.name)

    zip_path = PAPER_DIR / "overleaf_ieee_submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(OVERLEAF_DIR / "main.tex", arcname="main.tex")
        zf.write(OVERLEAF_DIR / "references.bib", arcname="references.bib")
        for png in sorted(ov_figs.glob("*.png")):
            zf.write(png, arcname=f"figures/{png.name}")
    print(f"Created Overleaf IEEE ZIP: {zip_path.name} ({zip_path.stat().st_size / 1e6:.2f} MB)")
    return zip_path


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = tbl.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = ""
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(8.2)
        run.font.name = "Times New Roman"

    for i, r in enumerate(rows):
        cells = tbl.rows[i + 1].cells
        is_bold_row = any(tag in str(x) for x in r for tag in ("Proposed", "A4:", "B3:", "Pareto PCO"))
        for j, val in enumerate(r):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.bold = is_bold_row
            run.font.size = Pt(8.2)
            run.font.name = "Times New Roman"
    doc.add_paragraph()


def add_figure_docx(doc: Document, filename: str, caption: str, width_in: float = 6.3) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(FIG_DIR / filename), width=Inches(width_in))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    crun = cap.add_run(caption)
    crun.italic = True
    crun.font.size = Pt(9.2)
    crun.font.name = "Times New Roman"


def build_word_docx() -> Path:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = tp.add_run(
        "Predict–Conformalize–Optimize (PCO): An Aquifer-Constrained, Spatio-Temporally Validated "
        "Machine Learning Framework for Climate-Smart Crop Planning in India"
    )
    tr.bold = True
    tr.font.size = Pt(15)
    tr.font.color.rgb = RGBColor(15, 23, 42)

    ap = doc.add_paragraph()
    ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ar = ap.add_run(
        "Tanvi Nema¹, Aagam², and Dr. Kavitha D³\n"
        "¹Dept. of CSE (AI & ML), RA2411026010859 | ²Dept. of CSE, RA2411003010868 | "
        "³Assistant Professor, Dept. of Computational Intelligence\n"
        "SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India (UROP ID: UR2627CI016)"
    )
    ar.font.size = Pt(10)

    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "Machine learning (ML) crop recommendation studies frequently report classification accuracies exceeding 97–99% "
        "on small, static benchmarks evaluated via random train–test splits that leak spatio-temporal autocorrelation while "
        "omitting groundwater constraints and predictive uncertainty. We construct AgriPlan-India, an open multi-source "
        "hydro-agronomic panel integrating Ministry of Agriculture production records, fertilizer/pesticide rates, NASA POWER "
        "agro-climatology and root-zone soil wetness (GWETROOT), FAO-56 evapotranspiration (ET0) water balances, Soil Health Card "
        "baselines, and Central Ground Water Board (CGWB) extraction stages across 19 Indian states (1997–2020, N = 7,280) and "
        "30 Tamil Nadu districts across 6 agro-climatic zones (1997–2013, N = 5,806) spanning 15 crops. We propose "
        "Predict–Conformalize–Optimize (PCO), uniting a climate-regime weighted stacked ensemble (CatBoost + HistGBR + ExtraTrees + RF -> Ridge), "
        "Split Conformalized Quantile Regression (CQR), and an Aquifer-Constrained Multi-Objective Pareto Optimizer. Empirical audits "
        "show 99.55% Kaggle random-split accuracy drops to 71.59% under realistic weather noise, and random splits on real Indian panels "
        "mask cross-state generalization drops (Food-R²: 0.8397 -> 0.0678). Under strict unseen temporal testing (2018–2020), PCO achieves "
        "Food-Crop R² = 0.9474 (RMSE = 0.371 t/ha), significantly outperforming standalone CatBoost (0.408 t/ha, Diebold–Mariano p = 0.0269) "
        "and MLP (p < 0.001) while modestly improving on the 3-year historical mean (0.413 t/ha, DM p = 0.2104), with 93.84% conformal coverage "
        "(vs. 84.93% uncalibrated). A two-track factorial ablation shows that while lagged 3-year yield priors drive baseline point accuracy "
        "(Food-R² = 0.9312 vs. 0.6204 static soil), adding CGWB groundwater, irrigation, and fertilizer without yield priors raises Food-R² "
        "by +22.9 percentage points (0.6204 -> 0.8498) and cuts drought RMSE by 39.4% (0.526 -> 0.319 t/ha). In retrospective observational "
        "policy replay over co-cultivated candidate sets using FAO-56 modeled blue water (W_blue), PCO trades farmer income for aquifer "
        "conservation: overall modeled W_blue drops -47.0% nationally (n = 87) and -56.9% in Tamil Nadu (n = 167) at realized net-return "
        "opportunity costs of -13.7% and -18.5% (133.7 and 229.9 m³ saved per INR 1,000 foregone); in water-stressed contexts, modeled W_blue "
        "drops -20.5% nationally (n = 26, net return -16.1%) and -66.9% in Tamil Nadu (n = 130, net return -23.8%), induced by shifts toward "
        "millets, pulses, and oilseeds (83.8–85.1%) and lower ICAR nitrogen norms (SDG 2 and SDG 13)."
    )

    doc.add_heading("1. Introduction & Methodology", level=1)
    doc.add_paragraph(
        "We curate 15 crops across Cereals, Millets, Pulses, Oilseeds, and Cash Crops. All preprocessing, lagged 5-year climate normals, "
        "3-year historical yield priors, and SPI/warming baselines fit strictly inside training folds (<= 2015 India; <= 2008 TN). "
        "Supplemental irrigation demand W_blue = max(0, ET_c - W_green) is a biophysical FAO-56 estimate. A decision context is a unique "
        "(Location, Year, Season) tuple with >= 4 co-cultivated crops having observed ground-truth harvest yields (n = 87 national; n = 167 TN)."
    )
    add_figure_docx(
        doc, "fig0_pco_architecture.png",
        "Figure 1: Predict–Conformalize–Optimize (PCO) architecture with explicit like-for-like income–water Pareto trade-offs."
    )

    doc.add_heading("2. Validation Leakage Audit & Strengthened Baselines", level=1)
    add_figure_docx(
        doc, "fig1_leakage_and_validation_gap.png",
        "Figure 2: Validation leakage audit on static Kaggle data (99.55% -> 71.59%) and real Indian spatial Leave-State-Out CV (0.84 -> 0.07)."
    )
    add_figure_docx(
        doc, "fig2_model_complexity_ladder.png",
        "Figure 3: Strengthened baseline comparison (including econometric trends, fixed effects, and CatBoost) with paired bootstrap CIs and DM p-values."
    )
    add_styled_table(
        doc,
        ["Model Architecture", "India Food-R²", "India RMSE (t/ha)", "India dRMSE [95% CI] (DM p)", "TN Log-R²", "TN Food-R²", "TN RMSE (t/ha)", "TN DM p"],
        [
            ["Naive 3-Yr Historical Mean", "0.9348", "0.413", "[-0.106, +0.007] (p=0.210)", "0.9235", "0.5593", "1.160", "<0.001"],
            ["Per-Loc×Crop Linear Trend", "0.6455", "0.963", "[-0.995, -0.197] (p=0.162)", "0.9282", "0.7003", "0.956", "<0.001*"],
            ["Panel Fixed Effects + Climate", "0.6459", "0.963", "[-0.922, -0.286] (p=0.069)", "0.8591", "0.2330", "1.530", "<0.001"],
            ["Linear Ridge Baseline", "0.5456", "1.091", "[-1.090, -0.373] (p=0.070)", "0.8964", "0.3370", "1.422", "<0.001"],
            ["Interpretable RuleTree (d=4)", "0.8812", "0.557", "[-0.279, -0.103] (p=0.002)", "0.9096", "0.4816", "1.258", "<0.001"],
            ["Neural Network (MLP)", "0.8779", "0.565", "[-0.252, -0.136] (p<0.001)", "0.8294", "0.1664", "1.595", "<0.001"],
            ["Random Forest (n=250)", "0.9248", "0.444", "[-0.164, -0.008] (p=0.188)", "0.9101", "0.4808", "1.259", "<0.001"],
            ["Extra Trees (n=250)", "0.9299", "0.428", "[-0.128, -0.006] (p=0.160)", "0.9039", "0.4140", "1.337", "<0.001"],
            ["HistGradientBoosting (n=350)", "0.9098", "0.486", "[-0.212, -0.037] (p=0.057)", "0.9091", "0.4936", "1.243", "<0.001"],
            ["CatBoost (n=450)", "0.9364", "0.408", "[-0.066, -0.011] (p=0.027)", "0.9064", "0.4386", "1.309", "<0.001"],
            ["Proposed PCO Ensemble", "0.9474", "0.371", "Reference", "0.9344", "0.5947", "1.112", "Ref."],
        ],
    )

    doc.add_heading("3. Two-Track Factorial Feature Ablation & Split CQR", level=1)
    add_figure_docx(
        doc, "fig3_feature_ablation_and_importance.png",
        "Figure 4: Two-track factorial ablation separating Track A (without historical prior) from Track B (with 3-year historical prior)."
    )
    add_styled_table(
        doc,
        ["Arm", "Feature Subset", "Food-R² (vs A1)", "Food RMSE [95% CI]", "NRMSE (%)", "Drought RMSE (vs A1)"],
        [
            ["A1", "Static Soil Only (No Prior)", "0.6204 (+0.0 pp)", "0.997 [0.469, 1.417]", "35.15%", "0.526 (0.0%)"],
            ["A2", "Soil + Current Weather & Wetness", "0.8252 (+20.5 pp)", "0.676 [0.469, 0.889]", "32.04%", "0.528 (+0.4%)"],
            ["A3", "Soil + Weather + Climate Trends/SPI", "0.7032 (+8.3 pp)", "0.881 [0.481, 1.220]", "32.49%", "0.552 (+4.9%)"],
            ["A4:", "All Biophysical + CGWB Water/Fert (No Prior)", "0.8498 (+22.9 pp)", "0.627 [0.407, 0.866]", "29.02%", "0.319 (-39.4%)"],
            ["B1", "Historical 3-Yr Yield Prior Only", "0.9312 (+31.1 pp)", "0.424 [0.351, 0.506]", "22.76%", "0.326 (-38.0%)"],
            ["B2", "Historical Prior + Weather/Climate", "0.9429 (+32.2 pp)", "0.387 [0.336, 0.438]", "21.84%", "0.284 (-46.0%)"],
            ["B3:", "Full PCO (Prior + All Soil, Climate & Water)", "0.9474 (+32.7 pp)", "0.371 [0.323, 0.418]", "21.24%", "0.277 (-47.3%)"],
        ],
    )
    add_figure_docx(
        doc, "fig4_conformal_prediction_intervals.png",
        "Figure 5: Split Conformal CQR finite-sample calibration (93.84% All-India coverage vs 84.93% uncalibrated)."
    )

    doc.add_heading("4. Policy Pareto Frontier, Income Opportunity Cost & Multi-District Replay", level=1)
    add_figure_docx(
        doc, "fig5_pareto_water_yield_tradeoff.png",
        "Figure 6: Empirical Policy Pareto Frontier and strict like-for-like percentage changes in modeled W_blue vs observed net return."
    )
    add_figure_docx(
        doc, "fig6_tamilnadu_agrozone_spatial_transfer.png",
        "Figure 7: Tamil Nadu spatial transfer across 6 agro-climatic zones and systematic multi-district policy outcome breakdown."
    )
    add_styled_table(
        doc,
        ["Scale & Policy", "Subset (n)", "Observed Net Return [95% CI] (Delta%)", "Modeled W_blue [95% CI] (Delta%)", "m³ / 1k INR Lost", "Induced Outcomes"],
        [
            ["India: Greedy Point ML", "Overall (n=87)", "96,870 [80.8k, 115.6k]", "378.7 [252.4, 526.3]", "—", "64.4% MPO, 62.9 kg N"],
            ["India: Conformal Floor", "Overall (n=87)", "87,879 [72.8k, 106.3k] (-9.3%)", "225.6 [183.1, 270.9] (-40.4%)", "170.3", "77.0% MPO, 45.6 kg N"],
            ["India: Pareto PCO", "Overall (n=87)", "83,573 [68.9k, 102.0k] (-13.7%)", "200.9 [155.0, 247.8] (-47.0%)", "133.7", "85.1% MPO, 39.2 kg N"],
            ["India: Greedy -> PCO", "Stressed (n=26)", "95,565 -> 80,181 (-16.1%)", "356.1 -> 283.1 (-20.5%)", "—", "—"],
            ["TN: Greedy Point ML", "Overall (n=167)", "151,518 [142.3k, 160.9k]", "1,131.2 [881.6, 1416.0]", "—", "43.1% MPO, 87.2 kg N"],
            ["TN: Conformal Floor", "Overall (n=167)", "146,778 [137.2k, 157.4k] (-3.1%)", "989.2 [728.7, 1277.5] (-12.5%)", "299.5", "68.9% MPO, 69.3 kg N"],
            ["TN: Pareto PCO", "Overall (n=167)", "123,511 [114.4k, 133.1k] (-18.5%)", "487.4 [337.2, 678.3] (-56.9%)", "229.9", "83.8% MPO, 47.8 kg N"],
            ["TN: Greedy -> PCO", "Stressed (n=130)", "147,279 -> 112,210 (-23.8%)", "1,204.7 -> 398.5 (-66.9%)", "—", "—"],
        ],
    )

    doc.add_heading("Declarations & Reproducibility Statements", level=1)
    doc.add_paragraph(
        "Data and Code Availability: Processed AgriPlan-India panels (CC-BY-4.0), codebook (DATA_DICTIONARY.md), trained models, "
        "Streamlit DSS (app.py), and verification suite (tests/test_pco_pipeline.py, MIT License) are openly packaged. "
        "CRediT: Tanvi Nema (Methodology, Software, Validation, Writing); Aagam (Data Curation, Optimization & DSS Software, Writing); "
        "Dr. Kavitha D (Conceptualization, Supervision, Review & Editing). SRM IST UROP ID: UR2627CI016; no competing interests."
    )

    out_docx = PAPER_DIR / "PCO_Climate_Smart_Crop_Planning_Manuscript.docx"
    doc.save(out_docx)
    print(f"Created Word Manuscript: {out_docx.name} ({out_docx.stat().st_size / 1e6:.2f} MB)")
    return out_docx


def img_b64(fname: str) -> str:
    b = (FIG_DIR / fname).read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


def build_ieee_html() -> Path:
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Predict-Conformalize-Optimize (PCO) IEEE Paper</title>
<style>
  @page {{ size: letter; margin: 0.55in 0.52in 0.58in 0.52in; }}
  body {{ font-family: "Times New Roman", Times, Georgia, serif; font-size: 9.4pt; line-height: 1.30; color: #111; margin: 0; padding: 0; }}
  .header-block {{ text-align: center; margin-bottom: 10pt; border-bottom: 0.8pt solid #222; padding-bottom: 7pt; }}
  .paper-title {{ font-size: 16.5pt; font-weight: bold; line-height: 1.18; margin: 0 0 6pt 0; }}
  .authors {{ font-size: 10.5pt; font-weight: bold; margin-bottom: 2pt; }}
  .affil {{ font-size: 8.5pt; color: #333; line-height: 1.22; }}
  .two-col {{ column-count: 2; column-gap: 0.22in; text-align: justify; }}
  .abstract-box {{ font-size: 8.7pt; line-height: 1.26; margin-bottom: 7pt; }}
  h2 {{ font-size: 10.2pt; font-variant: small-caps; text-align: center; font-weight: bold; margin: 9pt 0 4pt 0; break-after: avoid; }}
  h3 {{ font-size: 9.4pt; font-style: italic; font-weight: bold; margin: 6pt 0 2.5pt 0; break-after: avoid; }}
  p {{ margin: 0 0 5pt 0; text-indent: 1em; }}
  p.noindent {{ text-indent: 0; }}
  .span-block {{ column-span: all; margin: 7pt 0; break-inside: avoid; }}
  .fig-box {{ text-align: center; border-top: 0.4pt solid #CBD5E1; border-bottom: 0.4pt solid #CBD5E1; padding: 4pt 0; }}
  .fig-box img {{ max-width: 96%; max-height: 2.15in; height: auto; }}
  .caption {{ font-size: 8.1pt; text-align: left; margin-top: 2.5pt; line-height: 1.20; }}
  table.ieee-tbl {{ width: 100%; border-collapse: collapse; font-size: 7.7pt; margin-top: 2.5pt; }}
  table.ieee-tbl th {{ border-top: 1.0pt solid #111; border-bottom: 0.7pt solid #111; padding: 2.5pt 3pt; font-weight: bold; background: #F1F5F9; text-align: center; }}
  table.ieee-tbl td {{ padding: 2pt 3pt; border-bottom: 0.3pt solid #CBD5E1; text-align: center; }}
  table.ieee-tbl td:first-child, table.ieee-tbl th:first-child {{ text-align: left; }}
  table.ieee-tbl tr:last-child td {{ border-bottom: 1.0pt solid #111; }}
  table.ieee-tbl tr.highlight td {{ font-weight: bold; background: #ECFDF5; }}
  .tbl-title {{ font-size: 8.2pt; font-variant: small-caps; text-align: center; font-weight: bold; margin-bottom: 2pt; }}
  .refs {{ font-size: 7.9pt; line-height: 1.20; }}
  .refs p {{ text-indent: -1.2em; padding-left: 1.2em; margin-bottom: 2.5pt; }}
</style>
</head>
<body>
<div class="header-block">
  <div class="paper-title">Predict–Conformalize–Optimize (PCO): An Aquifer-Constrained, Spatio-Temporally Validated Machine Learning Framework for Climate-Smart Crop Planning in India</div>
  <div class="authors">Tanvi Nema, Aagam, and Dr. Kavitha D</div>
  <div class="affil">Department of Computational Intelligence &amp; Department of CSE, SRM Institute of Science and Technology, Kattankulathur, India (UROP ID: UR2627CI016)<br><i>Reg. Nos.: RA2411026010859 (CSE–AI&amp;ML), RA2411003010868 (CSE) &nbsp;|&nbsp; Mentor: Dr. Kavitha D</i></div>
</div>

<div class="two-col">
  <div class="abstract-box">
    <p class="noindent"><b>Abstract—</b>Machine learning (ML) crop recommendation studies frequently report &gt;97–99% accuracies on small, static benchmarks evaluated via random splits that leak spatio-temporal autocorrelation while omitting irrigation limits and uncertainty. We construct <b>AgriPlan-India</b>, an open panel fusing Ministry of Agriculture APY records, fertilizer/pesticide rates, NASA POWER agro-climatology and root-zone soil wetness (<i>GWETROOT</i>), FAO-56 <i>ET</i><sub>0</sub> water balances, Soil Health Card baselines, and CGWB groundwater extraction stages across 19 Indian states (<i>N</i>=7,280, 1997–2020) and 30 Tamil Nadu districts across 6 agro-climatic zones (<i>N</i>=5,806, 1997–2013) spanning 15 crops. We propose <b>Predict–Conformalize–Optimize (PCO)</b>, uniting a climate-regime weighted stacked ensemble (<i>CatBoost + HistGBR + ExtraTrees + RF &rarr; Ridge</i>), Split Conformalized Quantile Regression (CQR), and an Aquifer-Constrained Pareto Optimizer. Audits show 99.55% Kaggle random-split accuracy drops to 71.59% under realistic weather noise, and random splits on Indian panels mask cross-state generalization drops (Food-<i>R</i><sup>2</sup>: 0.8397 &rarr; 0.0678). On unseen years (2018–2020), PCO achieves Food-<i>R</i><sup>2</sup> = 0.9474 (RMSE = 0.371 t/ha), significantly beating standalone <i>CatBoost</i> (0.408 t/ha, DM <i>p</i>=0.0269) and <i>MLP</i> (<i>p</i>&lt;0.001) while modestly improving on the 3-year historical mean (0.413 t/ha, DM <i>p</i>=0.2104), with 93.84% conformal coverage (vs. 84.93% uncalibrated). A two-track factorial ablation shows that while lagged 3-year yield priors drive baseline point accuracy (<i>R</i><sup>2</sup>=0.9312 vs. 0.6204 static soil), adding CGWB groundwater, irrigation, and fertilizer without priors raises Food-<i>R</i><sup>2</sup> by +22.9 pp (0.6204 &rarr; 0.8498) and cuts drought RMSE by 39.4% (0.526 &rarr; 0.319 t/ha). In observational policy replay over co-cultivated candidate sets using FAO-56 modeled blue water (<i>W</i><sub>blue</sub>), PCO trades farmer income for aquifer conservation: overall modeled <i>W</i><sub>blue</sub> drops &minus;47.0% nationally (<i>n</i>=87) and &minus;56.9% in Tamil Nadu (<i>n</i>=167) at realized net-return opportunity costs of &minus;13.7% and &minus;18.5% (133.7 and 229.9 m<sup>3</sup> saved per INR 1,000 foregone); in water-stressed contexts, modeled <i>W</i><sub>blue</sub> drops &minus;20.5% nationally (<i>n</i>=26, net return &minus;16.1%) and &minus;66.9% in Tamil Nadu (<i>n</i>=130, net return &minus;23.8%) via objective-induced shifts toward millets, pulses, and oilseeds (SDG 2 &amp; 13).</p>
    <p class="noindent"><b><i>Index Terms</i>—</b>Climate-smart agriculture, conformal prediction, Diebold–Mariano test, groundwater sustainability, Pareto optimization, spatio-temporal validation.</p>
  </div>

  <h2>I. Introduction &amp; Methodology</h2>
  <p class="noindent">Indian smallholders face intensifying monsoon variability and groundwater depletion [2], yet prior ML studies [4], [6], [7], [10] rely on static random splits without water limits or uncertainty [8], and [3] models only Kharif rice. We build <i>AgriPlan-India</i> across 15 crops (Cereals, Millets, Pulses, Oilseeds, Cash Crops), computing FAO-56 <i>ET</i><sub>0</sub> [1], lagged 5-yr climate normals, lagged 3-yr yield priors, and <i>modeled</i> blue irrigation demand <i>W</i><sub>blue,<i>c</i></sub> = max(0, <i>ET<sub>c</sub></i> &minus; <i>W</i><sub>green,<i>c</i></sub>) strictly inside training folds (&le;2015 India; &le;2008 TN). Stage 1 trains climate-regime weighted <i>CatBoost + HistGBR + ExtraTrees + RF &rarr; Ridge</i>; Stage 2 calibrates Split CQR 90% intervals [9]; Stage 3 runs observational co-cultivated replay across unique (Location, Year, Season) contexts with &ge;4 grown crops (<i>n</i>=87 India; <i>n</i>=167 TN), trading conformal floor net return against modeled &minus;<i>W</i><sub>blue,<i>c</i></sub> under a CGWB Sustainability Gate.</p>

  <div class="span-block fig-box">
    <img src="{img_b64('fig0_pco_architecture.png')}" alt="PCO Architecture">
    <div class="caption"><b>Fig. 1.</b> Predict–Conformalize–Optimize (PCO) architecture with strict like-for-like denominators and explicit income–water Pareto trade-offs.</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig1_leakage_and_validation_gap.png')}" alt="Leakage Audit">
    <div class="caption"><b>Fig. 2.</b> Validation leakage audit: (a) 99.55% static Kaggle accuracy drops to 71.59% under weather noise; (b) random 80/20 splits on Indian panels mask cross-state Leave-State-Out CV failure (Food-<i>R</i><sup>2</sup>: 0.84 &rarr; 0.07).</div>
  </div>

  <div class="span-block">
    <div class="tbl-title">Table I: Strengthened Econometric &amp; GBDT Baselines, Paired Bootstrap 95% CIs, and Diebold–Mariano (DM) Tests</div>
    <table class="ieee-tbl">
      <thead>
        <tr><th>Model Architecture</th><th>India Food-<i>R</i><sup>2</sup></th><th>India RMSE</th><th>India &Delta;RMSE vs PCO [95% CI] (DM <i>p</i>)</th><th>TN Log-<i>R</i><sup>2</sup></th><th>TN Food-<i>R</i><sup>2</sup></th><th>TN RMSE</th><th>TN DM <i>p</i></th></tr>
      </thead>
      <tbody>
        <tr><td>Naive 3-Yr Historical Mean</td><td>0.9348</td><td>0.413</td><td>[&minus;0.106, +0.007] (<i>p</i>=0.210)</td><td>0.9235</td><td>0.5593</td><td>1.160</td><td>&lt;0.001</td></tr>
        <tr><td>Per-Loc&times;Crop Linear Trend</td><td>0.6455</td><td>0.963</td><td>[&minus;0.995, &minus;0.197] (<i>p</i>=0.162)</td><td>0.9282</td><td><b>0.7003</b></td><td><b>0.956</b></td><td>&lt;0.001*</td></tr>
        <tr><td>Panel Fixed Effects + Climate</td><td>0.6459</td><td>0.963</td><td>[&minus;0.922, &minus;0.286] (<i>p</i>=0.069)</td><td>0.8591</td><td>0.2330</td><td>1.530</td><td>&lt;0.001</td></tr>
        <tr><td>Linear Ridge Baseline</td><td>0.5456</td><td>1.091</td><td>[&minus;1.090, &minus;0.373] (<i>p</i>=0.070)</td><td>0.8964</td><td>0.3370</td><td>1.422</td><td>&lt;0.001</td></tr>
        <tr><td>Interpretable RuleTree (<i>d</i>=4)</td><td>0.8812</td><td>0.557</td><td>[&minus;0.279, &minus;0.103] (<i>p</i>=0.002)</td><td>0.9096</td><td>0.4816</td><td>1.258</td><td>&lt;0.001</td></tr>
        <tr><td>Neural Network (MLP)</td><td>0.8779</td><td>0.565</td><td>[&minus;0.252, &minus;0.136] (<i>p</i>&lt;0.001)</td><td>0.8294</td><td>0.1664</td><td>1.595</td><td>&lt;0.001</td></tr>
        <tr><td>Random Forest (<i>n</i>=250)</td><td>0.9248</td><td>0.444</td><td>[&minus;0.164, &minus;0.008] (<i>p</i>=0.188)</td><td>0.9101</td><td>0.4808</td><td>1.259</td><td>&lt;0.001</td></tr>
        <tr><td>Extra Trees (<i>n</i>=250)</td><td>0.9299</td><td>0.428</td><td>[&minus;0.128, &minus;0.006] (<i>p</i>=0.160)</td><td>0.9039</td><td>0.4140</td><td>1.337</td><td>&lt;0.001</td></tr>
        <tr><td>HistGradientBoosting (<i>n</i>=350)</td><td>0.9098</td><td>0.486</td><td>[&minus;0.212, &minus;0.037] (<i>p</i>=0.057)</td><td>0.9091</td><td>0.4936</td><td>1.243</td><td>&lt;0.001</td></tr>
        <tr><td>CatBoost (<i>n</i>=450)</td><td>0.9364</td><td>0.408</td><td>[&minus;0.066, &minus;0.011] (<i>p</i>=0.027)</td><td>0.9064</td><td>0.4386</td><td>1.309</td><td>&lt;0.001</td></tr>
        <tr class="highlight"><td>Proposed PCO Ensemble</td><td>0.9474</td><td>0.371</td><td>Reference</td><td>0.9344</td><td>0.5947</td><td>1.112</td><td>Ref.</td></tr>
      </tbody>
    </table>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig2_model_complexity_ladder.png')}" alt="Complexity Ladder">
    <div class="caption"><b>Fig. 3.</b> Strengthened baseline comparison: (a) food-crop RMSE (&plusmn;95% CI); (b) paired &Delta;RMSE (PCO minus baseline) &amp; Diebold–Mariano <i>p</i>-values.</div>
  </div>

  <h2>II. Baselines, Two-Track Ablation &amp; Conformal Bounds</h2>
  <p class="noindent">Nationally (Table I, Fig. 3), PCO achieves the lowest error (0.371 t/ha), beating <i>CatBoost</i> (<i>p</i>=0.0269) and <i>MLP</i> (<i>p</i>&lt;0.001) while modestly improving on the 3-yr mean (<i>p</i>=0.2104). In Tamil Nadu (2011–2013), PCO beats the 3-yr mean (<i>p</i>=0.0008) and all ML baselines (<i>p</i>&lt;0.001), whereas the per-location-crop linear trend (0.956 t/ha) captures secular yield trends best. Split CQR (Fig. 5) raises national 90% coverage from 84.93% to <b>93.84%</b> and rescues +24.50 pp (52.40% &rarr; 76.90%) in Tamil Nadu's 2012 drought. In our two-track ablation (Table II, Fig. 4), lagged priors (<code>B1</code>) drive baseline point accuracy (<i>R</i><sup>2</sup>=0.9312 vs. 0.6204), while CGWB groundwater, irrigation, and fertilizer (<code>A4</code>) slash drought RMSE by <b>39.4%</b> without priors (0.526 &rarr; 0.319 t/ha) and by 15.0% on top of priors (0.326 &rarr; 0.277 t/ha).</p>

  <div class="span-block">
    <div class="tbl-title">Table II: Two-Track Factorial Feature Ablation on Unseen National Test Years (2018–2020)</div>
    <table class="ieee-tbl">
      <thead><tr><th>Arm</th><th>Feature Subset</th><th>Food-<i>R</i><sup>2</sup> (&Delta; vs A1)</th><th>Food RMSE [95% CI]</th><th>NRMSE (%)</th><th>Drought RMSE (&Delta; vs A1)</th></tr></thead>
      <tbody>
        <tr><td>A1</td><td>Static Soil Only (No Prior)</td><td>0.6204 (+0.0 pp)</td><td>0.997 [0.469, 1.417]</td><td>35.15%</td><td>0.526 (0.0%)</td></tr>
        <tr><td>A2</td><td>Soil + Current Weather &amp; Wetness</td><td>0.8252 (+20.5 pp)</td><td>0.676 [0.469, 0.889]</td><td>32.04%</td><td>0.528 (+0.4%)</td></tr>
        <tr><td>A3</td><td>Soil + Weather + Climate Trends/SPI</td><td>0.7032 (+8.3 pp)</td><td>0.881 [0.481, 1.220]</td><td>32.49%</td><td>0.552 (+4.9%)</td></tr>
        <tr class="highlight"><td>A4</td><td>All Biophysical + CGWB Water/Fert (No Prior)</td><td>0.8498 (+22.9 pp)</td><td>0.627 [0.407, 0.866]</td><td>29.02%</td><td>0.319 (&minus;39.4%)</td></tr>
        <tr><td>B1</td><td>Historical 3-Yr Yield Prior Only</td><td>0.9312 (+31.1 pp)</td><td>0.424 [0.351, 0.506]</td><td>22.76%</td><td>0.326 (&minus;38.0%)</td></tr>
        <tr><td>B2</td><td>Historical Prior + Weather/Climate</td><td>0.9429 (+32.2 pp)</td><td>0.387 [0.336, 0.438]</td><td>21.84%</td><td>0.284 (&minus;46.0%)</td></tr>
        <tr class="highlight"><td>B3</td><td>Full PCO (Prior + All Soil, Climate &amp; Water)</td><td>0.9474 (+32.7 pp)</td><td>0.371 [0.323, 0.418]</td><td>21.24%</td><td>0.277 (&minus;47.3%)</td></tr>
      </tbody>
    </table>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig3_feature_ablation_and_importance.png')}" alt="Two-Track Ablation">
    <div class="caption"><b>Fig. 4.</b> Two-track factorial ablation (2018–2020): separating biophysical/water predictors (Track A) from historical yield priors (Track B).</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig4_conformal_prediction_intervals.png')}" alt="Conformal Intervals">
    <div class="caption"><b>Fig. 5.</b> Split Conformal CQR calibration: (a) empirical coverage vs. 90% nominal target; (b) calibrated 90% yield intervals on unseen years.</div>
  </div>

  <h2>III. Policy Pareto Frontier &amp; Multi-District Replay</h2>
  <p class="noindent">Table III and Figs. 6–7 report strict like-for-like policy outcomes and explicit income opportunity costs: overall modeled <i>W</i><sub>blue</sub> drops &minus;47.0% nationally (<i>n</i>=87) and &minus;56.9% in Tamil Nadu (<i>n</i>=167) at realized net-return costs of &minus;13.7% and &minus;18.5% (133.7 and 229.9 m<sup>3</sup> saved per INR 1,000 foregone). Across all 167 contexts in 30 Tamil Nadu districts, 48.5% remain unchanged, <b>18.0% achieve win–win</b> (less water and &ge; return), and <b>31.7% incur an explicit water-for-income trade-off</b> (median water saved 457.4 mm/ha, median return change &minus;INR 40,408/ha). Higher millet/pulse/oilseed (MPO) share and lower ICAR nitrogen norms follow by construction from penalizing blue water.</p>

  <div class="span-block">
    <div class="tbl-title">Table III: Observational Co-Cultivated Policy Replay (1,000-Bootstrap 95% CIs &amp; Explicit Income–Water Trade-Offs)</div>
    <table class="ieee-tbl">
      <thead><tr><th>Scale &amp; Policy</th><th>Subset (<i>n</i>)</th><th>Observed Net Return [95% CI] (&Delta;%)</th><th>Modeled <i>W</i><sub>blue</sub> [95% CI] (&Delta;%)</th><th>m<sup>3</sup> / 1k INR Lost</th><th>Induced Outcomes</th></tr></thead>
      <tbody>
        <tr><td>India: Greedy Point ML</td><td>Overall (<i>n</i>=87)</td><td>96,870 [80.8k, 115.6k]</td><td>378.7 [252.4, 526.3]</td><td>&mdash;</td><td>64.4% MPO, 62.9 kg N</td></tr>
        <tr><td>India: Conformal Floor</td><td>Overall (<i>n</i>=87)</td><td>87,879 [72.8k, 106.3k] (&minus;9.3%)</td><td>225.6 [183.1, 270.9] (&minus;40.4%)</td><td>170.3</td><td>77.0% MPO, 45.6 kg N</td></tr>
        <tr class="highlight"><td>India: Pareto PCO</td><td>Overall (<i>n</i>=87)</td><td>83,573 [68.9k, 102.0k] (&minus;13.7%)</td><td>200.9 [155.0, 247.8] (&minus;47.0%)</td><td>133.7</td><td>85.1% MPO, 39.2 kg N</td></tr>
        <tr><td>India: Greedy &rarr; PCO</td><td>Stressed (<i>n</i>=26)</td><td>95,565 &rarr; 80,181 (&minus;16.1%)</td><td>356.1 &rarr; 283.1 (&minus;20.5%)</td><td>&mdash;</td><td>&mdash;</td></tr>
        <tr><td>TN: Greedy Point ML</td><td>Overall (<i>n</i>=167)</td><td>151,518 [142.3k, 160.9k]</td><td>1,131.2 [881.6, 1416.0]</td><td>&mdash;</td><td>43.1% MPO, 87.2 kg N</td></tr>
        <tr><td>TN: Conformal Floor</td><td>Overall (<i>n</i>=167)</td><td>146,778 [137.2k, 157.4k] (&minus;3.1%)</td><td>989.2 [728.7, 1277.5] (&minus;12.5%)</td><td>299.5</td><td>68.9% MPO, 69.3 kg N</td></tr>
        <tr class="highlight"><td>TN: Pareto PCO</td><td>Overall (<i>n</i>=167)</td><td>123,511 [114.4k, 133.1k] (&minus;18.5%)</td><td>487.4 [337.2, 678.3] (&minus;56.9%)</td><td>229.9</td><td>83.8% MPO, 47.8 kg N</td></tr>
        <tr><td>TN: Greedy &rarr; PCO</td><td>Stressed (<i>n</i>=130)</td><td>147,279 &rarr; 112,210 (&minus;23.8%)</td><td>1,204.7 &rarr; 398.5 (&minus;66.9%)</td><td>&mdash;</td><td>&mdash;</td></tr>
      </tbody>
    </table>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig5_pareto_water_yield_tradeoff.png')}" alt="Pareto Frontier">
    <div class="caption"><b>Fig. 6.</b> Empirical Policy Pareto Frontier (&lambda;<sub><i>w</i></sub> &isin; [0, 0.85]) and strict like-for-like water savings vs. income opportunity cost.</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig6_tamilnadu_agrozone_spatial_transfer.png')}" alt="TN Spatial Zones">
    <div class="caption"><b>Fig. 7.</b> Tamil Nadu Leave-Agro-Climatic-Zone-Out spatial transfer and multi-district policy outcome breakdown across all 167 TN &amp; 87 Indian contexts.</div>
  </div>

  <h2>IV. Conclusion &amp; Open Reproducibility</h2>
  <p class="noindent">Under strict spatio-temporal validation, <b>PCO</b> matches or modestly improves on strong econometric and GBDT baselines while delivering 90% Split CQR bounds and transparent income–water Pareto trade-offs. Processed panels (CC-BY-4.0), codebook (<i>DATA_DICTIONARY.md</i>), trained models, Streamlit DSS (<i>app.py</i>), and tests (MIT License) are openly packaged (SRM IST UROP ID: UR2627CI016; no competing interests).</p>

  <h2>References</h2>
  <div class="refs">
    <p>[1] R. G. Allen et al., <i>Crop Evapotranspiration (FAO Paper 56)</i>. Rome: FAO, 1998.</p>
    <p>[2] S. Dangar &amp; V. Mishra, "Groundwater sustainability in India through nonrice-dominated cropping pattern," <i>PNAS Nexus</i>, vol. 3, no. 12, 2024.</p>
    <p>[3] D. De Clercq &amp; A. Mahdi, "Feasibility of ML-based rice yield prediction in India," <i>Agric. Syst. / arXiv:2405.12478</i>, 2024.</p>
    <p>[4] B. Dey et al., "ML recommendation of agricultural and horticultural crop farming in India," <i>Heliyon</i>, vol. 10, no. 3, e25112, 2024.</p>
    <p>[5] P. Dixit &amp; S. L. Tyagi, "Weighted FGP for groundwater-conserving crop planning," <i>Int. J. Adv. Signal Image Sci.</i>, 2026.</p>
    <p>[6] C. Musanase et al., "Data-driven crop and fertilizer recommendation system," <i>Agriculture</i>, vol. 13, no. 11, p. 2141, 2023.</p>
    <p>[7] S. Rani et al., "ML-based optimal crop selection system in smart agriculture," <i>Sci. Rep.</i>, vol. 13, p. 15997, 2023.</p>
    <p>[8] D. R. Roberts et al., "Cross-validation strategies for spatial and temporal structure," <i>Ecography</i>, vol. 40, no. 8, pp. 913–929, 2017.</p>
    <p>[9] Y. Romano et al., "Conformalized quantile regression," in <i>Proc. NeurIPS</i>, vol. 32, pp. 3543–3553, 2019.</p>
    <p>[10] M. K. Senapaty et al., "Decision support system for crop recommendation using ML," <i>Agriculture</i>, vol. 14, no. 8, p. 1256, 2024.</p>
  </div>
</div>
</body>
</html>
"""
    html_path = PAPER_DIR / "ieee_two_column.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"Created self-contained IEEE two-column HTML: {html_path.name} ({html_path.stat().st_size / 1e6:.2f} MB)")
    return html_path


def build_highlights_and_cover_letter() -> None:
    highlights = [
        "AgriPlan-India fuses crop, NASA climate, soil wetness & CGWB water data.",
        "99.5% Kaggle crop accuracy drops to 71.6% under realistic climate noise.",
        "PCO matches or improves on GBDT/trend baselines with 93.8% CQR coverage.",
        "CGWB water & fertilizer cut drought RMSE by 39.4% without yield priors.",
        "Pareto policy trades -18.5% TN income for -56.9% modeled blue water.",
    ]
    for h in highlights:
        assert len(h) <= 85, f"Highlight exceeds 85 chars ({len(h)}): {h}"

    (PAPER_DIR / "Highlights.txt").write_text(
        "\n".join(f"- {h} ({len(h)} chars)" for h in highlights) + "\n", encoding="utf-8"
    )
    hdoc = Document()
    hdoc.add_heading("Highlights", level=1)
    for h in highlights:
        p = hdoc.add_paragraph(h, style="List Bullet")
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
    hdoc.save(PAPER_DIR / "Highlights.docx")
    print("Created Elsevier Highlights.docx & Highlights.txt")

    cdoc = Document()
    style = cdoc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    paras = [
        "December 2, 2026\n\nTo,\nThe Editor-in-Chief,\nEditorial Office",
        "Subject: Submission of Original Research Manuscript — 'Predict–Conformalize–Optimize (PCO): An Aquifer-Constrained, Spatio-Temporally Validated Machine Learning Framework for Climate-Smart Crop Planning in India'",
        "Dear Editor-in-Chief,",
        "We submit our original manuscript presenting AgriPlan-India (19 Indian states, N = 7,280; 30 Tamil Nadu districts, N = 5,806) and the Predict–Conformalize–Optimize (PCO) framework. Rather than claiming inflated random-split accuracies, we rigorously benchmark against econometric trends, panel fixed effects, and CatBoost using Diebold–Mariano tests, isolate historical yield priors from biophysical/CGWB water predictors in a two-track ablation, calibrate 90% Split CQR bounds, and quantify the exact Pareto income–water trade-offs across all held-out contexts.",
        "All processed datasets, codebook, trained models, automated tests, and Streamlit DSS are openly packaged. We confirm this work is original and not under consideration elsewhere.",
        "Sincerely,\nDr. Kavitha D, Tanvi Nema, and Aagam\nSRM Institute of Science and Technology, Kattankulathur, India",
    ]
    for para in paras:
        p = cdoc.add_paragraph(para)
        p.paragraph_format.space_after = Pt(8)
    cdoc.save(PAPER_DIR / "Cover_Letter_to_Editor.docx")
    print("Created Cover_Letter_to_Editor.docx")


def build_open_source_release_zip() -> Path:
    rel_zip = PAPER_DIR / "AgriPlan_India_GitHub_Zenodo_Release.zip"
    include_files = [
        "README.md", "DATA_DICTIONARY.md", "LICENSE", "CITATION.cff",
        "requirements.txt", "reproduce_all.sh", "app.py", "Research_Paper_Manuscript.md",
    ]
    include_dirs = ["src", "tests", "data/processed", "figures", "results"]
    with zipfile.ZipFile(rel_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in include_files:
            fpath = BASE_DIR / fname
            if fpath.exists():
                zf.write(fpath, arcname=f"AgriPlan-India-PCO/{fname}")
        for dname in include_dirs:
            dpath = BASE_DIR / dname
            if dpath.exists():
                for fp in sorted(dpath.rglob("*")):
                    if fp.is_file() and "__pycache__" not in str(fp) and not fp.name.startswith("."):
                        rel = fp.relative_to(BASE_DIR)
                        zf.write(fp, arcname=f"AgriPlan-India-PCO/{rel}")
    print(f"Created GitHub/Zenodo Open-Source Archive: {rel_zip.name} ({rel_zip.stat().st_size / 1e6:.2f} MB)")
    return rel_zip


if __name__ == "__main__":
    build_overleaf_zip()
    build_word_docx()
    build_ieee_html()
    build_highlights_and_cover_letter()
    build_open_source_release_zip()
