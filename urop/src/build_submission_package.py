"""
Build complete submission-ready paper deliverables in paper/:
1. paper/overleaf_ieee_submission.zip  (1-click uploadable Overleaf IEEEtran project)
2. paper/PCO_Climate_Smart_Crop_Planning_Manuscript.docx (Elsevier/Word journal manuscript)
3. paper/ieee_two_column.html          (Print-ready IEEE two-column HTML/CSS layout for PDF compilation)
"""

from __future__ import annotations

import base64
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
        run.font.size = Pt(8.5)
        run.font.name = "Times New Roman"

    for i, r in enumerate(rows):
        cells = tbl.rows[i + 1].cells
        is_bold_row = any("Proposed" in str(x) or "Stage 4" in str(x) or "Stage 5" in str(x) for x in r)
        for j, val in enumerate(r):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.bold = is_bold_row
            run.font.size = Pt(8.5)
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
    crun.font.size = Pt(9.5)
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

    # Title
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = tp.add_run(
        "Predict–Conformalize–Optimize (PCO): An Aquifer-Constrained, Spatio-Temporally Validated "
        "Machine Learning Framework for Climate-Smart Crop Planning in India"
    )
    tr.bold = True
    tr.font.size = Pt(15.5)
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

    # Abstract
    h = doc.add_heading("Abstract", level=1)
    p = doc.add_paragraph(
        "Machine learning (ML) crop recommendation systems frequently report classification accuracies exceeding 97–99%. "
        "However, critical synthesis reveals three pervasive flaws preventing deployment across Indian smallholder agriculture: "
        "(i) reliance on small, static benchmarks (e.g., the 2,200-row Kaggle dataset) evaluated via random train–test splits "
        "that leak spatio-temporal autocorrelation; (ii) omission of irrigation constraints, aquifer depletion, and fertilizer intensity; "
        "and (iii) deterministic single-metric optimization ignoring yield uncertainty and groundwater limits. To address these gaps, "
        "we construct AgriPlan-India, an open multi-source hydro-agronomic panel integrating Ministry of Agriculture APY records, "
        "fertilizer/pesticide rates, NASA POWER agro-climatology and root-zone soil wetness (GWETROOT), FAO-56 evapotranspiration (ET0) "
        "water balances, Soil Health Card baselines, and Central Ground Water Board (CGWB) extraction stages across 19 Indian states "
        "(N = 7,280, 1997–2020) and 30 districts across 6 agro-climatic zones in Tamil Nadu (N = 5,806, 1997–2013). We propose "
        "Predict–Conformalize–Optimize (PCO), uniting a climate-regime weighted stacked ensemble (HistGBR + ExtraTrees + RF + GBR -> Ridge), "
        "distribution-free Split Conformalized Quantile Regression (CQR), and an Aquifer-Constrained Multi-Objective Pareto Optimizer with "
        "contrastive counterfactual explanations. Empirical audits demonstrate that 99.55% Kaggle random-split accuracy drops to 71.59% "
        "under realistic agro-climatic noise, while random splits on real Indian panels conceal severe cross-state generalization drops "
        "(R²: 0.8397 -> 0.0678). Under strict unseen temporal testing (2018–2020), PCO achieves food-crop R² = 0.9423, RMSE = 0.389 t/ha "
        "(95% CI: [0.334, 0.444]), drought-slice RMSE = 0.286 t/ha, and 93.84% conformal coverage. Adding CGWB groundwater, irrigation, "
        "and fertilizer features yields a +21.8 percentage-point jump in food-crop R² and cuts drought error by 29.7%. Evaluated on actual "
        "realized harvest yields, PCO slashes blue irrigation water demand by 71.1% in stressed Tamil Nadu districts (1,173.2 -> 339.0 mm/ha) "
        "and 51.4% nationally while raising climate-smart millet/pulse/oilseed recommendations to 89.7–90.4% (SDG 2 and SDG 13)."
    )
    kw = doc.add_paragraph()
    kwr = kw.add_run("Keywords: ")
    kwr.bold = True
    kw.add_run("Climate-Smart Agriculture; Conformal Prediction; Crop Recommendation; Groundwater Sustainability; Multi-Objective Pareto Optimization; Spatio-Temporal Validation.")

    doc.add_heading("1. Introduction & Digital Agriculture Market Gaps", level=1)
    doc.add_paragraph(
        "Indian agriculture supports over 140 million farming households—more than 85% cultivating holdings smaller than two hectares—"
        "under intensifying monsoon variability, unseasonal heat stress, and acute groundwater over-exploitation. Existing public platforms "
        "such as Krishi-DSS (macro GIS rasters), Soil Health Cards (static nutrient prescriptions decoupled from seasonal rainfall), and "
        "Meghdoot (one-way weather alerts) leave a critical last-mile prescriptive gap, while commercial IoT soil-sensor systems remain "
        "cost-prohibitive for marginal farmers. Meanwhile, recent ML crop-recommendation studies rely on random splits of static datasets "
        "without testing temporal or spatial generalization or bounding aquifer extraction."
    )
    add_figure_docx(
        doc, "fig0_pco_architecture.png",
        "Figure 1: Architecture of the proposed Predict–Conformalize–Optimize (PCO) climate-smart crop planning framework."
    )

    doc.add_heading("2. Materials, Data Unification (AgriPlan-India), and Agro-Hydrological Physics", level=1)
    doc.add_paragraph(
        "We construct two leakage-free empirical panels spanning 15 major crops across Cereals (Rice, Wheat, Maize), Millets (Bajra, Jowar, Ragi), "
        "Pulses (Moong, Urad, Arhar/Tur, Gram), Oilseeds (Groundnut, Sesamum, Mustard), and Cash Crops (Cotton, Sugarcane): "
        "(1) National Panel (1997–2020, N = 7,280 across 19 states) combining Ministry of Agriculture APY records, per-hectare fertilizer and "
        "pesticide rates, NASA POWER seasonal agro-climatology and root-zone soil wetness (GWETROOT), Soil Health Card baselines, irrigation %, "
        "and published CGWB Stage of Groundwater Extraction (SGE %); and (2) Tamil Nadu High-Resolution District Panel (1997–2013, N = 5,806 across "
        "30 districts and 6 ICAR Agro-Climatic Zones). Seasonal Vapor Pressure Deficit (VPD), radiation-calibrated FAO-56 ET0, Green/Blue crop water "
        "footprints (W_blue), and strictly causal lagged 5-year SPI and warming anomalies are computed without future test-year leakage."
    )

    doc.add_heading("3. Proposed PCO Methodology", level=1)
    doc.add_paragraph(
        "Stage 1 (Predict) trains four diverse tree ensembles (HistGradientBoosting, ExtraTrees, RandomForest, GradientBoosting) on log-yield "
        "z = log(1 + Y) with Group-DRO inverse climate-regime weights w_i in [0.75, 2.40] upweighting drought (SPI <= -0.75) and hot-dry seasons, "
        "combined via a non-negative Ridge meta-learner on chronological calibration data D_cal. Stage 2 (Conformalize) calibrates conditional "
        "quantile boosters q_0.05 and q_0.95 via Split Conformalized Quantile Regression (Romano et al., 2019) to guarantee finite-sample 90% "
        "yield bounds [y_low, y_high]. Stage 3 (Optimize) extracts the exact non-dominated Pareto front over (1) 90% floor net return, "
        "(2) blue-water conservation (-W_blue), and (3) drought resilience, enforcing a CGWB Aquifer Sustainability Gate (capping >700 mm guzzlers "
        "when SGE >= 90%) paired with contrastive counterfactual explanations."
    )

    doc.add_heading("4. Experimental Results and Discussion", level=1)
    doc.add_heading("4.1 Validation Leakage Audit (Gap 2)", level=2)
    add_figure_docx(
        doc, "fig1_leakage_and_validation_gap.png",
        "Figure 2: Quantitative validation leakage audit on static Kaggle data (a) and real Indian multi-crop panels across split designs (b)."
    )
    add_styled_table(
        doc,
        ["Dataset & Split Protocol", "Validation Regime", "Result", "Key Scientific Finding"],
        [
            ["Kaggle Static (n = 2,200)", "Random 80/20 Split", "99.55% Acc", "Reproduces inflated >98% literature claims"],
            ["Kaggle Static (n = 2,200)", "Climate/Field Shock (±0.35 sd)", "71.59% Acc (-28.0 pp)", "Collapses under realistic weather/sensor noise"],
            ["AgriPlan-India (Env+Water)", "Random 80/20 Split (Leaked)", "Food R² = 0.8397", "Leaks contemporaneous year & state baselines"],
            ["AgriPlan-India (Env+Water)", "Strict Temporal (2018–2020)", "Food R² = 0.8666", "Honest forecast skill when state agro-ecology is seen"],
            ["AgriPlan-India (Env+Water)", "5-Fold Leave-State-Out CV", "Food R² = 0.0678", "Proves severe cross-state hydro-climatic regime shift"],
        ],
    )

    doc.add_heading("4.2 Model Complexity Ladder & Conformal Calibration (Gaps 4 & 5)", level=2)
    add_figure_docx(
        doc, "fig2_model_complexity_ladder.png",
        "Figure 3: Complexity ladder comparison on strict unseen future years (All-India 2018–2020 and Tamil Nadu 2011–2013) and drought slice."
    )
    add_styled_table(
        doc,
        ["Model Architecture", "India Log-R² [95% CI]", "India Food-R²", "India RMSE (t/ha)", "Drought RMSE", "TN Log-R²", "TN Food MAE"],
        [
            ["Naive 3-Yr Historical Mean", "0.9716 [0.949, 0.983]", "0.9348", "0.413", "0.291", "0.9235", "0.770"],
            ["Linear Ridge Baseline", "0.9144 [0.888, 0.931]", "0.5456", "1.091", "0.819", "0.8964", "0.943"],
            ["Interpretable RuleTree (d=4)", "0.9632 [0.938, 0.977]", "0.8812", "0.558", "0.495", "0.9096", "0.821"],
            ["Neural Network (MLP)", "0.9550 [0.935, 0.966]", "0.8779", "0.565", "0.430", "0.8294", "1.046"],
            ["Random Forest (n=250)", "0.9704 [0.948, 0.982]", "0.9248", "0.444", "0.295", "0.9101", "0.814"],
            ["Extra Trees (n=250)", "0.9716 [0.954, 0.982]", "0.9299", "0.428", "0.295", "0.9039", "0.849"],
            ["HistGradientBoosting (n=350)", "0.9674 [0.947, 0.978]", "0.9098", "0.486", "0.298", "0.9091", "0.800"],
            ["Proposed PCO Ensemble", "0.9718 [0.955, 0.981]", "0.9423", "0.389", "0.286", "0.9243", "0.742"],
        ],
    )
    add_figure_docx(
        doc, "fig4_conformal_prediction_intervals.png",
        "Figure 4: Split Conformal CQR finite-sample calibration (93.84% All-India coverage vs 84.93% uncalibrated) and sorted 90% yield bounds."
    )

    doc.add_heading("4.3 Multi-Factor Feature Ablation (Gap 1)", level=2)
    add_figure_docx(
        doc, "fig3_feature_ablation_and_importance.png",
        "Figure 5: Five-stage feature ablation (2018–2020) proving CGWB groundwater, irrigation, and fertilizer cut drought RMSE by 29.7%."
    )
    add_styled_table(
        doc,
        ["Ablation Stage", "# Features", "Food-Crop R²", "Food RMSE (t/ha)", "Within-Crop NRMSE", "Drought RMSE (t/ha)"],
        [
            ["Stage 1: Static Soil Only", "8", "0.5621", "1.071", "37.71%", "0.577"],
            ["Stage 2: + Current Weather & Wetness", "21", "0.6565", "0.948", "35.92%", "0.580"],
            ["Stage 3: + Climate Normals & SPI", "25", "0.6160", "1.003", "36.32%", "0.624"],
            ["Stage 4: + CGWB Water, Irrig & Fert", "30", "0.7805 (+21.8 pp)", "0.758", "32.05%", "0.405 (-29.7%)"],
            ["Stage 5: + Causal Yield Prior (Full PCO)", "31", "0.9423 (+38.0 pp)", "0.389", "21.85%", "0.286 (-50.4%)"],
        ],
    )

    doc.add_heading("4.4 Aquifer-Constrained Pareto Crop Planning & Tamil Nadu Deep-Dive (Gap 3)", level=2)
    add_figure_docx(
        doc, "fig5_pareto_water_yield_tradeoff.png",
        "Figure 6: Seasonal crop water–return trade-off in over-exploited Tamil Nadu aquifers and realized blue-water savings."
    )
    add_figure_docx(
        doc, "fig6_tamilnadu_agrozone_spatial_transfer.png",
        "Figure 7: Tamil Nadu Leave-Agro-Climatic-Zone-Out zero-shot spatial transfer and climate-smart crop portfolio shift."
    )
    add_styled_table(
        doc,
        ["Scale & Policy", "Realized Net Return (INR/ha)", "Mean Blue Water (mm/ha)", "Stressed Aquifer Water (mm/ha)", "Mean N (kg/ha)", "Millet/Pulse/Oilseed Share"],
        [
            ["All-India: Greedy Point ML", "96,353", "378.5", "356.1", "62.1", "65.5%"],
            ["All-India: Conformal Floor ML", "87,879", "225.6", "346.9", "45.6", "77.0%"],
            ["All-India: Proposed Pareto PCO", "78,747", "184.1 (-51.4%)", "233.8 (-34.3%)", "36.7 (-40.9%)", "89.7%"],
            ["Tamil Nadu: Greedy Point ML", "1,50,961", "1,103.8", "1,173.2", "82.9", "49.1%"],
            ["Tamil Nadu: Conformal Floor ML", "1,46,778", "989.2", "1,043.1", "69.3", "68.9%"],
            ["Tamil Nadu: Proposed Pareto PCO", "1,12,270", "410.6 (-62.8%)", "339.0 (-71.1%)", "44.8 (-46.0%)", "90.4%"],
        ],
    )

    doc.add_heading("5. Conclusion", level=1)
    doc.add_paragraph(
        "By unifying multi-decadal Indian crop records, NASA POWER agro-climatology, root-zone soil wetness, and CGWB groundwater telemetry "
        "under strict spatio-temporal validation, Predict–Conformalize–Optimize (PCO) resolves the accuracy inflation and resource blind spots "
        "of existing crop-recommendation studies—achieving Food-R² = 0.9423, 93.84% conformal coverage, and 51.4% to 71.1% blue-water reductions "
        "in water-stressed aquifers in direct support of SDG 2 and SDG 13."
    )

    doc.add_heading("References", level=1)
    refs = [
        "[1] R. G. Allen, L. S. Pereira, D. Raes, and M. Smith, Crop Evapotranspiration (FAO Paper 56). Rome: FAO, 1998.",
        "[2] S. Dangar and V. Mishra, 'Groundwater sustainability in India through nonrice-dominated cropping pattern,' PNAS Nexus, vol. 3, no. 12, 2024.",
        "[3] D. De Clercq and A. Mahdi, 'Feasibility of machine learning-based rice yield prediction in India at the district level using climate reanalysis data,' Agricultural Systems / arXiv:2405.12478, 2024.",
        "[4] B. Dey, J. Ferdous, and R. Ahmed, 'Machine learning based recommendation of agricultural and horticultural crop farming in India,' Heliyon, vol. 10, no. 3, e25112, 2024.",
        "[5] P. Dixit and S. L. Tyagi, 'Weighted FGP for Groundwater-Conserving Crop Planning: A Baghpat Case Study,' Int. J. Adv. Signal Image Sci., 2026.",
        "[6] C. Musanase et al., 'Data-Driven Analysis and Machine Learning-Based Crop and Fertilizer Recommendation System,' Agriculture, vol. 13, no. 11, p. 2141, 2023.",
        "[7] S. Rani et al., 'Machine learning-based optimal crop selection system in smart agriculture,' Scientific Reports, vol. 13, p. 15997, 2023.",
        "[8] D. R. Roberts et al., 'Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,' Ecography, vol. 40, no. 8, pp. 913–929, 2017.",
        "[9] Y. Romano, E. Patterson, and E. Candès, 'Conformalized Quantile Regression,' in Proc. NeurIPS, vol. 32, pp. 3543–3553, 2019.",
        "[10] M. K. Senapaty, A. Ray, and N. Padhy, 'A Decision Support System for Crop Recommendation Using Machine Learning Classification Algorithms,' Agriculture, vol. 14, no. 8, p. 1256, 2024.",
    ]
    for r in refs:
        rp = doc.add_paragraph(r)
        rp.paragraph_format.space_after = Pt(3)
        for run in rp.runs:
            run.font.size = Pt(9.5)

    out_docx = PAPER_DIR / "PCO_Climate_Smart_Crop_Planning_Manuscript.docx"
    doc.save(out_docx)
    print(f"Created Word Manuscript: {out_docx.name} ({out_docx.stat().st_size / 1e6:.2f} MB)")
    return out_docx


def img_b64(fname: str) -> str:
    b = (FIG_DIR / fname).read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


def build_ieee_html() -> Path:
    """Create self-contained IEEE two-column print-calibrated HTML for headless Chrome PDF export."""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Predict-Conformalize-Optimize (PCO) IEEE Paper</title>
<style>
  @page {{
    size: letter;
    margin: 0.58in 0.55in 0.62in 0.55in;
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.6pt;
    line-height: 1.32;
    color: #111;
    margin: 0;
    padding: 0;
  }}
  .header-block {{
    text-align: center;
    margin-bottom: 12pt;
    border-bottom: 0.8pt solid #222;
    padding-bottom: 8pt;
  }}
  .paper-title {{
    font-size: 17.5pt;
    font-weight: bold;
    line-height: 1.18;
    margin: 0 0 8pt 0;
  }}
  .authors {{
    font-size: 10.8pt;
    font-weight: bold;
    margin-bottom: 3pt;
  }}
  .affil {{
    font-size: 8.8pt;
    color: #333;
    line-height: 1.25;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 0.24in;
    text-align: justify;
  }}
  .abstract-box {{
    font-size: 8.9pt;
    line-height: 1.28;
    margin-bottom: 8pt;
  }}
  .abstract-box b {{
    font-style: italic;
  }}
  h2 {{
    font-size: 10.5pt;
    font-variant: small-caps;
    text-align: center;
    font-weight: bold;
    margin: 10pt 0 4pt 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.6pt;
    font-style: italic;
    font-weight: bold;
    margin: 7pt 0 3pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 5.5pt 0;
    text-indent: 1em;
  }}
  p.noindent {{
    text-indent: 0;
  }}
  .eq {{
    font-family: "Times New Roman", serif;
    font-size: 9.1pt;
    text-align: center;
    background: #F8FAFC;
    border: 0.5pt solid #CBD5E1;
    border-radius: 3pt;
    padding: 4pt 5pt;
    margin: 5pt 0;
    break-inside: avoid;
  }}
  .span-block {{
    column-span: all;
    margin: 9pt 0;
    break-inside: avoid;
  }}
  .fig-box {{
    text-align: center;
    border-top: 0.4pt solid #CBD5E1;
    border-bottom: 0.4pt solid #CBD5E1;
    padding: 5pt 0;
  }}
  .fig-box img {{
    max-width: 96%;
    max-height: 2.22in;
    height: auto;
  }}
  .caption {{
    font-size: 8.3pt;
    text-align: left;
    margin-top: 3pt;
    line-height: 1.22;
  }}
  table.ieee-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.1pt;
    margin-top: 3pt;
  }}
  table.ieee-tbl th {{
    border-top: 1.1pt solid #111;
    border-bottom: 0.8pt solid #111;
    padding: 3pt 4pt;
    font-weight: bold;
    background: #F1F5F9;
    text-align: center;
  }}
  table.ieee-tbl td {{
    padding: 2.5pt 4pt;
    border-bottom: 0.3pt solid #CBD5E1;
    text-align: center;
  }}
  table.ieee-tbl td:first-child, table.ieee-tbl th:first-child {{
    text-align: left;
  }}
  table.ieee-tbl tr:last-child td {{
    border-bottom: 1.1pt solid #111;
  }}
  table.ieee-tbl tr.highlight td {{
    font-weight: bold;
    background: #ECFDF5;
  }}
  .tbl-title {{
    font-size: 8.4pt;
    font-variant: small-caps;
    text-align: center;
    font-weight: bold;
    margin-bottom: 2pt;
  }}
  ol.contrib {{
    margin: 3pt 0 6pt 0;
    padding-left: 15pt;
  }}
  ol.contrib li {{
    margin-bottom: 3pt;
  }}
  .refs {{
    font-size: 8.1pt;
    line-height: 1.22;
  }}
  .refs p {{
    text-indent: -1.3em;
    padding-left: 1.3em;
    margin-bottom: 2.8pt;
  }}
</style>
</head>
<body>

<div class="header-block">
  <div class="paper-title">Predict–Conformalize–Optimize (PCO): An Aquifer-Constrained, Spatio-Temporally Validated Machine Learning Framework for Climate-Smart Crop Planning in India</div>
  <div class="authors">Tanvi Nema, Aagam, and Dr. Kavitha D</div>
  <div class="affil">
    Department of Computational Intelligence &amp; Department of Computer Science and Engineering<br>
    SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India (UROP Project ID: UR2627CI016)<br>
    <i>Reg. Nos.: RA2411026010859 (CSE – AI &amp; ML), RA2411003010868 (CSE) &nbsp;|&nbsp; Mentor: Dr. Kavitha D</i>
  </div>
</div>

<div class="two-col">
  <div class="abstract-box">
    <p class="noindent"><b>Abstract—</b>Machine learning (ML) crop recommendation studies frequently report classification accuracies exceeding 97–99%. However, critical synthesis reveals three pervasive flaws preventing deployment across Indian smallholder agriculture: (i) reliance on small, static benchmarks (e.g., the 2,200-row Kaggle dataset) evaluated via random train–test splits that leak spatio-temporal autocorrelation; (ii) omission of irrigation constraints, aquifer depletion, and fertilizer intensity; and (iii) deterministic single-metric optimization ignoring yield uncertainty and groundwater limits. To address these gaps, we construct <b>AgriPlan-India</b>, an open multi-source hydro-agronomic panel integrating Ministry of Agriculture production records, fertilizer/pesticide rates, NASA POWER agro-climatology and root-zone soil wetness (<i>GWETROOT</i>), FAO-56 evapotranspiration (<i>ET</i><sub>0</sub>) water balances, Soil Health Card baselines, and Central Ground Water Board (CGWB) extraction stages across 19 Indian states (<i>N</i> = 7,280, 1997–2020) and 30 districts across 6 agro-climatic zones in Tamil Nadu (<i>N</i> = 5,806, 1997–2013). We propose <b>Predict–Conformalize–Optimize (PCO)</b>, uniting a climate-regime weighted stacked ensemble (<i>HistGBR + ExtraTrees + RF + GBR &rarr; Ridge</i>), distribution-free Split Conformalized Quantile Regression (CQR), and an Aquifer-Constrained Multi-Objective Pareto Optimizer with contrastive counterfactual explanations. Empirical audits prove that 99.55% Kaggle random-split accuracy drops to 71.59% under realistic agro-climatic perturbation, while random splits on real Indian panels mask cross-state generalization drops (<i>R</i><sup>2</sup>: 0.8397 &rarr; 0.0678). Under strict unseen temporal testing (2018–2020), PCO achieves food-crop <i>R</i><sup>2</sup> = 0.9423, RMSE = 0.389 t/ha (95% CI: [0.334, 0.444]), drought-slice RMSE = 0.286 t/ha, and 93.84% conformal coverage. Adding CGWB groundwater, irrigation, and fertilizer features yields a +21.8 percentage-point jump in food-crop <i>R</i><sup>2</sup> and cuts drought error by 29.7%. Evaluated on actual realized yields, PCO slashes blue irrigation demand by 71.1% in stressed Tamil Nadu districts (1,173.2 &rarr; 339.0 mm/ha) and 51.4% nationally while raising climate-smart millet/pulse/oilseed share to 89.7–90.4% (SDG 2 and SDG 13).</p>
    <p class="noindent"><b><i>Index Terms</i>—</b>Climate-smart agriculture, conformal prediction, crop recommendation, groundwater sustainability, Pareto optimization, spatio-temporal validation.</p>
  </div>

  <h2>I. Introduction</h2>
  <p class="noindent">Indian agriculture supports over 140 million farming households—more than 85% cultivating holdings below two hectares—amid intensifying southwest and northeast monsoon volatility, unseasonal heatwaves, and severe groundwater depletion [2]. Suboptimal crop choices and blanket fertilizer or flood-irrigation practices depress yields and accelerate aquifer exhaustion, directly threatening United Nations Sustainable Development Goals <b>SDG 2 (Zero Hunger)</b> and <b>SDG 13 (Climate Action)</b>.</p>
  <p>Although Digital Public Infrastructure (DPI) initiatives such as <i>Krishi-DSS</i>, the <i>Soil Health Card (SHC)</i> scheme, and <i>Meghdoot</i> have expanded macro-level monitoring, a critical last-mile prescriptive gap persists in the Indian agritech market: geospatial portals expose macro satellite layers without plot-level portfolio optimization, SHC nutrient advice remains static across monsoon anomalies, and private IoT soil-sensor systems require prohibitive capital outlay (&gt;INR 15,000/acre). Concurrently, recent academic ML studies [4], [6], [7], [10] report &gt;97% accuracies on small static datasets via random train–test splits without spatial or temporal holdouts [8], omitting groundwater limits and prediction uncertainty.</p>
  <p>To address both research and market gaps, our contributions are:</p>
  <ol class="contrib">
    <li><b>AgriPlan-India Dual-Scale Panel:</b> Zero-IoT fusion of Ministry of Agriculture APY records, fertilizer/pesticide rates, NASA POWER agro-climatology and root-zone soil wetness, FAO-56 water balances [1], SHC baselines, and CGWB extraction stages across 19 Indian states (<i>N</i> = 7,280) and 30 Tamil Nadu districts (<i>N</i> = 5,806) spanning 15 crops.</li>
    <li><b>Empirical Validation Leakage Proof:</b> Controlled perturbation and Leave-State-Out spatial cross-validation proving how random splits mask generalization failure.</li>
    <li><b>Predict–Conformalize–Optimize (PCO) Framework:</b> Uniting Group-DRO climate-regime weighted stacking, finite-sample 90% Split CQR bounds [9], and CGWB Aquifer-Constrained Pareto Optimization with contrastive counterfactual XAI.</li>
  </ol>

  <div class="span-block fig-box">
    <img src="{img_b64('fig0_pco_architecture.png')}" alt="PCO Architecture">
    <div class="caption"><b>Fig. 1.</b> Architecture of the proposed Predict–Conformalize–Optimize (PCO) framework integrating open Indian hydro-agronomic data fusion, Group-DRO climate-regime ensemble prediction, Split Conformal CQR uncertainty bounds, and CGWB aquifer-constrained Pareto crop selection.</div>
  </div>

  <h2>II. Related Work &amp; Literature Critique</h2>
  <p class="noindent">Dey et al. [4] trained five classifiers on a static 2,200-row Kaggle dataset (21 crops; N, P, K, pH, temperature, humidity, rainfall), reporting 98–99% XGBoost precision under random splitting without irrigation or temporal testing. Rani et al. [7] combined LSTM weather forecasts with Random Forest crop selection in Telangana (~97% accuracy) without cross-district holdouts or groundwater budgets. Senapaty et al. [10] merged ~246k Indian APY records with three Odisha districts and reported 100% SGDC accuracy after global <i>SMOTE</i>, symptomatic of overlapping-record leakage. Musanase et al. [6] applied an MLP neural network to Rwandan N-P-K-pH data without climate non-stationarity. De Clercq and Mahdi [3] rigorously forecasted district Kharif rice yields across 247 Indian districts (<i>R</i><sup>2</sup> &approx; 0.82), yet modeled only rice without soil fertility, aquifer limits, or multi-crop optimization. Hydrological studies by Dangar and Mishra [2] and Dixit and Tyagi [5] confirm that sustainable Indian crop planning requires shifting water-stressed aquifers away from paddy/sugarcane toward climate-resilient millets and pulses.</p>

  <h2>III. Data Unification &amp; Agro-Hydrological Physics</h2>
  <p class="noindent">We curate 15 crops across five groups: <i>Cereals</i> (Rice, Wheat, Maize), <i>Millets</i> (Bajra, Jowar, Ragi), <i>Pulses</i> (Moong, Urad, Arhar/Tur, Gram), <i>Oilseeds</i> (Groundnut, Sesamum, Mustard), and <i>Cash Crops</i> (Cotton, Sugarcane). Auditing and removing unharvested/zero rows and unit-entry outliers (&gt;99.5th training percentile) yields <i>N</i> = 7,280 state–season–crop records (1997–2020) and <i>N</i> = 5,806 Tamil Nadu district–season–crop records across 30 districts and 6 ICAR agro-climatic zones (1997–2013).</p>
  <p>From 15,876 monthly NASA POWER records, we compute seasonal Vapor Pressure Deficit (VPD), root-zone soil wetness (&theta;<sub>root</sub>), and radiation-calibrated FAO-56 reference evapotranspiration [1]:</p>
  <div class="eq"><i>ET</i><sub>0,day</sub> = max(1.2, 0.0135(<i>T</i><sub>mean</sub> + 17.78)(<i>R<sub>s</sub></i> / 2.45)&radic;[(<i>T</i><sub>max</sub> &minus; <i>T</i><sub>min</sub>)/12]) &nbsp;&nbsp;(1)</div>
  <p class="noindent">To prevent temporal leakage, rolling 5-year normals are strictly lagged (<i>t</i>&minus;5 to <i>t</i>&minus;1), and Standardized Precipitation Index (SPI) and warming anomaly (&Delta;<i>T</i>) baselines are fitted <i>exclusively</i> on training years (&le;2015 nationally; &le;2008 in Tamil Nadu). Crop water demand (<i>ET<sub>c</sub></i> = <i>K<sub>c</sub></i><i>ET</i><sub>0,season</sub>&gamma;<sub><i>c</i></sub> + &Delta;<sub>perc</sub>) is split into green rainwater/soil storage and blue irrigation demand:</p>
  <div class="eq"><i>W</i><sub>blue,<i>c</i></sub> = max(0, <i>ET<sub>c</sub></i> &minus; min(<i>ET<sub>c</sub></i>, <i>P</i><sub>eff</sub> + 60&theta;<sub>root,sow</sub>)) &nbsp;&nbsp;(2)</div>

  <h2>IV. Proposed PCO Methodology</h2>
  <h3>A. Climate-Regime Weighted Heterogeneous Ensemble</h3>
  <p class="noindent">All imputers, encoders, and scalers are fitted strictly inside training folds on log-yield <i>z</i> = log(1 + <i>Y</i>). To prevent normal monsoon years from dominating Empirical Risk Minimization, training samples are grouped into four regimes <i>g</i> &isin; {{Normal, Drought (SPI &le; &minus;0.75), Heat Anomaly (&Delta;<i>T</i> &ge; 0.45&deg;C), Compound Hot–Dry}} with dampened inverse-frequency weights <i>w<sub>i</sub></i> &prop; (0.25 / max(0.04, <i>p<sub>g(i)</sub></i>))<sup>0.45</sup> &isin; [0.75, 2.40]. Four base ensembles (<i>HistGBR</i>, <i>ExtraTrees</i>, <i>RF</i>, <i>GBR</i>) are combined on chronological calibration data <i>D</i><sub>cal</sub> via a non-negative Ridge meta-learner.</p>

  <h3>B. Split Conformalized Quantile Regression (CQR)</h3>
  <p class="noindent">Regime-weighted quantile boosters <i>q̂</i><sub>0.05</sub>(<i>x</i>) and <i>q̂</i><sub>0.95</sub>(<i>x</i>) evaluate non-conformity residuals on <i>D</i><sub>cal</sub> [9]:</p>
  <div class="eq"><i>E<sub>i</sub></i> = max(<i>q̂</i><sub>0.05</sub>(<i>X<sub>i</sub></i>) &minus; <i>z<sub>i</sub></i>, <i>z<sub>i</sub></i> &minus; <i>q̂</i><sub>0.95</sub>(<i>X<sub>i</sub></i>)), &nbsp; <i>C</i><sub>0.90</sub>(<i>x</i>) = [<i>ŷ</i><sup>low</sup>(<i>x</i>), <i>ŷ</i><sup>high</sup>(<i>x</i>)] &nbsp;&nbsp;(3)</div>
  <p class="noindent">guaranteeing finite-sample 90% prediction coverage without parametric Gaussian assumptions.</p>

  <h3>C. Aquifer-Constrained Multi-Objective Pareto Selection</h3>
  <p class="noindent">Across candidate crops <i>c</i> &isin; <i>C<sub>x</sub></i>, PCO extracts the exact Pareto front maximizing: (1) 90%-confidence floor net return <i>O</i><sub>1</sub>(<i>c</i>) = MSP<sub><i>c</i></sub><i>ŷ</i><sup>low</sup><sub><i>c</i></sub> &minus; Cost<sub><i>c</i></sub>, (2) blue-water conservation <i>O</i><sub>2</sub>(<i>c</i>) = &minus;<i>W</i><sub>blue,<i>c</i></sub>, and (3) climate resilience <i>O</i><sub>3</sub>(<i>c</i>) = &tau;<sub>drought,<i>c</i></sub> &minus; 0.25(&Delta;<i>ŷ<sub>c</sub></i> / <i>ŷ<sub>c</sub></i>). When CGWB groundwater stage is critical/over-exploited (SGE &ge; 90%) or rainfed drought stress occurs (irrig &lt; 40%, SPI &lt; &minus;0.5), water conservation weight scales upward and guzzlers (&gt;700 mm/ha) incur a sustainability gate penalty.</p>

  <div class="span-block fig-box">
    <img src="{img_b64('fig1_leakage_and_validation_gap.png')}" alt="Leakage Audit">
    <div class="caption"><b>Fig. 2.</b> Empirical validation leakage audit: (a) 99.55% static Kaggle accuracy collapses by 28.0 percentage points under realistic field/climate perturbation; (b) random 80/20 splitting on real Indian panels conceals severe zero-shot cross-state generalization drops under 5-fold Leave-State-Out CV.</div>
  </div>

  <h2>V. Experimental Results &amp; Discussion</h2>
  <h3>A. Experiment 1: Proof of Validation Leakage</h3>
  <p class="noindent">Fig. 2 demonstrates why literature accuracy claims above 98% fail in practice: Random Forest achieves 99.55% on a random 80/20 split of the 2,200-row Kaggle dataset, yet collapses to <b>71.59%</b> under realistic &plusmn;0.35&sigma; weather/sensor perturbation. On <i>AgriPlan-India</i> (env+soil+water features), random 80/20 splitting yields Food-Crop <i>R</i><sup>2</sup> = 0.8397, whereas 5-fold Leave-State-Out Spatial CV drops to <i>R</i><sup>2</sup> = 0.0678 (NRMSE = 66.97%), proving distinct cross-state agro-hydrological regimes.</p>

  <div class="span-block">
    <div class="tbl-title">Table I: Model Complexity Ladder on Strict Unseen Future Test Years (500-Bootstrap 95% CIs)</div>
    <table class="ieee-tbl">
      <thead>
        <tr>
          <th>Model Architecture</th>
          <th>India Log-<i>R</i><sup>2</sup> [95% CI]</th>
          <th>India Food-<i>R</i><sup>2</sup></th>
          <th>India Food RMSE (t/ha)</th>
          <th>Drought RMSE</th>
          <th>TN Log-<i>R</i><sup>2</sup> [95% CI]</th>
          <th>TN Food-<i>R</i><sup>2</sup></th>
          <th>TN Food MAE</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Naive 3-Yr Historical Mean</td><td>0.9716 [0.949, 0.983]</td><td>0.9348</td><td>0.413 [0.347, 0.486]</td><td>0.291</td><td>0.9235 [0.908, 0.935]</td><td><b>0.5593</b></td><td>0.770</td></tr>
        <tr><td>Linear Ridge Baseline</td><td>0.9144 [0.888, 0.931]</td><td>0.5456</td><td>1.091 [0.731, 1.471]</td><td>0.819</td><td>0.8964 [0.876, 0.912]</td><td>0.3370</td><td>0.943</td></tr>
        <tr><td>Interpretable RuleTree (<i>d</i>=4)</td><td>0.9632 [0.938, 0.977]</td><td>0.8812</td><td>0.558 [0.463, 0.655]</td><td>0.495</td><td>0.9096 [0.892, 0.924]</td><td>0.4816</td><td>0.821</td></tr>
        <tr><td>Neural Network (MLP)</td><td>0.9550 [0.935, 0.966]</td><td>0.8779</td><td>0.565 [0.492, 0.645]</td><td>0.430</td><td>0.8294 [0.794, 0.856]</td><td>0.1664</td><td>1.046</td></tr>
        <tr><td>Random Forest (<i>n</i>=250)</td><td>0.9704 [0.948, 0.982]</td><td>0.9248</td><td>0.444 [0.349, 0.547]</td><td>0.295</td><td>0.9101 [0.892, 0.924]</td><td>0.4808</td><td>0.814</td></tr>
        <tr><td>Extra Trees (<i>n</i>=250)</td><td>0.9716 [0.954, 0.982]</td><td>0.9299</td><td>0.428 [0.349, 0.514]</td><td>0.295</td><td>0.9039 [0.885, 0.919]</td><td>0.4140</td><td>0.849</td></tr>
        <tr><td>HistGradientBoosting (<i>n</i>=350)</td><td>0.9674 [0.947, 0.978]</td><td>0.9098</td><td>0.486 [0.379, 0.596]</td><td>0.298</td><td>0.9091 [0.891, 0.923]</td><td>0.4936</td><td>0.800</td></tr>
        <tr class="highlight"><td>Proposed PCO Regime Ensemble</td><td>0.9718 [0.955, 0.981]</td><td>0.9423</td><td>0.389 [0.334, 0.444]</td><td>0.286</td><td>0.9243 [0.909, 0.936]</td><td>0.5218 (Best ML)</td><td>0.742</td></tr>
      </tbody>
    </table>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig2_model_complexity_ladder.png')}" alt="Complexity Ladder">
    <div class="caption"><b>Fig. 3.</b> Complexity ladder on strict unseen test years: (a) All-India (2018–2020) and Tamil Nadu (2011–2013) food-crop RMSE; (b) monsoon-deficit drought stress-test RMSE (SPI &le; &minus;0.75).</div>
  </div>

  <h3>B. Experiment 2: Complexity Ladder &amp; Conformal Coverage</h3>
  <p class="noindent">Table I and Fig. 3 show that PCO outperforms all standalone ML models on unseen years: nationally achieving Food-<i>R</i><sup>2</sup> = 0.9423, RMSE = 0.389 t/ha (12.4% lower than Random Forest; 64.3% lower than Ridge), and drought RMSE = 0.286 t/ha. In Tamil Nadu's extreme 2011–2013 drought window, MLP degrades sharply (<i>R</i><sup>2</sup> = 0.1664), whereas PCO achieves the highest Log-<i>R</i><sup>2</sup> (0.9243) and lowest MAE (0.742 t/ha). Split Conformal CQR (Fig. 5) raises national coverage from 84.93% (uncalibrated) to <b>93.84%</b> (mean food width 1.432 t/ha), and rescues +24.50 pp of coverage (52.40% &rarr; 76.90%) during Tamil Nadu's severe 2012 drought shift.</p>

  <div class="span-block fig-box">
    <img src="{img_b64('fig3_feature_ablation_and_importance.png')}" alt="Feature Ablation">
    <div class="caption"><b>Fig. 4.</b> Five-stage feature ablation (2018–2020): (a) adding CGWB groundwater, irrigation, and fertilizer (Stage 4) slashes drought RMSE by 29.7%; (b) irrigation coverage (21.4%) and CGWB groundwater extraction stage (11.3%) rank as the top hydro-agronomic predictors.</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig4_conformal_prediction_intervals.png')}" alt="Conformal Intervals">
    <div class="caption"><b>Fig. 5.</b> Split Conformal CQR calibration: (a) empirical coverage vs. 90% nominal target; (b) calibrated 90% yield bounds across unseen test instances.</div>
  </div>

  <h3>C. Experiment 3 &amp; 4: Feature Ablation &amp; Spatial Zone CV</h3>
  <p class="noindent">In our 5-stage ablation (Fig. 4), weather variables alone (Stages 2–3) fail to lower drought error (0.577 &rarr; 0.580 t/ha) because drought vulnerability hinges on irrigation buffering. Adding <b>CGWB groundwater stage, irrigation %, and fertilizer rate (Stage 4)</b> lifts Food-<i>R</i><sup>2</sup> from 0.6160 to <b>0.7805 (+21.8 pp over static soil)</b> and cuts drought RMSE by <b>29.7%</b> (0.405 t/ha). Leave-Agro-Climatic-Zone-Out CV across Tamil Nadu's 6 zones (Fig. 7a) yields zero-shot Log-<i>R</i><sup>2</sup> from 0.9196 to 0.9653.</p>

  <div class="span-block">
    <div class="tbl-title">Table II: Pre-Sowing Crop Recommendation Policies Evaluated on Actual Realized Yields &amp; Blue-Water Demand</div>
    <table class="ieee-tbl">
      <thead>
        <tr>
          <th>Scale &amp; Policy</th>
          <th>Realized Net Return (INR/ha)</th>
          <th>Overall <i>W</i><sub>blue</sub> (mm/ha)</th>
          <th>Stressed-Aquifer <i>W</i><sub>blue</sub> (mm/ha)</th>
          <th>Mean N Rate (kg/ha)</th>
          <th>NDCG@3</th>
          <th>Millet / Pulse / Oilseed Share</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>All-India: 1. Greedy Point ML</td><td>96,353</td><td>378.5</td><td>356.1</td><td>62.1</td><td>0.9545</td><td>65.5%</td></tr>
        <tr><td>All-India: 2. Conformal Floor ML</td><td>87,879</td><td>225.6</td><td>346.9</td><td>45.6</td><td>0.8968</td><td>77.0%</td></tr>
        <tr class="highlight"><td>All-India: 3. Proposed Pareto PCO</td><td>78,747</td><td>184.1 (&minus;51.4%)</td><td>233.8 (&minus;34.3%)</td><td>36.7 (&minus;40.9%)</td><td>0.8102</td><td>89.7%</td></tr>
        <tr><td>Tamil Nadu: 1. Greedy Point ML</td><td>1,50,961</td><td>1,103.8</td><td>1,173.2</td><td>82.9</td><td>0.9400</td><td>49.1%</td></tr>
        <tr><td>Tamil Nadu: 2. Conformal Floor ML</td><td>1,46,778</td><td>989.2</td><td>1,043.1</td><td>69.3</td><td>0.9005</td><td>68.9%</td></tr>
        <tr class="highlight"><td>Tamil Nadu: 3. Proposed Pareto PCO</td><td>1,12,270</td><td>410.6 (&minus;62.8%)</td><td>339.0 (&minus;71.1%)</td><td>44.8 (&minus;46.0%)</td><td>0.7023</td><td>90.4%</td></tr>
      </tbody>
    </table>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig5_pareto_water_yield_tradeoff.png')}" alt="Pareto Optimization">
    <div class="caption"><b>Fig. 6.</b> Multi-objective Pareto optimization: (a) seasonal water–return trade-off in over-exploited Tamil Nadu aquifers (SGE &ge; 95%); (b) realized blue irrigation water savings across stressed aquifers.</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig6_tamilnadu_agrozone_spatial_transfer.png')}" alt="TN Spatial Zones">
    <div class="caption"><b>Fig. 7.</b> Tamil Nadu regional deep-dive: (a) Leave-Agro-Climatic-Zone-Out zero-shot spatial transfer; (b) portfolio shift from water-intensive cash crops to climate-smart millets, pulses, and oilseeds under PCO.</div>
  </div>

  <h3>D. Experiment 5: Pareto Crop Planning &amp; Counterfactuals</h3>
  <p class="noindent">Scored on actual observed harvest yields across 87 unseen national contexts and 167 unseen Tamil Nadu contexts (Table II, Figs. 6–7), PCO cuts blue irrigation water demand by <b>71.1% in water-stressed Tamil Nadu aquifers</b> (1,173.2 &rarr; 339.0 mm/ha, saving 8,342 m<sup>3</sup>/ha) and <b>51.4% nationally</b>, cuts nitrogen demand by 40.9–46.0%, and boosts millet/pulse/oilseed share to ~90%. In over-exploited Dharmapuri (SGE = 114%, 2011 Kharif), PCO pivots from Cotton to Groundnut, saving 410.7 mm/ha of blue water while <i>increasing</i> realized net profit from INR 1,67,048/ha to INR 1,73,476/ha.</p>

  <h2>VI. Conclusion</h2>
  <p class="noindent">By uniting open multi-decadal Indian crop statistics, NASA POWER agro-climatology, root-zone soil wetness, and CGWB groundwater telemetry under strict spatio-temporal validation, <b>Predict–Conformalize–Optimize (PCO)</b> resolves the accuracy inflation and resource blind spots of existing crop-recommendation systems, advancing SDG 2 and SDG 13 across vulnerable smallholder agro-ecosystems.</p>

  <h2>References</h2>
  <div class="refs">
    <p>[1] R. G. Allen, L. S. Pereira, D. Raes, and M. Smith, <i>Crop Evapotranspiration (FAO Paper 56)</i>. Rome: FAO, 1998.</p>
    <p>[2] S. Dangar and V. Mishra, "Groundwater sustainability in India through nonrice-dominated cropping pattern," <i>PNAS Nexus</i>, vol. 3, no. 12, 2024.</p>
    <p>[3] D. De Clercq and A. Mahdi, "Feasibility of machine learning-based rice yield prediction in India at the district level using climate reanalysis data," <i>Agric. Syst. / arXiv:2405.12478</i>, 2024.</p>
    <p>[4] B. Dey, J. Ferdous, and R. Ahmed, "Machine learning based recommendation of agricultural and horticultural crop farming in India," <i>Heliyon</i>, vol. 10, no. 3, e25112, 2024.</p>
    <p>[5] P. Dixit and S. L. Tyagi, "Weighted FGP for groundwater-conserving crop planning: A Baghpat case study," <i>Int. J. Adv. Signal Image Sci.</i>, 2026.</p>
    <p>[6] C. Musanase et al., "Data-driven analysis and ML-based crop and fertilizer recommendation system," <i>Agriculture</i>, vol. 13, no. 11, p. 2141, 2023.</p>
    <p>[7] S. Rani et al., "Machine learning-based optimal crop selection system in smart agriculture," <i>Sci. Rep.</i>, vol. 13, p. 15997, 2023.</p>
    <p>[8] D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," <i>Ecography</i>, vol. 40, no. 8, pp. 913–929, 2017.</p>
    <p>[9] Y. Romano, E. Patterson, and E. Candès, "Conformalized quantile regression," in <i>Proc. NeurIPS</i>, vol. 32, pp. 3543–3553, 2019.</p>
    <p>[10] M. K. Senapaty, A. Ray, and N. Padhy, "A decision support system for crop recommendation using ML classification," <i>Agriculture</i>, vol. 14, no. 8, p. 1256, 2024.</p>
  </div>
</div>
</body>
</html>
"""
    html_path = PAPER_DIR / "ieee_two_column.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"Created self-contained IEEE two-column HTML: {html_path.name} ({html_path.stat().st_size / 1e6:.2f} MB)")
    return html_path


if __name__ == "__main__":
    build_overleaf_zip()
    build_word_docx()
    build_ieee_html()
