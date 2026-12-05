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

ABSTRACT_TEXT = (
    "Machine learning (ML) crop-recommendation studies often report >97% accuracy on small static "
    "datasets using random splits while omitting groundwater limits and uncertainty. We build AgriPlan-India, "
    "an open panel fusing official production and input records, NASA POWER agro-climatology and root-zone "
    "wetness, FAO-56 evapotranspiration (ET0) water balances, Soil Health Card baselines, and CGWB "
    "extraction stages across 19 states (N=7,280, 1997–2020) and 30 Tamil Nadu "
    "districts (six agro-climatic zones, N=5,806, 1997–2013) spanning 15 crops. We propose "
    "Predict–Conformalize–Optimize (PCO), uniting a climate-regime weighted ensemble (CatBoost, HistGBR, "
    "ExtraTrees, RF stacked via Ridge), Split Conformalized Quantile Regression (CQR), and a CGWB-gated "
    "multi-objective utility rule. In a 22-crop classification audit, 99.55% Kaggle random-split accuracy falls to 71.59% under "
    "weather noise; in yield regression, biophysical Leave-State-Out Food-R² collapses from 0.84 (random split) to 0.07. On unseen years, "
    "PCO attains national Food-RMSE=0.371 t/ha (Food-R²=0.9474, n=726), lowering error vs. MLP and RuleTree "
    "(Holm-adjusted cluster Diebold–Mariano tests) with comparable RMSE to the 3-year mean and single GBDTs. In "
    "Tamil Nadu (Food-RMSE=1.112 t/ha, n=1,183), PCO outperforms all ML baselines but trails a per-district-crop linear trend "
    "(0.956 t/ha). Split CQR achieves 93.84% national coverage and 76.90% under Tamil Nadu's 2012 drought "
    "shift (+24.5 pp over uncalibrated quantiles). Nested ablation shows yield priors drive baseline R², "
    "whereas CGWB water, irrigation, and fertilizer cut non-prior drought RMSE by 42.2%. In oracle-timing "
    "replay, PCO cuts stressed modeled blue-water depth (W_blue) by -66.9% in Tamil Nadu at "
    "-23.8% return (all-TN: 20.4% lose >INR 50,000/ha), while national savings "
    "(-47.0% overall, -20.5% stressed) concentrate in sugarcane and Punjab/Haryana."
)

REFERENCES_ORDERED = [
    '[1] S. Dangar and V. Mishra, "Groundwater sustainability in India through nonrice-dominated cropping pattern," PNAS Nexus, vol. 3, no. 9, p. pgae378, 2024, doi: 10.1093/pnasnexus/pgae378.',
    '[2] B. Dey, J. Ferdous, and R. Ahmed, "Machine learning based recommendation of agricultural and horticultural crop farming in India under the regime of NPK, soil pH and three climatic variables," Heliyon, vol. 10, no. 3, p. e25112, 2024.',
    '[3] M. K. Senapaty, A. Ray, and N. Padhy, "A decision support system for crop recommendation using machine learning classification algorithms," Agriculture, vol. 14, no. 8, p. 1256, 2024.',
    '[4] C. Musanase et al., "Data-driven analysis and machine learning-based crop and fertilizer recommendation system for revolutionizing farming practices," Agriculture, vol. 13, no. 11, p. 2141, 2023.',
    '[5] D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," Ecography, vol. 40, no. 8, pp. 913–929, 2017.',
    '[6] S. Rani, A. K. Mishra, A. Kataria, S. Mallik, and H. Qin, "Machine learning-based optimal crop selection system in smart agriculture," Sci. Rep., vol. 13, p. 15997, 2023.',
    '[7] D. De Clercq and A. Mahdi, "Feasibility of machine learning-based rice yield prediction in India at the district level using climate reanalysis and remote sensing data," Agric. Syst., vol. 220, art. no. 104099, 2024, doi: 10.1016/j.agsy.2024.104099.',
    '[8] K. F. Davis, D. D. Chiarelli, M. C. Rulli, A. Chhatre, B. Richter, D. Singh, and R. DeFries, "Alternative cereals can improve water use and nutrient supply in India," Sci. Adv., vol. 4, no. 7, art. no. eaao1108, 2018, doi: 10.1126/sciadv.aao1108.',
    '[9] Directorate of Economics and Statistics, District-wise Area, Production and Yield (APY) Statistics, Ministry of Agriculture and Farmers Welfare, Govt. of India, New Delhi, 2022.',
    '[10] A. H. Sparks, "nasapower: A NASA POWER global meteorology, surface solar energy and climatology data client for R," J. Open Source Softw., vol. 3, no. 30, p. 1035, 2018.',
    '[11] R. G. Allen, L. S. Pereira, D. Raes, and M. Smith, Crop Evapotranspiration: Guidelines for Computing Crop Water Requirements, FAO Irrigation and Drainage Paper 56. Rome: FAO, 1998.',
    '[12] Central Ground Water Board (CGWB), National Compilation on Dynamic Ground Water Resources of India, Ministry of Jal Shakti, Govt. of India, Faridabad, 2023.',
    '[13] Dept. of Agriculture, Cooperation and Farmers Welfare, Soil Health Card (SHC) Scheme and ICAR-NBSS&LUP District Soil Fertility Baselines, Govt. of India, New Delhi, 2020.',
    '[14] L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, "CatBoost: unbiased boosting with categorical features," in Proc. NeurIPS, vol. 31, 2018, pp. 6638–6648.',
    '[15] Y. Romano, E. Patterson, and E. Candès, "Conformalized quantile regression," in Proc. NeurIPS, vol. 32, 2019, pp. 3543–3553.',
    '[16] R. F. Barber, E. J. Candès, A. Ramdas, and R. J. Tibshirani, "Conformal prediction beyond exchangeability," Ann. Statist., vol. 51, no. 2, pp. 816–845, 2023.',
    '[17] F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," J. Bus. Econ. Statist., vol. 13, no. 3, pp. 253–263, 1995.',
]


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


def add_styled_table(
    doc: Document,
    tbl_num: str,
    tbl_caption: str,
    headers: list[str],
    rows: list[list[str]],
    footnote: str | None = None,
) -> None:
    p_num = doc.add_paragraph()
    p_num.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_num.paragraph_format.space_after = Pt(1)
    r_num = p_num.add_run(tbl_num)
    r_num.bold = True
    r_num.font.size = Pt(9.5)
    r_num.font.name = "Times New Roman"

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(4)
    r_cap = p_cap.add_run(tbl_caption)
    r_cap.italic = True
    r_cap.font.size = Pt(9.5)
    r_cap.font.name = "Times New Roman"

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
        is_bold_row = any(tag in str(x) for x in r for tag in ("Proposed", "A4", "B3", "overall (Greedy"))
        for j, val in enumerate(r):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.bold = is_bold_row
            run.font.size = Pt(8.2)
            run.font.name = "Times New Roman"

    if footnote:
        pf = doc.add_paragraph()
        pf.paragraph_format.space_before = Pt(2)
        pf.paragraph_format.space_after = Pt(6)
        rf = pf.add_run(footnote)
        rf.font.size = Pt(8.2)
        rf.font.name = "Times New Roman"
    else:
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
        "Predict–Conformalize–Optimize (PCO): A Groundwater-Aware Machine Learning Framework "
        "with Spatio-Temporal Audit for Climate-Smart Crop Planning in India"
    )
    tr.bold = True
    tr.font.size = Pt(15)
    tr.font.color.rgb = RGBColor(15, 23, 42)

    ap = doc.add_paragraph()
    ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ar = ap.add_run(
        "Tanvi Nema, Aagam Jain, and D. Kavitha\n"
        "SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India"
    )
    ar.font.size = Pt(10)

    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(ABSTRACT_TEXT)

    doc.add_heading("1. Introduction & Related Work", level=1)
    doc.add_paragraph(
        "Indian agriculture supports over 140 million farming households—more than 85% cultivating holdings below two hectares—"
        "amid intensifying monsoon volatility and severe groundwater depletion [1]. Tabular crop-recommendation classifiers [2]–[4] "
        "evaluate NPK-and-climate benchmarks via random splits that leak spatial and temporal autocorrelation [5]. Rani et al. [6] "
        "advance beyond static weather inputs by coupling LSTM weather forecasts with random-forest crop selection, yet still omit "
        "multi-state spatial block holdouts, calibrated yield intervals, and aquifer extraction limits. De Clercq and Mahdi [7] "
        "rigorously validate temporal district generalization across 247 Indian districts (R² ≈ 0.82) using reanalysis and remote sensing, "
        "but model only Kharif rice. Conversely, deterministic crop-reallocation studies such as Davis et al. [8] demonstrate substantial "
        "national irrigation savings from replacing rice with coarse cereals and millets, yet optimize over historical average yields and "
        "water footprints without learned agro-climatic yield models or conformal downside uncertainty."
    )

    doc.add_heading("2. Data Unification & PCO Methodology", level=1)
    doc.add_paragraph(
        "Figure 1 summarizes the four-stage PCO pipeline across 15 crops (Cereals, Millets, Pulses, Oilseeds, Cash Crops). Seasonal yield "
        "(Y = Production/Area, t/ha) and fertilizer/pesticide rates (kg/ha) come from MoA&FW Area, Production and Yield (APY) records [9]; "
        "monthly agro-climatology and root-zone soil wetness (theta_root = GWETROOT) come from NASA POWER [10] across 15,876 location–month "
        "records to compute FAO-56 water balances [11]. Hydrogeological stress is indexed by Central Ground Water Board (CGWB) Stage of "
        "Groundwater Extraction (SGE%, annual draft / net recharge * 100; >=90% Critical, >=100% Over-Exploited) and regional gross irrigated "
        "area share (irrig in [0, 100]%) [12], paired with Soil Health Card (SHC) and Indian Council of Agricultural Research–National Bureau "
        "of Soil Survey and Land Use Planning (ICAR–NBSS&LUP) soil baselines [13] plus Commission for Agricultural Costs and Prices (CACP) "
        "2023–24 Minimum Support Price (MSP_c, INR/t), cultivation cost (Cost_c, INR/ha), and fixed per-crop ICAR nitrogen norms "
        "(N_c in [20, 220] kg N/ha). Tamil Nadu's 30 plains/delta districts span six of its seven National Agricultural Research Project "
        "(NARP) agro-climatic zones; the seventh zone (Hilly and High Altitude, e.g., The Nilgiris) grows perennial plantation/horticultural "
        "crops (tea, coffee, spices, potato) rather than the 15 field crops in AgriPlan-India."
    )
    doc.add_paragraph(
        "FAO-56 Water Balance [11]: Daily reference ET0_day = max(1.2, 0.0135 * (T_mean + 17.78) * (R_s / 2.45) * sqrt(max(1, T_max - T_min)/12)) "
        "(radiation-calibrated Hargreaves–Makkink form using 2-m mean air temperature T_mean with the +17.78°C Fahrenheit-origin offset and "
        "NASA POWER surface shortwave radiation R_s divided by latent heat 2.45 MJ/kg), summed over season months to ET0_season. Crop demand "
        "ET_c = K_c * ET0_season * gamma_c + Delta_perc (mm), where K_c in [0.65, 1.25] is the FAO-56 seasonal crop coefficient, L_c in [70, 330] "
        "is typical crop growth duration in days, gamma_c = clip(L_c/135, 0.55, 2.20) is the duration scaling factor, and Delta_perc is percolation "
        "(220 mm rice, 180 mm sugarcane, 0 others), is partitioned into effective green water W_green,c = min(ET_c, P_eff(P) + 60 * theta_sow) and "
        "modeled blue-water irrigation depth W_blue,c = max(0, ET_c - W_green,c) (mm; over 1 ha = 10,000 m², 1 mm depth = 10 m³/ha; no metered "
        "aquifer outcome). Rolling 5-year climate means and 3-year yield priors are strictly lagged, and SPI_s and Delta T are fitted strictly "
        "on training years (<= 2015 India; <= 2008 TN)."
    )
    doc.add_paragraph(
        "Stage 1 (Predict), Baselines & Stage 2 (Split CQR): Training rows on z = log(1 + Y) are assigned to four regimes—Compound Hot–Dry "
        "(SPI_s <= -0.75 and Delta T >= 0.45°C), Drought (SPI_s <= -0.75), Heat Anomaly (Delta T >= 0.45°C), or Normal—with normalized inverse-frequency "
        "weights w_i = clip(w_tilde / mean(w_tilde), 0.75, 2.40), w_tilde_r = (0.25 / max(0.04, pi_r))^0.45. CatBoost [14], HistGBR, ExtraTrees, "
        "and RF are stacked via non-negative Ridge on D_cal (n_cal = 734 India; 642 TN). Econometric baselines include Per-Loc×Crop Linear Trend "
        "(z = alpha_{i,c} + beta_{i,c}(t - t_bar) with empirical-Bayes slope shrinkage n/(n+6)) and Panel Fixed Effects + Climate "
        "(z = mu_{i,c} + delta_s + theta * t + beta^T x_env via L2-penalized Ridge alpha=2.0, where theta is the linear time-trend slope). "
        "Split CQR [15] fits q_0.05, q_0.95 strictly on D_tr, computes E_i = max(q_0.05(x_i) - z_i, z_i - q_0.95(x_i)) on D_cal, and sets "
        "Q_hat_0.90 at quantile ceil((n_cal+1)*0.90)/n_cal to form [max(0, exp(q_0.05 - Q_hat_0.90) - 1), exp(q_0.95 + Q_hat_0.90) - 1], "
        "auditing temporal regime-shift sensitivity [16]. Tests use cluster-robust Diebold–Mariano (DM) statistics [17] with Holm–Bonferroni "
        "correction (bootstrap draws: 700 Table I RMSE, 1,000 paired dRMSE, 600 Table II ablation, 2,000 whole-location Table III replay)."
    )
    doc.add_paragraph(
        "Stage 3 (Optimize & Replay): Across unique (Location, Year, Season) contexts with >= 4 co-cultivated candidate crops C (n = 87 India; "
        "n = 167 TN), candidate objectives are O1 = y_low * MSP - Cost, O2 = -W_blue, and O3 = tau_drought - 0.25*(y_high - y_low)/max(0.1, y_hat), "
        "where tau_drought in [0.15, 0.90] is the fixed per-crop agronomic drought-tolerance score (0.15 sugarcane, 0.20 rice up to 0.88 ragi, "
        "0.90 bajra). Let O_tilde in [0, 1] denote within-context min–max normalization and P <= C denote the non-dominated 3-objective Pareto front "
        "over (O1_tilde, O2_tilde, O3_tilde). Greedy Point ML picks argmax(y_hat * MSP - Cost); Conformal Floor picks argmax O1 (lambda_w = 0). "
        "PCO maximizes U_c = max(0, 1 - 1.15*lambda_w)*O1_tilde + lambda_w*O2_tilde + 0.15*lambda_w*O3_tilde - P_gate - P_dom, with "
        "lambda_w = 0.16 + 0.24*s, s = clip(clip((SGE-60)/60,0,1) + 0.35*I[SPI_s<=-0.6] + 0.25*I[irrig<45%], 0, 1), Pareto-dominance penalty "
        "P_dom = 0.15*min(1, lambda_w/0.35)*I[c not in P], and CGWB gate P_gate = 0.45*min(1, lambda_w/0.35)*I[W_blue > 700 mm] whenever "
        "lambda_w > 0.05 and (SGE >= 90% or (irrig < 40% and SPI_s < -0.5)). Contexts are stressed if SGE >= 85% or SPI_s <= -0.6. All constants "
        "are hand-set heuristics fixed prior to replay, and replay features use realized in-season values (oracle/hindsight scenario)."
    )
    add_figure_docx(
        doc, "fig0_pco_architecture.png",
        "Figure 1. Predict–Conformalize–Optimize (PCO) architecture integrating data fusion, climate-regime ensemble, Split CQR, and CGWB-gated replay."
    )

    doc.add_heading("3. Perturbation Fragility, Baselines & Holm-DM Tests", level=1)
    doc.add_paragraph(
        "Figure 2 separates perturbation fragility from spatial generalization: on the 2,200-row static Kaggle dataset (Figure 2a), 99.55% "
        "random-split accuracy drops to 71.59% under +-0.35 sigma weather noise; on AgriPlan-India biophysical+water predictors without yield priors "
        "(Figure 2b), random 80/20 yields Food-R² = 0.8397 and strict temporal yields 0.8666, whereas 5-fold Leave-State-Out CV collapses to 0.0678. "
        "In Table I and Figure 3a–b, PCO (0.371 t/ha) significantly beats MLP (p < 0.001) and RuleTree (p = 0.027) nationally, matching the 3-yr mean "
        "and single GBDTs; in Tamil Nadu, PCO (1.112 t/ha) beats the 3-yr mean and all ML baselines, while Per-Loc×Crop Linear Trend (0.956 t/ha) outperforms PCO."
    )
    add_figure_docx(
        doc, "fig1_leakage_and_validation_gap.png",
        "Figure 2. Perturbation fragility on static Kaggle data (a) and Leave-State-Out biophysical spatial CV audit on AgriPlan-India (b)."
    )
    add_styled_table(
        doc,
        "TABLE I",
        "Strengthened Baselines, Cluster-Block 95% CIs, and Holm-Adjusted Cluster-DM Tests (n_India=726, 39 Clusters; n_TN=1,183, 90 Clusters)",
        ["Model Architecture", "India Food-R²", "India RMSE (t/ha)", "India dRMSE [Cluster CI] (Holm p)", "TN Log-R²", "TN Food-R²", "TN RMSE (t/ha)", "TN Holm p"],
        [
            ["Naive 3-Yr Historical Mean", "0.9348", "0.413", "[-0.112, +0.011] (p=0.467‡)", "0.9235", "0.5593", "1.160", "0.001"],
            ["Per-Loc×Crop Linear Trend", "0.6455", "0.963", "[-1.021, -0.184] (p=0.325)", "0.9282", "0.7003", "0.956", "0.001*"],
            ["Panel Fixed Effects + Climate", "0.6459", "0.963", "[-0.966, -0.240] (p=0.293)", "0.8591", "0.2330", "1.530", "<0.001"],
            ["Linear Ridge Baseline", "0.5456", "1.091", "[-1.087, -0.370] (p=0.151)", "0.8964", "0.3370", "1.422", "<0.001"],
            ["Interpretable RuleTree (d=4)", "0.8812", "0.557", "[-0.285, -0.104] (p=0.027)", "0.9096", "0.4816", "1.258", "<0.001"],
            ["Neural Network (MLP)", "0.8779", "0.565", "[-0.261, -0.129] (p<0.001)", "0.8294", "0.1664", "1.595", "<0.001"],
            ["Random Forest (n=250)", "0.9248", "0.444", "[-0.172, -0.013] (p=0.467‡)", "0.9101", "0.4808", "1.259", "<0.001"],
            ["Extra Trees (n=250)", "0.9299", "0.428", "[-0.133, -0.003] (p=0.467‡)", "0.9039", "0.4140", "1.337", "<0.001"],
            ["HistGradientBoosting (n=350)", "0.9098", "0.486", "[-0.216, -0.033] (p=0.311)", "0.9091", "0.4936", "1.243", "<0.001"],
            ["CatBoost (n=450)", "0.9364", "0.408", "[-0.067, -0.012] (p=0.175)", "0.9064", "0.4386", "1.309", "<0.001"],
            ["Proposed PCO Ensemble", "0.9474", "0.371", "Reference", "0.9344", "0.5947", "1.112", "Ref."],
        ],
        footnote=(
            "*Negative result wrt PCO: in Tamil Nadu (2011–2013), Per-Loc×Crop Linear Trend outperforms PCO on food-crop RMSE "
            "(dRMSE = [+0.075, +0.242], Holm p = 0.001). ‡Unadjusted cluster-DM p-values are 0.156 (RF, rank 8/10), 0.167 (Extra Trees, "
            "rank 9/10), and 0.225 (3-Yr Mean, rank 10/10); Holm–Bonferroni step-down monotonicity ties ranks 8–10 at 3 × 0.1555 = 0.467."
        ),
    )
    add_figure_docx(
        doc, "fig2_model_complexity_ladder.png",
        "Figure 3. Strengthened baseline comparison: (a) food-crop RMSE (+-95% cluster CI); (b) paired dRMSE and Holm-adjusted DM p-values."
    )

    doc.add_heading("4. Nested Two-Track Ablation & Split Conformal CQR", level=1)
    doc.add_paragraph(
        "In Table II and Figure 4a–b (n_food = 726, n_drought = 111), lagged 3-year priors (B1, 0.424 t/ha) drive baseline R² (0.9312 vs 0.6204 A1), "
        "A3 underperforms A2 due to unbuffered SPI anomalies without irrigation share (irrig), and adding CGWB water, irrig, and fertilizer (A3 -> A4) "
        "raises Food-R² by +14.7 pp and cuts drought RMSE by 42.2% (0.552 -> 0.319 t/ha). In Figure 5a–b, Split CQR achieves 93.84% national coverage "
        "(width 1.432 t/ha) and rescues Tamil Nadu coverage by +24.5 pp from 52.40% to 76.90% (width 2.131 t/ha, 13.1 pp below 90% under the 2012 drought shift)."
    )
    add_styled_table(
        doc,
        "TABLE II",
        "Nested Two-Track Feature Ablation (n_food=726, n_drought=111, 600-Draw Cluster-Block 95% CIs)",
        ["Arm", "Feature Subset", "Food-R² (vs A1)", "Food RMSE [Cluster CI]", "NRMSE_wc (%)§", "Drought RMSE [Cluster CI] (vs A1)"],
        [
            ["A1", "Static Soil Only (No Prior)", "0.6204 (+0.0 pp)", "0.997 [0.492, 1.511]", "34.84%", "0.526 [0.273, 0.742] (0.0%)"],
            ["A2", "Soil + Current Weather & Wetness", "0.8252 (+20.5 pp)", "0.676 [0.477, 0.928]", "30.01%", "0.528 [0.296, 0.737] (+0.4%)"],
            ["A3", "Soil + Weather + Climate Trends/SPI", "0.7032 (+8.3 pp)", "0.881 [0.497, 1.286]", "32.99%", "0.552 [0.279, 0.773] (+4.9%)"],
            ["A4", "All Biophysical + CGWB Water/Fert (No Prior)", "0.8498 (+22.9 pp)", "0.627 [0.415, 0.900]", "28.21%", "0.319 [0.233, 0.398] (-39.4%)"],
            ["B1", "Historical 3-Yr Yield Prior Only", "0.9312 (+31.1 pp)", "0.424 [0.343, 0.513]", "23.02%", "0.326 [0.255, 0.395] (-38.0%)"],
            ["B2", "Historical Prior + Weather/Climate", "0.9429 (+32.2 pp)", "0.387 [0.329, 0.437]", "21.67%", "0.284 [0.223, 0.365] (-46.0%)"],
            ["B3", "Full PCO (Prior + All Soil, Climate & Water)", "0.9474 (+32.7 pp)", "0.371 [0.319, 0.421]", "21.22%", "0.277 [0.209, 0.356] (-47.3%)"],
        ],
        footnote="§NRMSE_wc is the unweighted mean across all crops (n_c >= 5) of 100 * RMSE_c / mean(Y_c), which scales differently from pooled raw t/ha food-crop RMSE.",
    )
    add_figure_docx(
        doc, "fig3_feature_ablation_and_importance.png",
        "Figure 4. Nested two-track ablation (a) and top non-prior biophysical/water predictors in Track A4 (b)."
    )
    add_figure_docx(
        doc, "fig4_conformal_prediction_intervals.png",
        "Figure 5. Split Conformal CQR empirical coverage (a) and calibrated 90% yield bounds across unseen instances (b)."
    )

    doc.add_heading("5. Policy Replay, Regional Zone Transfer & Heavy-Tail Loss", level=1)
    doc.add_paragraph(
        "Figure 6a–b and Tables III–IV evaluate policy replay with 2,000-draw location-clustered paired-difference 95% CIs. Overall modeled "
        "W_blue falls -47.0% (177.8 mm = 1,778 m³/ha saved; 133.7 m³/kINR foregone) nationally and -56.9% (643.8 mm = "
        "6,438 m³/ha saved; 229.9 m³/kINR foregone) in Tamil Nadu. Nationally, PCO saves less water in stressed (-20.5%) "
        "than non-stressed (-57.3%) contexts because 20/26 stressed contexts are rainfall-only (SGE < 85%, -10.3% saved) versus 6 Punjab/Haryana "
        "aquifer-stressed contexts (-48.0% at -33.0% return), while 6 sugarcane-greedy contexts drive the non-stressed drop (-90.4%, vs. -7.9% "
        "without them). In Tamil Nadu—where biophysical PCO transfers zero-shot across all six field-crop NARP zones with Leave-Zone-Out "
        "Log-R² in [0.920, 0.965] (Figure 7a)—stress targeting cuts W_blue by -66.9% (806.2 mm saved; -72.9% aquifer-stressed) vs. -8.3% in "
        "non-stressed contexts (though 6 non-stressed TN sugarcane-greedy contexts with mean modeled W_blue = 4,521.2 mm, Table III, never "
        "trigger the gate). Across contexts (Figure 7b, Table IV), All-India comprises 74.7% (65/87) unchanged, 4.6% (4/87) gain (3.4% win–win "
        "+ 1.1% other gain), and 20.7% (18/87) loss (18.4% trade-off + 2.3% forecast miss); across all 167 TN contexts, 20.4% lose >INR 50,000/ha "
        "(p90 loss INR 152,673/ha, worst case INR 282,625/ha)."
    )
    add_figure_docx(
        doc, "fig5_pareto_water_yield_tradeoff.png",
        "Figure 6. Empirical Policy Pareto Frontier (a) and stratified Overall, Stressed, and Non-Stressed paired percentage changes with 95% cluster CIs (b)."
    )
    add_figure_docx(
        doc, "fig6_tamilnadu_agrozone_spatial_transfer.png",
        "Figure 7. Tamil Nadu Leave-Agro-Climatic-Zone-Out spatial transfer across 6 NARP zones (a) and multi-district policy outcome breakdown (b)."
    )
    add_styled_table(
        doc,
        "TABLE III",
        "Stratified Observational Policy Replay with Location-Clustered Paired-Difference 95% CIs (2,000 Bootstrap Draws)",
        ["Panel / Stratum (Policy Comparison)", "n (Locs)", "W_blue (mm)‖", "dW_blue Saved (mm) [95% CI]", "Rel. W_blue [95% CI]", "dReturn INR/ha [95% CI]", "Rel. Return [95% CI]"],
        [
            ["India: Conformal Floor vs Greedy", "87 (19)", "378.7 -> 225.6", "153.1 (170.3 m³/kINR)", "-40.4%", "-8,991 (96.9k->87.9k)", "-9.3%"],
            ["India overall (Greedy -> PCO)", "87 (19)", "378.7 -> 200.9", "177.8 [40.2, 385.2]", "-47.0% [-66.1, -15.9]", "-13,298 [-23,988, -5,275]", "-13.7% [-23.5, -5.8]"],
            ["India stressed (SGE>=85 or SPI<=-0.6)", "26 (12)", "356.1 -> 283.1", "73.0 [17.8, 127.7]", "-20.5% [-37.5, -5.4]", "-15,383 [-31,586, -986]", "-16.1% [-26.1, -1.4]"],
            ["  -> Rainfall-only stressed (SGE<85)", "20 (10)", "337.7 -> 302.9", "34.8 [0.0, 72.1]", "-10.3% [-21.7, 0.0]", "-3,465 [-11,517, +2,542]", "-4.7% [-14.3, +4.5]"],
            ["  -> Aquifer-stressed (SGE>=85: PB, HR)†", "6 (2)", "417.6 -> 217.0", "200.6 (descriptive)", "-48.0%", "-55,113 (descriptive)", "-33.0%"],
            ["India non-stressed", "61 (17)", "388.3 -> 165.8", "222.5 [18.2, 520.9]", "-57.3% [-74.1, -10.2]", "-12,409 [-25,584, -3,073]", "-12.7% [-25.7, -3.1]"],
            ["  -> Excl. 6 sugarcane-greedy contexts", "55 (16)", "172.8 -> 159.1", "13.7 [0.6, 33.4]", "-7.9% [-16.6, -0.4]", "-4,816 [-10,089, -993]", "-5.2% [-11.6, -1.1]"],
            ["  -> 6 sugarcane-greedy contexts only", "6 (3)", "2,364.0 -> 227.3", "2,136.7 [1,392.6, 3,577.8]", "-90.4% [-100.0, -86.1]", "-82,010 [-153,776, -5,154]", "-56.9% [-66.8, -8.5]"],
            ["TN: Conformal Floor vs Greedy", "167 (30)", "1,131.2 -> 989.2", "142.0 (299.5 m³/kINR)", "-12.5%", "-4,740 (151.5k->146.8k)", "-3.1%"],
            ["TN overall (Greedy -> PCO)", "167 (30)", "1,131.2 -> 487.4", "643.8 [485.3, 803.4]", "-56.9% [-68.7, -44.3]", "-28,007 [-37,929, -18,132]", "-18.5% [-25.2, -12.1]"],
            ["TN stressed (SGE>=85 or SPI<=-0.6)", "130 (30)", "1,204.7 -> 398.5", "806.2 [644.6, 946.2]", "-66.9% [-77.7, -54.4]", "-35,069 [-45,504, -23,998]", "-23.8% [-30.6, -16.8]"],
            ["  -> Aquifer-stressed (SGE>=85)", "90 (15)", "1,213.9 -> 328.7", "885.2 [708.2, 1,033.2]", "-72.9% [-83.0, -59.8]", "-38,560 [-50,255, -26,441]", "-25.0% [-31.8, -17.5]"],
            ["  -> Rainfall-only stressed (SGE<85)", "40 (15)", "1,184.1 -> 555.4", "628.7 [288.7, 921.2]", "-53.1% [-80.2, -27.5]", "-27,216 [-48,944, -4,103]", "-20.7% [-37.0, -3.2]"],
            ["TN non-stressed", "37 (12)", "872.8 -> 800.0", "72.8 [11.9, 157.9]", "-8.3% [-16.4, -1.6]", "-3,192 [-11,889, +6,014]", "-1.9% [-7.5, +3.6]"],
            ["  -> Excl. 6 sugarcane-greedy contexts", "31 (12)", "166.7 -> 79.8", "86.9 [14.2, 190.4]", "-52.1% [-64.0, -22.4]", "-3,809 [-14,140, +6,914]", "-2.5% [-9.9, +4.3]"],
            ["  -> 6 sugarcane-greedy contexts only", "6 (6)", "4,521.2 -> 4,521.2", "0.0 [0.0, 0.0]", "0.0% [0.0, 0.0]", "0 [0, 0]", "0.0% [0.0, 0.0]"],
        ],
        footnote=(
            "‖W_blue is seasonal irrigation depth in mm; over 1 ha (10,000 m²), 1 mm = 10 m³/ha (so 177.8 mm = 1,778 m³/ha ÷ 13.298 kINR/ha = "
            "133.7 m³/kINR, and 643.8 mm = 6,438 m³/ha ÷ 28.007 kINR/ha = 229.9 m³/kINR). †With only k=2 clustering states (Punjab, Haryana), the cluster-bootstrap interval is degenerate and omitted."
        ),
    )
    add_styled_table(
        doc,
        "TABLE IV",
        "Per-Context Return Change, Outcome Sub-Splits, and Heavy-Tail Loss Distribution (PCO - Greedy, INR/ha)",
        ["Panel / Subset", "Unchanged", "Gain (Win–Win / Other)", "Loss (Trade-Off / Miss)", "Loss > 50k", "Loss > 80k", "Mean Loss (If Loss)¶", "p90 Loss", "p95 Loss", "Worst Case"],
        [
            ["All-India (all n=87)", "74.7%", "4.6% (3.4% / 1.1%)", "20.7% (18.4% / 2.3%)", "9.2%", "8.0%", "69,143", "43,693", "111,220", "187,905"],
            ["Tamil Nadu (all n=167)", "48.5%", "18.0% (18.0% / 0.0%)", "33.5% (31.7% / 1.8%)", "20.4%", "15.0%", "103,892", "152,673", "208,751", "282,625"],
            ["Tamil Nadu (switched, n=86)", "0.0%", "34.9% (34.9% / 0.0%)", "65.1% (61.6% / 3.5%)", "39.5%", "29.1%", "103,892", "208,433", "231,678", "282,625"],
        ],
        footnote=(
            "¶Share and percentile columns (p90, p95, with loss_i = max(0, Greedy_i - PCO_i)) are unconditional across all n contexts in the row, "
            "whereas Mean Loss (If Loss) averages strictly over losing contexts (n_loss = 18 in India, 56 in TN), explaining why India's conditional "
            "mean loss (INR 69,143/ha) exceeds its unconditional p90 loss (INR 43,693/ha)."
        ),
    )

    doc.add_heading("6. Conclusion & Reproducibility", level=1)
    doc.add_paragraph(
        "Under strict temporal and spatial audits, PCO matches strong GBDTs and the 3-year mean nationally while beating MLP and RuleTree, "
        "and beats all learned ML baselines in Tamil Nadu while trailing a per-district-crop linear trend. Split CQR achieves 93.84% national "
        "coverage and rescues +24.5 pp in Tamil Nadu (76.90% under the 2012 drought shift). Oracle-timing replay demonstrates strong stress-targeted "
        "modeled blue-water reductions in Tamil Nadu (-66.9% stressed vs. -8.3% non-stressed), whereas national savings concentrate in sugarcane and "
        "Punjab/Haryana contexts, and right-skewed farmer income losses motivate targeted ecosystem-service compensation and pre-sowing seasonal forecasts. "
        "Processed AgriPlan-India panels (CC-BY-4.0), codebook (DATA_DICTIONARY.md), trained models, Streamlit DSS (app.py), and verification suite "
        "(tests/test_pco_pipeline.py, MIT License) are openly packaged."
    )

    doc.add_heading("References", level=1)
    for ref in REFERENCES_ORDERED:
        pr = doc.add_paragraph(ref)
        pr.paragraph_format.space_after = Pt(3)
        for r in pr.runs:
            r.font.size = Pt(9.5)
            r.font.name = "Times New Roman"

    out_docx = PAPER_DIR / "PCO_Climate_Smart_Crop_Planning_Manuscript.docx"
    doc.save(out_docx)
    print(f"Created Word Manuscript: {out_docx.name} ({out_docx.stat().st_size / 1e6:.2f} MB)")
    return out_docx


def img_b64(fname: str) -> str:
    b = (FIG_DIR / fname).read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


def build_ieee_html() -> Path:
    refs_html = "\n".join(f"    <p>{r.replace('&', '&amp;')}</p>" for r in REFERENCES_ORDERED)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Predict-Conformalize-Optimize (PCO) IEEE Paper</title>
<style>
  @page {{ size: letter; margin: 0.50in 0.48in 0.52in 0.48in; }}
  body {{ font-family: "Times New Roman", Times, Georgia, serif; font-size: 9.1pt; line-height: 1.27; color: #111; margin: 0; padding: 0; }}
  .header-block {{ text-align: center; margin-bottom: 8pt; border-bottom: 0.8pt solid #222; padding-bottom: 6pt; }}
  .paper-title {{ font-size: 15.4pt; font-weight: bold; line-height: 1.18; margin: 0 0 5pt 0; }}
  .authors {{ font-size: 10.3pt; font-weight: bold; margin-bottom: 2pt; }}
  .affil {{ font-size: 8.2pt; color: #333; line-height: 1.20; }}
  .two-col {{ column-count: 2; column-gap: 0.20in; text-align: justify; }}
  .abstract-box {{ font-size: 8.4pt; line-height: 1.24; margin-bottom: 6.5pt; }}
  h2 {{ font-size: 9.9pt; font-variant: small-caps; text-align: center; font-weight: bold; margin: 7.5pt 0 3pt 0; break-after: avoid; }}
  h3 {{ font-size: 9.1pt; font-style: italic; font-weight: bold; margin: 5pt 0 2pt 0; break-after: avoid; }}
  p {{ margin: 0 0 4pt 0; text-indent: 1em; }}
  p.noindent {{ text-indent: 0; }}
  .eq-box {{ font-size: 8.3pt; text-align: center; margin: 3pt 0; padding: 2pt 3pt; background: #F8FAFC; border-left: 1.5pt solid #0F766E; text-indent: 0; }}
  .span-block {{ column-span: all; margin: 6pt 0; break-inside: avoid; }}
  .fig-box {{ text-align: center; border-top: 0.4pt solid #CBD5E1; border-bottom: 0.4pt solid #CBD5E1; padding: 3pt 0; }}
  .fig-box img {{ max-width: 96%; max-height: 2.00in; height: auto; }}
  .caption {{ font-size: 7.9pt; text-align: left; margin-top: 2pt; line-height: 1.17; }}
  .tbl-num {{ font-size: 8.1pt; text-align: center; font-weight: bold; letter-spacing: 0.4pt; margin-bottom: 1pt; }}
  .tbl-title {{ font-size: 8.0pt; font-variant: small-caps; text-align: center; margin-bottom: 2pt; }}
  .tbl-note {{ font-size: 7.2pt; text-align: left; margin-top: 2pt; line-height: 1.15; color: #222; }}
  table.ieee-tbl {{ width: 100%; border-collapse: collapse; font-size: 7.35pt; margin-top: 1.5pt; }}
  table.ieee-tbl th {{ border-top: 1.0pt solid #111; border-bottom: 0.7pt solid #111; padding: 2pt 2.8pt; font-weight: bold; background: #F1F5F9; text-align: center; }}
  table.ieee-tbl td {{ padding: 1.6pt 2.8pt; border-bottom: 0.3pt solid #CBD5E1; text-align: center; }}
  table.ieee-tbl td:first-child, table.ieee-tbl th:first-child {{ text-align: left; }}
  table.ieee-tbl tr:last-child td {{ border-bottom: 1.0pt solid #111; }}
  table.ieee-tbl tr.highlight td {{ font-weight: bold; background: #ECFDF5; }}
  .refs {{ font-size: 7.5pt; line-height: 1.17; }}
  .refs p {{ text-indent: -1.3em; padding-left: 1.3em; margin-bottom: 1.8pt; }}
</style>
</head>
<body>
<div class="header-block">
  <div class="paper-title">Predict–Conformalize–Optimize (PCO): A Groundwater-Aware Machine Learning Framework with Spatio-Temporal Audit for Climate-Smart Crop Planning in India</div>
  <div class="authors">Tanvi Nema, Aagam Jain, and D. Kavitha</div>
  <div class="affil">SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India</div>
</div>

<div class="two-col">
  <div class="abstract-box">
    <p class="noindent"><b>Abstract—</b>Machine learning (ML) crop-recommendation studies often report &gt;97% accuracy on small static datasets using random splits while omitting groundwater limits and uncertainty. We build <b>AgriPlan-India</b>, an open panel fusing official production and input records, NASA POWER agro-climatology and root-zone wetness, FAO-56 evapotranspiration (<i>ET</i><sub>0</sub>) water balances, Soil Health Card baselines, and CGWB extraction stages across 19 states (<i>N</i>=7,280, 1997–2020) and 30 Tamil Nadu districts (six agro-climatic zones, <i>N</i>=5,806, 1997–2013) spanning 15 crops. We propose <b>Predict–Conformalize–Optimize (PCO)</b>, uniting a climate-regime weighted ensemble (<i>CatBoost</i>, <i>HistGBR</i>, <i>ExtraTrees</i>, <i>RF</i> stacked via Ridge), Split Conformalized Quantile Regression (CQR), and a CGWB-gated multi-objective utility rule. In a 22-crop classification audit, 99.55% Kaggle random-split accuracy falls to 71.59% under weather noise; in yield regression, biophysical Leave-State-Out Food-<i>R</i><sup>2</sup> collapses from 0.84 (random split) to 0.07. On unseen years, PCO attains national Food-RMSE=0.371 t/ha (Food-<i>R</i><sup>2</sup>=0.9474, <i>n</i>=726), lowering error vs. <i>MLP</i> and <i>RuleTree</i> (Holm-adjusted cluster Diebold–Mariano tests) with comparable RMSE to the 3-year mean and single GBDTs. In Tamil Nadu (Food-RMSE=1.112 t/ha, <i>n</i>=1,183), PCO outperforms all ML baselines but trails a per-district-crop linear trend (0.956 t/ha). Split CQR achieves 93.84% national coverage and 76.90% under Tamil Nadu's 2012 drought shift (+24.5 pp over uncalibrated quantiles). Nested ablation shows yield priors drive baseline <i>R</i><sup>2</sup>, whereas CGWB water, irrigation, and fertilizer cut non-prior drought RMSE by 42.2%. In oracle-timing replay, PCO cuts stressed modeled blue-water depth (<i>W</i><sub>blue</sub>) by &minus;66.9% in Tamil Nadu at &minus;23.8% return (all-TN: 20.4% lose &gt;INR 50,000/ha), while national savings (&minus;47.0% overall, &minus;20.5% stressed) concentrate in sugarcane and Punjab/Haryana.</p>
    <p class="noindent"><b><i>Index Terms</i>—</b>Climate-smart agriculture, conformal prediction, crop recommendation, Diebold–Mariano test, groundwater sustainability, Pareto optimization, spatio-temporal validation.</p>
  </div>

  <h2>I. Introduction &amp; Related Work</h2>
  <p class="noindent">Indian agriculture supports over 140 million farming households—more than 85% cultivating holdings below two hectares—amid intensifying monsoon volatility and severe groundwater depletion [1]. Translating ML crop advisories into field deployment faces three methodological gaps.</p>
  <h3>A. Related Work</h3>
  <p class="noindent">First, tabular crop-recommendation classifiers [2]–[4] evaluate NPK-and-climate benchmarks via random splits that leak spatial and temporal autocorrelation [5]. Rani et al. [6] advance beyond static weather inputs by coupling LSTM weather forecasts with random-forest crop selection, yet still omit multi-state spatial block holdouts, calibrated yield intervals, and aquifer extraction limits. Second, De Clercq and Mahdi [7] rigorously validate district temporal generalization across 247 Indian districts (<i>R</i><sup>2</sup>&approx;0.82) using climate reanalysis and MODIS data, but forecast only Kharif rice rather than multi-crop portfolio trade-offs. Third, deterministic crop-reallocation studies such as Davis et al. [8] demonstrate substantial national irrigation savings from replacing rice with coarse cereals and millets, yet optimize over historical average yields and footprints without learned agro-climatic yield models or conformal downside uncertainty. We bridge these gaps via the open <i>AgriPlan-India</i> dual-scale panel, cluster-robust econometric/GBDT benchmarking, nested two-track ablation, Split CQR calibration, and stratified policy replay.</p>

  <div class="span-block fig-box">
    <img src="{img_b64('fig0_pco_architecture.png')}" alt="PCO Architecture">
    <div class="caption"><b>Fig. 1.</b> System architecture of Predict–Conformalize–Optimize (PCO) integrating open Indian hydro-agronomic data fusion, climate-regime ensemble prediction, Split Conformal CQR bounds, and CGWB-gated multi-objective policy replay.</div>
  </div>

  <h2>II. Data Unification &amp; PCO Methodology</h2>
  <h3>A. Data Sources, Agro-Zones &amp; FAO-56 Water Balance</h3>
  <p class="noindent">Fig. 1 summarizes the four-stage PCO pipeline across 15 crops spanning Cereals (<i>Rice, Wheat, Maize</i>), Millets (<i>Bajra, Jowar, Ragi</i>), Pulses (<i>Moong, Urad, Arhar/Tur, Gram</i>), Oilseeds (<i>Groundnut, Sesamum, Rapeseed &amp; Mustard</i>), and Cash Crops (<i>Cotton, Sugarcane</i>). Seasonal yield (<i>Y</i> = Production/Area, t/ha) and state fertilizer/pesticide intensities (kg/ha) come from MoA&amp;FW Area, Production and Yield (APY) records [9]; monthly agro-climatology (<i>T</i><sub>mean</sub>, <i>T</i><sub>max</sub>, <i>T</i><sub>min</sub>, precipitation, relative humidity, surface shortwave radiation <i>R<sub>s</sub></i>, and root-zone wetness &theta;<sub>root</sub> = <i>GWETROOT</i> &isin; [0,1]) comes from NASA POWER [10] across 15,876 location–month records to compute FAO-56 water balances [11]. Hydrogeological stress is indexed by Central Ground Water Board (CGWB) Stage of Groundwater Extraction (SGE%, annual draft &divide; net recharge &times; 100; &ge;90% Critical, &ge;100% Over-Exploited) and regional gross irrigated area share (irrig &isin; [0,100]%) [12]. Soil pH, organic carbon, and NPK indices come from the Soil Health Card (SHC) scheme and Indian Council of Agricultural Research–National Bureau of Soil Survey and Land Use Planning (ICAR–NBSS&amp;LUP) baselines [13], paired with Commission for Agricultural Costs and Prices (CACP) 2023–24 Minimum Support Price (MSP<sub><i>c</i></sub>, INR/t), cultivation cost (Cost<sub><i>c</i></sub>, INR/ha), and fixed per-crop ICAR nitrogen norms (<i>N<sub>c</sub></i> &isin; [20, 220] kg N/ha). Tamil Nadu's 30 plains/delta districts span <b>six of its seven National Agricultural Research Project (NARP) agro-climatic zones</b>; the seventh zone (<i>Hilly and High Altitude</i>, e.g., The Nilgiris) cultivates perennial plantation/horticultural crops (tea, coffee, spices, potato) and lacks valid 15-crop field-crop panels.</p>
  <p>Using 2-m mean temperature <i>T</i><sub>mean</sub> (+17.78&deg;C Hargreaves Fahrenheit-origin offset) and NASA POWER shortwave radiation <i>R<sub>s</sub></i> (latent heat 2.45 MJ/kg), daily radiation-calibrated Hargreaves–Makkink reference evapotranspiration and seasonal crop water depth (mm) are:</p>
  <div class="eq-box"><i>ET</i><sub>0,day</sub> = max(1.2, 0.0135(<i>T</i><sub>mean</sub>+17.78)(<i>R<sub>s</sub></i>/2.45)[max(1, <i>T</i><sub>max</sub>&minus;<i>T</i><sub>min</sub>)/12]<sup>1/2</sup>), &nbsp; <i>ET<sub>c</sub></i> = <i>K<sub>c</sub>ET</i><sub>0,season</sub>&gamma;<sub><i>c</i></sub> + &Delta;<sub>perc,<i>c</i></sub> &nbsp;(1)</div>
  <div class="eq-box"><i>W</i><sub>green,<i>c</i></sub> = min(<i>ET<sub>c</sub></i>, <i>P</i><sub>eff</sub>(<i>P</i>) + 60&theta;<sub>sow</sub>), &nbsp;&nbsp; <i>W</i><sub>blue,<i>c</i></sub> = max(0, <i>ET<sub>c</sub></i> &minus; <i>W</i><sub>green,<i>c</i></sub>) &nbsp;(2)</div>
  <p class="noindent">where <i>K<sub>c</sub></i> &isin; [0.65, 1.25] is the FAO-56 seasonal crop coefficient, <i>L<sub>c</sub></i> &isin; [70, 330] is typical crop duration (days), &gamma;<sub><i>c</i></sub> = clip(<i>L<sub>c</sub></i>/135, 0.55, 2.20) is the duration scaling factor, &Delta;<sub>perc,<i>c</i></sub> is puddling/percolation depth (220 mm rice, 180 mm sugarcane, 0 others), and USDA-SCS <i>P</i><sub>eff</sub>(<i>P</i>) = <i>P</i>(1250&minus;0.8<i>P</i>)/1250 for <i>P</i>&lt;250 mm else 125+0.55<i>P</i>. <i>W</i><sub>blue,<i>c</i></sub> is a biophysical FAO-56 depth in mm (over 1 ha = 10,000 m<sup>2</sup>, <b>1 mm depth = 10 m<sup>3</sup>/ha</b>; no metered aquifer outcome). Rolling 5-yr climate normals and 3-yr yield priors are strictly lagged, and SPI<sub><i>s</i></sub> = clip((<i>P</i>&minus;&mu;&#770;<sub>tr</sub>)/&sigma;&#770;<sub>tr</sub>, &minus;3.5, 3.5) and &Delta;<i>T</i> are fitted strictly on training years (&le;2015 India; &le;2008 TN).</p>

  <h3>B. Stage 1 (Predict), Baselines &amp; Stage 2 (Split CQR)</h3>
  <p class="noindent">Training rows on <i>z<sub>i</sub></i> = log(1+<i>Y<sub>i</sub></i>) fall into four regimes—<i>Compound Hot–Dry</i> (SPI<sub><i>s</i></sub>&le;&minus;0.75 &and; &Delta;<i>T</i>&ge;0.45&deg;C), <i>Drought</i> (SPI<sub><i>s</i></sub>&le;&minus;0.75), <i>Heat Anomaly</i> (&Delta;<i>T</i>&ge;0.45&deg;C), or <i>Normal</i>—with empirical frequency &pi;<sub><i>r</i></sub> and weight:</p>
  <div class="eq-box"><i>w<sub>i</sub></i> = clip(<i>w&#771;</i><sub><i>r</i>(<i>i</i>)</sub> / mean(<i>w&#771;</i>), 0.75, 2.40), &nbsp;&nbsp; <i>w&#771;<sub>r</sub></i> = (0.25 / max(0.04, &pi;<sub><i>r</i></sub>))<sup>0.45</sup> &nbsp;(3)</div>
  <p class="noindent">PCO stacks <i>CatBoost</i> [14], <i>HistGBR</i>, <i>ExtraTrees</i>, and <i>RF</i> via non-negative Ridge on calibration window <i>D</i><sub>cal</sub> (2016–2017 India, <i>n</i><sub>cal</sub>=734; 2009–2010 TN, <i>n</i><sub>cal</sub>=642) before refitting point learners on <i>D</i><sub>tr</sub>&cup;<i>D</i><sub>cal</sub>. Econometric baselines on <i>D</i><sub>tr</sub>&cup;<i>D</i><sub>cal</sub> are <i>Per-Loc&times;Crop Linear Trend</i>, <i>z<sub>i,c,t</sub></i> = &alpha;<sub><i>i,c</i></sub> + &beta;<sub><i>i,c</i></sub>(<i>t</i>&minus;<i>t&#772;</i><sub>tr</sub>) with empirical-Bayes shrinkage <i>n</i>/(<i>n</i>+6), and <i>Panel Fixed Effects + Climate</i>, <i>z<sub>i,c,s,t</sub></i> = &mu;<sub><i>i,c</i></sub> + &delta;<sub><i>s</i></sub> + &theta;<i>t</i> + <b>&beta;</b><sup>T</sup><b>x</b><sup>env</sup> (where &theta; is the linear time-trend slope) via Ridge (&alpha;=2.0, excluding yield priors). Split CQR [15] fits <i>q&#770;</i><sub>0.05</sub>, <i>q&#770;</i><sub>0.95</sub> strictly on <i>D</i><sub>tr</sub>, scores <i>E<sub>i</sub></i> = max(<i>q&#770;</i><sub>0.05</sub>(<i>x<sub>i</sub></i>)&minus;<i>z<sub>i</sub></i>, <i>z<sub>i</sub></i>&minus;<i>q&#770;</i><sub>0.95</sub>(<i>x<sub>i</sub></i>)) on <i>D</i><sub>cal</sub>, and sets <i>Q&#770;</i><sub>0.90</sub> at quantile &lceil;(<i>n</i><sub>cal</sub>+1)(0.90)&rceil;/<i>n</i><sub>cal</sub>:</p>
  <div class="eq-box">[<i>y&#770;</i><sup>low</sup>(<i>x</i>), <i>y&#770;</i><sup>high</sup>(<i>x</i>)] = [max(0, exp(<i>q&#770;</i><sub>0.05</sub>(<i>x</i>)&minus;<i>Q&#770;</i><sub>0.90</sub>)&minus;1), &nbsp;exp(<i>q&#770;</i><sub>0.95</sub>(<i>x</i>)+<i>Q&#770;</i><sub>0.90</sub>)&minus;1] &nbsp;(4)</div>
  <p class="noindent">auditing coverage sensitivity under non-exchangeable drought shift [16]. Tests use cluster-robust DM statistics [17] with Holm–Bonferroni correction across 10 baselines (cluster-block bootstrap draws: 700 Table I RMSE, 1,000 paired &Delta;RMSE, 600 Table II ablation, 2,000 location-clustered Table III replay).</p>

  <h3>C. Stage 3 (Optimize) &amp; Observational Policy Replay</h3>
  <p class="noindent">Across unique (Location, Year, Season) contexts with &ge;4 co-cultivated candidate crops <i>C</i> (<i>n</i>=87 India; <i>n</i>=167 TN), candidate objectives are <i>O</i><sub>1,<i>c</i></sub> = <i>y&#770;</i><sup>low</sup><sub><i>c</i></sub>MSP<sub><i>c</i></sub> &minus; Cost<sub><i>c</i></sub>, <i>O</i><sub>2,<i>c</i></sub> = &minus;<i>W</i><sub>blue,<i>c</i></sub>, and <i>O</i><sub>3,<i>c</i></sub> = &tau;<sub>drought,<i>c</i></sub> &minus; 0.25(<i>y&#770;</i><sup>high</sup><sub><i>c</i></sub>&minus;<i>y&#770;</i><sup>low</sup><sub><i>c</i></sub>)/max(0.1, <i>y&#770;<sub>c</sub></i>), where &tau;<sub>drought,<i>c</i></sub> &isin; [0.15, 0.90] is the fixed per-crop agronomic drought-tolerance score (0.15 sugarcane, 0.20 rice up to 0.88 ragi, 0.90 bajra). Let <i>O&#771;<sub>k,c</sub></i> &isin; [0,1] denote within-context min–max normalization and <i>P</i> &sube; <i>C</i> denote the non-dominated 3-objective Pareto front over (<i>O&#771;</i><sub>1,<i>c</i></sub>, <i>O&#771;</i><sub>2,<i>c</i></sub>, <i>O&#771;</i><sub>3,<i>c</i></sub>). <i>Greedy Point ML</i> picks argmax(<i>y&#770;<sub>c</sub></i>MSP<sub><i>c</i></sub>&minus;Cost<sub><i>c</i></sub>); <i>Conformal Floor</i> picks argmax <i>O</i><sub>1,<i>c</i></sub> (&lambda;<sub><i>w</i></sub>=0). <i>PCO</i> maximizes:</p>
  <div class="eq-box"><i>U<sub>c</sub></i> = max(0, 1&minus;1.15&lambda;<sub><i>w</i></sub>)<i>O&#771;</i><sub>1,<i>c</i></sub> + &lambda;<sub><i>w</i></sub><i>O&#771;</i><sub>2,<i>c</i></sub> + 0.15&lambda;<sub><i>w</i></sub><i>O&#771;</i><sub>3,<i>c</i></sub> &minus; <i>P</i><sub>gate,<i>c</i></sub> &minus; <i>P</i><sub>dom,<i>c</i></sub> &nbsp;(5)</div>
  <p class="noindent">with &lambda;<sub><i>w</i></sub> = 0.16 + 0.24<i>s</i>, stress score <i>s</i> = clip(clip((SGE&minus;60)/60,0,1) + 0.35<b>1</b>[SPI<sub><i>s</i></sub>&le;&minus;0.6] + 0.25<b>1</b>[irrig&lt;45%], 0, 1), Pareto-dominance penalty <i>P</i><sub>dom,<i>c</i></sub> = 0.15 min(1,&lambda;<sub><i>w</i></sub>/0.35)<b>1</b>[<i>c</i>&notin;<i>P</i>], and <i>CGWB gate</i> <i>P</i><sub>gate,<i>c</i></sub> = 0.45 min(1,&lambda;<sub><i>w</i></sub>/0.35)<b>1</b>[<i>W</i><sub>blue,<i>c</i></sub>&gt;700 mm] when &lambda;<sub><i>w</i></sub>&gt;0.05 and (SGE&ge;90% or (irrig&lt;40% and SPI<sub><i>s</i></sub>&lt;&minus;0.5)). Contexts are <i>stressed</i> if SGE&ge;85% or SPI<sub><i>s</i></sub>&le;&minus;0.6. Constants are hand-set heuristics fixed prior to replay, and replay uses realized in-season test-year values (<i>oracle/hindsight</i> scenario).</p>

  <div class="span-block fig-box">
    <img src="{img_b64('fig1_leakage_and_validation_gap.png')}" alt="Leakage Audit">
    <div class="caption"><b>Fig. 2.</b> Perturbation fragility and spatial generalization audit: (a) 99.55% static Kaggle random-split accuracy drops to 71.59% under &plusmn;0.35&sigma; weather noise; (b) on <i>AgriPlan-India</i> biophysical+water features (without yield priors), 5-fold Leave-State-Out CV collapses relative to random and temporal splits (Food-<i>R</i><sup>2</sup>: 0.8397, 0.8666, 0.0678).</div>
  </div>

  <h2>III. Experimental Results &amp; Discussion</h2>
  <h3>A. Perturbation Fragility &amp; Spatial Generalization Audit</h3>
  <p class="noindent">Fig. 2 separates two distinct failure modes. On the 2,200-row static Kaggle benchmark (Fig. 2(a)), 99.55% random-split accuracy drops by &minus;27.96 pp to 71.59% under &plusmn;0.35&sigma; weather/sensor noise, reflecting boundary fragility rather than data leakage. On <i>AgriPlan-India</i> using purely biophysical and water predictors without historical yield priors (Fig. 2(b)), random 80/20 yields Food-<i>R</i><sup>2</sup>=0.8397 and strict temporal (2018–2020) yields 0.8666 (lower reporting noise in 2018–2020 than early-2000s records), whereas 5-fold Leave-State-Out CV collapses to 0.0678, showing environmental-only models cannot extrapolate zero-shot across unseen states.</p>

  <div class="span-block">
    <div class="tbl-num">TABLE I</div>
    <div class="tbl-title">Strengthened Baselines, Cluster-Block 95% CIs, and Holm-Adjusted Cluster-DM Tests (<i>n</i><sub>India</sub>=726, 39 Clusters; <i>n</i><sub>TN</sub>=1,183, 90 Clusters)</div>
    <table class="ieee-tbl">
      <thead>
        <tr><th>Model Architecture</th><th>India Food-<i>R</i><sup>2</sup></th><th>India RMSE</th><th>India &Delta;RMSE [Cluster CI] (Holm <i>p</i>)</th><th>TN Log-<i>R</i><sup>2</sup></th><th>TN Food-<i>R</i><sup>2</sup></th><th>TN RMSE</th><th>TN Holm <i>p</i></th></tr>
      </thead>
      <tbody>
        <tr><td>Naive 3-Yr Historical Mean</td><td>0.9348</td><td>0.413</td><td>[&minus;0.112, +0.011] (<i>p</i>=0.467&Dagger;)</td><td>0.9235</td><td>0.5593</td><td>1.160</td><td>0.001</td></tr>
        <tr><td>Per-Loc&times;Crop Linear Trend</td><td>0.6455</td><td>0.963</td><td>[&minus;1.021, &minus;0.184] (<i>p</i>=0.325)</td><td>0.9282</td><td><b>0.7003</b></td><td><b>0.956</b></td><td>0.001*</td></tr>
        <tr><td>Panel Fixed Effects + Climate</td><td>0.6459</td><td>0.963</td><td>[&minus;0.966, &minus;0.240] (<i>p</i>=0.293)</td><td>0.8591</td><td>0.2330</td><td>1.530</td><td>&lt;0.001</td></tr>
        <tr><td>Linear Ridge Baseline</td><td>0.5456</td><td>1.091</td><td>[&minus;1.087, &minus;0.370] (<i>p</i>=0.151)</td><td>0.8964</td><td>0.3370</td><td>1.422</td><td>&lt;0.001</td></tr>
        <tr><td>Interpretable RuleTree (<i>d</i>=4)</td><td>0.8812</td><td>0.557</td><td>[&minus;0.285, &minus;0.104] (<b><i>p</i>=0.027</b>)</td><td>0.9096</td><td>0.4816</td><td>1.258</td><td>&lt;0.001</td></tr>
        <tr><td>Neural Network (MLP)</td><td>0.8779</td><td>0.565</td><td>[&minus;0.261, &minus;0.129] (<b><i>p</i>&lt;0.001</b>)</td><td>0.8294</td><td>0.1664</td><td>1.595</td><td>&lt;0.001</td></tr>
        <tr><td>Random Forest (<i>n</i>=250)</td><td>0.9248</td><td>0.444</td><td>[&minus;0.172, &minus;0.013] (<i>p</i>=0.467&Dagger;)</td><td>0.9101</td><td>0.4808</td><td>1.259</td><td>&lt;0.001</td></tr>
        <tr><td>Extra Trees (<i>n</i>=250)</td><td>0.9299</td><td>0.428</td><td>[&minus;0.133, &minus;0.003] (<i>p</i>=0.467&Dagger;)</td><td>0.9039</td><td>0.4140</td><td>1.337</td><td>&lt;0.001</td></tr>
        <tr><td>HistGradientBoosting (<i>n</i>=350)</td><td>0.9098</td><td>0.486</td><td>[&minus;0.216, &minus;0.033] (<i>p</i>=0.311)</td><td>0.9091</td><td>0.4936</td><td>1.243</td><td>&lt;0.001</td></tr>
        <tr><td>CatBoost (<i>n</i>=450)</td><td>0.9364</td><td>0.408</td><td>[&minus;0.067, &minus;0.012] (<i>p</i>=0.175)</td><td>0.9064</td><td>0.4386</td><td>1.309</td><td>&lt;0.001</td></tr>
        <tr class="highlight"><td>Proposed PCO Ensemble</td><td>0.9474</td><td>0.371</td><td>Reference</td><td>0.9344</td><td>0.5947</td><td>1.112</td><td>Ref.</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">*Negative result wrt PCO: in Tamil Nadu (2011–2013), <i>Per-Loc&times;Crop Linear Trend</i> outperforms PCO on food-crop RMSE (&Delta;RMSE = [+0.075, +0.242], Holm <i>p</i>=0.001). &Dagger;Unadjusted cluster-DM <i>p</i>-values are 0.156 (<i>RF</i>, rank 8/10), 0.167 (<i>Extra Trees</i>, rank 9/10), and 0.225 (<i>3-Yr Mean</i>, rank 10/10); Holm–Bonferroni step-down monotonicity <i>p&#771;</i><sub>(<i>k</i>)</sub>=max<sub><i>j</i>&le;<i>k</i></sub>(10&minus;<i>j</i>+1)<i>p</i><sub>(<i>j</i>)</sub> ties ranks 8–10 at 3&times;0.1555 = 0.467.</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig2_model_complexity_ladder.png')}" alt="Complexity Ladder">
    <div class="caption"><b>Fig. 3.</b> Strengthened baseline comparison: (a) food-crop RMSE (&plusmn;95% cluster-block CI); (b) paired &Delta;RMSE (PCO minus baseline) and Holm-adjusted cluster-DM <i>p</i>-values on All-India (2018–2020).</div>
  </div>

  <h3>B. Baselines, Nested Ablation &amp; Split CQR Calibration</h3>
  <p class="noindent">Nationally (Table I, Fig. 3(a)–(b), <i>n</i>=726, 39 clusters), PCO (0.371 t/ha, CI [0.316, 0.420]) significantly beats only <i>MLP</i> (<i>p</i>&lt;0.001) and <i>RuleTree</i> (<i>p</i>=0.027), matching the 3-yr mean (<i>p</i>=0.467) and single GBDTs (<i>p</i>=0.175–0.467); linear trend and panel FE both round to 0.963 t/ha (0.9633 vs. 0.9627) because location&times;crop intercepts plus a linear trend dominate linear climate slopes at state scale. In Tamil Nadu (<i>n</i>=1,183, 90 clusters), PCO (1.112 t/ha) beats the 3-yr mean (<i>p</i>=0.001) and all ML baselines (<i>p</i>&lt;0.001), whereas <i>Per-Loc&times;Crop Linear Trend</i> (0.956 t/ha) outperforms PCO (<i>p</i>=0.001).</p>
  <p>In our nested two-track ablation (Table II, Fig. 4(a)–(b), <i>n</i><sub>drought</sub>=111), lagged priors (<code>B1</code>, 0.424 t/ha) drive baseline accuracy (<i>R</i><sup>2</sup>=0.9312 vs. 0.6204 <code>A1</code>) while slightly trailing the raw 3-yr mean (0.413 t/ha); <code>A3</code> underperforms <code>A2</code> due to unbuffered SPI anomalies without irrigation share (irrig); and adding CGWB groundwater, irrig, and fertilizer (<code>A3</code>&rarr;<code>A4</code>) raises Food-<i>R</i><sup>2</sup> by +14.7 pp and cuts drought RMSE by <b>42.2%</b> (0.552 &rarr; 0.319 t/ha, &minus;39.4% vs. <code>A1</code>), while water/soil on top of priors (<code>B2</code>&rarr;<code>B3</code>) cuts drought RMSE by 2.5%. Split CQR (Fig. 5(a)–(b)) achieves <b>93.84%</b> national coverage (<i>n</i><sub>test</sub>=763, width 1.432 t/ha; slight over-coverage vs. 84.93% uncalibrated) and rescues Tamil Nadu coverage by +24.5 pp from 52.40% to <b>76.90%</b> (<i>n</i><sub>test</sub>=1,273, width 2.131 t/ha), remaining 13.1 pp below 90% under the 2012 drought shift [16].</p>

  <div class="span-block">
    <div class="tbl-num">TABLE II</div>
    <div class="tbl-title">Nested Two-Track Feature Ablation (<i>n</i><sub>food</sub>=726, <i>n</i><sub>drought</sub>=111, 600-Draw Cluster-Block 95% CIs)</div>
    <table class="ieee-tbl">
      <thead><tr><th>Arm</th><th>Feature Subset</th><th>Food-<i>R</i><sup>2</sup> (&Delta; vs A1)</th><th>Food RMSE [Cluster CI]</th><th>NRMSE<sub>wc</sub> (%)&sect;</th><th>Drought RMSE [Cluster CI] (&Delta; vs A1)</th></tr></thead>
      <tbody>
        <tr><td>A1</td><td>Static Soil Only (No Prior)</td><td>0.6204 (+0.0 pp)</td><td>0.997 [0.492, 1.511]</td><td>34.84%</td><td>0.526 [0.273, 0.742] (0.0%)</td></tr>
        <tr><td>A2</td><td>Soil + Current Weather &amp; Wetness</td><td>0.8252 (+20.5 pp)</td><td>0.676 [0.477, 0.928]</td><td>30.01%</td><td>0.528 [0.296, 0.737] (+0.4%)</td></tr>
        <tr><td>A3</td><td>Soil + Weather + Climate Trends/SPI</td><td>0.7032 (+8.3 pp)</td><td>0.881 [0.497, 1.286]</td><td>32.99%</td><td>0.552 [0.279, 0.773] (+4.9%)</td></tr>
        <tr class="highlight"><td>A4</td><td>All Biophysical + CGWB Water/Fert (No Prior)</td><td>0.8498 (+22.9 pp)</td><td>0.627 [0.415, 0.900]</td><td>28.21%</td><td>0.319 [0.233, 0.398] (&minus;39.4%)</td></tr>
        <tr><td>B1</td><td>Historical 3-Yr Yield Prior Only</td><td>0.9312 (+31.1 pp)</td><td>0.424 [0.343, 0.513]</td><td>23.02%</td><td>0.326 [0.255, 0.395] (&minus;38.0%)</td></tr>
        <tr><td>B2</td><td>Historical Prior + Weather/Climate</td><td>0.9429 (+32.2 pp)</td><td>0.387 [0.329, 0.437]</td><td>21.67%</td><td>0.284 [0.223, 0.365] (&minus;46.0%)</td></tr>
        <tr class="highlight"><td>B3</td><td>Full PCO (Prior + All Soil, Climate &amp; Water)</td><td>0.9474 (+32.7 pp)</td><td>0.371 [0.319, 0.421]</td><td>21.22%</td><td>0.277 [0.209, 0.356] (&minus;47.3%)</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">&sect;NRMSE<sub>wc</sub> is the unweighted mean across all crops (<i>n<sub>c</sub></i>&ge;5) of 100&middot;RMSE<sub><i>c</i></sub>/<i>Y&#772;<sub>c</sub></i>, which scales differently from pooled raw t/ha food-crop RMSE.</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig3_feature_ablation_and_importance.png')}" alt="Two-Track Ablation">
    <div class="caption"><b>Fig. 4.</b> Nested two-track ablation (2018–2020): (a) Track A (no prior) vs. Track B (with 3-yr prior); (b) top Track A4 predictors.</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig4_conformal_prediction_intervals.png')}" alt="Conformal Intervals">
    <div class="caption"><b>Fig. 5.</b> Split Conformal CQR calibration: (a) empirical coverage vs. 90% nominal target; (b) calibrated 90% yield intervals on unseen years.</div>
  </div>

  <h3>C. Policy Replay, Regional Zone Transfer &amp; Heavy-Tail Loss</h3>
  <p class="noindent">Sweeping &lambda;<sub><i>w</i></sub> &isin; [0, 0.85] (Fig. 6(a)) traces the empirical water–income frontier, while Fig. 6(b) and Table III report 2,000-draw location-clustered paired-difference 95% CIs (&Delta;<i>W</i><sub>blue</sub> = Greedy &minus; PCO saved; &Delta;Return = PCO &minus; Greedy). Overall modeled <i>W</i><sub>blue</sub> drops &minus;47.0% [&minus;66.1%, &minus;15.9%] nationally (<i>n</i>=87, saving 177.8 mm = 1,778 m<sup>3</sup>/ha) and &minus;56.9% [&minus;68.7%, &minus;44.3%] in Tamil Nadu (<i>n</i>=167, saving 643.8 mm = 6,438 m<sup>3</sup>/ha) at realized net-return costs of &minus;13.7% (&minus;INR 13,298/ha) and &minus;18.5% (&minus;INR 28,007/ha), corresponding to 133.7 m<sup>3</sup>/kINR and 229.9 m<sup>3</sup>/kINR conserved per INR 1,000/ha foregone. Higher millet/pulse/oilseed shares (83.8–85.1%) and lower fixed ICAR nitrogen norms follow by construction from penalizing <i>W</i><sub>blue</sub>.</p>
  <p>Nationally, PCO saves <i>less</i> water in stressed (&minus;20.5%) than non-stressed (&minus;57.3%) contexts because 20/26 stressed contexts are rainfall-only (SGE&lt;85%, &minus;10.3% saved) versus <i>n</i>=6 Punjab/Haryana aquifer-stressed contexts (SGE&ge;85%, &minus;48.0% at &minus;33.0% return), and six sugarcane-greedy contexts drive the non-stressed saving (&minus;90.4%, vs. &minus;7.9% without them). In Tamil Nadu—where biophysical PCO transfers zero-shot across all six field-crop NARP zones with Leave-Zone-Out Log-<i>R</i><sup>2</sup> &isin; [0.920, 0.965] from High Rainfall to North Western (Fig. 7(a))—stress targeting cuts <i>W</i><sub>blue</sub> by &minus;66.9% in stressed (806.2 mm saved; &minus;72.9% aquifer-stressed) vs. &minus;8.3% in non-stressed contexts, although six non-stressed TN sugarcane-greedy contexts (mean modeled <i>W</i><sub>blue</sub> = 4,521.2 mm, Table III) never trigger the stress gate. Across contexts (Fig. 7(b), Table IV), All-India (<i>n</i>=87) comprises 74.7% (65/87) unchanged, 4.6% (4/87) gain (3.4% win–win + 1.1% other gain), and 20.7% (18/87) loss (18.4% trade-off + 2.3% forecast miss), summing to 100.0%; Tamil Nadu (<i>n</i>=167) comprises 48.5% unchanged, 18.0% win–win gain, and 33.5% loss (31.7% trade-off + 1.8% forecast miss), with 20.4% of all 167 TN contexts losing &gt;INR 50,000/ha (<i>p</i><sub>90</sub> loss INR 152,673/ha, worst case INR 282,625/ha).</p>

  <div class="span-block">
    <div class="tbl-num">TABLE III</div>
    <div class="tbl-title">Stratified Policy Replay with Location-Clustered Paired-Difference 95% CIs (2,000 Bootstrap Draws)</div>
    <table class="ieee-tbl">
      <thead><tr><th>Panel / Stratum (Policy Comparison)</th><th><i>n</i> (Locs)</th><th><i>W</i><sub>blue</sub> (mm)&parallel;</th><th>&Delta;<i>W</i><sub>blue</sub> Saved (mm) [95% CI]</th><th>Rel. <i>W</i><sub>blue</sub> [95% CI]</th><th>&Delta;Return (INR/ha) [95% CI]</th><th>Rel. Return [95% CI]</th></tr></thead>
      <tbody>
        <tr><td>India: Conformal Floor vs. Greedy (&lambda;<sub><i>w</i></sub>=0)</td><td>87 (19)</td><td>378.7 &rarr; 225.6</td><td>153.1 (170.3 m<sup>3</sup>/kINR)</td><td>&minus;40.4%</td><td>&minus;8,991 (96.9k&rarr;87.9k)</td><td>&minus;9.3%</td></tr>
        <tr class="highlight"><td>India overall (Greedy &rarr; PCO)</td><td>87 (19)</td><td>378.7 &rarr; 200.9</td><td>177.8 [40.2, 385.2]</td><td>&minus;47.0% [&minus;66.1, &minus;15.9]</td><td>&minus;13,298 [&minus;23,988, &minus;5,275]</td><td>&minus;13.7% [&minus;23.5, &minus;5.8]</td></tr>
        <tr><td>India stressed (SGE&ge;85 or SPI<sub><i>s</i></sub>&le;&minus;0.6)</td><td>26 (12)</td><td>356.1 &rarr; 283.1</td><td>73.0 [17.8, 127.7]</td><td>&minus;20.5% [&minus;37.5, &minus;5.4]</td><td>&minus;15,383 [&minus;31,586, &minus;986]</td><td>&minus;16.1% [&minus;26.1, &minus;1.4]</td></tr>
        <tr><td>&nbsp;&nbsp;&hookrightarrow; Rainfall-only stressed (SGE&lt;85)</td><td>20 (10)</td><td>337.7 &rarr; 302.9</td><td>34.8 [0.0, 72.1]</td><td>&minus;10.3% [&minus;21.7, 0.0]</td><td>&minus;3,465 [&minus;11,517, +2,542]</td><td>&minus;4.7% [&minus;14.3, +4.5]</td></tr>
        <tr><td>&nbsp;&nbsp;&hookrightarrow; Aquifer-stressed (SGE&ge;85: PB, HR)&dagger;</td><td>6 (2)</td><td>417.6 &rarr; 217.0</td><td>200.6 (descriptive)</td><td>&minus;48.0%</td><td>&minus;55,113 (descriptive)</td><td>&minus;33.0%</td></tr>
        <tr><td>India non-stressed</td><td>61 (17)</td><td>388.3 &rarr; 165.8</td><td>222.5 [18.2, 520.9]</td><td>&minus;57.3% [&minus;74.1, &minus;10.2]</td><td>&minus;12,409 [&minus;25,584, &minus;3,073]</td><td>&minus;12.7% [&minus;25.7, &minus;3.1]</td></tr>
        <tr><td>&nbsp;&nbsp;&hookrightarrow; Excl. 6 sugarcane-greedy contexts</td><td>55 (16)</td><td>172.8 &rarr; 159.1</td><td>13.7 [0.6, 33.4]</td><td>&minus;7.9% [&minus;16.6, &minus;0.4]</td><td>&minus;4,816 [&minus;10,089, &minus;993]</td><td>&minus;5.2% [&minus;11.6, &minus;1.1]</td></tr>
        <tr><td>&nbsp;&nbsp;&hookrightarrow; 6 sugarcane-greedy contexts only</td><td>6 (3)</td><td>2,364.0 &rarr; 227.3</td><td>2,136.7 [1,392.6, 3,577.8]</td><td>&minus;90.4% [&minus;100.0, &minus;86.1]</td><td>&minus;82,010 [&minus;153,776, &minus;5,154]</td><td>&minus;56.9% [&minus;66.8, &minus;8.5]</td></tr>
        <tr><td>TN: Conformal Floor vs. Greedy (&lambda;<sub><i>w</i></sub>=0)</td><td>167 (30)</td><td>1,131.2 &rarr; 989.2</td><td>142.0 (299.5 m<sup>3</sup>/kINR)</td><td>&minus;12.5%</td><td>&minus;4,740 (151.5k&rarr;146.8k)</td><td>&minus;3.1%</td></tr>
        <tr class="highlight"><td>TN overall (Greedy &rarr; PCO)</td><td>167 (30)</td><td>1,131.2 &rarr; 487.4</td><td>643.8 [485.3, 803.4]</td><td>&minus;56.9% [&minus;68.7, &minus;44.3]</td><td>&minus;28,007 [&minus;37,929, &minus;18,132]</td><td>&minus;18.5% [&minus;25.2, &minus;12.1]</td></tr>
        <tr><td>TN stressed (SGE&ge;85 or SPI<sub><i>s</i></sub>&le;&minus;0.6)</td><td>130 (30)</td><td>1,204.7 &rarr; 398.5</td><td>806.2 [644.6, 946.2]</td><td>&minus;66.9% [&minus;77.7, &minus;54.4]</td><td>&minus;35,069 [&minus;45,504, &minus;23,998]</td><td>&minus;23.8% [&minus;30.6, &minus;16.8]</td></tr>
        <tr><td>&nbsp;&nbsp;&hookrightarrow; Aquifer-stressed (SGE&ge;85)</td><td>90 (15)</td><td>1,213.9 &rarr; 328.7</td><td>885.2 [708.2, 1,033.2]</td><td>&minus;72.9% [&minus;83.0, &minus;59.8]</td><td>&minus;38,560 [&minus;50,255, &minus;26,441]</td><td>&minus;25.0% [&minus;31.8, &minus;17.5]</td></tr>
        <tr><td>&nbsp;&nbsp;&hookrightarrow; Rainfall-only stressed (SGE&lt;85)</td><td>40 (15)</td><td>1,184.1 &rarr; 555.4</td><td>628.7 [288.7, 921.2]</td><td>&minus;53.1% [&minus;80.2, &minus;27.5]</td><td>&minus;27,216 [&minus;48,944, &minus;4,103]</td><td>&minus;20.7% [&minus;37.0, &minus;3.2]</td></tr>
        <tr><td>TN non-stressed</td><td>37 (12)</td><td>872.8 &rarr; 800.0</td><td>72.8 [11.9, 157.9]</td><td>&minus;8.3% [&minus;16.4, &minus;1.6]</td><td>&minus;3,192 [&minus;11,889, +6,014]</td><td>&minus;1.9% [&minus;7.5, +3.6]</td></tr>
        <tr><td>&nbsp;&nbsp;&hookrightarrow; Excl. 6 sugarcane-greedy contexts</td><td>31 (12)</td><td>166.7 &rarr; 79.8</td><td>86.9 [14.2, 190.4]</td><td>&minus;52.1% [&minus;64.0, &minus;22.4]</td><td>&minus;3,809 [&minus;14,140, +6,914]</td><td>&minus;2.5% [&minus;9.9, +4.3]</td></tr>
        <tr><td>&nbsp;&nbsp;&hookrightarrow; 6 sugarcane-greedy contexts only</td><td>6 (6)</td><td>4,521.2 &rarr; 4,521.2</td><td>0.0 [0.0, 0.0]</td><td>0.0% [0.0, 0.0]</td><td>0 [0, 0]</td><td>0.0% [0.0, 0.0]</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">&parallel;<i>W</i><sub>blue</sub> is seasonal irrigation depth in mm; over 1 ha (10,000 m<sup>2</sup>), 1 mm = 10 m<sup>3</sup>/ha (so 177.8 mm = 1,778 m<sup>3</sup>/ha &divide; 13.298 kINR/ha = 133.7 m<sup>3</sup>/kINR, and 643.8 mm = 6,438 m<sup>3</sup>/ha &divide; 28.007 kINR/ha = 229.9 m<sup>3</sup>/kINR). &dagger;With only <i>k</i>=2 clustering states (Punjab, Haryana), the cluster-bootstrap interval is degenerate and omitted.</div>
  </div>

  <div class="span-block">
    <div class="tbl-num">TABLE IV</div>
    <div class="tbl-title">Per-Context Return Change, Outcome Sub-Splits, and Heavy-Tail Loss Distribution (PCO &minus; Greedy, INR/ha)</div>
    <table class="ieee-tbl">
      <thead><tr><th>Panel / Subset</th><th>Unchanged</th><th>Gain (Win–Win / Other)</th><th>Loss (Trade-Off / Miss)</th><th>Loss &gt; 50k</th><th>Loss &gt; 80k</th><th>Mean Loss (If Loss)&para;</th><th><i>p</i><sub>90</sub> Loss</th><th><i>p</i><sub>95</sub> Loss</th><th>Worst Case</th></tr></thead>
      <tbody>
        <tr><td>All-India (all <i>n</i>=87)</td><td>74.7%</td><td>4.6% (3.4% / 1.1%)</td><td>20.7% (18.4% / 2.3%)</td><td>9.2%</td><td>8.0%</td><td>69,143</td><td>43,693</td><td>111,220</td><td>187,905</td></tr>
        <tr><td>Tamil Nadu (all <i>n</i>=167)</td><td>48.5%</td><td>18.0% (18.0% / 0.0%)</td><td>33.5% (31.7% / 1.8%)</td><td>20.4%</td><td>15.0%</td><td>103,892</td><td>152,673</td><td>208,751</td><td>282,625</td></tr>
        <tr><td>Tamil Nadu (switched, <i>n</i>=86)</td><td>0.0%</td><td>34.9% (34.9% / 0.0%)</td><td>65.1% (61.6% / 3.5%)</td><td>39.5%</td><td>29.1%</td><td>103,892</td><td>208,433</td><td>231,678</td><td>282,625</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">&para;Share and percentile columns (<i>p</i><sub>90</sub>, <i>p</i><sub>95</sub>, with loss<sub><i>i</i></sub> = max(0, Greedy<sub><i>i</i></sub> &minus; PCO<sub><i>i</i></sub>)) are unconditional across all <i>n</i> contexts in the row, whereas <i>Mean Loss (If Loss)</i> averages strictly over losing contexts (<i>n</i><sub>loss</sub>=18 in India, 56 in TN), explaining why India's conditional mean loss (INR 69,143/ha) exceeds its unconditional <i>p</i><sub>90</sub> loss (INR 43,693/ha).</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig5_pareto_water_yield_tradeoff.png')}" alt="Pareto Frontier">
    <div class="caption"><b>Fig. 6.</b> Empirical Policy Pareto Frontier: (a) sweeping &lambda;<sub><i>w</i></sub> &isin; [0, 0.85] vs. adaptive &lambda;<sub><i>w</i></sub>(<i>s</i>) stars (1 mm = 10 m<sup>3</sup>/ha); (b) stratified Overall, Stressed, and Non-Stressed paired percentage changes with 95% cluster CIs.</div>
  </div>

  <div class="span-block fig-box">
    <img src="{img_b64('fig6_tamilnadu_agrozone_spatial_transfer.png')}" alt="TN Spatial Zones">
    <div class="caption"><b>Fig. 7.</b> Tamil Nadu regional evaluation: (a) Leave-Agro-Climatic-Zone-Out zero-shot spatial transfer across the six field-crop NARP zones; (b) multi-district policy outcome breakdown across all 167 TN and 87 Indian contexts.</div>
  </div>

  <h2>IV. Conclusion &amp; Open Reproducibility</h2>
  <p class="noindent">Under strict temporal and spatial audits, <b>PCO</b> matches strong GBDTs and the 3-year mean nationally while beating <i>MLP</i> and <i>RuleTree</i>, and beats all learned ML baselines in Tamil Nadu while trailing a per-district-crop linear trend. Split CQR achieves 93.84% national coverage and rescues +24.5 pp in Tamil Nadu (76.90% under the 2012 drought shift). Oracle-timing replay confirms strong stress-targeted modeled blue-water reductions in Tamil Nadu (&minus;66.9% stressed vs. &minus;8.3% non-stressed), whereas national savings concentrate in sugarcane and Punjab/Haryana contexts, and right-skewed income losses motivate targeted ecosystem-service compensation and pre-sowing seasonal forecasts. Processed panels (CC-BY-4.0), codebook (<i>DATA_DICTIONARY.md</i>), trained models, Streamlit DSS (<i>app.py</i>), and tests (MIT License) are openly packaged.</p>

  <h2>References</h2>
  <div class="refs">
{refs_html}
  </div>
  <h2>Author Notes &amp; Declarations</h2>
  <p class="noindent" style="font-size:7.6pt;line-height:1.22;">Tanvi Nema (Dept. of CSE&ndash;AI&amp;ML, Reg. No. RA2411026010859) and Aagam Jain (Dept. of CSE, Reg. No. RA2411003010868) are undergraduate researchers mentored by D. Kavitha (Assistant Professor, Dept. of Computational Intelligence), SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India (UROP Project ID: UR2627CI016). Competing interests: The authors declare no competing interests.</p>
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
        "PCO matches GBDTs nationally (R²=0.947); linear trend leads in TN (0.956).",
        "CGWB water & fertilizer cut drought RMSE by 42.2% over weather/climate.",
        "TN stressed replay cuts modeled blue water 66.9% at -23.8% net return.",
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
        "December 4, 2026\n\nTo,\nThe Editor-in-Chief,\nEditorial Office",
        "Subject: Submission of Original Research Manuscript — 'Predict–Conformalize–Optimize (PCO): A Groundwater-Aware Machine Learning Framework with Spatio-Temporal Audit for Climate-Smart Crop Planning in India'",
        "Dear Editor-in-Chief,",
        "We submit our original manuscript presenting AgriPlan-India (19 Indian states, N = 7,280; 30 Tamil Nadu districts across six field-crop NARP zones, N = 5,806) and the Predict–Conformalize–Optimize (PCO) framework. Rather than claiming inflated random-split accuracies, we benchmark against econometric linear trends, panel fixed effects, and CatBoost using Holm-adjusted cluster-robust Diebold–Mariano tests, separate historical yield priors from biophysical/CGWB water predictors in a nested two-track ablation, audit Split CQR bounds under temporal drought shift, and report stratified paired-difference 95% CIs and heavy-tail farmer loss distributions across all held-out contexts.",
        "All processed datasets, codebook, trained models, automated tests, and Streamlit DSS are openly packaged. We confirm this work is original and not under consideration elsewhere. No competing interests.",
        "Sincerely,\nD. Kavitha, Tanvi Nema, and Aagam Jain\nSRM Institute of Science and Technology, Kattankulathur, India",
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
