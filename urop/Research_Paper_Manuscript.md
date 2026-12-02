# Predict–Conformalize–Optimize (PCO): An Aquifer-Constrained, Spatio-Temporally Validated Machine Learning Framework for Climate-Smart Crop Planning in India

**Authors:** Tanvi Nema, Aagam, Dr. Kavitha D *(Department of Computational Intelligence & CSE, SRM Institute of Science and Technology)*  
**Target Venues:** *Computers and Electronics in Agriculture* (Elsevier) / *Agricultural Systems* (Elsevier) / *Heliyon* / *Scientific Reports*

---

## Abstract

Machine learning (ML) crop recommendation studies frequently report classification accuracies exceeding 97–99% on small, static benchmarks evaluated via random train–test splits that leak spatio-temporal autocorrelation while omitting groundwater constraints and predictive uncertainty. We construct **`AgriPlan-India`**, an open multi-source hydro-agronomic panel fusing official Ministry of Agriculture production records, fertilizer/pesticide rates, NASA POWER agro-climatology and root-zone soil wetness (`GWETROOT`), FAO-56 evapotranspiration ($ET_0$) water balances, Soil Health Card baselines, and Central Ground Water Board (CGWB) extraction stages across **19 Indian states (`1997–2020`, $N = 7,280$)** and **30 Tamil Nadu districts across 6 agro-climatic zones (`1997–2013`, $N = 5,806$)** spanning 15 crops. We propose **Predict–Conformalize–Optimize (PCO)**, uniting a climate-regime weighted heterogeneous ensemble (`CatBoost + HistGradientBoosting + ExtraTrees + RandomForest` $\rightarrow$ non-negative Ridge meta-learner), Split Conformalized Quantile Regression (CQR), and an Aquifer-Constrained Multi-Objective Pareto Optimizer. Empirical audits show that 99.55% Kaggle random-split accuracy drops to **71.59%** under realistic weather perturbation, and random splits on Indian panels mask cross-state generalization drops (Food-$R^2$: $0.8397 \rightarrow 0.0678$). Under strict unseen temporal testing (`2018–2020`), PCO achieves **Food-Crop $R^2 = 0.9474$ ($\text{RMSE} = 0.371\text{ t/ha}$)**, significantly outperforming standalone `CatBoost` ($\text{RMSE} = 0.408\text{ t/ha}$, Diebold–Mariano $p = 0.0269$) and `MLP` ($p < 0.001$) while modestly improving on the 3-year historical mean ($\text{RMSE} = 0.413\text{ t/ha}$, DM $p = 0.2104$), and delivering **93.84% finite-sample conformal coverage** (vs. 84.93% uncalibrated). A two-track factorial ablation shows that while lagged 3-year yield priors account for the primary baseline accuracy jump (`Food-R² = 0.9312` vs. `0.6204` for static soil), adding CGWB groundwater, irrigation, and fertilizer features without yield priors raises `Food-R²` by **+22.9 percentage points** ($0.6204 \rightarrow 0.8498$) and cuts monsoon-drought RMSE by **39.4%** ($0.526 \rightarrow 0.319\text{ t/ha}$), and further reduces drought RMSE by **15.0%** ($0.326 \rightarrow 0.277\text{ t/ha}$) when combined with priors. In retrospective observational policy replay over co-cultivated candidate sets using FAO-56 modeled blue water ($W_{\text{blue}}$), PCO trades explicit farmer income for aquifer conservation: **overall** modeled $W_{\text{blue}}$ drops **−47.0%** nationally (`378.7` $\rightarrow$ `200.9 mm/ha`, $n=87$) and **−56.9%** in Tamil Nadu (`1,131.2` $\rightarrow$ `487.4 mm/ha`, $n=167$) at realized net-return opportunity costs of **−13.7%** (`INR 96,870` $\rightarrow$ `83,573/ha`) and **−18.5%** (`INR 151,518` $\rightarrow$ `123,511/ha`), respectively (**$133.7\text{ m}^3$** and **$229.9\text{ m}^3$** conserved per `INR 1,000` foregone). In **water-stressed** contexts, modeled $W_{\text{blue}}$ drops **−20.5%** nationally ($n=26$, net return **−16.1%**) and **−66.9%** in Tamil Nadu ($n=130$, net return **−23.8%**), induced by an objective shift toward lower-water millets, pulses, and oilseeds (`83.8–85.1%` share) and lower ICAR nitrogen norms (SDG 2 and SDG 13).

---

## 1. Introduction & Reconciling Literature Gaps

Indian agriculture supports over 140 million farming households—more than 85% cultivating holdings below two hectares—amid intensifying monsoon volatility and acute groundwater depletion (Dangar & Mishra, 2024). While recent ML crop-recommendation studies (Dey et al., 2024; Senapaty et al., 2024; Rani et al., 2023; Musanase et al., 2023) report >97% accuracies, they rely on static datasets with random train–test splits, omit irrigation/groundwater limits, and output deterministic point predictions. De Clercq & Mahdi (2024) rigorously evaluated temporal generalization across 247 Indian districts ($R^2 \approx 0.82$) but modeled only Kharif rice without aquifer or multi-crop trade-offs.

This paper makes five verified contributions:
1. **`AgriPlan-India` Dual-Scale Panel:** Open fusion of Ministry of Agriculture APY records, fertilizer/pesticide rates, NASA POWER agro-climatology and root-zone soil wetness (`GWETROOT`), FAO-56 $ET_0$ water balances (Allen et al., 1998), Soil Health Card baselines, and CGWB groundwater extraction stages across 19 states (`N = 7,280`) and 30 Tamil Nadu districts (`N = 5,806`).
2. **Validation Leakage Proof:** Empirical demonstration of accuracy collapse on perturbed static benchmarks (`99.55%` $\rightarrow$ `71.59%`) and cross-state spatial holdouts (`Food-R²`: `0.8397` $\rightarrow$ `0.0678`).
3. **Econometric & GBDT Benchmarking with Formal Statistical Tests:** Evaluates PCO against 10 baselines—including **per-location-crop linear trends**, **two-way panel fixed effects**, `RuleTree`, `MLP`, `RandomForest`, `ExtraTrees`, `HistGBR`, and `CatBoost`—using paired 2,000-bootstrap 95% CIs and two-sided Diebold–Mariano tests.
4. **Two-Track Factorial Feature Ablation & Split CQR:** Separates autoregressive historical yield priors from biophysical/CGWB water features and guarantees finite-sample 90% yield bounds (Romano et al., 2019).
5. **Explicit Policy Pareto Frontier & Multi-District Replay:** Quantifies the exact income–water trade-off ($m^3$ saved per `INR 1,000` foregone) across all held-out contexts (`n=87` national, `n=167` Tamil Nadu) with 1,000-bootstrap 95% CIs.

---

## 2. Data & Methodology (Predict–Conformalize–Optimize)

- **FAO-56 Water Balance (Modeled $W_{\text{blue}}$):** Seasonal crop evapotranspiration $ET_c = K_c \cdot ET_{0,\text{season}} \cdot \gamma_c + \Delta_{\text{perc}}$ is partitioned into USDA-SCS effective precipitation + root-zone soil buffer ($W_{\text{green}}$) and **modeled supplemental blue irrigation demand** $W_{\text{blue}, c} = \max(0, ET_c - W_{\text{green}, c})$. Note that $W_{\text{blue}}$ is a biophysical FAO-56 model estimate rather than metered field pumpage.
- **Strict Leakage-Free Featurization:** Rolling 5-year climate baselines and 3-year historical yield priors are strictly lagged ($t-k$ to $t-1$). SPI and warming anomaly parameters ($\Delta T$) are fitted exclusively on training years ($\le 2015$ nationally; $\le 2008$ in Tamil Nadu). All imputers, encoders, and scalers fit strictly inside training folds.
- **Stage 1 (Predict):** Group-DRO-inspired inverse climate-regime weights $w_i \in [0.75, 2.40]$ upweight drought ($\text{SPI} \le -0.75$) and hot-anomaly seasons across `CatBoost + HistGBR + ExtraTrees + RF`, combined via a non-negative Ridge meta-learner.
- **Stage 2 (Conformalize):** Split Conformalized Quantile Regression (CQR) calibrates $\hat{q}_{0.05}, \hat{q}_{0.95}$ on a chronological calibration window ($\mathcal{D}_{\text{cal}}$) for finite-sample 90% intervals $[\hat{y}^{\text{low}}, \hat{y}^{\text{high}}]$.
- **Stage 3 (Optimize — Observational Co-Cultivated Replay):** A *decision context* is defined as a unique `(Location, Year, Season)` tuple containing $\ge 4$ co-cultivated candidate crops with observed ground-truth harvest yields (`n = 87` state–seasons across 19 states, `2018–2020`; `n = 167` district–seasons across 30 Tamil Nadu districts, `2011–2013`). Policies select from observed co-cultivated crops in that context (avoiding unverified counterfactual yield imputation), trading off conformal floor net return ($\text{MSP}_c \hat{y}^{\text{low}}_c - \text{Cost}_c$), modeled $-W_{\text{blue},c}$, and drought resilience under a CGWB Sustainability Gate ($\text{SGE} \ge 90\%$ or rainfed drought).

---

## 3. Experimental Results

### 3.1 Experiment 1: Validation Leakage Audit
- **Static Kaggle (`n = 2,200`):** Random 80/20 split achieves `99.55%` accuracy, collapsing to **`71.59%` (−27.96 pp)** under $\pm 0.35\sigma$ sensor/weather noise.
- **`AgriPlan-India` (Biophysical + Water Only):** Random 80/20 split yields `Food-R² = 0.8397` (`NRMSE = 31.68%`), strict temporal `2018–2020` yields `Food-R² = 0.8666` (`30.92%`), and 5-fold **Leave-State-Out Spatial CV** drops to **`Food-R² = 0.0678` (`66.97%`)**, proving random splits mask cross-state generalization failure.

### 3.2 Experiment 2: Strengthened Baselines & Diebold–Mariano Tests

| Model Architecture | All-India `Food-R²` | All-India Food RMSE (`t/ha`) | Paired $\Delta\text{RMSE}$ vs PCO `[95% CI]` (DM $p$) | Tamil Nadu `Log-R²` | Tamil Nadu `Food-R²` | Tamil Nadu Food RMSE (`t/ha`) | Paired $\Delta\text{RMSE}$ vs PCO (DM $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive 3-Yr Historical Mean** | 0.9348 | 0.413 | `[-0.106, +0.007]` ($p=0.210$) | 0.9235 | 0.5593 | 1.160 | `[-0.077, -0.019]` ($p<0.001$) |
| **Per-Loc×Crop Linear Trend** | 0.6455 | 0.963 | `[-0.995, -0.197]` ($p=0.162$) | 0.9282 | **0.7003** | **0.956** | `[+0.087, +0.226]` ($p<0.001$) |
| **Panel Fixed Effects + Climate** | 0.6459 | 0.963 | `[-0.922, -0.286]` ($p=0.069$) | 0.8591 | 0.2330 | 1.530 | `[-0.471, -0.364]` ($p<0.001$) |
| **Linear Ridge Baseline** | 0.5456 | 1.091 | `[-1.090, -0.373]` ($p=0.070$) | 0.8964 | 0.3370 | 1.422 | `[-0.368, -0.252]` ($p<0.001$) |
| **Interpretable RuleTree ($d=4$)** | 0.8812 | 0.557 | `[-0.279, -0.103]` ($p=0.002$) | 0.9096 | 0.4816 | 1.258 | `[-0.174, -0.118]` ($p<0.001$) |
| **Neural Network (`MLP`)** | 0.8779 | 0.565 | `[-0.252, -0.136]` ($p<0.001$) | 0.8294 | 0.1664 | 1.595 | `[-0.536, -0.428]` ($p<0.001$) |
| **Random Forest (`n=250`)** | 0.9248 | 0.444 | `[-0.164, -0.008]` ($p=0.188$) | 0.9101 | 0.4808 | 1.259 | `[-0.168, -0.125]` ($p<0.001$) |
| **Extra Trees (`n=250`)** | 0.9299 | 0.428 | `[-0.128, -0.006]` ($p=0.160$) | 0.9039 | 0.4140 | 1.337 | `[-0.254, -0.198]` ($p<0.001$) |
| **HistGradientBoosting (`n=350`)** | 0.9098 | 0.486 | `[-0.212, -0.037]` ($p=0.057$) | 0.9091 | 0.4936 | 1.243 | `[-0.146, -0.116]` ($p<0.001$) |
| **CatBoost (`n=450`)** | 0.9364 | 0.408 | `[-0.066, -0.011]` ($p=0.027$) | 0.9064 | 0.4386 | 1.309 | `[-0.227, -0.169]` ($p<0.001$) |
| **Proposed PCO Ensemble** | **0.9474** | **0.371** | **Reference** | **0.9344** | 0.5947 | 1.112 | **Reference** |

**Key Nuanced Interpretation:** Nationally, PCO achieves the lowest error (`0.371 t/ha`), significantly beating `CatBoost` ($p=0.0269$), `RuleTree` ($p=0.0019$), and `MLP` ($p<0.001$), while modestly improving on the `3-Yr Historical Mean` (`0.413 t/ha`, DM $p=0.2104$). In Tamil Nadu (`2011–2013`), PCO significantly beats the `3-Yr Historical Mean` ($p=0.0008$) and all standalone tree/GBDT/neural baselines ($p<0.001$), though the simple `Per-Location-Crop Linear Trend` (`0.956 t/ha`, $p=0.0001$) captures regional secular yield growth more accurately during that window. PCO's primary predictive advantage over simple trend/mean baselines lies in its calibrated **Split CQR 90% intervals** (`93.84%` national coverage vs. `84.93%` uncalibrated; `76.90%` vs. `52.40%` in Tamil Nadu's 2012 drought).

### 3.3 Experiment 3: Two-Track Factorial Feature Ablation (Single Reconciled Table)

| Track & Arm | Features | `Food-R²` ($\Delta$ vs `A1`) | Food RMSE `[95% CI]` | Drought RMSE ($\Delta$ vs `A1`) |
| :--- | :---: | :---: | :---: | :---: |
| **A1:** Static Soil Only *(No Prior)* | 8 | 0.6204 (`+0.0 pp`) | 0.997 `[0.469, 1.417]` | 0.526 (`0.0%`) |
| **A2:** Soil + Current Weather & Wetness *(No Prior)* | 21 | 0.8252 (`+20.5 pp`) | 0.676 `[0.469, 0.889]` | 0.528 (`+0.4%`) |
| **A3:** Soil + Weather + Climate Trends/SPI *(No Prior)* | 25 | 0.7032 (`+8.3 pp`) | 0.881 `[0.481, 1.220]` | 0.552 (`+4.9%`) |
| **A4:** **All Biophysical + CGWB Water/Fert *(No Prior)*** | 30 | **0.8498 (`+22.9 pp`)** | **0.627 `[0.407, 0.866]`** | **0.319 (`−39.4%`)** |
| **B1:** Historical 3-Yr Yield Prior Only | 4 | 0.9312 (`+31.1 pp`) | 0.424 `[0.351, 0.506]` | 0.326 (`−38.0%`) |
| **B2:** Historical Prior + Weather/Climate | 21 | 0.9429 (`+32.2 pp`) | 0.387 `[0.336, 0.438]` | 0.284 (`−46.0%`) |
| **B3:** **Full PCO (Prior + All Soil, Climate & Water)** | 31 | **0.9474 (`+32.7 pp`)** | **0.371 `[0.323, 0.418]`** | **0.277 (`−47.3%`)** |

This factorial design honestly isolates both mechanisms: lagged yield priors (`B1`) provide the largest baseline jump in cross-crop point accuracy (`0.6204` $\rightarrow$ `0.9312`), whereas **CGWB groundwater, irrigation, and fertilizer features (`A4`) drive drought resilience**—cutting drought RMSE by **39.4%** without priors (`0.526` $\rightarrow$ `0.319 t/ha`) and by a further **15.0%** (`0.326` $\rightarrow$ `0.277 t/ha`) on top of priors.

### 3.4 Experiment 4 & 5: Policy Pareto Frontier, Explicit Income Cost & Multi-District Outcomes

| Scale & Policy | Subset ($n$) | Observed Net Return (INR/ha) `[95% CI]` ($\Delta\%$) | Modeled $W_{\text{blue}}$ (mm/ha) `[95% CI]` ($\Delta\%$) | Trade-Off ($\text{m}^3$ / `1k INR` lost) | Induced Outcomes *(By Construction)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **India:** Greedy Point ML | Overall ($n=87$) | 96,870 `[80.8k, 115.6k]` | 378.7 `[252.4, 526.3]` | — | 64.4% MPO, 62.9 kg N |
| **India:** Conformal Floor ML | Overall ($n=87$) | 87,879 `[72.8k, 106.3k]` (`−9.3%`) | 225.6 `[183.1, 270.9]` (`−40.4%`) | `170.3 m³/kINR` | 77.0% MPO, 45.6 kg N |
| **India:** **Proposed Pareto PCO** | Overall ($n=87$) | **83,573 `[68.9k, 102.0k]` (`−13.7%`)** | **200.9 `[155.0, 247.8]` (`−47.0%`)** | **`133.7 m³/kINR`** | 85.1% MPO, 39.2 kg N |
| **India:** Greedy Point ML | Stressed ($n=26$) | 95,565 `[72.4k, 123.3k]` | 356.1 `[272.5, 445.2]` | — | — |
| **India:** **Proposed Pareto PCO** | Stressed ($n=26$) | **80,181 `[61.0k, 106.0k]` (`−16.1%`)** | **283.1 `[193.7, 386.1]` (`−20.5%`)** | — | — |
| **TN:** Greedy Point ML | Overall ($n=167$) | 151,518 `[142.3k, 160.9k]` | 1,131.2 `[881.6, 1416.0]` | — | 43.1% MPO, 87.2 kg N |
| **TN:** Conformal Floor ML | Overall ($n=167$) | 146,778 `[137.2k, 157.4k]` (`−3.1%`) | 989.2 `[728.7, 1277.5]` (`−12.5%`) | `299.5 m³/kINR` | 68.9% MPO, 69.3 kg N |
| **TN:** **Proposed Pareto PCO** | Overall ($n=167$) | **123,511 `[114.4k, 133.1k]` (`−18.5%`)** | **487.4 `[337.2, 678.3]` (`−56.9%`)** | **`229.9 m³/kINR`** | 83.8% MPO, 47.8 kg N |
| **TN:** Greedy Point ML | Stressed ($n=130$) | 147,279 `[136.5k, 158.5k]` | 1,204.7 `[917.8, 1522.6]` | — | — |
| **TN:** **Proposed Pareto PCO** | Stressed ($n=130$) | **112,210 `[101.7k, 122.5k]` (`−23.8%`)** | **398.5 `[253.1, 584.7]` (`−66.9%`)** | — | — |

**Multi-District Policy Distribution (No Single-District Cherry-Picking):** Across all 167 contexts spanning **30 Tamil Nadu districts**, PCO leaves the greedy crop unchanged in **48.5%** of contexts, achieves a **win–win** (less modeled water and $\ge$ realized return) in **18.0%**, and incurs an **explicit water-for-income trade-off** in **31.7%** (switched median water saved `457.4 mm/ha` [IQR `410.8–522.4`], median net return change `−INR 40,408` [IQR `−98,648` to `+15,229`]). Higher millet/pulse/oilseed (`MPO`) share and lower ICAR nitrogen norms (`n_req_kg_ha`) are **policy outcomes induced by penalizing blue water**, not independent agronomic claims.

---

## Declarations & Reproducibility Statements

- **Data and Code Availability:** Processed `AgriPlan-India` panels (CC-BY-4.0), codebook (`DATA_DICTIONARY.md`), trained models, Streamlit DSS (`app.py`), and automated verification suite (`tests/test_pco_pipeline.py`, MIT License) are openly packaged in `AgriPlan_India_GitHub_Zenodo_Release.zip`.
- **CRediT:** **Tanvi Nema:** Methodology, Software, Validation, Formal analysis, Writing – original draft. **Aagam:** Data curation, Optimization & DSS software, Visualization, Writing – original draft. **Dr. Kavitha D:** Conceptualization, Supervision, Writing – review & editing (SRM IST UROP ID: `UR2627CI016`; no competing interests).
