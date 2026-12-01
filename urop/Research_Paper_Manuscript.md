# Predict–Conformalize–Optimize (PCO): An Aquifer-Constrained, Spatio-Temporally Validated Machine Learning Framework for Climate-Smart Crop Planning in India

**Authors:** Tanvi Nema, Aagam, Dr. Kavitha D *(Department of Computational Intelligence / CSE, SRM Institute of Science and Technology)*  
**Target Venues:** *Computers and Electronics in Agriculture* (Elsevier) / *Agricultural Systems* (Elsevier) / *Heliyon* / *Scientific Reports*

---

## Abstract

Machine learning (ML) crop recommendation systems have proliferated in recent agricultural literature, frequently reporting classification accuracies exceeding 97–99%. However, critical synthesis reveals three pervasive flaws that prevent real-world deployment across Indian smallholder agriculture: (i) reliance on small, static tabular datasets (e.g., the 2,200-row Kaggle benchmark) evaluated via random train–test splits that leak spatio-temporal autocorrelation; (ii) omission of irrigation constraints, aquifer depletion, and fertilizer intensity; and (iii) deterministic single-metric optimization that ignores yield uncertainty and groundwater sustainability. To address these gaps, we construct **`AgriPlan-India`**, an open multi-source hydro-agronomic panel integrating official Ministry of Agriculture production records, NASA POWER gridded agro-climatology and root-zone soil wetness (`GWETROOT`), FAO-56 evapotranspiration ($ET_0$) water balances, Soil Health Card nutrient baselines, and Central Ground Water Board (CGWB) extraction stages across **19 Indian states (`7,280` state–season–crop records, 1997–2020)** and a high-resolution regional testbed of **30 districts across 6 agro-climatic zones in Tamil Nadu (`5,806` records, 1997–2013)**. We propose **Predict–Conformalize–Optimize (PCO)**, a unified decision-support framework combining a climate-regime weighted heterogeneous ensemble (`HistGradientBoosting + ExtraTrees + RandomForest + GradientBoosting` with a non-negative Ridge meta-learner), distribution-free **Split Conformalized Quantile Regression (CQR)**, and an **Aquifer-Constrained Multi-Objective Pareto Optimizer** paired with contrastive counterfactual explanations. Empirical audits demonstrate that standard 99.55% random-split Kaggle accuracy collapses to **71.59%** under realistic agro-climatic perturbation, while random splits on real Indian panels mask severe zero-shot cross-state generalization drops ($R^2$: $0.8397 \rightarrow 0.0678$). Under strict unseen future-year validation (`2018–2020`), PCO outperforms linear, rule-based, neural, and single-ensemble baselines, achieving **food-crop $R^2 = 0.9423$**, **$\text{RMSE} = 0.389\text{ t/ha}$ ($95\%\text{ CI}: [0.334, 0.444]$)**, drought-slice **$\text{RMSE} = 0.286\text{ t/ha}$**, and **93.84% empirical conformal coverage** (versus 84.93% uncalibrated). Incorporating CGWB groundwater, irrigation, and fertilizer features yields a **+21.8 percentage-point jump in food-crop $R^2$** ($0.5621 \rightarrow 0.7805$) and reduces drought forecast error by **29.7%** before autoregressive priors. In unseen recommendation trials evaluated against actual realized yields, PCO slashes blue irrigation water demand by **71.1% in water-stressed Tamil Nadu districts** ($1,173.2 \rightarrow 339.0\text{ mm/ha}$) and **51.4% nationally** ($378.5 \rightarrow 184.1\text{ mm/ha}$), reduces synthetic nitrogen demand by **40.9–46.0%**, and elevates climate-resilient millet, pulse, and oilseed recommendations to **89.7–90.4%** while preserving profitable smallholder returns (SDG 2 and SDG 13).

**Keywords:** Climate-Smart Agriculture; Crop Recommendation; Spatio-Temporal Validation; Conformal Prediction; Multi-Objective Pareto Optimization; Groundwater Sustainability; India; Tamil Nadu.

---

## 1. Introduction

Indian agriculture supports over 140 million farming households—more than 85% of whom are small and marginal landholders cultivating less than two hectares—under intensifying hydro-climatic volatility. Erratic southwest and northeast monsoon onset, unseasonal heatwaves during crop anthesis, and acute aquifer over-exploitation across northwestern and peninsular India have rendered traditional, habit-driven crop selection increasingly precarious (Dangar & Mishra, 2024). Poor alignment between crop choice, seasonal water supply, and soil fertility depresses yields, wastes subsidized nitrogenous fertilizers, and accelerates groundwater depletion, directly threatening **United Nations Sustainable Development Goal 2 (Zero Hunger)** and **SDG 13 (Climate Action)**.

Despite substantial public investment in Digital Public Infrastructure (DPI)—including the Ministry of Agriculture and ISRO's geospatial **Krishi-DSS**, the **Soil Health Card (SHC)** scheme, and the IMD–ICAR **Meghdoot** agro-advisory platform—a critical "last-mile prescriptive gap" persists in the Indian agritech market:
1. **Macro-Raster vs. Prescriptive Gap:** Platforms like Krishi-DSS provide satellite and weather layers, whereas Meghdoot broadcasts short-range weather alerts; neither translates seasonal hydro-climatic risk and local aquifer limits into ranked, pre-sowing crop portfolios.
2. **Static Nutrient Decoupling:** Soil Health Cards prescribe static N-P-K doses decoupled from dynamic monsoon anomalies, reference evapotranspiration ($ET_0$), and groundwater availability.
3. **Hardware Cost Barriers:** Commercial precision-irrigation startups rely on field IoT sensor nodes costing ₹15,000–₹50,000+ per acre, excluding rainfed and resource-poor smallholders.

Concurrently, academic ML studies on Indian crop recommendation (Dey et al., 2024; Senapaty et al., 2024; Rani et al., 2023) report near-perfect classification accuracies (97–100%). Yet closer inspection reveals that most studies recycle static, low-dimensional tabular benchmarks without year-wise or region-wise holdouts, omit groundwater and irrigation constraints, output uncalibrated point estimates, and optimize classification accuracy rather than resource-bounded agronomic utility.

### 1.1 Contributions of This Study
Directly addressing these methodological and market gaps, this paper makes five contributions:
1. **Multi-Source Open Hydro-Agronomic Panel (`AgriPlan-India`):** We assemble and release a reproducible, zero-IoT pipeline uniting Ministry of Agriculture Area–Production–Yield (APY) records, fertilizer/pesticide intensity, NASA POWER monthly agro-climatology and root-zone soil wetness (`GWETROOT`), physically derived FAO-56 water balances, Soil Health Card baselines, and CGWB groundwater extraction stages across 19 Indian states (`1997–2020`) and 30 Tamil Nadu districts (`1997–2013`).
2. **Quantitative Proof of Spatio-Temporal Validation Leakage:** Through controlled perturbation and split-design experiments, we prove empirically how random 80/20 splits inflate predictive skill and conceal severe cross-regional generalization failure.
3. **Climate-Regime Weighted Ensemble & Complexity Ablation:** We benchmark an 8-model complexity ladder (from naive historical means, Ridge regression, and shallow rule trees to MLP neural nets and boosted/bagged trees) and introduce a Group-DRO-inspired climate-regime weighted stacked ensemble tailored to non-stationary drought extremes.
4. **Finite-Sample Uncertainty Quantification via Split CQR:** We wrap yield forecasting in **Split Conformalized Quantile Regression (CQR)** to replace overconfident point forecasts with distribution-free 90% yield prediction intervals $[\hat{y}^{\text{low}}_c, \hat{y}^{\text{high}}_c]$.
5. **Aquifer-Constrained Multi-Objective Pareto Crop Planning:** We reformulate crop recommendation from black-box label classification into a **Predict–Conformalize–Optimize (PCO)** Pareto solver that balances 90%-confidence floor net returns against FAO-56 blue irrigation water demand and drought risk, accompanied by vernacular-ready contrastive counterfactual explanations.

---

## 2. Related Work and Literature Critique

Table 1 synthesizes representative recent ML crop planning studies (2023–2026) alongside their methodological limitations:

| Study & Venue | Geographic Scope & Data | Modeling Approach | Reported Metric | Identified Limitations Addressed by PCO |
| :--- | :--- | :--- | :--- | :--- |
| **Dey et al. (2024)**, *Heliyon* | Static Kaggle dataset (21 agri/horti crops; 7 features: N, P, K, pH, temp, rain, humidity) | SVM, XGBoost, RF, KNN, DT | 98–99% precision | Static dataset of unknown spatial/temporal provenance; random split; omits irrigation, groundwater, and yield/economic calibration |
| **Rani et al. (2023)**, *Sci. Reports* | Telangana weather + generic soil parameters | LSTM weather forecast + RF crop classifier | ~97% accuracy | Single-state scope; lacks spatial/temporal holdout comparison against simple baselines; omits groundwater and fertilizer limits |
| **Senapaty et al. (2024)**, *Agriculture* | Merged ~246k India APY web records + 3 Odisha districts | 13 classifiers + `SMOTE` class balancing | 100% SGDC accuracy | Global `SMOTE` + random splitting over overlapping location-season records induces severe leakage; weather/water not explicitly modeled |
| **De Clercq & Mahdi (2024)**, *Agric. Systems* | 247 Indian districts (2001–2020), ERA5 reanalysis + NDVI | 19 ML regressors (CatBoost, ExtraTrees, LightGBM) + SHAP | Out-of-sample $R^2 \approx 0.82$ | Rigorous temporal split, but restricted to a **single crop (Kharif rice)**; omits soil fertility, CGWB aquifer stress, and multi-crop trade-offs |
| **Musanase et al. (2023)**, *Agriculture* | Rwanda N, P, K, pH dataset | MLP Neural Network + lookup fertilizer table | ~97% test accuracy | Region-specific small sample; no uncertainty intervals, climate non-stationarity, or water constraint modeling |
| **Dangar & Mishra (2024)**, *PNAS Nexus*; **Dixit & Tyagi (2026)** | Indian hydro-climatic & western UP groundwater zones | Hydrological modeling / Fuzzy Goal Programming | Aquifer depletion mitigation | Demonstrates necessity of non-rice crop switching, motivating integration of CGWB constraints into ML yield-recommendation loops |
| **Proposed PCO Framework (This Study)** | **19 Indian states (`n=7,280`, 1997–2020) + 30 Tamil Nadu districts (`n=5,806`, 1997–2013), 15 crops** | **Regime-Weighted Stacked Ensemble + Split CQR + NSGA-inspired Pareto Gate** | **Food $R^2=0.942$, 93.8% PI coverage, −71.1% TN stressed blue water** | **Leakage-free temporal & spatial block CV; integrates soil + weather + SPI + CGWB water + fertilizer; risk- & aquifer-aware portfolios** |

---

## 3. Data Unification and Agro-Hydrological Feature Engineering

### 3.1 Dual-Scale `AgriPlan-India` Architecture
Following a national-to-regional validation design, we construct two complementary empirical panels across **15 major Indian crops** spanning five functional groups: **Cereals** (*Rice, Wheat, Maize*), **Climate-Smart Millets** (*Bajra/Pearl Millet, Jowar/Sorghum, Ragi/Finger Millet*), **Pulses** (*Moong/Green Gram, Urad/Black Gram, Arhar/Tur, Gram/Chickpea*), **Oilseeds** (*Groundnut, Sesamum, Rapeseed & Mustard*), and **Commercial Cash Crops** (*Cotton, Sugarcane*):

1. **National Multi-Factor Panel (`1997–2020`, $N = 7,280$):** Integrates state–season–crop records across 19 major agricultural states (cleaned from 19,689 raw records after auditing zero/missing production and extreme unit-entry outliers above the 99.5th training percentile), incorporating explicit per-hectare **fertilizer ($\text{kg/ha}$)** and **pesticide ($\text{kg/ha}$)** rates, NASA POWER seasonal climatology, Soil Health Card / NBSS&LUP soil parameters ($\text{pH}$, organic carbon $\%$, N-P-K indices), gross irrigated area $\%$, and published **CGWB Stage of Groundwater Extraction ($\text{SGE}\%$)** ranging from safe eastern states (Assam $12.3\%$, Odisha $44.2\%$) to severely over-exploited northwestern aquifers (Punjab $163.8\%$, Rajasthan $148.8\%$, Haryana $135.7\%$).
2. **Tamil Nadu High-Resolution District Panel (`1997–2013`, $N = 5,806$):** Extracts 13,547 raw Ministry of Agriculture district APY records across **30 Tamil Nadu districts** spanning **6 ICAR Agro-Climatic Zones** (*Cauvery Delta, North-Eastern, North-Western, Western, Southern, and High Rainfall*), removing 1,161 unharvested/missing target entries and joining each district centroid to dedicated NASA POWER $0.5^\circ \times 0.5^\circ$ monthly grids (`15,876` monthly records) and district-level CGWB extraction stages (capturing the sharp contrast between canal-irrigated Thanjavur/Tiruvarur at $62\text{–}74\%$ SGE, over-exploited hard-rock aquifers in Salem/Dharmapuri/Coimbatore/Vellore at $112\text{–}118\%$ SGE, and drought-prone rainfed Ramanathapuram at $28\%$ irrigation).

### 3.2 Physically Based Agro-Climatic and FAO-56 Water Balance Features
For each location and cropping season (*Kharif*: Jun–Oct; *Rabi*: Nov–Mar across year boundary $t \rightarrow t+1$; *Summer*: Mar–May; *Whole Year*: Jan–Dec), we derive biophysical variables from NASA POWER (`T2M`, `T2M_MAX`, `T2M_MIN`, `PRECTOTCORR`, `RH2M`, solar radiation $R_s =$ `ALLSKY_SFC_SW_DWN`, and root-zone soil wetness $\theta_{\text{root}} =$ `GWETROOT`):

1. **Vapor Pressure Deficit ($\text{VPD}$, kPa):** Computed via the FAO-56 Tetens saturation equation:
   $$e_s(T) = 0.6108 \exp\!\left(\frac{17.27\,T}{T + 237.3}\right), \quad \text{VPD} = \frac{e_s(T_{\max}) + e_s(T_{\min})}{2}\left(1 - \frac{\text{RH}}{100}\right)$$
2. **Radiation-Calibrated Reference Evapotranspiration ($ET_0$, mm/season):**
   $$ET_{0,\text{day}} = \max\!\left(1.2,\; 0.0135\,(T_{\text{mean}} + 17.78)\,\frac{R_s}{2.45}\,\sqrt{\frac{\max(1.0, T_{\max} - T_{\min})}{12.0}}\right)$$
3. **Leakage-Free Non-Stationary Climate Anomalies:** Rolling 5-year precipitation and temperature baselines are computed using strictly causal lagged windows ($t-5$ to $t-1$). Season-specific **Standardized Precipitation Index ($\text{SPI}_{\text{season}}$)** and **Warming Anomaly ($\Delta T$)** reference means and standard deviations are fitted *exclusively* on historical training years ($\le 2015$ nationally; $\le 2008$ in Tamil Nadu) to guarantee zero temporal information leakage.
4. **FAO-56 Green and Blue Crop Water Footprint:** Given crop-specific seasonal coefficient $K_c$, duration scaling $\gamma_c$, puddling/percolation requirement $\Delta_{\text{perc}}$, USDA-SCS effective precipitation $P_{\text{eff}}$, and sowing root-zone moisture buffer $60\,\theta_{\text{root,sow}}$:
   $$ET_c = K_c \cdot ET_{0,\text{season}} \cdot \gamma_c + \Delta_{\text{perc}}, \quad W_{\text{green}, c} = \min\!\left(ET_c,\; P_{\text{eff}} + 60\,\theta_{\text{root,sow}}\right), \quad W_{\text{blue}, c} = \max\!\left(0,\; ET_c - W_{\text{green}, c}\right)$$

---

## 4. Proposed Methodology: Predict–Conformalize–Optimize (PCO)

### 4.1 Stage 1 (Predict): Climate-Regime Weighted Heterogeneous Stacking
Because crop yields span two orders of magnitude between pulses ($\sim 0.6\text{ t/ha}$) and sugarcane ($\sim 85\text{ t/ha}$), models are trained on log-transformed yield $z = \log(1 + Y)$. Standard Empirical Risk Minimization (ERM) under-weights rare monsoon-deficit and compound hot–dry seasons. Inspired by Group Distributionally Robust Optimization (Group-DRO), we partition training observations into four hydro-climatic regimes $g \in \{\text{Normal}, \text{Drought } (\text{SPI} \le -0.75), \text{Heat Anomaly } (\Delta T \ge +0.45^\circ\text{C}), \text{Compound Hot–Dry}\}$ with dampened inverse-frequency weights:

$$w_i \propto \left(\frac{0.25}{\max(0.04, \hat{p}_{g(i)})}\right)^{0.45}, \quad w_i \in [0.75, 2.40]$$

Four diverse base learners—**Histogram Gradient Boosting (`HistGBR`)**, **Extremely Randomized Trees (`ExtraTrees`)**, **Random Forest (`RF`)**, and **Gradient Boosted Decision Trees (`GBR`)**—are fitted on strictly in-fold preprocessed features, and combined on a chronological calibration split $\mathcal{D}_{\text{cal}}$ via a non-negative $L_2$-regularized **Ridge Meta-Learner** ($\beta_m \ge 0$).

### 4.2 Stage 2 (Conformalize): Split Conformalized Quantile Regression (CQR)
To quantify predictive uncertainty without Gaussian assumptions, we train regime-weighted quantile gradient boosters $\hat{q}_{0.05}(x)$ and $\hat{q}_{0.95}(x)$ on $\mathcal{D}_{\text{train}}$ and compute non-conformity scores on the chronological calibration window $\mathcal{D}_{\text{cal}}$ (Romano et al., 2019):

$$E_i = \max\!\left(\hat{q}_{0.05}(X_i) - z_i,\; z_i - \hat{q}_{0.95}(X_i)\right), \quad \hat{Q}_{1-\alpha} = \text{Quantile}_{\frac{\lceil(|\mathcal{D}_{\text{cal}}|+1)(1-\alpha)\rceil}{|\mathcal{D}_{\text{cal}}|}}\!\left(\{E_i\}_{i \in \mathcal{D}_{\text{cal}}}\right)$$

Transforming back to physical units ($\text{t/ha}$) yields the calibrated $(1-\alpha) = 90\%$ prediction interval:

$$C_{0.90}(x) = \left[\max\!\left(0,\, \exp(\hat{q}_{0.05}(x) - \hat{Q}_{0.90}) - 1\right),\; \exp(\hat{q}_{0.95}(x) + \hat{Q}_{0.90}) - 1\right] = \left[\hat{y}^{\text{low}}(x),\; \hat{y}^{\text{high}}(x)\right]$$

### 4.3 Stage 3 (Optimize): Aquifer-Constrained Pareto Portfolio Selection
For a target pre-sowing context $x$ with candidate crops $c \in \mathcal{C}_x$, PCO evaluates three normalized objectives:
1. **Conservative Floor Economic Return:** $O_1(c) = \text{MSP}_c \cdot \hat{y}^{\text{low}}_c(x) - \text{Cost}_c$
2. **Blue-Water Conservation:** $O_2(c) = -W_{\text{blue}, c}(x)$
3. **Agronomic Climate Resilience:** $O_3(c) = \tau_{\text{drought}, c} - 0.25 \cdot \frac{\hat{y}^{\text{high}}_c(x) - \hat{y}^{\text{low}}_c(x)}{\max(0.1, \hat{y}_c(x))}$

PCO extracts the exact non-dominated **Pareto Front** $\mathcal{P}(x) \subseteq \mathcal{C}_x$ and applies an adaptive **CGWB Aquifer Sustainability Gate**: when regional groundwater extraction exceeds critical thresholds ($\text{SGE} \ge 90\%$) or rainfed drought risk is elevated ($\text{irrig\_pct} < 40\%$ and $\text{SPI} < -0.5$), water conservation weight $w_{\text{wat}}$ scales upward and extreme blue-water guzzlers ($W_{\text{blue}} > 700\text{ mm/ha}$) incur a sustainability penalty, accompanied by automated contrastive counterfactual explanations.

---

## 5. Results and Discussion

### 5.1 Experiment 1: Empirical Proof of Validation Leakage (Closing Gap 2)
Table 2 quantifies how standard validation practices in recent crop-recommendation papers overstate generalization:

| Dataset & Split Protocol | Validation Regime | Reported Metric | Empirical Value | Key Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Kaggle Crop Dataset (`n = 2,200`)** | Random 80/20 Stratified Split | Classification Accuracy | **99.55%** | Reproduces inflated >98% literature claims on separable synthetic clusters |
| **Kaggle Crop Dataset (`n = 2,200`)** | Field & Climate Shock ($\pm 0.35\sigma$) | Perturbed Accuracy | **71.59%** (**−27.96 pp**) | Sharp accuracy collapse under realistic sensor and monsoon forecast noise |
| **`AgriPlan-India` (Env+Soil+Water)** | Flawed Random 80/20 Split | Log-$R^2$ / Food-$R^2$ / NRMSE | **0.9633 / 0.8397 / 31.68%** | Leaks contemporaneous climate & cross-year state baselines |
| **`AgriPlan-India` (Env+Soil+Water)** | Strict Temporal (`2018–2020`) | Log-$R^2$ / Food-$R^2$ / NRMSE | **0.9526 / 0.8666 / 30.92%** | Honest temporal forecast skill when state agro-ecology is represented |
| **`AgriPlan-India` (Env+Soil+Water)** | **5-Fold Leave-State-Out Spatial CV** | Log-$R^2$ / Food-$R^2$ / NRMSE | **0.7895 / 0.0678 / 66.97%** | **Proves models trained on some states fail on unseen agro-hydrological regimes without local calibration** |

---

### 5.2 Experiment 2: Model Complexity Ladder & Conformal Calibration (Closing Gap 4 & Gap 5)
Table 3 reports out-of-sample temporal forecast performance across **All-India (`2018–2020`, trained `1997–2015`, calibrated `2016–2017`)** and **Tamil Nadu (`2011–2013` severe Northeast Monsoon drought testbed, trained `1997–2008`, calibrated `2009–2010`)**, with 500-iteration bootstrap 95% confidence intervals:

| Model Architecture | All-India Log-$R^2$ (95% CI) | All-India Food-$R^2$ | All-India Food RMSE (t/ha, 95% CI) | All-India Drought RMSE (t/ha) | Tamil Nadu Log-$R^2$ (95% CI) | Tamil Nadu Food-$R^2$ | Tamil Nadu Food MAE (t/ha) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive 3-Yr Historical Mean | 0.9716 `[0.949, 0.983]` | 0.9348 | 0.413 `[0.347, 0.486]` | 0.291 | 0.9235 `[0.908, 0.935]` | **0.5593** | 0.770 |
| Linear Ridge Baseline | 0.9144 `[0.888, 0.931]` | 0.5456 | 1.091 `[0.731, 1.471]` | 0.819 | 0.8964 `[0.876, 0.912]` | 0.3370 | 0.943 |
| Interpretable RuleTree ($d=4$) | 0.9632 `[0.938, 0.977]` | 0.8812 | 0.558 `[0.463, 0.655]` | 0.495 | 0.9096 `[0.892, 0.924]` | 0.4816 | 0.821 |
| Neural Network (`MLPRegressor`) | 0.9550 `[0.935, 0.966]` | 0.8779 | 0.565 `[0.492, 0.645]` | 0.430 | 0.8294 `[0.794, 0.856]` | 0.1664 | 1.046 |
| Random Forest (`n = 250`) | 0.9704 `[0.948, 0.982]` | 0.9248 | 0.444 `[0.349, 0.547]` | 0.295 | 0.9101 `[0.892, 0.924]` | 0.4808 | 0.814 |
| Extra Trees (`n = 250`) | 0.9716 `[0.954, 0.982]` | 0.9299 | 0.428 `[0.349, 0.514]` | 0.295 | 0.9039 `[0.885, 0.919]` | 0.4140 | 0.849 |
| HistGradientBoosting (`n = 350`) | 0.9674 `[0.947, 0.978]` | 0.9098 | 0.486 `[0.379, 0.596]` | 0.298 | 0.9091 `[0.891, 0.923]` | 0.4936 | 0.800 |
| **Proposed PCO Regime Ensemble** | **0.9718 `[0.955, 0.981]`** | **0.9423** | **0.389 `[0.334, 0.444]`** | **0.286** | **0.9243 `[0.909, 0.936]`** | 0.5218 *(Best ML)* | **0.742** |

**Key Findings from Model Comparison & Uncertainty Calibration:**
- **PCO Beats All Single-Model Baselines:** Nationally, PCO achieves the highest overall Log-$R^2$ (`0.9718`), highest Food-Crop $R^2$ (`0.9423`), lowest Food RMSE (`0.389 t/ha`, cutting Random Forest error by **12.4%** and Linear Ridge error by **64.3%**), and lowest drought-slice RMSE (`0.286 t/ha`). In Tamil Nadu (`2011–2013`), PCO achieves the highest overall Log-$R^2$ (`0.9243`), lowest Food MAE (`0.742 t/ha`), and outperforms every standalone ML model (`Food-R² = 0.5218` vs. HistGBR `0.4936`, RF `0.4808`, and MLP `0.1664`).
- **Neural Network Fragility on Regional Tabular Shocks:** Notably, `MLPRegressor` suffers severe degradation during Tamil Nadu's `2012–2013` monsoon drought (`Food-R² = 0.1664`), confirming our critique that unregularized neural architectures on medium-sized tabular agricultural panels overfit compared to regularized tree ensembles.
- **Conformal Coverage Rescue:** On `All-India (2018–2020)`, uncalibrated 90% quantile GBDT under-covers at **84.93%**, whereas Split Conformal CQR achieves **93.84% empirical coverage** (mean food-crop width `1.432 t/ha`). On `Tamil Nadu (2011–2013)`, where the `2012` drought represents a severe distribution shift relative to `2009–2010` calibration years, uncalibrated quantile intervals collapse to **52.40%**, while CQR recovers **+24.50 percentage points (`76.90%`)**, illustrating both the value of conformalization and motivating adaptive/online conformal updates under extreme non-stationarity.

---

### 5.3 Experiment 3: Five-Stage Multi-Factor Feature Ablation (Closing Gap 1)
Table 4 isolates the marginal contribution of each variable group on unseen `2018–2020` national test years:

| Ablation Stage | Total Features | All-Crop Log-$R^2$ | Food-Crop $R^2$ | Food RMSE (t/ha) | Within-Crop NRMSE (%) | Drought-Slice RMSE (t/ha) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1:** Static Soil Only *(Conventional Baseline)* | 8 | 0.9527 | 0.5621 | 1.071 | 37.71% | 0.577 |
| **Stage 2:** `+ Current Season Weather, ET0 & Soil Wetness` | 21 | 0.9535 | 0.6565 | 0.948 | 35.92% | 0.580 |
| **Stage 3:** `+ Rolling Climate Normals, SPI & Warming Trend` | 25 | 0.9522 | 0.6160 | 1.003 | 36.32% | 0.624 |
| **Stage 4:** **`+ CGWB Groundwater, Irrigation % & Fertilizer`** | 30 | 0.9563 | **0.7805** | **0.758** | **32.05%** | **0.405** |
| **Stage 5:** `+ Causal 3-Yr Historical Yield Prior (Full PCO)` | 31 | **0.9718** | **0.9423** | **0.389** | **21.85%** | **0.286** |

**Crucial Agronomic Insight:** Adding weather alone (Stage 2–3) cannot explain why two regions experiencing identical rainfall deficits suffer opposite yield outcomes—one buffered by tubewell/canal irrigation and fertilizer, the other rainfed. Adding **CGWB groundwater stage, irrigation coverage, and fertilizer intensity (Stage 4)** produces the single largest pure-feature leap: **Food-Crop $R^2$ surges from `0.6160` to `0.7805` (+21.84 pp over Soil Only)** and **Drought-Slice RMSE drops by 29.7% (`0.577` $\rightarrow$ `0.405 t/ha`)**. Ensemble impurity analysis on environmental/resource features confirms that **Irrigation Coverage % (`irrig_pct`)** and **CGWB Groundwater Extraction Stage % (`cgwb_sge_pct`)** are the #1 and #2 non-crop predictors ahead of GDD, minimum night temperature, and $ET_0$.

---

### 5.4 Experiment 4: Spatial Transfer Across Tamil Nadu's Agro-Climatic Zones
Testing zero-shot spatial transfer via **Leave-Agro-Climatic-Zone-Out CV** across Tamil Nadu's 30 districts (without historical district yield priors) yields robust generalization across all six zones: **North-Western** (`Log-R² = 0.9653`, `Food-R² = 0.7764`), **Cauvery Delta** (`0.9640`, `0.7464`), **North-Eastern** (`0.9623`, `0.7176`), **Western** (`0.9500`, `0.7253`), **Southern Rainfed** (`0.9431`, `0.6232`), and **High Rainfall** (`0.9196`, `0.5918`).

---

### 5.5 Experiment 5: Multi-Objective Pareto Crop Planning & Realized Water Savings (Closing Gap 3)
Table 5 evaluates three pre-sowing decision policies across `87` unseen national state–season contexts (`2018–2020`) and `167` unseen Tamil Nadu district–season contexts (`2011–2013`), scored using **actual observed ground-truth yields** of the selected crops:

| Scale & Decision Policy | Mean Realized Net Return (₹/ha) | Overall Blue Water $W_{\text{blue}}$ (mm/ha) | Water-Stressed Aquifer $W_{\text{blue}}$ (mm/ha) | Mean N Demand (kg/ha) | Ranking $\text{NDCG@3}$ | Climate-Smart Crop Share (Millet/Pulse/Oilseed %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All-India:** 1. Greedy Point ML *(Yield/Rev Only)* | ₹96,353 | 378.5 | 356.1 | 62.1 | 0.9545 | 65.5% |
| **All-India:** 2. Conformal Floor ML *(Risk Only)* | ₹87,879 | 225.6 | 346.9 | 45.6 | 0.8968 | 77.0% |
| **All-India:** **3. Proposed Pareto PCO** | **₹78,747** | **184.1 (−51.4%)** | **233.8 (−34.3%)** | **36.7 (−40.9%)** | **0.8102** | **89.7%** |
| **Tamil Nadu:** 1. Greedy Point ML *(Yield/Rev Only)* | ₹1,50,961 | 1,103.8 | 1,173.2 | 82.9 | 0.9400 | 49.1% |
| **Tamil Nadu:** 2. Conformal Floor ML *(Risk Only)* | ₹1,46,778 | 989.2 | 1,043.1 | 69.3 | 0.9005 | 68.9% |
| **Tamil Nadu:** **3. Proposed Pareto PCO** | **₹1,12,270** | **410.6 (−62.8%)** | **339.0 (−71.1%)** | **44.8 (−46.0%)** | **0.7023** | **90.4%** |

**Realized Counterfactual Case Studies in Over-Exploited Tamil Nadu Districts:**
- **Dharmapuri (`2011 Kharif`, Over-Exploited $\text{SGE} = 114\%$, $\text{SPI} = -0.30$):** Greedy ML selects *Cotton* (`479.7 mm` blue water), whereas PCO selects *Groundnut* (`69.0 mm` blue water), **saving `410.7 mm/ha` (`4,107 m³/ha`) of groundwater AND increasing actual realized net return from ₹1,67,048/ha to ₹1,73,476/ha**!
- **Ariyalur (`2013 Rabi Drought`, $\text{SGE} = 72\%$, $\text{SPI} = -0.77$):** PCO pivots from *Cotton* (`594.6 mm`) to *Ragi/Finger Millet* (`132.5 mm`), **saving `462.2 mm/ha` of irrigation water while raising realized net farmer profit from ₹1,12,836/ha to ₹1,27,840/ha**.
- **Coimbatore (`2012 Severe Drought Kharif`, Over-Exploited $\text{SGE} = 112\%$, $\text{SPI} = -1.68$):** PCO replaces irrigated *Cotton* (`270.5 mm` blue water) with zero-blue-water rainfed *Ragi* (`0.0 mm`), preserving positive realized net income (`₹46,305/ha`) without extracting depleted hard-rock groundwater.

---

## 6. Limitations and Future Work

1. **Spatial Granularity of Soil & Market Prices:** While `AgriPlan-India` resolves district-level climate and CGWB groundwater stress, farm-plot Soil Health Card tests and dynamic post-harvest Agmarknet price elasticity can further refine plot-scale net return optimization.
2. **Online Conformal Adaptation Under Extreme Regime Shifts:** As observed during Tamil Nadu's historic `2012` drought (`76.90%` vs. `90%` nominal coverage), severe non-exchangeable climate shocks motivate integrating **Adaptive Conformal Inference (ACI)** (Gibbs & Candès, 2021) in operational deployments.
3. **Interoperability with AgriStack & Krishi-DSS:** Because PCO requires zero on-farm IoT hardware, it can be deployed directly as a lightweight microservice atop Government of India's AgriStack Farmer Registry and Krishi-DSS geospatial feeds.

---

## 7. Conclusion

By unifying multi-decadal Indian crop statistics, satellite agro-climatology, root-zone soil wetness, and CGWB groundwater telemetry under strict spatio-temporal validation, this study exposes the fragility of conventional accuracy-driven crop classifiers and establishes **Predict–Conformalize–Optimize (PCO)** as a rigorous, open-source blueprint for climate-smart crop planning. PCO delivers state-of-the-art out-of-sample yield accuracy (`Food-R² = 0.9423`), calibrated uncertainty bounds (`93.84%` national coverage), and dramatic groundwater (`−51.4%` to `−71.1%`) and nitrogen (`−40.9%` to `−46.0%`) savings—directly advancing **SDG 2** and **SDG 13** across India's vulnerable agro-ecosystems.

---

## References

1. Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). *Crop evapotranspiration: Guidelines for computing crop water requirements* (FAO Irrigation and Drainage Paper 56). FAO, Rome.
2. Dangar, S., & Mishra, V. (2024). Groundwater sustainability in India through nonrice-dominated cropping pattern. *PNAS Nexus*, 3(12).
3. De Clercq, D., & Mahdi, A. (2024). Feasibility of machine learning-based rice yield prediction in India at the district level using climate reanalysis data. *Agricultural Systems* / *arXiv:2405.12478*.
4. Dey, B., Ferdous, J., & Ahmed, R. (2024). Machine learning based recommendation of agricultural and horticultural crop farming in India under the regime of NPK, soil pH and three climatic variables. *Heliyon*, 10(3), e25112.
5. Dixit, P., & Tyagi, S. L. (2026). Weighted FGP for Groundwater-Conserving Crop Planning: A Baghpat Case Study. *International Journal of Advances in Signal and Image Sciences*.
6. Musanase, C., Vodacek, A., Hanyurwimfura, D., Uwitonze, A., & Kabandana, I. (2023). Data-Driven Analysis and Machine Learning-Based Crop and Fertilizer Recommendation System for Revolutionizing Farming Practices. *Agriculture* (MDPI), 13(11), 2141.
7. Rani, S., et al. (2023). Machine learning-based optimal crop selection system in smart agriculture. *Scientific Reports*, 13, 15997.
8. Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.
9. Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized Quantile Regression. *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 3543–3553.
10. Senapaty, M. K., Ray, A., & Padhy, N. (2024). A Decision Support System for Crop Recommendation Using Machine Learning Classification Algorithms. *Agriculture* (MDPI), 14(8), 1256.
