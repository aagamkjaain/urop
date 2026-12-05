# Predict–Conformalize–Optimize (PCO): A Groundwater-Aware Machine Learning Framework with Spatio-Temporal Audit for Climate-Smart Crop Planning in India

**Authors:** Tanvi Nema, Aagam Jain, and D. Kavitha — *SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India*  
**Author Notes & Declarations:** Tanvi Nema (Dept. of CSE – AI & ML, Reg. No. RA2411026010859); Aagam Jain (Dept. of CSE, Reg. No. RA2411003010868); D. Kavitha (Assistant Professor, Dept. of Computational Intelligence); UROP Project ID: `UR2627CI016`. Competing interests: The authors declare no competing interests.  
**Target Venues:** *Computers and Electronics in Agriculture* (Elsevier) / *Agricultural Systems* (Elsevier) / *Heliyon* / *Scientific Reports*

---

## Abstract

Machine learning (ML) crop-recommendation studies often report >97% accuracy on small static datasets using random splits while omitting groundwater limits and uncertainty. We build **`AgriPlan-India`**, an open panel fusing official production and input records, NASA POWER agro-climatology and root-zone wetness, FAO-56 evapotranspiration ($ET_0$) water balances, Soil Health Card baselines, and CGWB extraction stages across 19 states ($N=7,280$, 1997–2020) and 30 Tamil Nadu districts (six agro-climatic zones, $N=5,806$, 1997–2013) spanning 15 crops. We propose **Predict–Conformalize–Optimize (PCO)**, uniting a climate-regime weighted ensemble (`CatBoost`, `HistGBR`, `ExtraTrees`, `RF` stacked via Ridge), Split Conformalized Quantile Regression (CQR), and a CGWB-gated multi-objective utility rule. In a 22-crop classification audit, 99.55% Kaggle random-split accuracy falls to 71.59% under weather noise; in yield regression, biophysical Leave-State-Out Food-$R^2$ collapses from $0.84$ (random split) to $0.07$. On unseen years, PCO attains national Food-RMSE=$0.371\text{ t/ha}$ (Food-$R^2=0.9474$, $n=726$), lowering error vs. `MLP` and `RuleTree` (Holm-adjusted cluster Diebold–Mariano tests) with comparable RMSE to the 3-year mean and single GBDTs. In Tamil Nadu (Food-RMSE=$1.112\text{ t/ha}$, $n=1,183$), PCO outperforms all ML baselines but trails a per-district-crop linear trend ($0.956\text{ t/ha}$). Split CQR achieves 93.84% national coverage and 76.90% under Tamil Nadu's 2012 drought shift (+24.5 pp over uncalibrated quantiles). Nested ablation shows yield priors drive baseline $R^2$, whereas CGWB water, irrigation, and fertilizer cut non-prior drought RMSE by 42.2%. In oracle-timing replay, PCO cuts stressed modeled blue-water depth ($W_{\text{blue}}$) by −66.9% in Tamil Nadu at −23.8% return (all-TN: 20.4% lose >INR 50,000/ha), while national savings (−47.0% overall, −20.5% stressed) concentrate in sugarcane and Punjab/Haryana.

---

## 1. Introduction & Related Work

Indian agriculture supports over 140 million farming households—more than 85% cultivating holdings below two hectares—amid intensifying monsoon volatility and severe groundwater depletion [1]. Translating ML crop advisories into field deployment faces three methodological gaps:

1. **Static Split Leakage & Missing Uncertainty:** Tabular crop-recommendation classifiers [2]–[4] evaluate NPK-and-climate datasets via random splits that leak spatial and temporal autocorrelation [5]. Rani et al. [6] advance beyond static weather inputs by coupling LSTM weather forecasts with random-forest crop selection, yet still omit multi-state spatial block holdouts, calibrated yield intervals, and aquifer extraction limits.
2. **Single-Crop Yield Forecasting:** De Clercq and Mahdi [7] rigorously validate district-level temporal generalization across 247 Indian districts ($R^2 \approx 0.82$) using reanalysis and MODIS data, but forecast only Kharif rice rather than multi-crop portfolio trade-offs.
3. **Deterministic Optimization Without Learned Yield Risk:** Crop-reallocation studies such as Davis et al. [8] demonstrate substantial national irrigation savings from replacing rice with coarse cereals and millets, yet optimize over historical average yields and footprints without learned agro-climatic yield ensembles or conformal downside protection.

### Contributions
1. **`AgriPlan-India` Dual-Scale Panel:** Open fusion of MoA&FW APY records [9], NASA POWER agro-climatology and root-zone wetness [10], FAO-56 water balances [11], CGWB groundwater extraction stages [12], and Soil Health Card baselines [13] across 19 states ($N=7,280$) and 30 Tamil Nadu districts ($N=5,806$).
2. **Cluster-Robust Econometric & GBDT Benchmarking:** Evaluates PCO against 10 baselines—including per-location-crop linear trends, two-way panel fixed effects, and `CatBoost` [14]—using Location×Year cluster-block bootstrap CIs and Holm–Bonferroni adjusted cluster Diebold–Mariano (DM) tests [17], explicitly reporting negative findings where linear trends prevail.
3. **Nested Two-Track Ablation, Split CQR & Stratified Policy Replay:** Separates lagged yield priors from biophysical/water features, audits Split CQR [15] coverage under drought shift [16], and quantifies oracle-timing water–income trade-offs with location-clustered paired CIs and heavy-tail farmer loss distributions.

---

## 2. Data Unification & PCO Methodology

### 2.1 Data Sources, Agro-Zones & FAO-56 Water Balance
**Fig. 1** (`fig0_pco_architecture.png`) summarizes the four-stage PCO pipeline across 15 crops spanning Cereals (*Rice, Wheat, Maize*), Millets (*Bajra, Jowar, Ragi*), Pulses (*Moong, Urad, Arhar/Tur, Gram*), Oilseeds (*Groundnut, Sesamum, Rapeseed & Mustard*), and Cash Crops (*Cotton, Sugarcane*). Official seasonal yield ($Y = \text{Production}/\text{Area}$, t/ha) and state fertilizer/pesticide intensities (`kg/ha`) come from Directorate of Economics and Statistics Area, Production and Yield (APY) records [9]. Monthly agro-climatology ($T_{\text{mean}}, T_{\max}, T_{\min}$, precipitation, relative humidity, surface shortwave radiation $R_s$, and root-zone soil wetness $\theta_{\text{root}} = \texttt{GWETROOT} \in [0,1]$) is extracted from NASA POWER [10] across 15,876 location–month records to compute FAO-56 water balances [11]. Hydrogeological stress is indexed by the Central Ground Water Board (CGWB) Stage of Groundwater Extraction ($\text{SGE}\%$, annual groundwater draft $\div$ net extractable recharge $\times 100$; $\ge 90\%$ Critical, $\ge 100\%$ Over-Exploited) and regional gross irrigated area share ($\text{irrig} \in [0,100]\%$) [12]. Soil pH, organic carbon, and NPK fertility indices come from the Soil Health Card (SHC) scheme and the Indian Council of Agricultural Research–National Bureau of Soil Survey and Land Use Planning (ICAR–NBSS&LUP) [13], paired with Commission for Agricultural Costs and Prices (CACP) 2023–24 Minimum Support Price ($\text{MSP}_c$, `INR/t`), cultivation cost ($\text{Cost}_c$, `INR/ha`), and fixed per-crop ICAR nitrogen norms ($\text{N}_c \in [20, 220]\text{ kg N/ha}$). Tamil Nadu's 30 plains and delta districts span **six of the state's seven National Agricultural Research Project (NARP) agro-climatic zones** (*Cauvery Delta, North Eastern, North Western, Western, Southern, High Rainfall*); the seventh zone (*Hilly and High Altitude*, e.g., The Nilgiris) is dominated by perennial plantation and horticultural crops (tea, coffee, spices, potato) and lacks valid 15-crop field-crop panels.

From monthly NASA POWER series, we compute Tetens vapor pressure deficit (VPD) and a radiation-calibrated Hargreaves–Makkink reference evapotranspiration approximation ($ET_{0,\text{day}}$, `mm/day`, using 2-m mean air temperature $T_{\text{mean}}$ with the $+17.78^\circ\text{C}$ Hargreaves Fahrenheit-origin offset and observed shortwave $R_s$ divided by latent heat $2.45\text{ MJ kg}^{-1}$, summed over season months $\mathcal{M}_s$ with $d_m$ days) [11]:

$$ET_{0,\text{day}} = \max\!\left(1.2,\; 0.0135\,(T_{\text{mean}} + 17.78)\,\frac{R_s}{2.45}\sqrt{\frac{\max(1, T_{\max}-T_{\min})}{12}}\right), \quad ET_{0,\text{season}} = \sum_{m \in \mathcal{M}_s} d_m ET_{0,\text{day},m}$$

Seasonal crop evapotranspiration depth $ET_c$ (`mm`) and **modeled** supplemental blue-water irrigation depth $W_{\text{blue},c}$ (`mm`; over $1\text{ ha} = 10,000\text{ m}^2$, **$1\text{ mm}$ of depth equals $10\text{ m}^3/\text{ha}$**) are:

$$ET_c = K_c\, ET_{0,\text{season}}\, \gamma_c + \Delta_{\text{perc},c}, \quad \gamma_c = \operatorname{clip}(L_c/135,\, 0.55, 2.20)$$

$$W_{\text{green},c} = \min\!\big(ET_c,\, P_{\text{eff}}(P) + 60\,\theta_{\text{sow}}\big), \quad W_{\text{blue},c} = \max(0,\, ET_c - W_{\text{green},c})$$

where $K_c \in [0.65, 1.25]$ is the FAO-56 seasonal crop coefficient, $L_c \in [70, 330]$ is typical crop growth duration (days), $\gamma_c$ is the crop-duration scaling factor, $\Delta_{\text{perc},c}$ is puddling/percolation depth (`220 mm` rice, `180 mm` sugarcane, `0` others), $\theta_{\text{sow}}$ is sowing-month root-zone wetness, and USDA-SCS effective rainfall depth is $P_{\text{eff}}(P) = P(1250 - 0.8P)/1250$ for $P < 250\text{ mm}$ and $125 + 0.55P$ for $P \ge 250\text{ mm}$. $W_{\text{blue},c}$ is a biophysical FAO-56 estimate rather than metered pumpage. Rolling 5-year climate means and 3-year yield priors (`hist3y_crop_yield`) are strictly lagged ($t-k$ to $t-1$), and location–season rainfall mean/std for $\text{SPI}_s = \operatorname{clip}((P - \hat{\mu}_{\text{tr}})/\hat{\sigma}_{\text{tr}}, -3.5, 3.5)$ and warming anomaly ($\Delta T = T_{\text{mean}} - \hat{\mu}_{T,\text{tr}}$) are fitted strictly on training years ($\le 2015$ India; $\le 2008$ TN).

### 2.2 Stage 1 (Predict), Econometric Baselines & Stage 2 (Split CQR)
Each training record $i \in \mathcal{D}_{\text{tr}}$ on log-yield $z_i = \log(1 + Y_i)$ is assigned to one of four climate regimes—*Compound Hot–Dry* ($\text{SPI}_s \le -0.75 \land \Delta T \ge 0.45^\circ\text{C}$), *Drought* ($\text{SPI}_s \le -0.75$), *Heat Anomaly* ($\Delta T \ge 0.45^\circ\text{C}$), or *Normal*—with empirical frequency $\pi_r$ and normalized inverse-frequency weight:

$$w_i = \operatorname{clip}\!\left(\frac{\tilde{w}_{r(i)}}{\frac{1}{|\mathcal{D}_{\text{tr}}|}\sum_{j \in \mathcal{D}_{\text{tr}}} \tilde{w}_{r(j)}},\, 0.75,\, 2.40\right), \quad \tilde{w}_r = \left(\frac{0.25}{\max(0.04, \pi_r)}\right)^{0.45}$$

PCO trains `CatBoost` [14], `HistGBR`, `ExtraTrees`, and `RandomForest`, stacked via a non-negative Ridge meta-learner ($\alpha=1.0$) on calibration window $\mathcal{D}_{\text{cal}}$ (`2016–2017` India, $n_{\text{cal}}=734$; `2009–2010` TN, $n_{\text{cal}}=642$) before refitting point base learners on $\mathcal{D}_{\text{tr}}\cup\mathcal{D}_{\text{cal}}$. Alongside standard ML models, we fit two econometric baselines on $\mathcal{D}_{\text{tr}}\cup\mathcal{D}_{\text{cal}}$: (i) **Per-Loc×Crop Linear Trend**, $z_{i,c,t} = \alpha_{i,c} + \beta_{i,c}(t - \bar{t}_{\text{tr}})$ with empirical-Bayes slope shrinkage $n_{i,c}/(n_{i,c}+6)$ toward the crop-level slope (clipped to $\pm 0.08\text{/yr}$), and (ii) **Panel Fixed Effects + Climate**, $z_{i,c,s,t} = \mu_{i,c} + \delta_s + \theta t + \boldsymbol{\beta}^\top \mathbf{x}^{\text{env}}_{i,c,s,t}$ with location×crop fixed effects $\mu_{i,c}$, season fixed effects $\delta_s$, and linear time-trend slope $\theta$, estimated via $\ell_2$-penalized Ridge ($\alpha=2.0$, excluding lagged yield priors).

Split CQR [15] fits quantile boosters $\hat{q}_{0.05}, \hat{q}_{0.95}$ strictly on $\mathcal{D}_{\text{tr}}$, computes calibration non-conformity scores $E_i = \max(\hat{q}_{0.05}(x_i) - z_i,\, z_i - \hat{q}_{0.95}(x_i))$ on $\mathcal{D}_{\text{cal}}$, and sets $\hat{Q}_{0.90} = \operatorname{Quantile}_{\lceil (n_{\text{cal}}+1)(0.90)\rceil / n_{\text{cal}}}(\{E_i\}_{i=1}^{n_{\text{cal}}})$:

$$[\hat{y}^{\text{low}}(x),\, \hat{y}^{\text{high}}(x)] = \Big[\max\!\big(0,\, e^{\hat{q}_{0.05}(x) - \hat{Q}_{0.90}} - 1\big),\; e^{\hat{q}_{0.95}(x) + \hat{Q}_{0.90}} - 1\Big]$$

Under exchangeability this guarantees $\ge 90\%$ marginal coverage, whereas severe temporal regime shift can reduce coverage [16]. Accuracy is evaluated via pooled food-crop RMSE (excluding sugarcane), within-crop normalized RMSE ($\text{NRMSE}_{\text{wc}} = \frac{1}{|C|}\sum_{c: n_c \ge 5} 100\cdot\text{RMSE}_c/\bar{Y}_c$), drought-slice RMSE ($\text{SPI}_s \le -0.75$ food crops, $n_{\text{drought}}=111$), and cluster-robust DM tests [17] with Holm–Bonferroni correction across 10 baselines (cluster-block bootstrap draws: `700` for Table I level RMSEs, `1,000` for paired $\Delta\text{RMSE}$, `600` for Table II ablations, and `2,000` whole-location draws for Table III policy replay).

### 2.3 Stage 3 (Optimize) & Observational Policy Replay
A *decision context* is a unique `(Location, Year, Season)` tuple with $\ge 4$ co-cultivated candidate crops $\mathcal{C}$ having observed harvest yields (`n = 87` across 19 states; `n = 167` across 30 TN districts). Candidate objectives are $O_{1,c} = \hat{y}^{\text{low}}_c \cdot \text{MSP}_c - \text{Cost}_c$, $O_{2,c} = -W_{\text{blue},c}$, and $O_{3,c} = \tau_{\text{drought},c} - 0.25\,(\hat{y}^{\text{high}}_c - \hat{y}^{\text{low}}_c)/\max(0.1, \hat{y}_c)$, where $\tau_{\text{drought},c} \in [0.15, 0.90]$ is the per-crop agronomic drought-tolerance score ($0.15$ sugarcane, $0.20$ rice up to $0.88$ ragi, $0.90$ bajra). Let $\tilde{O}_{k,c} \in [0,1]$ denote within-context min–max normalization and $\mathcal{P} \subseteq \mathcal{C}$ denote the non-dominated 3-objective Pareto front over $(\tilde{O}_{1,c}, \tilde{O}_{2,c}, \tilde{O}_{3,c})$. *Greedy Point ML* picks $\arg\max_c (\hat{y}_c\text{MSP}_c - \text{Cost}_c)$; *Conformal Floor* picks $\arg\max_c O_{1,c}$ ($\lambda_w = 0$). *PCO* maximizes:

$$U_c = \max(0, 1 - 1.15\lambda_w)\tilde{O}_{1,c} + \lambda_w \tilde{O}_{2,c} + 0.15\lambda_w \tilde{O}_{3,c} - P_{\text{gate},c} - P_{\text{dom},c}$$

with adaptive water weight $\lambda_w = 0.16 + 0.24\,s$, stress score $s = \operatorname{clip}(\operatorname{clip}((\text{SGE}-60)/60,0,1) + 0.35\,\mathbb{I}[\text{SPI}_s\le-0.6] + 0.25\,\mathbb{I}[\text{irrig}<45\%], 0, 1)$, Pareto-dominance penalty $P_{\text{dom},c} = 0.15\min(1,\lambda_w/0.35)\,\mathbb{I}[c \notin \mathcal{P}]$, and **CGWB gate** $P_{\text{gate},c} = 0.45\min(1,\lambda_w/0.35)\,\mathbb{I}[W_{\text{blue},c}>700\text{ mm}]$ active whenever $\lambda_w > 0.05$ and ($\text{SGE}\ge 90\%$ or ($\text{irrig}<40\%$ and $\text{SPI}_s<-0.5$)). Contexts are **stressed** if $\text{SGE}\ge 85\%$ or $\text{SPI}_s\le -0.6$. Constants are hand-set heuristics fixed prior to replay (not tuned on replay contexts, though not validated on a separate hold-out), and replay features use realized in-season test-year values (*oracle/hindsight* demonstration).

---

## 3. Experimental Results

### 3.1 Perturbation Fragility & Spatial Generalization Audit (Fig. 2)
- **Static Kaggle (`n = 2,200`, Fig. 2a):** Random 80/20 splitting achieves `99.55%` accuracy, dropping to **`71.59%` (−27.96 pp)** under $\pm 0.35\sigma$ weather/sensor noise—demonstrating boundary fragility to measurement perturbation rather than data leakage.
- **`AgriPlan-India` Biophysical + Water Only (Fig. 2b):** Evaluated without historical priors, random 80/20 yields `Food-R² = 0.8397` and strict temporal `2018–2020` yields `0.8666` (cleaner recent reporting than early-2000s records), whereas 5-fold **Leave-State-Out CV** collapses to **`0.0678`**, proving environmental-only models do not extrapolate zero-shot across unseen states.

### 3.2 Strengthened Baselines & Holm-Adjusted Cluster-DM Tests (Table I, Fig. 3)

**TABLE I**  
*Strengthened Baselines, Cluster-Block 95% CIs, and Holm-Adjusted Cluster-DM Tests ($n_{\text{India}}=726$, 39 Clusters; $n_{\text{TN}}=1,183$, 90 Clusters)*

| Model Architecture | India `Food-R²` | India RMSE `[Cluster CI]` | India $\Delta\text{RMSE}$ `[Cluster CI]` (Holm $p$) | TN `Log-R²` | TN `Food-R²` | TN RMSE `[Cluster CI]` | TN Holm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive 3-Yr Historical Mean** | 0.9348 | 0.413 `[0.337, 0.495]` | `[-0.112, +0.011]` ($p=0.467^\ddagger$) | 0.9235 | 0.5593 | 1.160 `[1.070, 1.245]` | `0.001` |
| **Per-Loc×Crop Linear Trend** | 0.6455 | 0.963 `[0.544, 1.379]` | `[-1.021, -0.184]` ($p=0.325$) | 0.9282 | **0.7003** | **0.956 `[0.913, 1.001]`** | `0.001*` |
| **Panel Fixed Effects + Climate** | 0.6459 | 0.963 `[0.609, 1.347]` | `[-0.966, -0.240]` ($p=0.293$) | 0.8591 | 0.2330 | 1.530 `[1.446, 1.613]` | `<0.001` |
| **Linear Ridge Baseline** | 0.5456 | 1.091 `[0.744, 1.471]` | `[-1.087, -0.370]` ($p=0.151$) | 0.8964 | 0.3370 | 1.422 `[1.340, 1.500]` | `<0.001` |
| **Interpretable RuleTree ($d=4$)** | 0.8812 | 0.557 `[0.450, 0.672]` | `[-0.285, -0.104]` (**$p=0.027$**) | 0.9096 | 0.4816 | 1.258 `[1.159, 1.348]` | `<0.001` |
| **Neural Network (`MLP`)** | 0.8779 | 0.565 `[0.487, 0.649]` | `[-0.261, -0.129]` (**$p<0.001$**) | 0.8294 | 0.1664 | 1.595 `[1.505, 1.678]` | `<0.001` |
| **Random Forest (`n=250`)** | 0.9248 | 0.444 `[0.347, 0.555]` | `[-0.172, -0.013]` ($p=0.467^\ddagger$) | 0.9101 | 0.4808 | 1.259 `[1.159, 1.349]` | `<0.001` |
| **Extra Trees (`n=250`)** | 0.9299 | 0.428 `[0.347, 0.523]` | `[-0.133, -0.003]` ($p=0.467^\ddagger$) | 0.9039 | 0.4140 | 1.337 `[1.237, 1.429]` | `<0.001` |
| **HistGradientBoosting (`n=350`)** | 0.9098 | 0.486 `[0.378, 0.602]` | `[-0.216, -0.033]` ($p=0.311$) | 0.9091 | 0.4936 | 1.243 `[1.143, 1.341]` | `<0.001` |
| **CatBoost (`n=450`)** | 0.9364 | 0.408 `[0.343, 0.464]` | `[-0.067, -0.012]` ($p=0.175$) | 0.9064 | 0.4386 | 1.309 `[1.214, 1.398]` | `<0.001` |
| **Proposed PCO Ensemble** | **0.9474** | **0.371 `[0.316, 0.420]`** | **Reference** | **0.9344** | 0.5947 | 1.112 `[1.022, 1.193]` | **Ref.** |

*\*Negative result wrt PCO: in Tamil Nadu (2011–2013), `Per-Loc×Crop Linear Trend` outperforms PCO on food-crop RMSE ($\Delta\text{RMSE} = [+0.075, +0.242]$, Holm $p=0.001$). ‡Unadjusted cluster-DM $p$-values are `0.156` (`RF`, rank 8/10), `0.167` (`Extra Trees`, rank 9/10), and `0.225` (`3-Yr Mean`, rank 10/10); Holm–Bonferroni step-down monotonicity $\tilde{p}_{(k)}=\max_{j\le k}(10-j+1)p_{(j)}$ ties ranks 8–10 at $3\times 0.1555 = 0.467$.*

Nationally (**Fig. 3a–b**), PCO significantly beats only `MLP` (`Holm p < 0.001`) and `RuleTree` (`Holm p = 0.027`), matching the `3-Yr Mean` and single GBDTs (`Holm p = 0.175–0.467`). `Per-Loc×Crop Linear Trend` and `Panel Fixed Effects` both round to `0.963 t/ha` nationally (`0.9633` vs. `0.9627`) because location×crop intercepts plus a linear trend dominate linear environmental slopes at state scale. In Tamil Nadu, PCO beats the `3-Yr Mean` (`p=0.001`) and all ML baselines (`p<0.001`), whereas `Per-Loc×Crop Linear Trend` (`0.956 t/ha`) beats PCO (`p=0.001`).

### 3.3 Nested Two-Track Feature Ablation (Table II, Fig. 4)

**TABLE II**  
*Nested Two-Track Feature Ablation ($n_{\text{food}}=726$, $n_{\text{drought}}=111$, 600-Draw Cluster-Block 95% CIs)*

| Track & Arm | Features | `Food-R²` ($\Delta$ vs `A1`) | Food RMSE `[Cluster CI]` | $\text{NRMSE}_{\text{wc}}$ (%)§ | Drought RMSE `[Cluster CI]` ($\Delta$ vs `A1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A1:** Static Soil Only *(No Prior)* | 8 | 0.6204 (`+0.0 pp`) | 0.997 `[0.492, 1.511]` | 34.84% | 0.526 `[0.273, 0.742]` (`0.0%`) |
| **A2:** Soil + Current Weather & Wetness *(No Prior)* | 21 | 0.8252 (`+20.5 pp`) | 0.676 `[0.477, 0.928]` | 30.01% | 0.528 `[0.296, 0.737]` (`+0.4%`) |
| **A3:** Soil + Weather + Climate Trends/SPI *(No Prior)* | 25 | 0.7032 (`+8.3 pp`) | 0.881 `[0.497, 1.286]` | 32.99% | 0.552 `[0.279, 0.773]` (`+4.9%`) |
| **A4:** **All Biophysical + CGWB Water/Fert *(No Prior)*** | 30 | **0.8498 (`+22.9 pp`)** | **0.627 `[0.415, 0.900]`** | **28.21%** | **0.319 `[0.233, 0.398]` (`−39.4%`)** |
| **B1:** Historical 3-Yr Yield Prior Only | 4 | 0.9312 (`+31.1 pp`) | 0.424 `[0.343, 0.513]` | 23.02% | 0.326 `[0.255, 0.395]` (`−38.0%`) |
| **B2:** Historical Prior + Weather/Climate | 21 | 0.9429 (`+32.2 pp`) | 0.387 `[0.329, 0.437]` | 21.67% | 0.284 `[0.223, 0.365]` (`−46.0%`) |
| **B3:** **Full PCO (Prior + All Soil, Climate & Water)** | 31 | **0.9474 (`+32.7 pp`)** | **0.371 `[0.319, 0.421]`** | **21.22%** | **0.277 `[0.209, 0.356]` (`−47.3%`)** |

*§$\text{NRMSE}_{\text{wc}}$ is the unweighted mean across all crops ($n_c \ge 5$) of $100\cdot\text{RMSE}_c/\bar{Y}_c$, which scales differently from pooled raw `t/ha` food-crop RMSE.*

`B1` (`0.424 t/ha`) drives baseline point accuracy while trailing the raw `3-Yr Mean` (`0.413 t/ha`); `A3` underperforms `A2` (**Fig. 4a**) because unbuffered SPI/climate anomalies without irrigation share (`irrig`) induce noisy splits; and adding CGWB groundwater, `irrig`, and fertilizer (`A3` $\rightarrow$ `A4`, **Fig. 4b**) raises `Food-R²` by **+14.7 pp** and cuts drought RMSE by **42.2%** (`0.552 -> 0.319 t/ha`, `−39.4%` vs `A1`), while `B2` $\rightarrow$ `B3` cuts drought RMSE by **2.5%**.

### 3.4 Split Conformal CQR Under Regime Shift (Fig. 5)
In **Fig. 5a–b**, Split CQR achieves **93.84%** national coverage ($n_{\text{test}}=763$, $n_{\text{cal}}=734$, width `1.432 t/ha`; slight over-coverage vs. `84.93%` uncalibrated) and rescues Tamil Nadu coverage by `+24.5 pp` from `52.40%` to **76.90%** ($n_{\text{test}}=1,273$, $n_{\text{cal}}=642$, width `2.131 t/ha`), remaining `13.1 pp` below 90% under the non-exchangeable `2012` drought shift [16].

### 3.5 Policy Replay, Regional Zone Transfer & Heavy-Tail Losses (Tables III–IV, Figs. 6–7)

**TABLE III**  
*Stratified Observational Policy Replay with Location-Clustered Paired-Difference 95% CIs (2,000 Bootstrap Draws)*

| Panel / Stratum (Policy Comparison) | $n$ (Locs) | $W_{\text{blue}}$ (mm)‖ | $\Delta W_{\text{blue}}$ Saved (mm) `[95% CI]` | Rel. $W_{\text{blue}}$ `[95% CI]` | $\Delta$Return INR/ha `[95% CI]` | Rel. Return `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| India: Conformal Floor vs. Greedy ($\lambda_w=0$) | 87 (19) | 378.7 → 225.6 | 153.1 (`170.3 m³/kINR`) | −40.4% | −8,991 (`96.9k→87.9k`) | −9.3% |
| **India overall (Greedy → PCO)** | **87 (19)** | **378.7 → 200.9** | **177.8 `[40.2, 385.2]`** | **−47.0% `[−66.1, −15.9]`** | **−13,298 `[−23,988, −5,275]`** | **−13.7% `[−23.5, −5.8]`** |
| India stressed (SGE≥85 or SPI≤−0.6) | 26 (12) | 356.1 → 283.1 | 73.0 `[17.8, 127.7]` | −20.5% `[−37.5, −5.4]` | −15,383 `[−31,586, −986]` | −16.1% `[−26.1, −1.4]` |
| ↳ Rainfall-only stressed (SGE<85) | 20 (10) | 337.7 → 302.9 | 34.8 `[0.0, 72.1]` | −10.3% `[−21.7, 0.0]` | −3,465 `[−11,517, +2,542]` | −4.7% `[−14.3, +4.5]` |
| ↳ Aquifer-stressed (SGE≥85: PB, HR)† | 6 (2) | 417.6 → 217.0 | 200.6 (descriptive) | −48.0% | −55,113 (descriptive) | −33.0% |
| India non-stressed | 61 (17) | 388.3 → 165.8 | 222.5 `[18.2, 520.9]` | −57.3% `[−74.1, −10.2]` | −12,409 `[−25,584, −3,073]` | −12.7% `[−25.7, −3.1]` |
| ↳ Excl. 6 sugarcane-greedy contexts | 55 (16) | 172.8 → 159.1 | 13.7 `[0.6, 33.4]` | −7.9% `[−16.6, −0.4]` | −4,816 `[−10,089, −993]` | −5.2% `[−11.6, −1.1]` |
| ↳ 6 sugarcane-greedy contexts only | 6 (3) | 2,364.0 → 227.3 | 2,136.7 `[1,392.6, 3,577.8]` | −90.4% `[−100.0, −86.1]` | −82,010 `[−153,776, −5,154]` | −56.9% `[−66.8, −8.5]` |
| TN: Conformal Floor vs. Greedy ($\lambda_w=0$) | 167 (30) | 1,131.2 → 989.2 | 142.0 (`299.5 m³/kINR`) | −12.5% | −4,740 (`151.5k→146.8k`) | −3.1% |
| **TN overall (Greedy → PCO)** | **167 (30)** | **1,131.2 → 487.4** | **643.8 `[485.3, 803.4]`** | **−56.9% `[−68.7, −44.3]`** | **−28,007 `[−37,929, −18,132]`** | **−18.5% `[−25.2, −12.1]`** |
| TN stressed (SGE≥85 or SPI≤−0.6) | 130 (30) | 1,204.7 → 398.5 | 806.2 `[644.6, 946.2]` | −66.9% `[−77.7, −54.4]` | −35,069 `[−45,504, −23,998]` | −23.8% `[−30.6, −16.8]` |
| ↳ Aquifer-stressed (SGE≥85) | 90 (15) | 1,213.9 → 328.7 | 885.2 `[708.2, 1,033.2]` | −72.9% `[−83.0, −59.8]` | −38,560 `[−50,255, −26,441]` | −25.0% `[−31.8, −17.5]` |
| ↳ Rainfall-only stressed (SGE<85) | 40 (15) | 1,184.1 → 555.4 | 628.7 `[288.7, 921.2]` | −53.1% `[−80.2, −27.5]` | −27,216 `[−48,944, −4,103]` | −20.7% `[−37.0, −3.2]` |
| TN non-stressed | 37 (12) | 872.8 → 800.0 | 72.8 `[11.9, 157.9]` | −8.3% `[−16.4, −1.6]` | −3,192 `[−11,889, +6,014]` | −1.9% `[−7.5, +3.6]` |
| ↳ Excl. 6 sugarcane-greedy contexts | 31 (12) | 166.7 → 79.8 | 86.9 `[14.2, 190.4]` | −52.1% `[−64.0, −22.4]` | −3,809 `[−14,140, +6,914]` | −2.5% `[−9.9, +4.3]` |
| ↳ 6 sugarcane-greedy contexts only | 6 (6) | 4,521.2 → 4,521.2 | 0.0 `[0.0, 0.0]` | 0.0% `[0.0, 0.0]` | 0 `[0, 0]` | 0.0% `[0.0, 0.0]` |

*‖$W_{\text{blue}}$ is seasonal irrigation depth in `mm`; over $1\text{ ha}$ ($10,000\text{ m}^2$), $1\text{ mm} = 10\text{ m}^3/\text{ha}$ (so $177.8\text{ mm} = 1,778\text{ m}^3/\text{ha} \div 13.298\text{ kINR/ha} = 133.7\text{ m}^3/\text{kINR}$, and $643.8\text{ mm} = 6,438\text{ m}^3/\text{ha} \div 28.007\text{ kINR/ha} = 229.9\text{ m}^3/\text{kINR}$). †With only $k=2$ clustering states (Punjab, Haryana), the cluster-bootstrap interval is degenerate and omitted.*

**TABLE IV**  
*Per-Context Return Change, Outcome Sub-Splits, and Heavy-Tail Loss Distribution ($\text{PCO} - \text{Greedy}$, INR/ha)*

| Panel / Subset | Unchanged | Gain (Win–Win / Other) | Loss (Trade-Off / Miss) | Loss > 50k | Loss > 80k | Mean Loss (If Loss)¶ | $p_{90}$ Loss | $p_{95}$ Loss | Worst Case |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All-India (all $n=87$) | 74.7% | 4.6% (3.4% / 1.1%) | 20.7% (18.4% / 2.3%) | 9.2% | 8.0% | 69,143 | 43,693 | 111,220 | 187,905 |
| Tamil Nadu (all $n=167$) | 48.5% | 18.0% (18.0% / 0.0%) | 33.5% (31.7% / 1.8%) | 20.4% | 15.0% | 103,892 | 152,673 | 208,751 | 282,625 |
| Tamil Nadu (switched, $n=86$) | 0.0% | 34.9% (34.9% / 0.0%) | 65.1% (61.6% / 3.5%) | 39.5% | 29.1% | 103,892 | 208,433 | 231,678 | 282,625 |

*¶Share and percentile columns ($p_{90}$, $p_{95}$, with $\text{loss}_i = \max(0, \text{Greedy}_i - \text{PCO}_i)$) are unconditional across all $n$ contexts in the row, whereas Mean Loss (If Loss) averages strictly over losing contexts ($n_{\text{loss}}=18$ in India, $56$ in TN), explaining why India's conditional mean loss (`INR 69,143/ha`) exceeds its unconditional $p_{90}$ loss (`INR 43,693/ha`).*

Sweeping $\lambda_w \in [0, 0.85]$ (**Fig. 6a**) traces the water–income frontier: overall modeled $W_{\text{blue}}$ falls −47.0% (`177.8 mm = 1,778 m³/ha` saved; `133.7 m³/kINR` foregone) nationally and −56.9% (`643.8 mm = 6,438 m³/ha` saved; `229.9 m³/kINR` foregone) in Tamil Nadu. **Fig. 6b** highlights the scale contrast: nationally, PCO saves *less* water in stressed (−20.5%) than non-stressed (−57.3%) contexts because 20/26 stressed contexts are rainfall-only (−10.3%) vs. 6 Punjab/Haryana aquifer-stressed contexts (−48.0% at −33.0% return), and 6 sugarcane-greedy contexts drive the non-stressed drop (−90.4%, vs. −7.9% without them). In Tamil Nadu—where biophysical PCO transfers zero-shot across all six NARP zones with Leave-Zone-Out `Log-R²` from `0.920` (High Rainfall) to `0.965` (North Western, **Fig. 7a**)—stress targeting cuts $W_{\text{blue}}$ by −66.9% (`806.2 mm` saved; −72.9% aquifer-stressed) vs. −8.3% in non-stressed contexts (though six non-stressed TN sugarcane-greedy contexts with mean modeled $W_{\text{blue}} = 4,521.2\text{ mm}$, Table III, never trigger the gate). Across contexts (**Fig. 7b**, Table IV), All-India ($n=87$) comprises `74.7%` (`65/87`) unchanged, `4.6%` (`4/87`) gain (`3.4%` win–win + `1.1%` higher return without water saved), and `20.7%` (`18/87`) loss (`18.4%` trade-off + `2.3%` forecast miss), summing to `100.0%`; Tamil Nadu ($n=167$) comprises `48.5%` unchanged, `18.0%` win–win gain, and `33.5%` loss (`31.7%` trade-off + `1.8%` forecast miss), with `20.4%` of all TN contexts losing `>INR 50,000/ha` (worst case `INR 282,625/ha`). Millet/pulse/oilseed shares (`83.8–85.1%`) and lower fixed ICAR nitrogen norms (`39.2–47.8 kg N/ha`) arise by construction from penalizing $W_{\text{blue}}$.

---

## 4. Conclusion & Reproducibility

Under strict temporal and spatial audits, **PCO** matches strong GBDTs and the 3-year mean nationally while beating `MLP` and `RuleTree`, and beats all learned ML baselines in Tamil Nadu while trailing a per-district-crop linear trend. Split CQR achieves 93.84% national coverage and rescues +24.5 pp in Tamil Nadu (76.90% under the 2012 drought shift). Oracle-timing replay demonstrates strong stress-targeted modeled blue-water reductions in Tamil Nadu (−66.9% stressed vs. −8.3% non-stressed), whereas national savings concentrate in sugarcane and Punjab/Haryana contexts, and right-skewed farmer income losses motivate targeted ecosystem-service compensation and pre-sowing seasonal forecasts. Processed `AgriPlan-India` panels (CC-BY-4.0), codebook (`DATA_DICTIONARY.md`), trained models, Streamlit DSS (`app.py`), and verification suite (`tests/test_pco_pipeline.py`, MIT License) are openly packaged in `AgriPlan_India_GitHub_Zenodo_Release.zip`.

---

## References (Ordered by First Citation)

1. S. Dangar and V. Mishra, "Groundwater sustainability in India through nonrice-dominated cropping pattern," *PNAS Nexus*, vol. 3, no. 9, p. pgae378, 2024, doi: 10.1093/pnasnexus/pgae378.
2. B. Dey, J. Ferdous, and R. Ahmed, "Machine learning based recommendation of agricultural and horticultural crop farming in India under the regime of NPK, soil pH and three climatic variables," *Heliyon*, vol. 10, no. 3, p. e25112, 2024.
3. M. K. Senapaty, A. Ray, and N. Padhy, "A decision support system for crop recommendation using machine learning classification algorithms," *Agriculture*, vol. 14, no. 8, p. 1256, 2024.
4. C. Musanase et al., "Data-driven analysis and machine learning-based crop and fertilizer recommendation system for revolutionizing farming practices," *Agriculture*, vol. 13, no. 11, p. 2141, 2023.
5. D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," *Ecography*, vol. 40, no. 8, pp. 913–929, 2017.
6. S. Rani, A. K. Mishra, A. Kataria, S. Mallik, and H. Qin, "Machine learning-based optimal crop selection system in smart agriculture," *Sci. Rep.*, vol. 13, p. 15997, 2023.
7. D. De Clercq and A. Mahdi, "Feasibility of machine learning-based rice yield prediction in India at the district level using climate reanalysis and remote sensing data," *Agric. Syst.*, vol. 220, art. no. 104099, 2024, doi: 10.1016/j.agsy.2024.104099.
8. K. F. Davis, D. D. Chiarelli, M. C. Rulli, A. Chhatre, B. Richter, D. Singh, and R. DeFries, "Alternative cereals can improve water use and nutrient supply in India," *Sci. Adv.*, vol. 4, no. 7, art. no. eaao1108, 2018, doi: 10.1126/sciadv.aao1108.
9. Directorate of Economics and Statistics, *District-wise Area, Production and Yield (APY) Statistics*, Ministry of Agriculture and Farmers Welfare, Govt. of India, New Delhi, 2022.
10. A. H. Sparks, "nasapower: A NASA POWER global meteorology, surface solar energy and climatology data client for R," *J. Open Source Softw.*, vol. 3, no. 30, p. 1035, 2018.
11. R. G. Allen, L. S. Pereira, D. Raes, and M. Smith, *Crop Evapotranspiration: Guidelines for Computing Crop Water Requirements*, FAO Irrigation and Drainage Paper 56. Rome: FAO, 1998.
12. Central Ground Water Board (CGWB), *National Compilation on Dynamic Ground Water Resources of India*, Ministry of Jal Shakti, Govt. of India, Faridabad, 2023.
13. Dept. of Agriculture, Cooperation and Farmers Welfare, *Soil Health Card (SHC) Scheme and ICAR-NBSS&LUP District Soil Fertility Baselines*, Govt. of India, New Delhi, 2020.
14. L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, "CatBoost: unbiased boosting with categorical features," in *Proc. NeurIPS*, vol. 31, 2018, pp. 6638–6648.
15. Y. Romano, E. Patterson, and E. Candès, "Conformalized quantile regression," in *Proc. NeurIPS*, vol. 32, 2019, pp. 3543–3553.
16. R. F. Barber, E. J. Candès, A. Ramdas, and R. J. Tibshirani, "Conformal prediction beyond exchangeability," *Ann. Statist.*, vol. 51, no. 2, pp. 816–845, 2023.
17. F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," *J. Bus. Econ. Statist.*, vol. 13, no. 3, pp. 253–263, 1995.
