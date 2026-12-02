# AgriPlan-India Data Dictionary & Codebook

This codebook documents the schema, physical units, formulas, and public data provenance for the two unified, leakage-free empirical panels released in `data/processed/`:

1. **`agriplan_india_panel.csv`** — *All-India Multi-Factor Panel* (`N = 7,280` records | `19` states | `15` crops | `1997–2020`)
2. **`agriplan_tamilnadu_panel.csv`** — *Tamil Nadu High-Resolution District Panel* (`N = 5,806` records | `30` districts | `6` ICAR Agro-Climatic Zones | `15` crops | `1997–2013`)

---

## 1. Primary Data Sources & Provenance

| Domain | Source Agency / Archive | Spatial & Temporal Resolution | License / Access |
| :--- | :--- | :--- | :--- |
| **Crop Area, Production & Yield** | Directorate of Economics & Statistics, Ministry of Agriculture & Farmers Welfare (Govt. of India APY) | State & District × Season × Year (`1997–2020`) | Open Government Data (OGD) India |
| **Fertilizer & Pesticide Inputs** | Ministry of Agriculture State Input Consumption Series | State × Year (`1997–2020`) | Public Open Data |
| **Agro-Climatology & Soil Moisture** | NASA Langley Research Center POWER Agroclimatology (`community=AG`, `15,876` monthly records) | $0.5^\circ \times 0.5^\circ$ Monthly (`1997–2023`) | NASA Open Data Policy |
| **Groundwater Extraction Stage** | Central Ground Water Board (CGWB), Ministry of Jal Shakti (*Dynamic Ground Water Resources of India*) | State & District Assessment Units | Govt. of India Public Report |
| **Soil Fertility Baselines** | Soil Health Card (SHC) Portal & ICAR–NBSS&LUP Agro-Ecological Benchmarks | State & District Agro-Climatic Zones | Govt. of India Open Portal |
| **Crop Water & Economic Parameters** | FAO Irrigation & Drainage Paper 56 (Allen et al., 1998) & CACP Minimum Support Prices (MSP) | Crop-Specific ($15$ crops) | Public Reference Standards |

---

## 2. Variable Schema & Physical Definitions

| Column Name | Panel(s) | Units / Type | Definition & Leakage-Free Derivation |
| :--- | :---: | :---: | :--- |
| `State` / `State_Name` | Both | Categorical | Indian state name ($19$ major agricultural states in national panel; `Tamil Nadu` in regional panel). |
| `District_Name` | TN Only | Categorical | Harmonized Tamil Nadu district identifier ($30$ districts). |
| `agro_zone` | TN Only | Categorical | ICAR Tamil Nadu Agro-Climatic Zone (`Cauvery_Delta`, `North_Eastern`, `North_Western`, `Western`, `Southern`, `High_Rainfall`). |
| `macro_region` | National | Categorical | Broad agro-ecological zone (`NW_Arid_IGP`, `IGP`, `Central`, `West`, `South`, `East_NE`, `North_Hill`). |
| `Crop_Year` | Both | Integer | Agricultural harvest year (`1997–2020` National; `1997–2013` Tamil Nadu). |
| `Season` | Both | Categorical | Cropping season (`Kharif`: Jun–Oct; `Rabi`: Nov–Mar across $t \rightarrow t+1$; `Summer`: Mar–May; `Whole Year`: Jan–Dec). |
| `Crop` | Both | Categorical | Standardized crop name ($15$ crops: `Rice`, `Wheat`, `Maize`, `Bajra`, `Jowar`, `Ragi`, `Moong(Green Gram)`, `Urad`, `Arhar/Tur`, `Gram`, `Groundnut`, `Sesamum`, `Rapeseed &Mustard`, `Cotton(lint)`, `Sugarcane`). |
| `crop_group` | Both | Categorical | Agronomic functional group (`Cereal`, `Millet`, `Pulse`, `Oilseed`, `Cash`). |
| `Area` | Both | Hectares ($\text{ha}$) | Cultivated area harvested (excluded from ML inputs to prevent scale leakage). |
| `Production` | Both | Metric Tons ($\text{t}$) | Total crop output harvested (excluded from ML inputs). |
| `Yield_t_ha` | Both | $\text{t/ha}$ | Physical crop yield (`Production / Area`), audited for $>0$ and $\le 99.5\text{th}$ training-window crop percentile. |
| `log_yield` | Both | $\log(1 + \text{t/ha})$ | Log-transformed target variable $z = \log(1 + Y)$ used during ensemble and quantile regression training. |
| `fert_kg_ha` | National | $\text{kg/ha}$ | Total fertilizer application intensity per cultivated hectare. |
| `pest_kg_ha` | National | $\text{kg/ha}$ | Total pesticide application intensity per cultivated hectare. |
| `season_t2m_mean` | Both | $^\circ\text{C}$ | Seasonal mean 2-meter air temperature (`NASA POWER T2M`). |
| `season_t2m_max` | Both | $^\circ\text{C}$ | Peak monthly maximum 2-meter air temperature during the growing season (`T2M_MAX`). |
| `season_t2m_min` | Both | $^\circ\text{C}$ | Lowest monthly minimum 2-meter air temperature during the growing season (`T2M_MIN`). |
| `season_precip_mm` | Both | $\text{mm}$ | Cumulative seasonal corrected precipitation (`PRECTOTCORR`). |
| `season_rh_mean` | Both | $\%$ | Seasonal mean 2-meter relative humidity (`RH2M`). |
| `season_solar_mean` | Both | $\text{MJ/m}^2/\text{day}$ | All-sky surface shortwave downward irradiance (`ALLSKY_SFC_SW_DWN`). |
| `season_vpd_kpa` | Both | $\text{kPa}$ | Seasonal mean Vapor Pressure Deficit derived via FAO-56 Tetens saturation pressure equations. |
| `season_et0_mm` | Both | $\text{mm}$ | Cumulative radiation-calibrated Hargreaves–Turc FAO-56 reference evapotranspiration ($ET_0$). |
| `season_soil_wetness` | Both | Fraction $[0,1]$ | Seasonal mean root-zone soil wetness (`NASA POWER GWETROOT`). |
| `sowing_soil_wetness` | Both | Fraction $[0,1]$ | Root-zone soil wetness in the initial sowing month of the season. |
| `season_heat_months` | Both | Count | Number of months in the season with $T_{\max} \ge 36^\circ\text{C}$. |
| `season_gdd` | Both | $^\circ\text{C}\cdot\text{days}$ | Cumulative Growing Degree Days above base $10^\circ\text{C}$. |
| `aridity_ratio` | Both | Ratio | Hydro-climatic moisture ratio $P_{\text{season}} / \max(50, ET_{0,\text{season}})$. |
| `prior5y_precip_mean` | Both | $\text{mm}$ | Strictly causal lagged 5-year rolling mean seasonal precipitation ($t-5$ to $t-1$). |
| `prior5y_t2m_mean` | Both | $^\circ\text{C}$ | Strictly causal lagged 5-year rolling mean seasonal temperature ($t-5$ to $t-1$). |
| `spi_season` | Both | $z$-score | Standardized Precipitation Index normalized **strictly** using training-period ($\le 2015$ / $\le 2008$) mean and SD. |
| `temp_anomaly_c` | Both | $^\circ\text{C}$ | Non-stationary warming anomaly relative to training-period seasonal baseline mean. |
| `cgwb_sge_pct` | Both | $\%$ | CGWB Stage of Groundwater Extraction (annual extraction / annual extractable recharge $\times 100$). |
| `irrig_pct` | Both | $\%$ | Gross irrigated area percentage of cultivated land. |
| `soil_ph` | Both | pH units | Regional topsoil reaction ($\text{pH}$). |
| `soil_oc_pct` | Both | $\%$ | Regional topsoil organic carbon percentage. |
| `soil_n_idx`, `soil_p_idx`, `soil_k_idx` | National | $[1.0, 3.0]$ | Soil Health Card nutrient fertility index (Low $=1$, Medium $=2$, High $=3$). |
| `crop_etc_mm` | Both | $\text{mm/ha}$ | FAO-56 seasonal crop evapotranspiration $ET_c = K_c \cdot ET_0 \cdot \gamma_c + \Delta_{\text{perc}}$. |
| `green_water_mm` | Both | $\text{mm/ha}$ | Effective rainwater + root-zone soil moisture storage utilized by crop ($W_{\text{green}}$). |
| `blue_water_mm` | Both | $\text{mm/ha}$ | Supplemental surface/groundwater irrigation requirement $W_{\text{blue}} = \max(0, ET_c - W_{\text{green}})$. |
| `msp_inr_ton` | Both | $\text{INR/t}$ | Reference Government of India Minimum Support Price / Fair & Remunerative Price. |
| `cult_cost_inr_ha` | Both | $\text{INR/ha}$ | Reference CACP cultivation cost per hectare. |
| `net_return_inr_ha` | Both | $\text{INR/ha}$ | Realized net economic return (`Yield_t_ha * msp_inr_ton - cult_cost_inr_ha`). |
| `hist3y_crop_yield` | Both | $\text{t/ha}$ | Strictly causal lagged 3-year rolling historical yield ($t-3$ to $t-1$) for `(Location, Season, Crop)`. |
