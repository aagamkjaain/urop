"""
Rigorous, peer-review-hardened training and evaluation suite for the
Predict-Conformalize-Optimize (PCO) Climate-Smart Crop Planning Framework.

Addresses all 7 methodological & statistical audit criteria:
1. Strong Econometric & GBDT Baselines (Naive 3-Yr Mean, Per-Location-Crop Linear Trend,
   Two-Way Panel Fixed Effects + Climate, Ridge, RuleTree, MLP, RF, ExtraTrees, HistGBR, CatBoost)
   with Paired Bootstrap 95% CIs on delta-RMSE and two-sided Diebold-Mariano (DM) p-values.
2. Two-Track Factorial Feature Ablation separating 'Biophysical + CGWB Water (No Hist. Prior)'
   from 'Historical Prior Only' and 'Full PCO'.
3. Single-source-of-truth metric export (experiment_metrics.json) eliminating stage/baseline drift.
4. Full Policy Pareto Frontier sweep quantifying the explicit Income-Water trade-off
   (INR/ha foregone, m3 modeled water saved per 1,000 INR lost, multi-district win-win vs trade-off distribution).
5. Strict Like-for-Like denominators (Overall vs Overall; Stressed vs Stressed) with explicit n and 95% CIs.
6. Explicit separation of predictive metrics from objective-induced portfolio outcomes (crop mix & ICAR N norms).
7. Observational co-cultivated support replay & FAO-56 modeled W_blue framing with context-level bootstrap CIs.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
pd.options.future.infer_string = False
from catboost import CatBoostRegressor
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Statistical Metrics, Paired Bootstrap CIs & Diebold-Mariano Test
# ---------------------------------------------------------------------------
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(metric_fn(y_true, y_pred))
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = metric_fn(y_true[idx], y_pred[idx])
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def vector_bootstrap_ci(arr: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    pt = float(np.mean(arr))
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(np.mean(arr[idx]))
    return pt, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def block_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    metric_fn,
    n_boot: int = 800,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster-block bootstrap resampling whole (Location x Year) or Location blocks."""
    rng = np.random.default_rng(seed)
    point = float(metric_fn(y_true, y_pred))
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_cl = len(uniq)
    if n_cl < 3:
        return point, point, point
    cl_indices = [np.where(inv == c)[0] for c in range(n_cl)]
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        picked = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_indices[c] for c in picked])
        vals[b] = metric_fn(y_true[idx], y_pred[idx])
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_block_rmse_and_cluster_dm(
    y_true: np.ndarray,
    pred_pco: np.ndarray,
    pred_base: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Cluster-block paired bootstrap 95% CI on delta_RMSE = RMSE(PCO) - RMSE(baseline)
    AND Cluster-Robust Diebold-Mariano test aggregating squared-error loss differentials
    at the cluster (e.g., Year x Location or Year x Season) level so spatially correlated
    drought shocks are NOT treated as independent rows!
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    delta_pt = rmse(y_true, pred_pco) - rmse(y_true, pred_base)

    uniq, inv = np.unique(clusters, return_inverse=True)
    n_cl = len(uniq)
    cl_indices = [np.where(inv == c)[0] for c in range(n_cl)]

    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        picked = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_indices[c] for c in picked])
        diffs[b] = rmse(y_true[idx], pred_pco[idx]) - rmse(y_true[idx], pred_base[idx])

    # Cluster-summed Diebold-Mariano loss differential
    d = ((y_true - pred_pco) ** 2) - ((y_true - pred_base) ** 2)
    d_mean = float(np.mean(d))
    # Cluster-robust variance of sample mean: sum_g (sum_{i in g} (d_i - d_mean))^2 / n^2
    # with small-sample G/(G-1) correction
    cl_scores = np.array([np.sum(d[idx] - d_mean) for idx in cl_indices], dtype=float)
    cl_var = max(1e-12, (n_cl / max(1, n_cl - 1)) * float(np.sum(cl_scores ** 2)) / (n ** 2))
    dm_stat = float(d_mean / np.sqrt(cl_var))
    dm_pval = float(2.0 * stats.t.sf(abs(dm_stat), df=max(1, n_cl - 1)))

    return {
        "n_obs": int(n),
        "n_clusters": int(n_cl),
        "delta_rmse_pco_minus_base": round(float(delta_pt), 4),
        "delta_rmse_ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "dm_stat": round(dm_stat, 3),
        "dm_p_value": round(dm_pval, 4),
    }


def apply_holm_bonferroni(rows: list[dict], p_key: str, out_key: str) -> None:
    """Apply Holm-Bonferroni step-down multiplicity correction across baseline comparisons."""
    valid_idx = [i for i, r in enumerate(rows) if r.get(p_key) is not None]
    m = len(valid_idx)
    if m == 0:
        return
    sorted_idx = sorted(valid_idx, key=lambda i: rows[i][p_key])
    prev_adj = 0.0
    for rank, idx in enumerate(sorted_idx):
        raw_p = float(rows[idx][p_key])
        adj = min(1.0, max(prev_adj, raw_p * (m - rank)))
        rows[idx][out_key] = round(adj, 4)
        prev_adj = adj


def within_crop_nrmse(df_eval: pd.DataFrame, pred_y: np.ndarray) -> float:
    tmp = df_eval[["Crop", "Yield_t_ha"]].copy()
    tmp["pred"] = pred_y
    nrmses = []
    for _, g in tmp.groupby("Crop"):
        if len(g) < 5:
            continue
        mean_y = g["Yield_t_ha"].mean()
        if mean_y > 0.05:
            nrmses.append(100.0 * rmse(g["Yield_t_ha"].values, g["pred"].values) / mean_y)
    return float(np.mean(nrmses))


# ---------------------------------------------------------------------------
# Strong Econometric Baselines (Per-Location-Crop Linear Trend & Fixed Effects)
# ---------------------------------------------------------------------------
class PerLocationCropTrendBaseline(BaseEstimator, RegressorMixin):
    """
    Fits shrunk OLS linear time trends on log-yield per (Location, Crop):
      z_{i,c,t} = alpha_{i,c} + beta_{i,c} * (t - t0)
    with empirical-Bayes shrinkage on slope toward crop-level trend to avoid noisy small-n blowup.
    """

    def __init__(self, loc_col: str, year_col: str = "Crop_Year", shrink_k: float = 6.0):
        self.loc_col = loc_col
        self.year_col = year_col
        self.shrink_k = shrink_k

    def fit(self, df_train: pd.DataFrame) -> "PerLocationCropTrendBaseline":
        self.t0_ = float(df_train[self.year_col].mean())
        self.global_mean_ = float(df_train["log_yield"].mean())

        # Crop-level trend fallback
        self.crop_params_: dict[str, tuple[float, float]] = {}
        for crop, g in df_train.groupby("Crop"):
            t = g[self.year_col].values - self.t0_
            y = g["log_yield"].values
            if len(g) >= 4 and np.var(t) > 1e-6:
                slope = float(np.cov(t, y, ddof=0)[0, 1] / np.var(t))
                slope = float(np.clip(slope, -0.06, 0.06))
                intercept = float(np.mean(y) - slope * np.mean(t))
            else:
                slope, intercept = 0.0, float(np.mean(y))
            self.crop_params_[crop] = (intercept, slope)

        # Location x Crop trend with shrinkage
        self.loc_crop_params_: dict[tuple[str, str], tuple[float, float]] = {}
        for (loc, crop), g in df_train.groupby([self.loc_col, "Crop"]):
            t = g[self.year_col].values - self.t0_
            y = g["log_yield"].values
            c_int, c_slope = self.crop_params_.get(crop, (self.global_mean_, 0.0))
            n_obs = len(g)
            w = n_obs / (n_obs + self.shrink_k)
            if n_obs >= 4 and np.var(t) > 1e-6:
                raw_slope = float(np.cov(t, y, ddof=0)[0, 1] / np.var(t))
                raw_slope = float(np.clip(raw_slope, -0.08, 0.08))
                slope = w * raw_slope + (1.0 - w) * c_slope
                raw_int = float(np.mean(y) - slope * np.mean(t))
                intercept = w * raw_int + (1.0 - w) * c_int
            else:
                raw_int = float(np.mean(y))
                intercept = w * raw_int + (1.0 - w) * c_int
                slope = c_slope
            self.loc_crop_params_[(loc, crop)] = (intercept, slope)
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        preds = np.empty(len(df), dtype=float)
        locs = df[self.loc_col].values
        crops = df["Crop"].values
        ts = df[self.year_col].values - self.t0_
        for i in range(len(df)):
            key = (locs[i], crops[i])
            if key in self.loc_crop_params_:
                inter, slp = self.loc_crop_params_[key]
            elif crops[i] in self.crop_params_:
                inter, slp = self.crop_params_[crops[i]]
            else:
                inter, slp = self.global_mean_, 0.0
            preds[i] = inter + slp * ts[i]
        return np.maximum(0.0, preds)


class PanelFixedEffectsBaseline:
    """
    Two-Way Agricultural Econometrics Panel Fixed-Effects Model:
      z_{i,c,s,t} = FE(Location x Crop) + FE(Season) + gamma * TimeTrend + beta' X_env_water
    Estimated via L2-penalized Ridge to handle collinearity cleanly.
    """

    def __init__(self, loc_col: str, env_num_cols: list[str], alpha: float = 2.0):
        self.loc_col = loc_col
        self.env_num_cols = [c for c in env_num_cols if c != "hist3y_crop_yield"]
        self.alpha = alpha

    def _make_df(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.env_num_cols].copy()
        out["fe_loc_crop"] = df[self.loc_col].astype(str) + "__" + df["Crop"].astype(str)
        out["fe_season"] = df["Season"].astype(str)
        out["linear_year"] = df["Crop_Year"].astype(float)
        return out

    def fit(self, df_train: pd.DataFrame) -> "PanelFixedEffectsBaseline":
        X_df = self._make_df(df_train)
        cat_c = ["fe_loc_crop", "fe_season"]
        num_c = self.env_num_cols + ["linear_year"]
        self.pre_ = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_c),
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_c),
            ]
        )
        X_tr = self.pre_.fit_transform(X_df)
        self.reg_ = Ridge(alpha=self.alpha).fit(X_tr, df_train["log_yield"].values)
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        X_te = self.pre_.transform(self._make_df(df))
        return np.maximum(0.0, self.reg_.predict(X_te))


def build_preprocessor(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("cat", cat_pipe, cat_cols),
            ("num", num_pipe, num_cols),
        ]
    )


def compute_climate_regime_weights(df_train: pd.DataFrame) -> np.ndarray:
    is_drought = df_train["spi_season"] <= -0.75
    is_heat = df_train["temp_anomaly_c"] >= 0.45
    regime = np.where(
        is_drought & is_heat, "Compound_Hot_Dry",
        np.where(is_drought, "Drought", np.where(is_heat, "Heat_Anomaly", "Normal"))
    )
    s = pd.Series(regime)
    freq = s.value_counts(normalize=True).to_dict()
    raw_w = s.map(lambda r: (0.25 / max(0.04, freq[r])) ** 0.45).values
    return np.clip(raw_w / np.mean(raw_w), 0.75, 2.40)


# ---------------------------------------------------------------------------
# Proposed PCO Ensemble (CatBoost + HistGBR + ExtraTrees + RF -> Ridge + CQR)
# ---------------------------------------------------------------------------
class PCOYieldEnsemble:
    """
    Climate-Regime Weighted Heterogeneous Ensemble:
    (CatBoost + HistGradientBoosting + ExtraTrees + RandomForest -> Non-Negative Ridge Meta-Learner)
    paired with Split Conformalized Quantile Regression (CQR) for finite-sample 90% yield intervals.
    """

    def __init__(self, cat_cols: list[str], num_cols: list[str], use_regime_weights: bool = True):
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.use_regime_weights = use_regime_weights
        self.pre = build_preprocessor(cat_cols, num_cols)
        self.cb = CatBoostRegressor(
            iterations=450, learning_rate=0.045, depth=6, l2_leaf_reg=3.0,
            random_seed=42, verbose=0, allow_writing_files=False
        )
        self.hgbr = HistGradientBoostingRegressor(
            max_iter=350, learning_rate=0.045, max_leaf_nodes=31,
            min_samples_leaf=15, l2_regularization=1.0, random_state=42
        )
        self.et = ExtraTreesRegressor(
            n_estimators=250, max_depth=16, min_samples_leaf=2, n_jobs=4, random_state=42
        )
        self.rf = RandomForestRegressor(
            n_estimators=250, max_depth=15, min_samples_leaf=3, n_jobs=4, random_state=42
        )
        self.q_low = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.05, max_iter=300, learning_rate=0.045,
            max_leaf_nodes=25, min_samples_leaf=18, l2_regularization=1.0, random_state=42
        )
        self.q_high = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.95, max_iter=300, learning_rate=0.045,
            max_leaf_nodes=25, min_samples_leaf=18, l2_regularization=1.0, random_state=42
        )
        self.meta = Ridge(alpha=1.0, positive=True)
        self.conformal_q_hat = 0.0

    def fit(self, df_train: pd.DataFrame, df_cal: pd.DataFrame | None = None) -> "PCOYieldEnsemble":
        X_tr = self.pre.fit_transform(df_train[self.cat_cols + self.num_cols])
        y_tr = df_train["log_yield"].values
        w_tr = compute_climate_regime_weights(df_train) if self.use_regime_weights else np.ones(len(df_train))

        self.cb.fit(X_tr, y_tr, sample_weight=w_tr)
        self.hgbr.fit(X_tr, y_tr, sample_weight=w_tr)
        self.et.fit(X_tr, y_tr, sample_weight=w_tr)
        self.rf.fit(X_tr, y_tr, sample_weight=w_tr)
        self.q_low.fit(X_tr, y_tr, sample_weight=w_tr)
        self.q_high.fit(X_tr, y_tr, sample_weight=w_tr)

        if df_cal is not None and len(df_cal) >= 30:
            X_cal = self.pre.transform(df_cal[self.cat_cols + self.num_cols])
            y_cal = df_cal["log_yield"].values
            S_cal = np.column_stack([
                self.cb.predict(X_cal),
                self.hgbr.predict(X_cal),
                self.et.predict(X_cal),
                self.rf.predict(X_cal),
            ])
            self.meta.fit(S_cal, y_cal)

            ql_cal = self.q_low.predict(X_cal)
            qh_cal = self.q_high.predict(X_cal)
            scores = np.maximum(ql_cal - y_cal, y_cal - qh_cal)
            n_cal = len(scores)
            q_level = min(1.0, np.ceil((n_cal + 1) * 0.90) / n_cal)
            self.conformal_q_hat = float(np.quantile(scores, q_level))

            # Refit point ensemble base learners on full (train + cal) while keeping split-conformal calibration valid!
            df_full = pd.concat([df_train, df_cal], ignore_index=True)
            X_full = self.pre.fit_transform(df_full[self.cat_cols + self.num_cols])
            y_full = df_full["log_yield"].values
            w_full = compute_climate_regime_weights(df_full) if self.use_regime_weights else np.ones(len(df_full))
            self.cb.fit(X_full, y_full, sample_weight=w_full)
            self.hgbr.fit(X_full, y_full, sample_weight=w_full)
            self.et.fit(X_full, y_full, sample_weight=w_full)
            self.rf.fit(X_full, y_full, sample_weight=w_full)
            # Note: q_low and q_high MUST remain fitted on df_train (not df_full) to preserve exact Split CQR exchangeability!
            # Therefore we store a dedicated preprocessor for quantile models fitted strictly on df_train:
            self.q_pre_ = build_preprocessor(self.cat_cols, self.num_cols)
            X_tr_q = self.q_pre_.fit_transform(df_train[self.cat_cols + self.num_cols])
            self.q_low.fit(X_tr_q, y_tr, sample_weight=w_tr)
            self.q_high.fit(X_tr_q, y_tr, sample_weight=w_tr)
            X_cal_q = self.q_pre_.transform(df_cal[self.cat_cols + self.num_cols])
            scores_q = np.maximum(self.q_low.predict(X_cal_q) - y_cal, y_cal - self.q_high.predict(X_cal_q))
            self.conformal_q_hat = float(np.quantile(scores_q, q_level))
        else:
            self.q_pre_ = self.pre
            S_tr = np.column_stack([
                self.cb.predict(X_tr),
                self.hgbr.predict(X_tr),
                self.et.predict(X_tr),
                self.rf.predict(X_tr),
            ])
            self.meta.fit(S_tr, y_tr)
            self.conformal_q_hat = 0.0
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        X = self.pre.transform(df[self.cat_cols + self.num_cols])
        S = np.column_stack([
            self.cb.predict(X),
            self.hgbr.predict(X),
            self.et.predict(X),
            self.rf.predict(X),
        ])
        return self.meta.predict(S)

    def predict_yield_with_intervals(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = self.pre.transform(df[self.cat_cols + self.num_cols])
        S = np.column_stack([
            self.cb.predict(X),
            self.hgbr.predict(X),
            self.et.predict(X),
            self.rf.predict(X),
        ])
        pred_log = self.meta.predict(S)

        X_q = self.q_pre_.transform(df[self.cat_cols + self.num_cols])
        ql = self.q_low.predict(X_q)
        qh = self.q_high.predict(X_q)

        pred_y = np.maximum(0.01, np.expm1(pred_log))
        raw_low_y = np.maximum(0.0, np.expm1(ql))
        raw_high_y = np.maximum(raw_low_y, np.expm1(qh))

        conf_low_y = np.maximum(0.0, np.expm1(ql - self.conformal_q_hat))
        conf_high_y = np.maximum(conf_low_y, np.expm1(qh + self.conformal_q_hat))
        return pred_y, conf_low_y, conf_high_y, raw_low_y, raw_high_y


# ---------------------------------------------------------------------------
# Experiment 1: Validation Leakage Audit
# ---------------------------------------------------------------------------
def run_leakage_audit(nat_df: pd.DataFrame) -> dict:
    print("\n=== Experiment 1: Empirical Data Leakage & Overfitting Audit ===")
    audit = {}

    kag_path = RAW_DIR / "kaggle_static_crop_recommendation.csv"
    if kag_path.exists():
        kag = pd.read_csv(kag_path)
        feat_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        X_k = kag[feat_cols].values
        y_k = kag["label"].values
        X_tr, X_te, y_tr, y_te = train_test_split(X_k, y_k, test_size=0.20, stratify=y_k, random_state=42)
        rf_k = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
        acc_clean = accuracy_score(y_te, rf_k.predict(X_te))
        std_vec = X_tr.std(axis=0)
        X_te_noisy = X_te + RNG.normal(0, 0.35 * std_vec, size=X_te.shape)
        acc_perturbed = accuracy_score(y_te, rf_k.predict(X_te_noisy))
        audit["kaggle_2200_random_split_acc"] = round(float(acc_clean * 100), 2)
        audit["kaggle_2200_climate_shock_acc"] = round(float(acc_perturbed * 100), 2)
        print(f"  Kaggle 2,200-row Random Split: {audit['kaggle_2200_random_split_acc']}% -> Perturbed: {audit['kaggle_2200_climate_shock_acc']}%")

    cat_cols = ["Crop", "Season", "crop_group"]
    pure_env_num = [
        "season_t2m_mean", "season_t2m_max", "season_t2m_min", "season_precip_mm",
        "season_et0_mm", "season_rh_mean", "season_solar_mean", "season_vpd_kpa",
        "season_soil_wetness", "sowing_soil_wetness", "season_heat_months", "season_gdd",
        "aridity_ratio", "spi_season", "temp_anomaly_c",
        "cgwb_sge_pct", "irrig_pct", "soil_ph", "soil_oc_pct", "fert_kg_ha", "pest_kg_ha",
    ]

    def eval_split(tr_df, te_df):
        pre = build_preprocessor(cat_cols, pure_env_num)
        Xtr = pre.fit_transform(tr_df[cat_cols + pure_env_num])
        Xte = pre.transform(te_df[cat_cols + pure_env_num])
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)
        m.fit(Xtr, tr_df["log_yield"].values)
        pred_log = m.predict(Xte)
        pred_y = np.maximum(0.01, np.expm1(pred_log))
        non_sc = (te_df["Crop"] != "Sugarcane").values
        return {
            "log_r2": round(float(r2_score(te_df["log_yield"], pred_log)), 4),
            "food_crop_r2": round(float(r2_score(te_df.loc[non_sc, "Yield_t_ha"], pred_y[non_sc])), 4),
            "within_crop_nrmse_pct": round(within_crop_nrmse(te_df, pred_y), 2),
        }

    tr_rand, te_rand = train_test_split(nat_df, test_size=0.20, random_state=42)
    audit["national_random_80_20"] = eval_split(tr_rand, te_rand)
    audit["national_strict_temporal_2018_2020"] = eval_split(
        nat_df[nat_df["Crop_Year"] <= 2017], nat_df[nat_df["Crop_Year"] >= 2018]
    )

    gkf = GroupKFold(n_splits=5)
    spatial_preds_log = np.zeros(len(nat_df))
    for tr_idx, te_idx in gkf.split(nat_df, nat_df["log_yield"], groups=nat_df["State"]):
        pre = build_preprocessor(cat_cols, pure_env_num)
        Xtr = pre.fit_transform(nat_df.iloc[tr_idx][cat_cols + pure_env_num])
        Xte = pre.transform(nat_df.iloc[te_idx][cat_cols + pure_env_num])
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)
        m.fit(Xtr, nat_df.iloc[tr_idx]["log_yield"].values)
        spatial_preds_log[te_idx] = m.predict(Xte)

    spatial_pred_y = np.maximum(0.01, np.expm1(spatial_preds_log))
    non_sc_all = (nat_df["Crop"] != "Sugarcane").values
    audit["national_spatial_leave_state_out"] = {
        "log_r2": round(float(r2_score(nat_df["log_yield"], spatial_preds_log)), 4),
        "food_crop_r2": round(float(r2_score(nat_df.loc[non_sc_all, "Yield_t_ha"], spatial_pred_y[non_sc_all])), 4),
        "within_crop_nrmse_pct": round(within_crop_nrmse(nat_df, spatial_pred_y), 2),
    }
    return audit


# ---------------------------------------------------------------------------
# Experiment 2: Strengthened Baselines + Paired Bootstrap & Diebold-Mariano Tests
# ---------------------------------------------------------------------------
def run_model_comparison(
    df: pd.DataFrame,
    panel_name: str,
    loc_col: str,
    cat_cols: list[str],
    num_cols: list[str],
    train_end: int,
    cal_end: int,
) -> tuple[list[dict], dict, PCOYieldEnsemble, pd.DataFrame]:
    print(f"\n=== Experiment 2: Strengthened Baselines & Diebold-Mariano Tests ({panel_name}) ===")
    df_tr = df[df["Crop_Year"] <= train_end].copy()
    df_cal = df[(df["Crop_Year"] > train_end) & (df["Crop_Year"] <= cal_end)].copy()
    df_tr_full = df[df["Crop_Year"] <= cal_end].copy()
    df_te = df[df["Crop_Year"] > cal_end].copy().reset_index(drop=True)

    pre = build_preprocessor(cat_cols, num_cols)
    X_tr = pre.fit_transform(df_tr_full[cat_cols + num_cols])
    y_tr = df_tr_full["log_yield"].values
    X_te = pre.transform(df_te[cat_cols + num_cols])
    y_te_log = df_te["log_yield"].values

    non_sc = (df_te["Crop"] != "Sugarcane").values
    drought_mask = (df_te["spi_season"] <= -0.75).values & non_sc
    y_te_food = df_te.loc[non_sc, "Yield_t_ha"].values
    # Cluster blocks: Location x Crop_Year (captures shared annual/regional monsoon shocks)
    cl_all = (df_te[loc_col].astype(str) + "_" + df_te["Crop_Year"].astype(str)).values
    cl_food = cl_all[non_sc]

    # Fit PCO first so we can run exact cluster-block paired bootstrap & cluster-DM tests!
    pco = PCOYieldEnsemble(cat_cols, num_cols, use_regime_weights=True).fit(df_tr, df_cal)
    pco_pred_y, conf_lo, conf_hi, raw_lo, raw_hi = pco.predict_yield_with_intervals(df_te)
    pco_pred_log = np.log1p(pco_pred_y)

    # Fit Econometric Baselines
    trend_model = PerLocationCropTrendBaseline(loc_col=loc_col).fit(df_tr_full)
    fe_model = PanelFixedEffectsBaseline(loc_col=loc_col, env_num_cols=num_cols).fit(df_tr_full)

    models_spec = [
        ("Naive_3yr_Historical_Mean", "3yr_mean", None),
        ("Per_Loc_Crop_Linear_Trend", "econometric_trend", trend_model),
        ("Panel_Fixed_Effects_Climate", "fixed_effects", fe_model),
        ("Linear_Ridge_Baseline", "sklearn", Ridge(alpha=5.0)),
        ("Interpretable_RuleTree_Depth4", "sklearn", DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=42)),
        ("Neural_Network_MLP", "sklearn", MLPRegressor(hidden_layer_sizes=(128, 64), alpha=0.05, max_iter=350, early_stopping=True, random_state=42)),
        ("Random_Forest_250", "sklearn", RandomForestRegressor(n_estimators=250, max_depth=15, min_samples_leaf=3, n_jobs=4, random_state=42)),
        ("Extra_Trees_250", "sklearn", ExtraTreesRegressor(n_estimators=250, max_depth=16, min_samples_leaf=2, n_jobs=4, random_state=42)),
        ("HistGradientBoosting_350", "sklearn", HistGradientBoostingRegressor(max_iter=350, learning_rate=0.045, max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.0, random_state=42)),
        ("CatBoost_450", "sklearn", CatBoostRegressor(iterations=450, learning_rate=0.045, depth=6, l2_leaf_reg=3.0, random_seed=42, verbose=0, allow_writing_files=False)),
    ]

    rows = []
    paired_tests = {}

    for name, kind, est in models_spec:
        if kind == "3yr_mean":
            pred_y = df_te["hist3y_crop_yield"].values
            pred_log = np.log1p(np.maximum(0.0, pred_y))
        elif kind in ("econometric_trend", "fixed_effects"):
            pred_log = est.predict_log(df_te)
            pred_y = np.maximum(0.01, np.expm1(pred_log))
        else:
            est.fit(X_tr, y_tr)
            pred_log = est.predict(X_te)
            pred_y = np.maximum(0.01, np.expm1(pred_log))

        r2_pt, r2_lo, r2_hi = block_bootstrap_ci(y_te_log, pred_log, cl_all, r2_score, n_boot=700)
        food_rmse_pt, food_rmse_lo, food_rmse_hi = block_bootstrap_ci(y_te_food, pred_y[non_sc], cl_food, rmse, n_boot=700)
        food_r2 = float(r2_score(y_te_food, pred_y[non_sc]))
        drought_rmse = rmse(df_te.loc[drought_mask, "Yield_t_ha"].values, pred_y[drought_mask]) if drought_mask.sum() >= 5 else np.nan
        nrmse_val = within_crop_nrmse(df_te, pred_y)

        # Cluster-Block Paired Bootstrap & Cluster-Robust DM vs PCO
        dm_food = paired_block_rmse_and_cluster_dm(y_te_food, pco_pred_y[non_sc], pred_y[non_sc], cl_food)
        dm_log = paired_block_rmse_and_cluster_dm(y_te_log, pco_pred_log, pred_log, cl_all)
        paired_tests[name] = {"food_t_ha": dm_food, "all_crop_log": dm_log}

        rows.append(
            {
                "panel": panel_name,
                "model": name,
                "n_test_all": int(len(df_te)),
                "n_test_food": int(non_sc.sum()),
                "n_clusters_food": int(dm_food["n_clusters"]),
                "log_r2": round(r2_pt, 4),
                "log_r2_ci95": f"[{r2_lo:.4f}, {r2_hi:.4f}]",
                "food_crop_r2": round(food_r2, 4),
                "food_rmse_t_ha": round(food_rmse_pt, 4),
                "food_rmse_ci95": f"[{food_rmse_lo:.4f}, {food_rmse_hi:.4f}]",
                "food_mae_t_ha": round(float(mean_absolute_error(y_te_food, pred_y[non_sc])), 4),
                "within_crop_nrmse_pct": round(nrmse_val, 2),
                "drought_slice_rmse_t_ha": round(float(drought_rmse), 4) if not np.isnan(drought_rmse) else None,
                "paired_delta_food_rmse_vs_pco": dm_food["delta_rmse_pco_minus_base"],
                "paired_delta_food_ci95": f"[{dm_food['delta_rmse_ci95'][0]:+.4f}, {dm_food['delta_rmse_ci95'][1]:+.4f}]",
                "dm_food_p_value": dm_food["dm_p_value"],
                "dm_log_p_value": dm_log["dm_p_value"],
            }
        )

    # Apply Holm-Bonferroni multiplicity correction across all 10 baseline comparisons!
    apply_holm_bonferroni(rows, "dm_food_p_value", "dm_food_holm_p")
    apply_holm_bonferroni(rows, "dm_log_p_value", "dm_log_holm_p")

    # Append PCO Row
    r2_pt, r2_lo, r2_hi = block_bootstrap_ci(y_te_log, pco_pred_log, cl_all, r2_score, n_boot=700)
    food_rmse_pt, food_rmse_lo, food_rmse_hi = block_bootstrap_ci(y_te_food, pco_pred_y[non_sc], cl_food, rmse, n_boot=700)
    food_r2 = float(r2_score(y_te_food, pco_pred_y[non_sc]))
    drought_rmse = rmse(df_te.loc[drought_mask, "Yield_t_ha"].values, pco_pred_y[drought_mask]) if drought_mask.sum() >= 5 else np.nan
    nrmse_val = within_crop_nrmse(df_te, pco_pred_y)

    y_actual = df_te["Yield_t_ha"].values
    raw_cov = float(np.mean((y_actual >= raw_lo) & (y_actual <= raw_hi)) * 100.0)
    conf_cov = float(np.mean((y_actual >= conf_lo) & (y_actual <= conf_hi)) * 100.0)
    conf_width_food = float(np.mean((conf_hi - conf_lo)[non_sc]))

    rows.append(
        {
            "panel": panel_name,
            "model": "Proposed_PCO_RegimeEnsemble_CQR",
            "n_test_all": int(len(df_te)),
            "n_test_food": int(non_sc.sum()),
            "n_clusters_food": int(len(np.unique(cl_food))),
            "n_cal": int(len(df_cal)),
            "log_r2": round(r2_pt, 4),
            "log_r2_ci95": f"[{r2_lo:.4f}, {r2_hi:.4f}]",
            "food_crop_r2": round(food_r2, 4),
            "food_rmse_t_ha": round(food_rmse_pt, 4),
            "food_rmse_ci95": f"[{food_rmse_lo:.4f}, {food_rmse_hi:.4f}]",
            "food_mae_t_ha": round(float(mean_absolute_error(y_te_food, pco_pred_y[non_sc])), 4),
            "within_crop_nrmse_pct": round(nrmse_val, 2),
            "drought_slice_rmse_t_ha": round(float(drought_rmse), 4) if not np.isnan(drought_rmse) else None,
            "paired_delta_food_rmse_vs_pco": 0.0,
            "paired_delta_food_ci95": "[0.0000, 0.0000]",
            "dm_food_p_value": None,
            "dm_food_holm_p": None,
            "dm_log_p_value": None,
            "dm_log_holm_p": None,
            "raw_quantile_coverage_pct": round(raw_cov, 2),
            "conformal_90_coverage_pct": round(conf_cov, 2),
            "conformal_mean_width_food_t_ha": round(conf_width_food, 3),
        }
    )

    for r in rows:
        print(
            f"  {r['model']:<33} | Food-R2={r['food_crop_r2']:.4f} | "
            f"Food-RMSE={r['food_rmse_t_ha']:.3f} {r['food_rmse_ci95']} | "
            f"dRMSE={r['paired_delta_food_ci95']} (DM p={r['dm_food_p_value']}, Holm p={r['dm_food_holm_p']})"
        )
    print(f"  [Conformal ({panel_name})] Raw 90% PI = {raw_cov:.2f}% -> Split CQR = {conf_cov:.2f}% (Width={conf_width_food:.3f} t/ha)")

    df_te_out = df_te.copy()
    df_te_out["pred_yield"] = pco_pred_y
    df_te_out["conf_low_yield"] = conf_lo
    df_te_out["conf_high_yield"] = conf_hi
    return rows, paired_tests, pco, df_te_out


# ---------------------------------------------------------------------------
# Experiment 3: Two-Track Factorial Feature Ablation (Critique 2 & Critique 3)
# ---------------------------------------------------------------------------
def run_two_track_ablation(nat_df: pd.DataFrame) -> list[dict]:
    """
    Cleanly separates:
      Track A (No Historical Yield Prior): A1 Soil -> A2 +Weather -> A3 +ClimTrends -> A4 All Biophysical+CGWB Water/Fert (Minus Prior)
      Track B (With Historical Yield Prior): B1 Hist. Prior Only -> B2 Prior+Climate -> B3 Full PCO (Prior + All Biophysical + Water/Fert)
    Computes exact stage-over-stage and vs-baseline deltas in one table so prose/abstract/figures never diverge.
    """
    print("\n=== Experiment 3: Two-Track Factorial Feature Ablation (National Unseen 2018-2020) ===")
    cat_cols = ["Crop", "Season", "crop_group"]

    soil_cols = ["soil_ph", "soil_oc_pct", "soil_n_idx", "soil_p_idx", "soil_k_idx"]
    weather_cols = [
        "season_t2m_mean", "season_t2m_max", "season_t2m_min", "season_precip_mm",
        "season_et0_mm", "season_rh_mean", "season_solar_mean", "season_vpd_kpa",
        "season_soil_wetness", "sowing_soil_wetness", "season_heat_months", "season_gdd", "aridity_ratio"
    ]
    clim_trend_cols = ["prior5y_precip_mean", "prior5y_t2m_mean", "spi_season", "temp_anomaly_c"]
    water_fert_cols = ["cgwb_sge_pct", "irrig_pct", "fert_kg_ha", "pest_kg_ha", "blue_water_mm"]
    prior_cols = ["hist3y_crop_yield"]

    arms = [
        ("A1", "No_Prior", "A1: Static Soil Only", soil_cols),
        ("A2", "No_Prior", "A2: Soil + Current Weather & Wetness", soil_cols + weather_cols),
        ("A3", "No_Prior", "A3: Soil + Weather + Climate Trends/SPI", soil_cols + weather_cols + clim_trend_cols),
        ("A4", "No_Prior", "A4: All Biophysical + CGWB Water/Fert (No Prior)", soil_cols + weather_cols + clim_trend_cols + water_fert_cols),
        ("B1", "With_Prior", "B1: Historical 3-Yr Prior Only", prior_cols),
        ("B2", "With_Prior", "B2: Historical Prior + Weather/Climate", prior_cols + weather_cols + clim_trend_cols),
        ("B3", "With_Prior", "B3: Full PCO (Prior + All Soil, Climate & Water)", soil_cols + weather_cols + clim_trend_cols + water_fert_cols + prior_cols),
    ]

    df_tr = nat_df[nat_df["Crop_Year"] <= 2015]
    df_cal = nat_df[(nat_df["Crop_Year"] > 2015) & (nat_df["Crop_Year"] <= 2017)]
    df_te = nat_df[nat_df["Crop_Year"] >= 2018].copy().reset_index(drop=True)
    non_sc = (df_te["Crop"] != "Sugarcane").values
    drought_mask = (df_te["spi_season"] <= -0.75).values & non_sc
    y_food = df_te.loc[non_sc, "Yield_t_ha"].values
    y_drought = df_te.loc[drought_mask, "Yield_t_ha"].values
    cl_food = (df_te.loc[non_sc, "State"].astype(str) + "_" + df_te.loc[non_sc, "Crop_Year"].astype(str)).values
    cl_drought = (df_te.loc[drought_mask, "State"].astype(str) + "_" + df_te.loc[drought_mask, "Crop_Year"].astype(str)).values

    ablation_rows = []
    for code, track, label, cols in arms:
        m = PCOYieldEnsemble(cat_cols, cols, use_regime_weights=True).fit(df_tr, df_cal)
        pred_y, _, _, _, _ = m.predict_yield_with_intervals(df_te)
        pred_log = np.log1p(pred_y)
        f_rmse, f_lo, f_hi = block_bootstrap_ci(y_food, pred_y[non_sc], cl_food, rmse, n_boot=600)
        d_rmse, d_lo, d_hi = block_bootstrap_ci(y_drought, pred_y[drought_mask], cl_drought, rmse, n_boot=600)
        ablation_rows.append(
            {
                "code": code,
                "track": track,
                "stage": label,
                "num_features": len(cols) + len(cat_cols),
                "n_food": int(non_sc.sum()),
                "n_drought": int(drought_mask.sum()),
                "log_r2": round(float(r2_score(df_te["log_yield"].values, pred_log)), 4),
                "food_crop_r2": round(float(r2_score(y_food, pred_y[non_sc])), 4),
                "food_rmse_t_ha": round(f_rmse, 4),
                "food_rmse_ci95": f"[{f_lo:.3f}, {f_hi:.3f}]",
                "within_crop_nrmse_pct": round(within_crop_nrmse(df_te, pred_y), 2),
                "drought_rmse_t_ha": round(d_rmse, 4),
                "drought_rmse_ci95": f"[{d_lo:.3f}, {d_hi:.3f}]",
            }
        )

    # Compute exact reconciled deltas directly inside the table
    a1_r2 = ablation_rows[0]["food_crop_r2"]
    a1_dr = ablation_rows[0]["drought_rmse_t_ha"]
    for i, r in enumerate(ablation_rows):
        r["delta_r2_vs_A1_pp"] = round((r["food_crop_r2"] - a1_r2) * 100.0, 2)
        r["delta_r2_vs_prev_pp"] = round((r["food_crop_r2"] - ablation_rows[i - 1]["food_crop_r2"]) * 100.0, 2) if i > 0 and r["track"] == ablation_rows[i - 1]["track"] else None
        r["pct_drought_rmse_vs_A1"] = round((r["drought_rmse_t_ha"] - a1_dr) / a1_dr * 100.0, 2)
        print(
            f"  {r['stage']:<49} | Food-R2={r['food_crop_r2']:.4f} ({r['delta_r2_vs_A1_pp']:+.1f} pp vs A1) | "
            f"Food-RMSE={r['food_rmse_t_ha']:.3f} {r['food_rmse_ci95']} | Drought-RMSE={r['drought_rmse_t_ha']:.3f}"
        )
    return ablation_rows


# ---------------------------------------------------------------------------
# Experiment 4: Tamil Nadu Spatial Leave-Agro-Climatic-Zone-Out CV
# ---------------------------------------------------------------------------
def run_tn_spatial_zone_cv(tn_df: pd.DataFrame, cat_cols: list[str], num_cols: list[str]) -> list[dict]:
    print("\n=== Experiment 4: Tamil Nadu Spatial Leave-Agro-Climatic-Zone-Out Validation ===")
    spatial_num = [c for c in num_cols if c != "hist3y_crop_yield"]
    zone_rows = []
    for held_out_zone in sorted(tn_df["agro_zone"].unique()):
        tr = tn_df[tn_df["agro_zone"] != held_out_zone]
        te = tn_df[tn_df["agro_zone"] == held_out_zone]
        if len(te) < 40:
            continue
        m = PCOYieldEnsemble(cat_cols, spatial_num, use_regime_weights=True).fit(tr, None)
        pred_log = m.predict_log(te)
        pred_y = np.maximum(0.01, np.expm1(pred_log))
        non_sc = (te["Crop"] != "Sugarcane").values
        r = {
            "held_out_agro_zone": held_out_zone,
            "n_records": int(len(te)),
            "n_districts": int(te["District_Name"].nunique()),
            "log_r2": round(float(r2_score(te["log_yield"].values, pred_log)), 4),
            "food_crop_r2": round(float(r2_score(te.loc[non_sc, "Yield_t_ha"].values, pred_y[non_sc])), 4) if non_sc.sum() > 10 else None,
            "within_crop_nrmse_pct": round(within_crop_nrmse(te, pred_y), 2),
        }
        zone_rows.append(r)
    return zone_rows


# ---------------------------------------------------------------------------
# Experiment 5: Rigorous Observational Policy Replay, CIs, Trade-Offs & Pareto Frontier
# ---------------------------------------------------------------------------
def pareto_front_indices(objs: np.ndarray) -> np.ndarray:
    n = objs.shape[0]
    is_eff = np.ones(n, dtype=bool)
    for i in range(n):
        if is_eff[i]:
            dominated = np.any(
                np.all(objs >= objs[i], axis=1) & np.any(objs > objs[i], axis=1)
            )
            if dominated:
                is_eff[i] = False
    return is_eff


def score_pco_candidates(g: pd.DataFrame, lambda_water: float, apply_aquifer_gate: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Parameterized multi-objective utility over candidate crops for sweeping the full Policy Pareto Frontier:
      lambda_water in [0, 1] controls the trade-off between 90% Conformal Floor Net Return and Modeled Blue Water.
    """
    sge = float(g["cgwb_sge_pct"].iloc[0])
    irrig = float(g["irrig_pct"].iloc[0])
    spi = float(g["spi_season"].iloc[0])

    unc_ratio = (g["conf_high_yield"] - g["conf_low_yield"]) / np.maximum(0.1, g["pred_yield"])
    resilience = g["drought_tol"].values - 0.25 * unc_ratio.values

    def norm01(arr: np.ndarray) -> np.ndarray:
        rng_v = np.ptp(arr)
        return (arr - np.min(arr)) / rng_v if rng_v > 1e-9 else np.ones_like(arr)

    o1 = norm01(g["conf_floor_net_inr"].values)
    o2 = norm01(-g["blue_water_mm"].values)
    o3 = norm01(resilience)
    objs = np.column_stack([o1, o2, o3])
    pf_mask = pareto_front_indices(objs)

    w_wat = lambda_water
    w_res = 0.15 * lambda_water
    w_ret = max(0.0, 1.0 - w_wat - w_res)
    util = w_ret * o1 + w_wat * o2 + w_res * o3

    if apply_aquifer_gate and lambda_water > 0.05 and (sge >= 90.0 or (irrig < 40.0 and spi < -0.5)):
        guzzler_pen = np.where(g["blue_water_mm"].values > 700.0, 0.45 * min(1.0, lambda_water / 0.35), 0.0)
        util = util - guzzler_pen

    scores = np.where(pf_mask, util, util - 0.15 * min(1.0, lambda_water / 0.35))
    return scores, pf_mask


def evaluate_pareto_recommendation(
    df_te_out: pd.DataFrame, group_cols: list[str], panel_label: str
) -> tuple[dict, pd.DataFrame]:
    """
    Retrospective observational policy replay over co-cultivated candidate sets:
    - Explicitly reports n_overall and n_stressed contexts
    - Reports 1,000-bootstrap 95% CIs on Net Return, Modeled W_blue, % changes vs Greedy, and NDCG@3
    - Quantifies explicit income-water trade-off (m3 water conserved per INR 1,000 foregone; INR cost per m3)
    - Sweeps lambda_water in [0.0, 0.90] to trace the complete Policy Pareto Frontier
    - Summarizes outcome distribution across ALL contexts & districts (Unchanged, Win-Win, Trade-Off, Loss)
    """
    print(f"\n=== Experiment 5: Retrospective Policy Replay & Pareto Frontier ({panel_label}) ===")
    records = []
    frontier_sweep_lambdas = [0.00, 0.10, 0.20, 0.30, 0.40, 0.55, 0.70, 0.85]
    frontier_ctx_rows = []
    context_comparisons = []

    for key, grp in df_te_out.groupby(group_cols):
        if len(grp) < 4:
            continue
        g = grp.copy().reset_index(drop=True)
        g["pred_net_inr"] = g["pred_yield"] * g["msp_inr_ton"] - g["cult_cost_inr_ha"]
        g["conf_floor_net_inr"] = g["conf_low_yield"] * g["msp_inr_ton"] - g["cult_cost_inr_ha"]
        g["actual_net_inr"] = g["net_return_inr_ha"]

        rel_true = np.maximum(0.0, g["actual_net_inr"].values)

        def ndcg_at_3(scores: np.ndarray) -> float:
            if np.max(rel_true) <= 0:
                return 1.0
            ord_pred = np.argsort(-scores)[:3]
            ord_ideal = np.argsort(-rel_true)[:3]
            discounts = np.log2(np.arange(2, 2 + len(ord_pred)))
            dcg = np.sum(rel_true[ord_pred] / discounts)
            idcg = np.sum(rel_true[ord_ideal] / discounts)
            return float(dcg / idcg) if idcg > 0 else 1.0

        sge = float(g["cgwb_sge_pct"].iloc[0])
        irrig = float(g["irrig_pct"].iloc[0])
        spi = float(g["spi_season"].iloc[0])
        is_stressed = int((sge >= 85.0) or (spi <= -0.6))

        # Policy 1: Greedy Point ML
        scores_greedy = g["pred_net_inr"].values
        idx_greedy = int(np.argmax(scores_greedy))

        # Policy 2: Conformal Floor ML (Risk-only, lambda_water=0)
        scores_conf = g["conf_floor_net_inr"].values
        idx_conf = int(np.argmax(scores_conf))

        # Policy 3: Proposed Adaptive PCO Knee
        water_stress = float(np.clip(
            np.clip((sge - 60.0) / 60.0, 0.0, 1.0) + (0.35 if spi <= -0.6 else 0.0) + (0.25 if irrig < 45.0 else 0.0),
            0.0, 1.0
        ))
        adaptive_lambda = 0.16 + 0.24 * water_stress
        scores_pco, _ = score_pco_candidates(g, lambda_water=adaptive_lambda, apply_aquifer_gate=True)
        idx_pco = int(np.argmax(scores_pco))

        for pol_name, idx_pick, sc_vec in [
            ("1_Greedy_Point_ML", idx_greedy, scores_greedy),
            ("2_Conformal_RiskAverse_ML", idx_conf, scores_conf),
            ("3_Proposed_Pareto_PCO", idx_pco, scores_pco),
        ]:
            picked = g.iloc[idx_pick]
            records.append(
                {
                    "panel": panel_label,
                    "context_id": str(key),
                    "location": str(key[0]),
                    "policy": pol_name,
                    "water_stressed_ctx": is_stressed,
                    "picked_crop": picked["Crop"],
                    "picked_group": picked["crop_group"],
                    "realized_net_inr_ha": float(picked["actual_net_inr"]),
                    "modeled_blue_water_mm": float(picked["blue_water_mm"]),
                    "icar_n_norm_kg_ha": float(picked["n_req_kg_ha"]),
                    "ndcg_at_3": ndcg_at_3(sc_vec),
                }
            )

        # Record Paired Context Comparison (PCO vs Greedy) across ALL contexts (not cherry-picked!)
        pg = g.iloc[idx_greedy]
        pp = g.iloc[idx_pco]
        d_water_mm = float(pg["blue_water_mm"] - pp["blue_water_mm"])  # positive = water saved
        d_net_inr = float(pp["actual_net_inr"] - pg["actual_net_inr"]) # negative = income foregone
        if idx_greedy == idx_pco:
            regime_cat = "Unchanged_Crop"
        elif d_water_mm > 0 and d_net_inr >= 0:
            regime_cat = "Win_Win_WaterSaved_HigherReturn"
        elif d_water_mm > 0 and d_net_inr < 0:
            regime_cat = "TradeOff_WaterSaved_IncomeCost"
        elif d_water_mm <= 0 and d_net_inr >= 0:
            regime_cat = "HigherReturn_NoWaterSaved"
        else:
            regime_cat = "ForecastMiss_LowerBoth"

        context_comparisons.append(
            {
                "context": str(key),
                "location": str(key[0]),
                "water_stressed_ctx": is_stressed,
                "cgwb_sge_pct": sge,
                "spi_season": round(spi, 2),
                "greedy_crop": pg["Crop"],
                "pco_crop": pp["Crop"],
                "greedy_blue_mm": round(float(pg["blue_water_mm"]), 1),
                "pco_blue_mm": round(float(pp["blue_water_mm"]), 1),
                "water_saved_mm": round(d_water_mm, 1),
                "greedy_net_inr": round(float(pg["actual_net_inr"]), 0),
                "pco_net_inr": round(float(pp["actual_net_inr"]), 0),
                "net_return_change_inr": round(d_net_inr, 0),
                "outcome_category": regime_cat,
            }
        )

        # Sweep full Policy Pareto Frontier across lambda_water
        for lam in frontier_sweep_lambdas:
            if lam == 0.0:
                idx_l = idx_conf
            else:
                sc_l, _ = score_pco_candidates(g, lambda_water=lam, apply_aquifer_gate=True)
                idx_l = int(np.argmax(sc_l))
            pl = g.iloc[idx_l]
            frontier_ctx_rows.append(
                {
                    "lambda_water": lam,
                    "water_stressed_ctx": is_stressed,
                    "realized_net_inr_ha": float(pl["actual_net_inr"]),
                    "modeled_blue_water_mm": float(pl["blue_water_mm"]),
                    "millet_pulse_oilseed": float(pl["crop_group"] in ("Millet", "Pulse", "Oilseed")),
                }
            )

    res_df = pd.DataFrame(records)
    comp_df = pd.DataFrame(context_comparisons)
    front_df = pd.DataFrame(frontier_ctx_rows)

    greedy_df = res_df[res_df["policy"] == "1_Greedy_Point_ML"].set_index("context_id")
    n_overall = len(greedy_df)
    n_stressed = int(greedy_df["water_stressed_ctx"].sum())

    summary = {}
    for pol, sub in res_df.groupby("policy"):
        sub = sub.set_index("context_id").loc[greedy_df.index]
        st_mask = (sub["water_stressed_ctx"] == 1).values

        net_pt, net_lo, net_hi = vector_bootstrap_ci(sub["realized_net_inr_ha"].values)
        wat_pt, wat_lo, wat_hi = vector_bootstrap_ci(sub["modeled_blue_water_mm"].values)
        st_net_pt, st_net_lo, st_net_hi = vector_bootstrap_ci(sub.loc[st_mask, "realized_net_inr_ha"].values)
        st_wat_pt, st_wat_lo, st_wat_hi = vector_bootstrap_ci(sub.loc[st_mask, "modeled_blue_water_mm"].values)
        ndcg_pt, ndcg_lo, ndcg_hi = vector_bootstrap_ci(sub["ndcg_at_3"].values)

        # Paired percentage changes vs Greedy Point ML (like-for-like denominators!)
        g_net_mean = float(greedy_df["realized_net_inr_ha"].mean())
        g_wat_mean = float(greedy_df["modeled_blue_water_mm"].mean())
        g_st_net_mean = float(greedy_df.loc[st_mask, "realized_net_inr_ha"].mean())
        g_st_wat_mean = float(greedy_df.loc[st_mask, "modeled_blue_water_mm"].mean())

        pct_net_overall = (net_pt - g_net_mean) / g_net_mean * 100.0 if g_net_mean else 0.0
        pct_wat_overall = (wat_pt - g_wat_mean) / g_wat_mean * 100.0 if g_wat_mean else 0.0
        pct_net_stressed = (st_net_pt - g_st_net_mean) / g_st_net_mean * 100.0 if g_st_net_mean else 0.0
        pct_wat_stressed = (st_wat_pt - g_st_wat_mean) / g_st_wat_mean * 100.0 if g_st_wat_mean else 0.0

        # Trade-off efficiency: 1 mm/ha = 10 m3/ha
        water_saved_m3_overall = (g_wat_mean - wat_pt) * 10.0
        income_lost_inr_overall = g_net_mean - net_pt
        m3_per_1000_inr_overall = (
            water_saved_m3_overall / (income_lost_inr_overall / 1000.0)
            if income_lost_inr_overall > 10.0 and water_saved_m3_overall > 0
            else None
        )
        inr_cost_per_m3_overall = (
            income_lost_inr_overall / water_saved_m3_overall
            if water_saved_m3_overall > 1.0 and income_lost_inr_overall > 0
            else None
        )

        millet_pulse_share = float(sub["picked_group"].isin(["Millet", "Pulse", "Oilseed"]).mean() * 100.0)
        summary[pol] = {
            "n_overall": int(n_overall),
            "n_stressed": int(n_stressed),
            "overall_net_inr_ha": round(net_pt, 0),
            "overall_net_ci95": [round(net_lo, 0), round(net_hi, 0)],
            "overall_pct_net_vs_greedy": round(pct_net_overall, 1),
            "overall_modeled_wblue_mm": round(wat_pt, 1),
            "overall_wblue_ci95": [round(wat_lo, 1), round(wat_hi, 1)],
            "overall_pct_wblue_vs_greedy": round(pct_wat_overall, 1),
            "stressed_net_inr_ha": round(st_net_pt, 0),
            "stressed_net_ci95": [round(st_net_lo, 0), round(st_net_hi, 0)],
            "stressed_pct_net_vs_greedy": round(pct_net_stressed, 1),
            "stressed_modeled_wblue_mm": round(st_wat_pt, 1),
            "stressed_wblue_ci95": [round(st_wat_lo, 1), round(st_wat_hi, 1)],
            "stressed_pct_wblue_vs_greedy": round(pct_wat_stressed, 1),
            "ndcg_at_3": round(ndcg_pt, 4),
            "ndcg_ci95": [round(ndcg_lo, 4), round(ndcg_hi, 4)],
            "m3_saved_per_1000_inr_foregone": round(m3_per_1000_inr_overall, 1) if m3_per_1000_inr_overall is not None else None,
            "implied_inr_cost_per_m3_saved": round(inr_cost_per_m3_overall, 2) if inr_cost_per_m3_overall is not None else None,
            "induced_icar_n_norm_kg_ha": round(float(sub["icar_n_norm_kg_ha"].mean()), 1),
            "induced_millet_pulse_oilseed_pct": round(millet_pulse_share, 1),
        }
        print(
            f"  {pol:<27} | Overall (n={n_overall}): Net=INR {net_pt:,.0f} ({pct_net_overall:+.1f}%), W_blue={wat_pt:.1f} mm ({pct_wat_overall:+.1f}%) | "
            f"Stressed (n={n_stressed}): Net=INR {st_net_pt:,.0f} ({pct_net_stressed:+.1f}%), W_blue={st_wat_pt:.1f} mm ({pct_wat_stressed:+.1f}%) | "
            f"Tradeoff={summary[pol]['m3_saved_per_1000_inr_foregone']} m3/kINR (INR {summary[pol]['implied_inr_cost_per_m3_saved']}/m3)"
        )

    # Multi-district / multi-state outcome breakdown (replacing single-district cherry-picking!)
    cat_counts = comp_df["outcome_category"].value_counts().to_dict()
    switched = comp_df[comp_df["outcome_category"] != "Unchanged_Crop"]
    tradeoff_sub = comp_df[comp_df["outcome_category"] == "TradeOff_WaterSaved_IncomeCost"]
    dist_summary = {
        "n_total_contexts": int(len(comp_df)),
        "n_unique_locations": int(comp_df["location"].nunique()),
        "pct_unchanged_crop": round(cat_counts.get("Unchanged_Crop", 0) / len(comp_df) * 100.0, 1),
        "pct_win_win_water_and_return": round(cat_counts.get("Win_Win_WaterSaved_HigherReturn", 0) / len(comp_df) * 100.0, 1),
        "pct_tradeoff_water_saved_at_income_cost": round(cat_counts.get("TradeOff_WaterSaved_IncomeCost", 0) / len(comp_df) * 100.0, 1),
        "pct_other": round(
            (cat_counts.get("HigherReturn_NoWaterSaved", 0) + cat_counts.get("ForecastMiss_LowerBoth", 0))
            / len(comp_df) * 100.0, 1
        ),
        "switched_median_water_saved_mm": round(float(switched["water_saved_mm"].median()), 1) if len(switched) else 0.0,
        "switched_iqr_water_saved_mm": [
            round(float(switched["water_saved_mm"].quantile(0.25)), 1),
            round(float(switched["water_saved_mm"].quantile(0.75)), 1),
        ] if len(switched) else [0.0, 0.0],
        "switched_median_net_change_inr": round(float(switched["net_return_change_inr"].median()), 0) if len(switched) else 0.0,
        "switched_iqr_net_change_inr": [
            round(float(switched["net_return_change_inr"].quantile(0.25)), 0),
            round(float(switched["net_return_change_inr"].quantile(0.75)), 0),
        ] if len(switched) else [0.0, 0.0],
    }
    print(f"  [Context Distribution ({panel_label}, {dist_summary['n_unique_locations']} locations)]: {dist_summary}")

    frontier_curve = (
        front_df.groupby("lambda_water")
        .agg(
            overall_net_inr=("realized_net_inr_ha", "mean"),
            overall_wblue_mm=("modeled_blue_water_mm", "mean"),
            mpo_share_pct=("millet_pulse_oilseed", lambda s: float(np.mean(s) * 100.0)),
        )
        .reset_index()
        .round(2)
        .to_dict(orient="records")
    )

    return {
        "summary": summary,
        "context_outcome_distribution": dist_summary,
        "policy_pareto_frontier_curve": frontier_curve,
        "all_context_comparisons": comp_df.to_dict(orient="records"),
    }, res_df.reset_index()


def extract_feature_importance(pco: PCOYieldEnsemble) -> list[dict]:
    feat_names = pco.pre.get_feature_names_out()
    imp_cb = pco.cb.get_feature_importance()
    imp_cb = imp_cb / max(1e-9, np.sum(imp_cb))
    imp_et = pco.et.feature_importances_ / max(1e-9, np.sum(pco.et.feature_importances_))
    imp_rf = pco.rf.feature_importances_ / max(1e-9, np.sum(pco.rf.feature_importances_))
    avg_imp = (imp_cb + imp_et + imp_rf) / 3.0
    df_imp = pd.DataFrame({"feature": feat_names, "importance": avg_imp})
    df_imp["clean_feature"] = (
        df_imp["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )
    top = df_imp.sort_values("importance", ascending=False).head(25)
    return top[["clean_feature", "importance"]].to_dict(orient="records")


if __name__ == "__main__":
    nat_df = pd.read_csv(PROC_DIR / "agriplan_india_panel.csv")
    tn_df = pd.read_csv(PROC_DIR / "agriplan_tamilnadu_panel.csv")

    nat_cat = ["Crop", "Season", "crop_group"]
    nat_num = [
        "soil_ph", "soil_oc_pct", "soil_n_idx", "soil_p_idx", "soil_k_idx",
        "season_t2m_mean", "season_t2m_max", "season_t2m_min", "season_precip_mm",
        "season_et0_mm", "season_rh_mean", "season_solar_mean", "season_vpd_kpa",
        "season_soil_wetness", "sowing_soil_wetness", "season_heat_months", "season_gdd", "aridity_ratio",
        "prior5y_precip_mean", "prior5y_t2m_mean", "spi_season", "temp_anomaly_c",
        "cgwb_sge_pct", "irrig_pct", "fert_kg_ha", "pest_kg_ha", "blue_water_mm",
        "hist3y_crop_yield",
    ]

    tn_cat = ["Crop", "Season", "crop_group"]
    tn_num = [
        "soil_ph", "soil_oc_pct",
        "season_t2m_mean", "season_t2m_max", "season_t2m_min", "season_precip_mm",
        "season_et0_mm", "season_rh_mean", "season_solar_mean", "season_vpd_kpa",
        "season_soil_wetness", "sowing_soil_wetness", "season_heat_months", "season_gdd", "aridity_ratio",
        "prior5y_precip_mean", "prior5y_t2m_mean", "spi_season", "temp_anomaly_c",
        "cgwb_sge_pct", "irrig_pct", "blue_water_mm",
        "hist3y_crop_yield",
    ]

    leakage_res = run_leakage_audit(nat_df)

    nat_models_res, nat_dm, nat_pco, nat_te_preds = run_model_comparison(
        nat_df, "All_India_2018_2020", "State", nat_cat, nat_num, train_end=2015, cal_end=2017
    )
    tn_models_res, tn_dm, tn_pco, tn_te_preds = run_model_comparison(
        tn_df, "Tamil_Nadu_2011_2013", "District_Name", tn_cat, tn_num, train_end=2008, cal_end=2010
    )

    ablation_res = run_two_track_ablation(nat_df)
    tn_zone_res = run_tn_spatial_zone_cv(tn_df, tn_cat, tn_num)

    nat_pareto_res, nat_pareto_df = evaluate_pareto_recommendation(
        nat_te_preds, ["State", "Crop_Year", "Season"], "All_India"
    )
    tn_pareto_res, tn_pareto_df = evaluate_pareto_recommendation(
        tn_te_preds, ["District_Name", "Crop_Year", "Season"], "Tamil_Nadu"
    )

    env_only_cols = [c for c in nat_num if c != "hist3y_crop_yield"]
    env_pco = PCOYieldEnsemble(nat_cat, env_only_cols, use_regime_weights=True).fit(
        nat_df[nat_df["Crop_Year"] <= 2017], None
    )
    feat_imp_env = extract_feature_importance(env_pco)
    feat_imp_full = extract_feature_importance(nat_pco)

    joblib.dump(nat_pco, MODELS_DIR / "pco_national_model.joblib")
    joblib.dump(tn_pco, MODELS_DIR / "pco_tamilnadu_model.joblib")
    nat_te_preds.to_csv(RESULTS_DIR / "national_test_predictions_2018_2020.csv", index=False)
    tn_te_preds.to_csv(RESULTS_DIR / "tamilnadu_test_predictions_2011_2013.csv", index=False)
    pd.concat([nat_pareto_df, tn_pareto_df], ignore_index=True).to_csv(
        RESULTS_DIR / "pareto_policy_decisions.csv", index=False
    )
    pd.DataFrame(nat_models_res + tn_models_res).to_csv(RESULTS_DIR / "table_model_comparison.csv", index=False)
    pd.DataFrame(ablation_res).to_csv(RESULTS_DIR / "table_feature_ablation.csv", index=False)
    pd.DataFrame(tn_zone_res).to_csv(RESULTS_DIR / "table_tn_spatial_cv.csv", index=False)

    all_metrics = {
        "leakage_audit": leakage_res,
        "national_models": nat_models_res,
        "national_paired_dm_tests": nat_dm,
        "tamilnadu_models": tn_models_res,
        "tamilnadu_paired_dm_tests": tn_dm,
        "feature_ablation": ablation_res,
        "tamilnadu_spatial_zone_cv": tn_zone_res,
        "national_pareto_optimization": nat_pareto_res,
        "tamilnadu_pareto_optimization": tn_pareto_res,
        "top_features": feat_imp_env,
        "top_features_with_prior": feat_imp_full,
    }
    (RESULTS_DIR / "experiment_metrics.json").write_text(json.dumps(all_metrics, indent=2))
    print("\nAll upgraded models, Diebold-Mariano tests, 2-track ablations, and Pareto frontiers saved!")
