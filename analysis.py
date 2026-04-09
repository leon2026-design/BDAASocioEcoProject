"""
Socioeconomic Determinants of Global Suicide Rates
====================================================
Panel regression (Fixed Effects) + Random Forest + SHAP analysis.

Output files
------------
  figures/01_distributions.png
  figures/02_correlation_heatmap.png
  figures/03_global_trend.png
  figures/04_scatter_features.png
  figures/05_ols_residuals.png
  figures/06_fe_coefficients.png
  figures/07_rf_importance.png
  figures/08_shap_beeswarm.png
  figures/09_pdp.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats

import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects, compare

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import shap

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ──────────────────────────────────────────────────────────────────────────────
DATA_FILE = "suicide_socioeconomic_extended.csv"
df = pd.read_csv(DATA_FILE)

# Log-transform GDP (economic variables are log-linear)
df["log_gdp"] = np.log(df["gdp_per_capita"])

# Drop rows with missing target or core features
CORE_FEATURES = ["log_gdp", "gini", "unemployment",
                 "health_exp_pct_gdp", "govt_health_exp_pct_gdp"]
EXTENDED_FEATURES = CORE_FEATURES + ["edu_upper_secondary_pct", "poverty_headcount_300",
                                      "alcohol_consumption"]
TARGET = "suicide_rate_age_standardized"

FEATURE_LABELS = {
    "log_gdp":                 "log(GDP per capita)",
    "gini":                    "Gini Index",
    "unemployment":            "Unemployment (%)",
    "health_exp_pct_gdp":      "Health Exp. (% GDP)",
    "govt_health_exp_pct_gdp": "Govt Health Exp. (% GDP)",
    "edu_upper_secondary_pct": "Upper Secondary Attainment (%)",
    "poverty_headcount_300":   "Poverty ($3/day, %)",
    "alcohol_consumption":     "Alcohol Consumption (L/capita)",
}

df_core = df.dropna(subset=[TARGET] + CORE_FEATURES).copy()
df_ext  = df.dropna(subset=[TARGET] + EXTENDED_FEATURES).copy()

print(f"Core dataset   : {df_core.shape[0]} rows, {df_core['country'].nunique()} countries")
print(f"Extended dataset: {df_ext.shape[0]} rows, {df_ext['country'].nunique()} countries")

# ──────────────────────────────────────────────────────────────────────────────
# 2. EDA
# ──────────────────────────────────────────────────────────────────────────────

# --- 2a. Distributions ---
cols_plot = [TARGET] + EXTENDED_FEATURES
ncols = 3
nrows = (len(cols_plot) + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(18, 5 * nrows))
for ax, col in zip(axes.flat, cols_plot):
    data = df[col].dropna()
    ax.hist(data, bins=40, edgecolor="white", color="#4C72B0")
    ax.set_title(FEATURE_LABELS.get(col, col), fontsize=9)
for ax in axes.flat[len(cols_plot):]:
    ax.set_visible(False)
plt.suptitle("Variable Distributions", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("figures/01_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/01_distributions.png")

# --- 2b. Correlation heatmap ---
corr_cols = [TARGET] + EXTENDED_FEATURES
corr = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, linewidths=0.5, ax=ax)
ax.set_title("Pearson Correlation Matrix", fontsize=12)
plt.tight_layout()
plt.savefig("figures/02_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/02_correlation_heatmap.png")

# --- 2c. Global average suicide rate trend ---
trend = df_core.groupby("Year")[TARGET].mean().reset_index()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(trend["Year"], trend[TARGET], marker="o", linewidth=2, color="#4C72B0")
ax.set_xlabel("Year")
ax.set_ylabel("Mean suicide rate (per 100k)")
ax.set_title("Global Average Age-Standardised Suicide Rate (2000–2020)")
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("figures/03_global_trend.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/03_global_trend.png")

# --- 2d. Scatter: each feature vs suicide rate ---
scatter_features = EXTENDED_FEATURES
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax, feat in zip(axes.flat, scatter_features):
    sub = df[[feat, TARGET]].dropna()
    ax.scatter(sub[feat], sub[TARGET], alpha=0.2, s=8, color="#4C72B0")
    m, b, r, p, _ = stats.linregress(sub[feat], sub[TARGET])
    xline = np.linspace(sub[feat].min(), sub[feat].max(), 200)
    ax.plot(xline, m * xline + b, color="crimson", linewidth=1.5,
            label=f"r={r:.2f}, p={'<.001' if p < .001 else f'{p:.3f}'}")
    ax.set_xlabel(FEATURE_LABELS.get(feat, feat), fontsize=9)
    ax.set_ylabel("Suicide rate" if ax in axes[:, 0] else "")
    ax.legend(fontsize=8)
for ax in axes.flat[len(scatter_features):]:
    ax.set_visible(False)
plt.suptitle("Feature vs. Suicide Rate (country-year observations)", fontsize=12)
plt.tight_layout()
plt.savefig("figures/04_scatter_features.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/04_scatter_features.png")

# ──────────────────────────────────────────────────────────────────────────────
# 3. MODEL A — OLS BASELINE (no fixed effects)
# ──────────────────────────────────────────────────────────────────────────────
X_core = sm.add_constant(df_core[CORE_FEATURES])
ols_model = sm.OLS(df_core[TARGET], X_core).fit(
    cov_type="HC3"  # heteroskedasticity-robust SEs
)
print("\n" + "=" * 60)
print("MODEL A: OLS Baseline (robust SEs)")
print("=" * 60)
print(ols_model.summary())

# Residual plot
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(ols_model.fittedvalues, ols_model.resid, alpha=0.3, s=8, color="#4C72B0")
ax.axhline(0, color="crimson", linewidth=1)
ax.set_xlabel("Fitted values")
ax.set_ylabel("Residuals")
ax.set_title("OLS Baseline — Residuals vs. Fitted")
plt.tight_layout()
plt.savefig("figures/05_ols_residuals.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/05_ols_residuals.png")

# ──────────────────────────────────────────────────────────────────────────────
# 4. MODEL B — PANEL OLS (country + year fixed effects)
# ──────────────────────────────────────────────────────────────────────────────
panel = df_core.set_index(["country", "Year"])

# Add year dummies for two-way FE
panel = panel.copy()
panel["_const"] = 1.0

fe_model = PanelOLS(
    dependent=panel[TARGET],
    exog=panel[CORE_FEATURES],
    entity_effects=True,   # country FE
    time_effects=True,     # year FE
    drop_absorbed=True
).fit(cov_type="clustered", cluster_entity=True)  # clustered SEs by country

print("\n" + "=" * 60)
print("MODEL B: Two-Way Fixed Effects (country + year FE, clustered SEs)")
print("=" * 60)
print(fe_model.summary)

# Coefficient plot (FE model)
params = fe_model.params
conf   = fe_model.conf_int()
labels_fe = {
    "log_gdp":                 "log(GDP per capita)",
    "gini":                    "Gini Index",
    "unemployment":            "Unemployment (%)",
    "health_exp_pct_gdp":      "Health Exp. (% GDP)",
    "govt_health_exp_pct_gdp": "Govt Health Exp. (% GDP)",
}
idx    = [c for c in params.index if c in labels_fe]
y_pos  = np.arange(len(idx))
colors = ["crimson" if params[c] < 0 else "#4C72B0" for c in idx]
xerr   = np.array([[params[c] - conf.loc[c, "lower"],
                     conf.loc[c, "upper"] - params[c]] for c in idx]).T

fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(y_pos, [params[c] for c in idx], xerr=xerr,
        color=colors, error_kw={"elinewidth": 1.5, "capsize": 4})
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels([labels_fe[c] for c in idx])
ax.set_xlabel("Coefficient (change in suicide rate per 100k)")
ax.set_title("Panel FE Model — Coefficient Plot (95% CI, clustered SEs)")
plt.tight_layout()
plt.savefig("figures/06_fe_coefficients.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/06_fe_coefficients.png")

# ──────────────────────────────────────────────────────────────────────────────
# 5. MODEL C — PANEL OLS extended (adds edu + poverty, smaller sample)
# ──────────────────────────────────────────────────────────────────────────────
panel_ext = df_ext.set_index(["country", "Year"])

fe_ext = PanelOLS(
    dependent=panel_ext[TARGET],
    exog=panel_ext[EXTENDED_FEATURES],
    entity_effects=True,
    time_effects=True,
    drop_absorbed=True
).fit(cov_type="clustered", cluster_entity=True)

print("\n" + "=" * 60)
print("MODEL C: Two-Way FE — Extended features (edu + poverty)")
print("=" * 60)
print(fe_ext.summary)

# ──────────────────────────────────────────────────────────────────────────────
# 6. HAUSMAN TEST (FE vs RE)
# ──────────────────────────────────────────────────────────────────────────────
re_model = RandomEffects(
    dependent=panel[TARGET],
    exog=sm.add_constant(panel[CORE_FEATURES])
).fit()

# Manual Hausman statistic
b_fe  = fe_model.params
b_re  = re_model.params.drop("const", errors="ignore")

# Align to common variables
common = b_fe.index.intersection(b_re.index)
b_fe_c = b_fe.loc[common]
b_re_c = b_re.loc[common]

diff = b_fe_c - b_re_c
cov_diff = fe_model.cov.loc[common, common] - re_model.cov.loc[common, common]

try:
    hausman_stat = float(diff @ np.linalg.pinv(cov_diff) @ diff)
    hausman_p    = 1 - stats.chi2.cdf(hausman_stat, df=len(diff))
    print(f"\nHausman test  chi2={hausman_stat:.3f}  df={len(diff)}  p={hausman_p:.4f}")
    if hausman_p < 0.05:
        print("-> Fixed Effects preferred (reject RE, p < 0.05)")
    else:
        print("-> Cannot reject Random Effects at 5%")
except np.linalg.LinAlgError:
    print("\nHausman test: covariance matrix singular — FE results are reported.")

# ──────────────────────────────────────────────────────────────────────────────
# 7. RANDOM FOREST — within-country demeaned features (mirrors FE transform)
#
# Raw features carry between-country variance that FE absorbs via fixed effects.
# Demeaning (subtracting each country's mean) leaves only within-country change,
# giving the RF the same signal the FE estimator operates on.
# ──────────────────────────────────────────────────────────────────────────────
TRAIN_CUTOFF = 2015

DM_FEATURES = [f"dm_{f}" for f in CORE_FEATURES]
DM_TARGET   = f"dm_{TARGET}"

# Split first, then compute country means from training years only.
# This prevents leakage: test-period values must not influence the means
# used to demean the training data (or vice versa).
train_raw = df_core[df_core["Year"] <  TRAIN_CUTOFF].dropna(subset=CORE_FEATURES + [TARGET])
test_raw  = df_core[df_core["Year"] >= TRAIN_CUTOFF].dropna(subset=CORE_FEATURES + [TARGET])

train_means = train_raw.groupby("country")[CORE_FEATURES + [TARGET]].mean()

train_dm = train_raw.copy()
for col in CORE_FEATURES + [TARGET]:
    train_dm[f"dm_{col}"] = train_dm[col] - train_dm["country"].map(train_means[col])

test_dm = test_raw.copy()
for col in CORE_FEATURES + [TARGET]:
    # Use training means; drops rows for countries not in training set
    test_dm[f"dm_{col}"] = test_dm[col] - test_dm["country"].map(train_means[col])
test_dm = test_dm.dropna(subset=DM_FEATURES + [DM_TARGET])

X_train_dm, y_train_dm = train_dm[DM_FEATURES].values, train_dm[DM_TARGET].values
X_test_dm,  y_test_dm  = test_dm[DM_FEATURES].values,  test_dm[DM_TARGET].values

rf_dm = RandomForestRegressor(n_estimators=500, max_features="sqrt",
                              random_state=42, n_jobs=1)
rf_dm.fit(X_train_dm, y_train_dm)
r2_test_dm = rf_dm.score(X_test_dm, y_test_dm)

# Raw RF for comparison
X_train, y_train = train_raw[CORE_FEATURES].values, train_raw[TARGET].values
X_test,  y_test  = test_raw[CORE_FEATURES].values,  test_raw[TARGET].values
rf_raw = RandomForestRegressor(n_estimators=500, max_features="sqrt",
                               random_state=42, n_jobs=1)
rf_raw.fit(X_train, y_train)
r2_test_raw = rf_raw.score(X_test, y_test)

print(f"\nRandom Forest R2 comparison (test years >= {TRAIN_CUTOFF}):")
print(f"  Raw features (country-blind)  : {r2_test_raw:.3f}")
print(f"  Demeaned features (within-FE) : {r2_test_dm:.3f}")

# Permutation importance on demeaned RF
perm = permutation_importance(rf_dm, X_test_dm, y_test_dm,
                              n_repeats=30, random_state=42, n_jobs=1)
perm_df = pd.DataFrame({
    "feature":    CORE_FEATURES,
    "importance": perm.importances_mean,
    "std":        perm.importances_std
}).sort_values("importance", ascending=True)

feature_labels = {
    "log_gdp":                 "log(GDP per capita)",
    "gini":                    "Gini Index",
    "unemployment":            "Unemployment (%)",
    "health_exp_pct_gdp":      "Health Exp. (% GDP)",
    "govt_health_exp_pct_gdp": "Govt Health Exp. (% GDP)",
}

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(perm_df["feature"].map(feature_labels), perm_df["importance"],
        xerr=perm_df["std"], color="#4C72B0",
        error_kw={"elinewidth": 1.5, "capsize": 4})
ax.set_xlabel("Mean decrease in R2 (permutation importance)")
ax.set_title("Random Forest (demeaned) — Permutation Feature Importance")
plt.tight_layout()
plt.savefig("figures/07_rf_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/07_rf_importance.png")

# ──────────────────────────────────────────────────────────────────────────────
# 8. SHAP VALUES (demeaned RF)
# ──────────────────────────────────────────────────────────────────────────────
explainer   = shap.TreeExplainer(rf_dm)
shap_values = explainer.shap_values(X_test_dm)

fig, ax = plt.subplots(figsize=(9, 5))
shap.summary_plot(shap_values, X_test_dm,
                  feature_names=[feature_labels.get(f, f) for f in CORE_FEATURES],
                  show=False)
plt.title("SHAP Beeswarm — Within-Country Feature Impact on Suicide Rate")
plt.tight_layout()
plt.savefig("figures/08_shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/08_shap_beeswarm.png")

# ──────────────────────────────────────────────────────────────────────────────
# 9. PARTIAL DEPENDENCE PLOTS (demeaned RF)
# ──────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, len(CORE_FEATURES), figsize=(20, 4))
PartialDependenceDisplay.from_estimator(
    rf_dm, X_train_dm, features=list(range(len(CORE_FEATURES))),
    feature_names=[feature_labels.get(f, f) for f in CORE_FEATURES],
    ax=axes, grid_resolution=50
)
plt.suptitle("Partial Dependence Plots (Random Forest, demeaned features)", fontsize=12)
plt.tight_layout()
plt.savefig("figures/09_pdp.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/09_pdp.png")

# ──────────────────────────────────────────────────────────────────────────────
# 10. SUMMARY TABLE
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY: Panel FE Model B (Two-Way FE, core features)")
print("=" * 60)
fe_summary = pd.DataFrame({
    "Coefficient": fe_model.params,
    "Std. Error":  fe_model.std_errors,
    "t-stat":      fe_model.tstats,
    "p-value":     fe_model.pvalues,
})
fe_summary["Significant"] = fe_summary["p-value"].apply(
    lambda p: "***" if p < .001 else ("**" if p < .01 else ("*" if p < .05 else ""))
)
print(fe_summary.to_string())
print(f"\nWithin R2  : {fe_model.rsquared_within:.4f}")
print(f"Between R2 : {fe_model.rsquared_between:.4f}")
print(f"Overall R2 : {fe_model.rsquared:.4f}")
print(f"Random Forest test R2 (raw features)     : {r2_test_raw:.4f}")
print(f"Random Forest test R2 (demeaned features): {r2_test_dm:.4f}")
print("\nAll figures saved to figures/")

# ==============================================================================
# ROBUSTNESS SECTION A — DATA QUALITY FILTER
# ==============================================================================
# Proxy for reporting completeness: keep only countries where the median
# age-standardised suicide rate >= 2.0 per 100k AND the series has >= 10 years.
# Near-zero rates signal non-reporting rather than genuine low suicide burden.
# ==============================================================================
country_stats = df_core.groupby("country")[TARGET].agg(["median", "count"])
quality_countries = country_stats[
    (country_stats["median"] >= 2.0) & (country_stats["count"] >= 10)
].index.tolist()

df_hq = df_core[df_core["country"].isin(quality_countries)].copy()
print(f"\n--- Quality filter ---")
print(f"Countries retained : {len(quality_countries)} / {df_core['country'].nunique()}")
print(f"Rows retained      : {df_hq.shape[0]} / {df_core.shape[0]}")

panel_hq = df_hq.set_index(["country", "Year"])
fe_hq = PanelOLS(
    dependent=panel_hq[TARGET],
    exog=panel_hq[CORE_FEATURES],
    entity_effects=True,
    time_effects=True,
    drop_absorbed=True
).fit(cov_type="clustered", cluster_entity=True)

print("\n=== FE Model — High-Quality Countries Only ===")
hq_summary = pd.DataFrame({
    "Coef (full)": fe_model.params.round(3),
    "Coef (HQ)":   fe_hq.params.round(3),
    "p (full)":    fe_model.pvalues.round(3),
    "p (HQ)":      fe_hq.pvalues.round(3),
})
print(hq_summary.to_string())

# ==============================================================================
# ROBUSTNESS SECTION B — LAGGED PREDICTORS (1 and 2 years)
# ==============================================================================
# Lagging breaks reverse causality: suicide_rate[t] is regressed on
# feature[t-1] (and feature[t-2]), so the predictor precedes the outcome.
# ==============================================================================
df_lag = df_core.sort_values(["country", "Year"]).copy()
for feat in CORE_FEATURES:
    df_lag[f"{feat}_lag1"] = df_lag.groupby("country")[feat].shift(1)
    df_lag[f"{feat}_lag2"] = df_lag.groupby("country")[feat].shift(2)

LAG1_FEATURES = [f"{f}_lag1" for f in CORE_FEATURES]
LAG2_FEATURES = [f"{f}_lag2" for f in CORE_FEATURES]

df_lag1 = df_lag.dropna(subset=[TARGET] + LAG1_FEATURES)
df_lag2 = df_lag.dropna(subset=[TARGET] + LAG2_FEATURES)

panel_lag1 = df_lag1.set_index(["country", "Year"])
fe_lag1 = PanelOLS(
    dependent=panel_lag1[TARGET],
    exog=panel_lag1[LAG1_FEATURES],
    entity_effects=True, time_effects=True, drop_absorbed=True
).fit(cov_type="clustered", cluster_entity=True)

panel_lag2 = df_lag2.set_index(["country", "Year"])
fe_lag2 = PanelOLS(
    dependent=panel_lag2[TARGET],
    exog=panel_lag2[LAG2_FEATURES],
    entity_effects=True, time_effects=True, drop_absorbed=True
).fit(cov_type="clustered", cluster_entity=True)

print("\n=== Lagged FE Models — Coefficient Comparison ===")
lag_summary = pd.DataFrame({
    "Feature":      CORE_FEATURES,
    "Coef t":       [fe_model.params[f] for f in CORE_FEATURES],
    "p t":          [fe_model.pvalues[f] for f in CORE_FEATURES],
    "Coef t-1":     [fe_lag1.params[f"{f}_lag1"] for f in CORE_FEATURES],
    "p t-1":        [fe_lag1.pvalues[f"{f}_lag1"] for f in CORE_FEATURES],
    "Coef t-2":     [fe_lag2.params[f"{f}_lag2"] for f in CORE_FEATURES],
    "p t-2":        [fe_lag2.pvalues[f"{f}_lag2"] for f in CORE_FEATURES],
}).set_index("Feature")
lag_summary = lag_summary.round(3)
print(lag_summary.to_string())

# Coefficient comparison plot (contemporaneous vs lag-1 vs lag-2)
fig, axes = plt.subplots(1, len(CORE_FEATURES), figsize=(20, 4), sharey=False)
feat_labels = {
    "log_gdp": "log GDP", "gini": "Gini",
    "unemployment": "Unemployment",
    "health_exp_pct_gdp": "Health Exp.",
    "govt_health_exp_pct_gdp": "Govt Health Exp.",
}
for ax, feat in zip(axes, CORE_FEATURES):
    coefs  = [fe_model.params[feat],
               fe_lag1.params[f"{feat}_lag1"],
               fe_lag2.params[f"{feat}_lag2"]]
    lowers = [fe_model.conf_int().loc[feat, "lower"],
               fe_lag1.conf_int().loc[f"{feat}_lag1", "lower"],
               fe_lag2.conf_int().loc[f"{feat}_lag2", "lower"]]
    uppers = [fe_model.conf_int().loc[feat, "upper"],
               fe_lag1.conf_int().loc[f"{feat}_lag1", "upper"],
               fe_lag2.conf_int().loc[f"{feat}_lag2", "upper"]]
    yerr = np.array([[c - l, u - c] for c, l, u in zip(coefs, lowers, uppers)]).T
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    ax.bar(["t", "t-1", "t-2"], coefs, yerr=yerr, color=colors,
           error_kw={"elinewidth": 1.5, "capsize": 4})
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(feat_labels.get(feat, feat), fontsize=9)
    ax.set_xlabel("Lag")
    if ax == axes[0]:
        ax.set_ylabel("Coefficient")
plt.suptitle("Effect of 0, 1 and 2-Year Lags on FE Estimates (95% CI)", fontsize=11)
plt.tight_layout()
plt.savefig("figures/10_lag_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: figures/10_lag_comparison.png")

# ==============================================================================
# ROBUSTNESS SECTION C — FIRST-DIFFERENCE MODEL
# ==============================================================================
# First-differencing removes all country fixed effects algebraically.
# Significant coefficients here represent short-run co-movement: when a
# country's unemployment RISES year-on-year, does its suicide rate also RISE?
# This is a stricter causality test than level FE.
# ==============================================================================
df_fd = df_core.sort_values(["country", "Year"]).copy()
for col in CORE_FEATURES + [TARGET]:
    df_fd[f"d_{col}"] = df_fd.groupby("country")[col].diff()

FD_FEATURES = [f"d_{f}" for f in CORE_FEATURES]
FD_TARGET   = f"d_{TARGET}"

df_fd = df_fd.dropna(subset=FD_FEATURES + [FD_TARGET])
print(f"\n--- First-difference dataset: {df_fd.shape[0]} rows ---")

# OLS on first differences (equivalent to FD estimator; add year dummies)
year_dummies = pd.get_dummies(df_fd["Year"], prefix="yr", drop_first=True).astype(float)
X_fd = pd.concat([df_fd[FD_FEATURES].reset_index(drop=True),
                   year_dummies.reset_index(drop=True)], axis=1)
X_fd = sm.add_constant(X_fd)
y_fd = df_fd[FD_TARGET].reset_index(drop=True)

ols_fd = sm.OLS(y_fd, X_fd).fit(
    cov_type="cluster",
    cov_kwds={"groups": df_fd["country"].reset_index(drop=True)}
)

print("\n=== First-Difference Model (year dummies, clustered SEs) ===")
fd_summary = pd.DataFrame({
    "Feature":   CORE_FEATURES,
    "FD Coef":   [ols_fd.params[f"d_{f}"] for f in CORE_FEATURES],
    "FD p":      [ols_fd.pvalues[f"d_{f}"] for f in CORE_FEATURES],
    "FE Coef":   [fe_model.params[f] for f in CORE_FEATURES],
    "FE p":      [fe_model.pvalues[f] for f in CORE_FEATURES],
}).set_index("Feature").round(3)
print(fd_summary.to_string())
print(f"FD Model R2: {ols_fd.rsquared:.4f}")

# Coefficient comparison plot: FE vs FD
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(CORE_FEATURES))
width = 0.35
fe_coefs = [fe_model.params[f] for f in CORE_FEATURES]
fd_coefs = [ols_fd.params[f"d_{f}"] for f in CORE_FEATURES]
fe_ci    = np.array([[fe_model.params[f] - fe_model.conf_int().loc[f, "lower"],
                       fe_model.conf_int().loc[f, "upper"] - fe_model.params[f]]
                      for f in CORE_FEATURES]).T
fd_ci    = np.array([[ols_fd.params[f"d_{f}"] - ols_fd.conf_int().loc[f"d_{f}", 0],
                       ols_fd.conf_int().loc[f"d_{f}", 1] - ols_fd.params[f"d_{f}"]]
                      for f in CORE_FEATURES]).T

bars1 = ax.bar(x - width/2, fe_coefs, width, label="FE (levels)",
               color="#4C72B0", yerr=fe_ci,
               error_kw={"elinewidth": 1.2, "capsize": 3})
bars2 = ax.bar(x + width/2, fd_coefs, width, label="First Difference",
               color="#DD8452", yerr=fd_ci,
               error_kw={"elinewidth": 1.2, "capsize": 3})
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xticks(x)
ax.set_xticklabels([feat_labels.get(f, f) for f in CORE_FEATURES], rotation=20, ha="right")
ax.set_ylabel("Coefficient")
ax.set_title("FE (levels) vs First-Difference Estimates (95% CI, clustered SEs)")
ax.legend()
plt.tight_layout()
plt.savefig("figures/11_fe_vs_fd.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/11_fe_vs_fd.png")

print("\nRobustness checks complete. Figures 10-11 saved.")
print("Indicators that survive all three checks (FE, lagged FE, FD) are the most credible.")
