"""
Project helpers for the Criteo causal analysis.

Balance (SMD), robust OLS, and 2SLS helpers.
ols_robust() and iv_2sls() return results in one common format:
    {"estimate", "se", "ci_low", "ci_high", "n", "t"}

Import from the notebook with:
    from src.helpers import smd, ols_robust, iv_2sls
"""

# ============================================================
# Imports
# ============================================================
import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels import IV2SLS


# ============================================================
# 1. Balance: standardized mean differences (SMD)
# ============================================================
def smd(df, features, group_col, weights=None):
    """
    Balance table comparing group_col == 1 vs. group_col == 0 on each feature.

    Used for:
      - Phase 1: treatment vs. control (randomization check), weights=None
      - Phase 2: exposed vs. unexposed treated users after IPW, weights=IPW weights

    Parameters
    ----------
    df : DataFrame
    features : list of str          e.g. [f"f{i}" for i in range(12)]
    group_col : str                 binary 0/1 column, e.g. "treatment" or "exposure"
    weights : array-like or None    one weight per row of df; None = equal weights

    Returns
    -------
    DataFrame indexed by feature, with columns:
      mean_1, mean_0, smd, var_ratio

    Definitions
    -----------
    smd       = (mean_1 - mean_0) / sqrt((var_1_unw + var_0_unw) / 2)
    var_ratio = var_1 / var_0
    The SMD denominator uses UNWEIGHTED variances even when weights are given,
    so before/after-weighting SMDs share a denominator and any change reflects
    the means moving, not the yardstick.
    Targets: |smd| < 0.1, var_ratio near 1 (roughly 0.5 to 2).
    """
    # --- Weights and masks as plain arrays (avoids pandas index alignment) ---
    weights = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    mask_1 = (df[group_col] == 1).to_numpy()
    mask_0 = (df[group_col] == 0).to_numpy()

    # --- Weighted means and variances per group ---
    # weighted mean:     sum(w * x) / sum(w)
    # weighted variance: sum(w * (x - weighted_mean)**2) / sum(w)
    mean_1 = np.average(df.loc[mask_1, features], axis=0, weights=weights[mask_1])
    mean_0 = np.average(df.loc[mask_0, features], axis=0, weights=weights[mask_0])

    var_1 = np.average((df.loc[mask_1, features] - mean_1)**2, axis=0, weights=weights[mask_1])
    var_0 = np.average((df.loc[mask_0, features] - mean_0)**2, axis=0, weights=weights[mask_0])

    # --- Unweighted variances per group (for the SMD denominator) ---
    var_1_unw = df.loc[mask_1, features].var(axis=0)
    var_0_unw = df.loc[mask_0, features].var(axis=0)

    # --- Assemble the table ---
    smd_values = (mean_1 - mean_0) / np.sqrt((var_1_unw + var_0_unw) / 2)
    var_ratio_values = var_1 / var_0

    table = pd.DataFrame({
        "mean_1": mean_1,
        "mean_0": mean_0,
        "smd": smd_values,
        "var_ratio": var_ratio_values
    }, index=features)

    return table


# ============================================================
# 2. Regression with heteroskedasticity-robust standard errors
# ============================================================
def ols_robust(df, y, x, alpha=0.05):
    """
    OLS of y on a constant and one regressor x, with HC1 robust SEs.

    With a binary x, the coefficient equals the difference in means of y
    between x == 1 and x == 0 (a good correctness check).

    Used for:
      - ITT:          ols_robust(df, "visit", "treatment")
      - First stage:  ols_robust(df, "exposure", "treatment")
      - Naive:        ols_robust(df_treated, "visit", "exposure")

    Returns
    -------
    dict with keys: estimate, se, ci_low, ci_high, n

    Notes
    -----
    Use sm.OLS with arrays (sm.add_constant(df[x])) rather than the formula
    interface: it uses less memory at 14M rows.
    """
    # --- Build design matrix (constant + x) and outcome vector ---
    X = sm.add_constant(df[x].astype(float))
    y_vec = df[y].astype(float)
    # --- Fit with cov_type="HC1" ---
    model = sm.OLS(y_vec, X).fit(cov_type="HC1")

    # --- Pull the x coefficient, its SE, and the CI (fit.conf_int(alpha)) ---
    coef = model.params[x]
    se = model.bse[x]
    ci = model.conf_int(alpha=alpha)
    ci_low = ci.loc[x, 0]
    ci_high = ci.loc[x, 1]

    return {
        "estimate": float(coef),
        "se": float(se),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n": int(model.nobs),
        "t": float(coef / se)
    }



# ============================================================
# 2b. Two-stage least squares (IV) with robust standard errors
# ============================================================
def iv_2sls(df, y, d, z, controls=None, alpha=0.05):
    """
    2SLS of y on endogenous d, instrumented by z, with robust (heteroskedastic) SEs.

    Returns only the coefficient on d, in the same format as ols_robust(), so it
    drops straight into the results table. The full linearmodels summary is not
    printed (its R-squared has no meaningful interpretation in IV).

    Used for:
      - Primary:   iv_2sls(df, "visit", "exposure", "treatment")
      - Secondary: iv_2sls(df, "visit", "exposure", "treatment", controls=features)

    Parameters
    ----------
    df : DataFrame
    y : str                     outcome, e.g. "visit"
    d : str                     endogenous treatment, e.g. "exposure"
    z : str                     instrument, e.g. "treatment"
    controls : list of str      exogenous covariates; enter both stages. None = none
    alpha : float               1 - confidence level

    Returns
    -------
    dict with keys: estimate, se, ci_low, ci_high, n, t
    """
    # --- Build the formula: exogenous terms outside brackets, IV inside ---
    exog = " + ".join(["1"] + list(controls or []))
    formula = f"{y} ~ {exog} + [{d} ~ {z}]"

    # --- Fit with robust standard errors ---
    model = IV2SLS.from_formula(formula, data=df).fit(cov_type="robust")

    # --- Pull the d coefficient, its SE, and the CI ---
    ci = model.conf_int(level=1 - alpha).loc[d]
    return {
        "estimate": float(model.params[d]),
        "se": float(model.std_errors[d]),
        "ci_low": float(ci["lower"]),
        "ci_high": float(ci["upper"]),
        "n": int(model.nobs),
        "t": float(model.tstats[d]),
    }


# ============================================================
# Sanity checks (run in the notebook once each function is written)
# ============================================================
# smd:
#   - Compare a group to an identical copy of itself -> smd == 0, var_ratio == 1.
#   - Shift a feature by exactly 1 SD in one group -> smd close to 1.
# ols_robust:
#   - ols_robust(df, "visit", "treatment")["estimate"] equals
#     df.groupby("treatment")["visit"].mean().diff().iloc[-1]

