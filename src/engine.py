"""Weighted re-implementation of the Sections 3-4 estimators, for the robustness and extension analyses.

One Engine holds every user as a design matrix [1, standardized f0-f11, treatment, exposure, visit] and
re-estimates, under any row weights (bootstrap counts, subset indicators, or 1):
  - both 2SLS benchmarks (no covariates; f0-f11 in both stages), on all users in the population
  - the naive comparison, regression adjustment, IPW, and AIPW (ATT), on treated users in the population
Weighted matrix products are computed in row chunks to cap memory.
"""
import numpy as np
import pandas as pd
from scipy.special import expit

Z_COL, D_COL, Y_COL = 13, 14, 15          # treatment, exposure, visit columns of the design matrix


class Engine:
    def __init__(self, df, features, ps_model, trim_upper, chunk=1_000_000):
        """df: all users; features: f0-f11 names; ps_model: the fitted Section 4 pipeline (scaler, logistic);
        trim_upper: the primary trimming rule (keep users with e(X) <= trim_upper)."""
        self.chunk = chunk
        scaler, logit = ps_model[0], ps_model[-1]

        # --- Design matrix, standardized with the Section 4 scaler so its coefficients are a valid start ---
        self.M = np.empty((len(df), 16))
        self.M[:, 0] = 1.0
        self.M[:, 1:13] = (df[features].to_numpy() - scaler.mean_) / scaler.scale_
        self.M[:, Z_COL], self.M[:, D_COL], self.M[:, Y_COL] = df["treatment"], df["exposure"], df["visit"]

        # --- Per-user arrays ---
        self.treat = df["treatment"].to_numpy() == 1
        self.d = self.M[:, D_COL].copy()                          # exposure
        self.y = self.M[:, Y_COL].copy()                          # visit (default outcome)
        self.conv = df["conversion"].to_numpy().astype(float)     # conversion (secondary outcome)
        self.ps = df["ps"].to_numpy()                             # Section 4 propensity scores
        self.trim_primary = self.ps <= trim_upper
        self.ones = np.ones(len(df))

        # --- Clusters: identical rows (all original columns) are one cluster, resampled together ---
        cols = features + ["treatment", "conversion", "visit", "exposure"]
        self.gid, _ = pd.factorize(pd.util.hash_pandas_object(df[cols], index=False))
        self.n_groups = int(self.gid.max()) + 1

        # --- Propensity coefficients: Section 4 fit, then refit here (same maximum) as the warm start ---
        self.beta_ps = np.r_[logit.intercept_, logit.coef_.ravel()]
        self.beta_full = self.logit_fit(self.d, self.treat.astype(float), beta0=self.beta_ps)

    # --- Weighted building blocks ---
    def _chunks(self):
        n = len(self.M)
        for s in range(0, n, self.chunk):
            yield slice(s, min(s + self.chunk, n))

    def _design(self, sl, extra):
        """Intercept + standardized f0-f11 for a chunk, plus an optional extra covariate column."""
        A = self.M[sl, :13]
        return A if extra is None else np.column_stack([A, extra[sl]])

    def wgram(self, w, y):
        """Weighted cross-product matrix of [1, f0-f11, treatment, exposure, outcome y]."""
        G = np.zeros((16, 16))
        for sl in self._chunks():
            C = np.column_stack([self.M[sl, :Y_COL], y[sl]])     # outcome column swapped in for this call
            G += C.T @ (C * w[sl, None])
        return G

    @staticmethod
    def iv_fit(G, controls):
        """Just-identified 2SLS from a weighted cross-product of [1, f0-f11, treatment, exposure, outcome]."""
        base = list(range(13)) if controls else [0]
        q, r = base + [Z_COL], base + [D_COL]                     # instruments, regressors
        return np.linalg.solve(G[np.ix_(q, r)], G[q, Y_COL])[-1]  # coefficient on exposure

    def logit_fit(self, D, w, extra=None, beta0=None, tol=1e-10, max_iter=50):
        """Weighted logistic regression by Newton's method (unpenalized maximum likelihood, like Section 4)."""
        k = 13 + (extra is not None)
        beta = np.zeros(k) if beta0 is None else beta0.astype(float).copy()
        for _ in range(max_iter):
            g, H = np.zeros(k), np.zeros((k, k))
            for sl in self._chunks():
                A = self._design(sl, extra)
                p = expit(A @ beta)
                g += A.T @ (w[sl] * (D[sl] - p))
                H += A.T @ (A * (w[sl] * p * (1 - p))[:, None])
            step = np.linalg.solve(H, g)
            beta += step
            if np.abs(step).max() < tol:
                return beta
        raise RuntimeError("Propensity model did not converge")

    def predict(self, beta, extra=None, link=None):
        out = np.empty(len(self.M))
        for sl in self._chunks():
            eta = self._design(sl, extra) @ beta
            out[sl] = expit(eta) if link == "logit" else eta
        return out

    # --- All estimators at once ---
    def fast_estimates(self, w, trim, D=None, extra=None, e=None, beta0=None, with_iv=True, y=None):
        """Naive, RA, IPW, AIPW (and both 2SLS benchmarks) for outcome y (default: visit) on the population
        `trim`, with row weights w. Refits the propensity model on the untrimmed treatment group (as in
        Section 4) unless e is given, and the linear outcome model on trimmed unexposed users (as in Section 4)."""
        D = self.d if D is None else D
        y = self.y if y is None else y
        out = {}
        if with_iv:
            G = self.wgram(w * trim, y)
            out["Unadjusted 2SLS"], out["Adjusted 2SLS (f0-f11)"] = self.iv_fit(G, False), self.iv_fit(G, True)
        if e is None:
            e = self.predict(self.logit_fit(D, w * self.treat, extra, beta0), extra, link="logit")
        # --- Outcome model: OLS of the outcome on [1, f0-f11 (, extra)] among trimmed unexposed treated users ---
        w_u = w * self.treat * trim * (D == 0)
        k = 13 + (extra is not None)
        XtX, Xty = np.zeros((k, k)), np.zeros(k)
        for sl in self._chunks():
            A = self._design(sl, extra)
            XtX += A.T @ (A * w_u[sl, None])
            Xty += A.T @ (w_u[sl] * y[sl])
        mu0 = self.predict(np.linalg.solve(XtX, Xty), extra)
        # --- ATT estimators on trimmed treated users ---
        w1, w0 = w * self.treat * trim * (D == 1), w * self.treat * trim * (D == 0)
        r = w0 * e / (1 - e)                                      # ATT weights for unexposed users
        res = y - mu0
        out["Naive"] = (w1 @ y) / w1.sum() - (w0 @ y) / w0.sum()
        out["Regression adjustment"] = (w1 @ res) / w1.sum()
        out["IPW"] = (w1 @ y) / w1.sum() - (r @ y) / r.sum()
        out["AIPW"] = (w1 @ res) / w1.sum() - (r @ res) / r.sum()
        return out
