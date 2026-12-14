"""Classical forecasting baselines.

Persistence (random walk)
    Tomorrow's surface = today's surface. Very hard to beat at a 1-day horizon.

PCA factor VAR (in the spirit of Cont and da Fonseca, 2002)
    Daily surfaces are highly correlated across the grid. Three to five
    principal components (level, skew, term structure, ...) explain almost all
    of the variation. We fit a ridge-regularised VAR(p) on the component scores
    (plus market features) to forecast their change, then map back to the grid.
"""

from __future__ import annotations

import numpy as np


class Persistence:
    name = "persistence"

    def fit(self, *args, **kwargs):
        return self

    def predict(self, iv_hist: np.ndarray, idx: np.ndarray, **kwargs) -> np.ndarray:
        return iv_hist[idx]


class PCAFactorVAR:
    name = "pca_var"

    def __init__(self, n_factors: int = 5, lags: int = 2, ridge: float = 1e-2, horizon: int = 1):
        self.n_factors = n_factors
        self.lags = lags
        self.ridge = ridge
        self.horizon = horizon

    def _scores(self, iv_hist):
        flat = iv_hist.reshape(len(iv_hist), -1)
        return (flat - self.mean_) @ self.components_.T

    def _design(self, scores, exo, idx):
        cols = [np.ones((len(idx), 1))]
        for lag in range(self.lags):
            cols.append(scores[idx - lag])
        if exo is not None:
            cols.append(exo[idx])
        return np.hstack(cols)

    def fit(
        self,
        iv_hist: np.ndarray,
        train_idx: np.ndarray,
        exo: np.ndarray | None = None,
        val_idx: np.ndarray | None = None,
    ):
        """Fit on train_idx. With val_idx, also fit a shrinkage factor alpha on the
        validation dates (like the networks), then refit on train + val."""
        self.alpha_ = 1.0
        if val_idx is not None and len(val_idx):
            self._fit(iv_hist, train_idx, exo)
            pred = self.predict(iv_hist, val_idx, exo) - iv_hist[val_idx]
            real = iv_hist[val_idx + self.horizon] - iv_hist[val_idx]
            from volsurf.training.trainer import fit_alpha

            self.alpha_ = fit_alpha(pred, real, self.horizon)
            train_idx = np.concatenate([train_idx, val_idx])
        return self._fit(iv_hist, train_idx, exo)

    def _fit(self, iv_hist, train_idx, exo):
        hi = train_idx.max()
        flat = iv_hist[: hi + 1].reshape(hi + 1, -1)
        self.mean_ = flat.mean(0)
        _, s, vt = np.linalg.svd(flat - self.mean_, full_matrices=False)
        self.components_ = vt[: self.n_factors]
        self.explained_ = (s[: self.n_factors] ** 2).sum() / (s**2).sum()

        if exo is not None:
            self.exo_mean_ = exo[: hi + 1].mean(0)
            self.exo_std_ = exo[: hi + 1].std(0) + 1e-8
            exo = (exo - self.exo_mean_) / self.exo_std_
        self.use_exo_ = exo is not None

        scores = self._scores(iv_hist)
        idx = train_idx[train_idx >= self.lags - 1]
        X = self._design(scores, exo, idx)
        Y = scores[idx + self.horizon] - scores[idx]
        A = X.T @ X + self.ridge * len(idx) * np.eye(X.shape[1])
        A[0, 0] -= self.ridge * len(idx)  # do not shrink the intercept
        self.coef_ = np.linalg.solve(A, X.T @ Y)
        return self

    def predict(self, iv_hist: np.ndarray, idx: np.ndarray, exo: np.ndarray | None = None):
        if self.use_exo_:
            exo = (exo - self.exo_mean_) / self.exo_std_
        scores = self._scores(iv_hist)
        d_scores = self._design(scores, exo if self.use_exo_ else None, idx) @ self.coef_
        d_surface = (d_scores @ self.components_).reshape(len(idx), *iv_hist.shape[1:])
        return iv_hist[idx] + self.alpha_ * d_surface
