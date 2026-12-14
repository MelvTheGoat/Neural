"""Turn a surface history into supervised learning samples.

For a date t, the model sees the last `lookback` surfaces (t-L+1 ... t) plus
a few market features, and must predict the change of the surface over the
next `horizon` days:  y = iv[t + h] - iv[t].

Predicting the change (not the level) matters: surfaces are very persistent,
so "tomorrow = today" is already a strong forecast. A model only adds value
if it explains part of the change.

Splits are chronological. Samples whose target window would cross into the
next split are dropped so no future data leaks into training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volsurf.surface.build import SurfaceHistory

EXO_FEATURES = ["ret_1d", "ret_5d", "rv_5d", "rv_21d"]


def market_features(meta: pd.DataFrame) -> np.ndarray:
    """Spot-based features per date: returns and realised vols (annualised)."""
    logp = np.log(meta["spot"].to_numpy())
    r = np.diff(logp, prepend=logp[0])
    s = pd.Series(r)
    feats = np.column_stack(
        [
            r,
            s.rolling(5, min_periods=1).sum().to_numpy(),
            np.sqrt(252 * s.pow(2).rolling(5, min_periods=1).mean()).to_numpy(),
            np.sqrt(252 * s.pow(2).rolling(21, min_periods=1).mean()).to_numpy(),
        ]
    )
    return feats.astype(np.float32)


@dataclass
class Split:
    train: np.ndarray  # sample indices t (the "today" of each sample)
    val: np.ndarray
    test: np.ndarray


def chronological_split(n_dates: int, lookback: int, horizon: int, val_frac=0.15, test_frac=0.15):
    first = lookback - 1
    last = n_dates - 1 - horizon
    idx = np.arange(first, last + 1)
    n = len(idx)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    n_train = n - n_val - n_test
    # purge: the target of the last training sample must not reach into val
    train = idx[: max(n_train - horizon, 0)]
    val = idx[n_train : n_train + n_val - horizon]
    test = idx[n_train + n_val :]
    return Split(train, val, test)


@dataclass
class Normalizer:
    """Per-grid-point scaling, fitted on the training dates only."""

    iv_mean: np.ndarray
    iv_std: np.ndarray
    dy_std: np.ndarray
    exo_mean: np.ndarray
    exo_std: np.ndarray

    @classmethod
    def fit(cls, iv, exo, train_idx, horizon):
        hi = train_idx.max()
        iv_tr = iv[: hi + 1]
        dy = iv[train_idx + horizon] - iv[train_idx]
        return cls(
            iv_mean=iv_tr.mean(0),
            iv_std=iv_tr.std(0) + 1e-6,
            dy_std=dy.std(0) + 1e-6,
            exo_mean=exo[: hi + 1].mean(0),
            exo_std=exo[: hi + 1].std(0) + 1e-8,
        )

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: np.asarray(v, dtype=np.float32) for k, v in d.items()})


class SurfaceWindows:
    """Indexable samples: (surface window, feature window, target change, today's iv)."""

    def __init__(
        self, hist: SurfaceHistory, lookback: int = 20, horizon: int = 1, use_exo: bool = True
    ):
        self.hist = hist
        self.lookback = lookback
        self.horizon = horizon
        self.iv = hist.iv.astype(np.float32)
        feats = market_features(hist.meta)
        # use_exo=False keeps the array shape (N, 0) so models simply get no extra inputs
        self.exo = feats if use_exo else feats[:, :0]
        self.norm: Normalizer | None = None

    def fit_normalizer(self, train_idx):
        self.norm = Normalizer.fit(self.iv, self.exo, train_idx, self.horizon)
        return self.norm

    def inputs(self, idx: np.ndarray):
        """Model inputs only (works for the latest date, whose future is unknown)."""
        assert self.norm is not None, "call fit_normalizer first"
        n = self.norm
        win = idx[:, None] + np.arange(-self.lookback + 1, 1)[None, :]
        x_surf = (self.iv[win] - n.iv_mean) / n.iv_std  # (N, L, T, M)
        x_exo = (self.exo[win] - n.exo_mean) / n.exo_std  # (N, L, F)
        return x_surf.astype(np.float32), x_exo.astype(np.float32), self.iv[idx].astype(np.float32)

    def arrays(self, idx: np.ndarray):
        """Model-ready float32 arrays (inputs, target, today) for sample indices `idx`."""
        x_surf, x_exo, today = self.inputs(idx)
        y = (self.iv[idx + self.horizon] - today) / self.norm.dy_std  # (N, T, M)
        return x_surf, x_exo, y.astype(np.float32), today
