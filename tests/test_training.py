import numpy as np
import pandas as pd
import pytest

from volsurf.surface.build import SurfaceHistory
from volsurf.surface.grid import SurfaceGrid
from volsurf.training.dataset import SurfaceWindows, chronological_split
from volsurf.training.trainer import TrainConfig, load_checkpoint, train


@pytest.mark.parametrize("lookback,horizon", [(1, 1), (20, 1), (10, 5)])
def test_split_has_no_leakage(lookback, horizon):
    n = 500
    s = chronological_split(n, lookback, horizon)
    # every input window starts inside the data
    assert s.train.min() - lookback + 1 >= 0
    # every target date stays inside its own block
    assert s.train.max() + horizon < s.val.min()
    assert s.val.max() + horizon < s.test.min()
    assert s.test.max() + horizon <= n - 1


def _toy_history(n=300, seed=0):
    """Surfaces driven by one AR(1) factor, so there is something to learn."""
    grid = SurfaceGrid(tenors_days=(30, 91, 365), moneyness=(-0.4, -0.2, 0.0, 0.2))
    rng = np.random.default_rng(seed)
    f = np.zeros(n)
    for t in range(1, n):
        f[t] = 0.6 * f[t - 1] + rng.standard_normal()
    iv = 0.2 + 0.01 * f[:, None, None] + 0.05 * np.abs(grid.k())[None]
    w = iv**2 * grid.tau[None, :, None]
    dates = pd.bdate_range("2020-01-01", periods=n).to_numpy().astype("datetime64[D]")
    spot = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    meta = pd.DataFrame({"date": dates.astype(str), "spot": spot})
    return SurfaceHistory(grid, dates, w, meta)


def test_normalizer_uses_train_only():
    hist = _toy_history()
    win = SurfaceWindows(hist, lookback=5, horizon=1)
    split = chronological_split(len(hist), 5, 1)
    norm = win.fit_normalizer(split.train)
    np.testing.assert_allclose(norm.iv_mean, hist.iv[: split.train.max() + 1].mean(0), rtol=1e-5)


def test_training_beats_persistence_on_learnable_data(tmp_path):
    hist = _toy_history(n=600)
    cfg = TrainConfig(
        model="mlp",
        model_kwargs={"hidden": 16, "depth": 1, "use_days": 1},
        lookback=2,
        epochs=30,
        patience=30,
        lr=3e-3,
        seed=0,
    )
    res = train(hist, cfg, tmp_path, verbose=False)
    # persistence predicts zero change, so its validation MSE is mean(y^2)
    _, _, y_val, _ = res.windows.arrays(res.split.val)
    persistence_mse = float((y_val**2).mean())
    # AR(1) with phi = 0.6: the best forecast removes ~20% of the error
    assert min(h["val_mse"] for h in res.history) < 0.9 * persistence_mse

    model, cfg2, norm, grid = load_checkpoint(tmp_path / "model.pt")
    assert cfg2.model == "mlp" and grid == hist.grid


def test_ensemble_round_trip(tmp_path):
    import torch

    from volsurf.models.neural import Ensemble

    hist = _toy_history(n=200)
    cfg = TrainConfig(
        model="mlp",
        model_kwargs={"hidden": 8, "depth": 1},
        lookback=2,
        epochs=2,
        n_seeds=3,
        factors=2,
    )
    res = train(hist, cfg, tmp_path, verbose=False)
    assert isinstance(res.model.model, Ensemble) and len(res.model.model.members) == 3
    model, *_ = load_checkpoint(tmp_path / "model.pt")
    xs, xe, _, _ = res.windows.arrays(res.split.test)
    a = res.model(torch.from_numpy(xs), torch.from_numpy(xe))
    b = model(torch.from_numpy(xs), torch.from_numpy(xe))
    assert torch.allclose(a, b)


def test_walk_forward_splits_are_purged_and_ordered():
    from volsurf.evaluation.walkforward import walk_forward_splits

    for h in (1, 5, 21):
        splits = walk_forward_splits(3000, 20, h, n_folds=4)
        assert len(splits) == 4
        prev_test_end = -1
        for sp in splits:
            assert sp.train.max() + h < sp.val.min()
            assert sp.val.max() + h < sp.test.min()
            assert sp.test.min() > prev_test_end
            prev_test_end = sp.test.max()
        assert splits[-1].test.max() + h <= 2999


def test_shrinkage_drops_useless_model():
    """On pure noise, the fitted shrinkage should pull the forecast to ~persistence."""
    rng = np.random.default_rng(3)
    hist = _toy_history(n=400)
    # a random walk: changes are independent of the past, so nothing is predictable
    walk = 0.2 + np.cumsum(0.002 * rng.standard_normal(hist.w.shape), axis=0)
    hist.w[:] = np.abs(walk) ** 2 * hist.grid.tau[None, :, None]
    cfg = TrainConfig(model="mlp", model_kwargs={"hidden": 64}, lookback=3, epochs=15, lr=3e-3)
    res = train(hist, cfg, verbose=False)
    assert float(res.model.alpha) < 0.5
