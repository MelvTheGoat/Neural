import numpy as np

from volsurf.data.simulator import MarketConfig, simulate_chain, true_surface
from volsurf.surface.build import SurfaceHistory, build_surfaces


def test_build_recovers_true_surface(tmp_path):
    cfg = MarketConfig(n_days=4, seed=12)
    chain, state = simulate_chain(cfg)
    hist = build_surfaces(chain)
    assert len(hist) == 4
    assert hist.w.shape == (4, *hist.grid.shape)
    assert np.isfinite(hist.w).all()

    truth = np.sqrt(true_surface(state, cfg, hist.grid) / hist.grid.tau[None, :, None])
    err = np.abs(hist.iv - truth)
    # inside the quoted region the rebuilt surface should be within ~0.5 vol pt
    assert np.median(err) < 0.005
    assert (hist.meta["calendar_violations"] == 0).all()

    path = hist.save(tmp_path / "surf.npz")
    again = SurfaceHistory.load(path)
    np.testing.assert_allclose(again.w, hist.w)
    assert list(again.dates) == list(hist.dates)
    assert again.grid == hist.grid
