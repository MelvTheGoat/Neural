import numpy as np
import pytest

from volsurf.surface.ssvi import ssvi_total_variance
from volsurf.surface.svi import SVIParams, durrleman_g, fit_svi, svi_g, svi_total_variance


def test_recovers_exact_svi():
    true = SVIParams(a=0.01, b=0.12, rho=-0.6, m=0.02, s=0.15)
    tau = 0.5
    k = np.linspace(-0.5, 0.3, 40)
    iv = np.sqrt(svi_total_variance(k, *true.to_array()) / tau)
    fit = fit_svi(k, iv, tau)
    assert fit.rmse_vol < 1e-5
    assert fit.butterfly_free


def test_fits_noisy_ssvi_smile():
    rng = np.random.default_rng(1)
    tau = 0.25
    k = np.linspace(-0.4, 0.15, 35)
    w = ssvi_total_variance(k, theta=0.04 * tau * 4 * 0.25, rho=-0.7, eta=1.0, gamma=0.45)
    iv = np.sqrt(w / tau) + rng.normal(0, 0.002, k.size)
    fit = fit_svi(k, iv, tau, iv_spread=np.full(k.size, 0.01))
    assert fit.rmse_vol < 0.004
    assert fit.butterfly_free


def test_penalty_removes_butterfly_arbitrage():
    # A smile with a sharp dip creates negative density if fitted exactly.
    tau = 0.1
    k = np.linspace(-0.2, 0.2, 30)
    iv = 0.2 + 0.6 * np.abs(k) - 0.08 * np.exp(-((k / 0.02) ** 2))
    fit = fit_svi(k, iv, tau)
    kk = np.linspace(-0.6, 0.6, 200)
    assert svi_g(kk, fit.params).min() > -1e-3


def test_durrleman_flat_smile_is_positive():
    k = np.linspace(-1, 1, 11)
    w = np.full_like(k, 0.04)
    g = durrleman_g(k, w, np.zeros_like(k), np.zeros_like(k))
    assert (g > 0).all()


def test_warm_start_is_used():
    true = SVIParams(a=0.02, b=0.1, rho=-0.4, m=0.0, s=0.2)
    k = np.linspace(-0.3, 0.3, 20)
    iv = np.sqrt(svi_total_variance(k, *true.to_array()) / 1.0)
    fit = fit_svi(k, iv, 1.0, init=true)
    assert fit.params.rho == pytest.approx(-0.4, abs=1e-4)
