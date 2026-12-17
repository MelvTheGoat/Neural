"""A synthetic options market with realistic volatility dynamics.

Why this exists
---------------
Free historical option chains are hard to get. Live sources (like Yahoo) only
give today's snapshot. To develop and test the full pipeline we need years of
daily chains, so we simulate them.

The goal is not a perfect model of the market. It is a market whose surface
moves in the ways real surfaces move, so the forecasting problem is realistic:

* Spot follows a two-factor stochastic-volatility model with jumps. Variance is
  the sum of a slow factor (months-long regimes) and a fast factor (spikes that
  fade within weeks), the usual two-factor picture of the VIX term structure.
  Spot and variance move in opposite directions (the leverage effect).
* Variance can jump up suddenly (crash days). Jumps hit the fast factor, so
  they decay with a half-life of a couple of weeks.
* The ATM term structure follows from the expected future variance, so it is
  inverted (downward sloping) after a spike and upward sloping in calm times.
* Skew and curvature have their own slow mean-reverting dynamics and react to
  spot returns, so the shape of the smile changes, not only its level.
* Each day the surface is an arbitrage-free SSVI surface. We price a listed set
  of strikes and expiries, then add bid/ask spreads and quote noise.

The output is a plain option chain table (see `volsurf.data.schema`). The rest
of the pipeline treats it exactly like real data: it has to back out forwards,
invert implied vols and fit the surface from noisy quotes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volsurf.pricing import bs_price
from volsurf.surface.ssvi import ssvi_total_variance

TRADING_DAYS = 252


@dataclass
class MarketConfig:
    start: str = "2010-01-04"
    n_days: int = 2000
    spot0: float = 4000.0
    seed: int = 7

    # slow variance factor (Heston-style CIR process)
    v0: float = 0.025
    kappa: float = 2.0  # speed of mean reversion (per year)
    theta_v: float = 0.028  # long-run variance (~17% vol)
    xi: float = 0.30  # vol of variance
    v_floor: float = 0.005  # ~7% vol floor
    rho_sv: float = -0.75  # spot/variance correlation

    # fast variance factor: spikes that fade quickly (half-life ~ 2.5 weeks)
    kappa_fast: float = 14.0
    xi_fast: float = 0.8
    rho_fast: float = -0.6

    # variance jumps (crash days), added to the fast factor
    jump_intensity: float = 1.5  # expected jumps per year
    jump_mean: float = 0.03  # mean variance jump size
    spot_jump_beta: float = -0.4  # spot log-return per unit of sqrt(variance jump)
    equity_premium: float = 0.05  # real-world drift above the risk-free rate

    # smile shape dynamics (SSVI parameters)
    skew_mean: float = -0.70
    skew_kappa: float = 8.0
    skew_vol: float = 0.35
    skew_beta: float = 2.0  # skew steepens when spot falls
    eta_mean: float = 1.1
    eta_kappa: float = 6.0
    eta_vol: float = 0.6
    gamma: float = 0.45

    # rates and dividends
    rate0: float = 0.02
    rate_kappa: float = 0.3
    rate_mean: float = 0.025
    rate_vol: float = 0.006
    div_yield: float = 0.015

    # quoting
    strike_step: float = 25.0
    quote_noise: float = 0.004  # relative noise on mids
    spread_vol_pts: float = 0.006  # half spread measured in vol points (times vega)
    tick: float = 0.05


def _third_fridays(start: pd.Timestamp, months: int) -> list[pd.Timestamp]:
    out = []
    first = pd.Timestamp(year=start.year, month=start.month, day=1)
    for m in range(months):
        d = first + pd.DateOffset(months=m)
        fridays = pd.date_range(d, d + pd.offsets.MonthEnd(0), freq="W-FRI")
        out.append(fridays[2])
    return out


def listed_expiries(date: pd.Timestamp) -> list[pd.Timestamp]:
    """Weeklies for the next 4 weeks, monthlies for 12 months, quarterlies to 2.5 years."""
    weeklies = list(pd.date_range(date + pd.Timedelta(days=1), periods=4, freq="W-FRI"))
    monthly = _third_fridays(date, 31)
    long_dated = [d for d in monthly[12:] if d.month in (3, 6, 9, 12)]
    exps = sorted(set(weeklies + monthly[:13] + long_dated))
    return [e for e in exps if (e - date).days >= 2]


def simulate_state(cfg: MarketConfig) -> pd.DataFrame:
    """Simulate the daily latent state: spot, variance, smile parameters, rate."""
    rng = np.random.default_rng(cfg.seed)
    dates = pd.bdate_range(cfg.start, periods=cfg.n_days)
    n = len(dates)
    dt = 1.0 / TRADING_DAYS
    substeps = 4
    h = dt / substeps

    spot = np.empty(n)
    var = np.empty(n)
    var_fast = np.empty(n)
    skew = np.empty(n)
    eta = np.empty(n)
    rate = np.empty(n)

    # Drift correction so that jumps do not drag the expected spot return down.
    mean_sqrt_jump = 0.5 * np.sqrt(np.pi * cfg.jump_mean)
    jump_comp = -cfg.jump_intensity * (np.exp(cfg.spot_jump_beta * mean_sqrt_jump) - 1.0)

    s, v, vf = cfg.spot0, cfg.v0, 0.0
    rho_t, eta_t, r_t = cfg.skew_mean, cfg.eta_mean, cfg.rate0
    for i in range(n):
        if i > 0:
            log_ret = 0.0
            for _ in range(substeps):
                z1, z2, z3 = rng.standard_normal(3)
                w_v = cfg.rho_sv * z1 + np.sqrt(1 - cfg.rho_sv**2) * z2
                w_f = cfg.rho_fast * z1 + np.sqrt(1 - cfg.rho_fast**2) * z3
                vp, fp = max(v, 0.0), max(vf, 0.0)
                total = vp + fp
                drift = r_t - cfg.div_yield + cfg.equity_premium + jump_comp - 0.5 * total
                log_ret += drift * h + np.sqrt(total * h) * z1
                v = v + cfg.kappa * (cfg.theta_v - vp) * h + cfg.xi * np.sqrt(vp * h) * w_v
                vf = vf - cfg.kappa_fast * fp * h + cfg.xi_fast * np.sqrt(fp * h) * w_f
            v = max(v, cfg.v_floor)
            vf = max(vf, 0.0)

            # variance jump with a matching spot drop
            if rng.random() < cfg.jump_intensity * dt:
                jump = rng.exponential(cfg.jump_mean)
                vf += jump
                log_ret += cfg.spot_jump_beta * np.sqrt(jump)

            s *= np.exp(log_ret)

            # skew: mean reverting, steepens (more negative) after down moves
            rho_t += (
                cfg.skew_kappa * (cfg.skew_mean - rho_t) * dt
                + cfg.skew_beta * log_ret * 0.5
                + cfg.skew_vol * np.sqrt(dt) * rng.standard_normal()
            )
            rho_t = float(np.clip(rho_t, -0.95, -0.2))

            # curvature: log-OU, rises with variance
            log_eta = np.log(eta_t)
            target = np.log(cfg.eta_mean) + 0.8 * (np.sqrt(v + vf) - np.sqrt(cfg.theta_v))
            log_eta += cfg.eta_kappa * (target - log_eta) * dt
            log_eta += cfg.eta_vol * np.sqrt(dt) * rng.standard_normal()
            eta_t = float(np.exp(log_eta))

            r_t += cfg.rate_kappa * (cfg.rate_mean - r_t) * dt
            r_t += cfg.rate_vol * np.sqrt(dt) * rng.standard_normal()
            r_t = max(r_t, 0.0)

        # keep SSVI free of butterfly arbitrage: eta * (1 + |rho|) <= 2
        eta_t = min(eta_t, 1.95 / (1 + abs(rho_t)))
        spot[i], var[i], var_fast[i], skew[i], eta[i], rate[i] = s, v, vf, rho_t, eta_t, r_t

    return pd.DataFrame(
        {
            "spot": spot,
            "variance": var + var_fast,
            "var_slow": var,
            "var_fast": var_fast,
            "rho": skew,
            "eta": eta,
            "rate": rate,
        },
        index=dates,
    )


def atm_total_variance(tau, v_slow, v_fast, cfg: MarketConfig):
    """Expected integrated variance E[int_0^tau (v_slow + v_fast) ds].

    Each factor relaxes exponentially to its mean (theta_v and 0), plus the
    expected contribution of future jumps.
    """
    tau = np.asarray(tau, dtype=float)
    k, kf = cfg.kappa, cfg.kappa_fast
    jump_level = cfg.jump_intensity * cfg.jump_mean / kf  # long-run mean of the fast factor
    slow = cfg.theta_v * tau + (v_slow - cfg.theta_v) * (1 - np.exp(-k * tau)) / k
    fast = jump_level * tau + (v_fast - jump_level) * (1 - np.exp(-kf * tau)) / kf
    return slow + fast


def _round_to_tick(x, tick):
    return np.round(x / tick) * tick


def simulate_chain(cfg: MarketConfig | None = None, state: pd.DataFrame | None = None):
    """Simulate a full daily option chain. Returns (chain, state)."""
    cfg = cfg or MarketConfig()
    state = simulate_state(cfg) if state is None else state
    rng = np.random.default_rng(cfg.seed + 1)

    frames = []
    for date, row in state.iterrows():
        expiries = listed_expiries(date)
        S, r, q = row.spot, row.rate, cfg.div_yield
        for exp in expiries:
            tau = (exp - date).days / 365.0
            theta = atm_total_variance(tau, row.var_slow, row.var_fast, cfg)
            atm_vol = np.sqrt(theta / tau)
            F = S * np.exp((r - q) * tau)

            # list strikes from about -4.5 to +2.5 standard deviations
            sd = atm_vol * np.sqrt(tau)
            lo = F * np.exp(-4.5 * sd)
            hi = F * np.exp(2.5 * sd)
            step = cfg.strike_step * (1 if tau < 0.25 else 2 if tau < 1 else 4)
            strikes = np.arange(np.ceil(lo / step) * step, hi + step, step)
            if strikes.size < 5:
                continue

            k = np.log(strikes / F)
            w = ssvi_total_variance(k, theta, row.rho, row.eta, cfg.gamma)
            vol = np.sqrt(w / tau)

            for opt_type, is_call in (("C", True), ("P", False)):
                fair = bs_price(S, strikes, tau, r, vol, q, is_call)
                # spread is wider for high-vega options and has a floor of one tick
                d = np.log(F / strikes) / sd + 0.5 * sd
                vega = (
                    S * np.exp(-q * tau) * np.exp(-0.5 * d * d) / np.sqrt(2 * np.pi) * np.sqrt(tau)
                )
                half_spread = np.maximum(cfg.spread_vol_pts * vega, cfg.tick)
                half_spread *= rng.uniform(0.7, 1.5, strikes.size)
                mid = fair * (1 + cfg.quote_noise * rng.standard_normal(strikes.size))
                bid = np.maximum(_round_to_tick(mid - half_spread, cfg.tick), 0.0)
                ask = np.maximum(_round_to_tick(mid + half_spread, cfg.tick), cfg.tick)

                moneyness_weight = np.exp(-0.5 * (k / sd) ** 2)
                volume = rng.poisson(2000 * moneyness_weight + 5)
                oi = rng.poisson(20000 * moneyness_weight + 50)
                frames.append(
                    pd.DataFrame(
                        {
                            "date": date,
                            "expiry": exp,
                            "strike": strikes,
                            "option_type": opt_type,
                            "bid": bid,
                            "ask": ask,
                            "volume": volume.astype(float),
                            "open_interest": oi.astype(float),
                            "underlying_price": S,
                        }
                    )
                )

    chain = pd.concat(frames, ignore_index=True)
    return chain, state


def true_surface(state: pd.DataFrame, cfg: MarketConfig, grid) -> np.ndarray:
    """The simulator's exact total variance on a grid, shape (N, T, M).

    Useful to measure how much error the surface construction itself adds.
    """
    tau = grid.tau
    k = grid.k()
    out = np.empty((len(state), *grid.shape))
    for n, row in enumerate(state.itertuples()):
        theta = atm_total_variance(tau, row.var_slow, row.var_fast, cfg)[:, None]
        out[n] = ssvi_total_variance(k, theta, row.rho, row.eta, cfg.gamma)
    return out


def oracle_forecast(state: pd.DataFrame, cfg: MarketConfig, grid, iv_today, horizon: int):
    """Best forecast possible with perfect knowledge of the hidden market state.

    Each state variable is moved to its expected value `horizon` days ahead
    (they all mean-revert exponentially), the true surface is rebuilt from it,
    and the predicted change is added to the observed surface. No real model can
    know the hidden state, so this is a ceiling on how predictable the surface is.

    state      rows aligned with iv_today (one per forecast date)
    iv_today   observed surfaces (N, T, M)
    """
    d = horizon / TRADING_DAYS
    jump_level = cfg.jump_intensity * cfg.jump_mean / cfg.kappa_fast
    k = grid.k()

    def surface(vs, vf, rho, eta):
        theta = atm_total_variance(grid.tau, vs, vf, cfg)[:, None]
        return np.sqrt(ssvi_total_variance(k, theta, rho, eta, cfg.gamma) / grid.tau[:, None])

    out = np.empty_like(iv_today)
    for n, r in enumerate(state.itertuples()):
        vs = cfg.theta_v + (r.var_slow - cfg.theta_v) * np.exp(-cfg.kappa * d)
        vf = jump_level + (r.var_fast - jump_level) * np.exp(-cfg.kappa_fast * d)
        rho = cfg.skew_mean + (r.rho - cfg.skew_mean) * np.exp(-cfg.skew_kappa * d)
        target = np.log(cfg.eta_mean) + 0.8 * (np.sqrt(vs + vf) - np.sqrt(cfg.theta_v))
        eta = np.exp(target + (np.log(r.eta) - target) * np.exp(-cfg.eta_kappa * d))
        eta = min(eta, 1.95 / (1 + abs(rho)))
        change = surface(vs, vf, rho, eta) - surface(r.var_slow, r.var_fast, r.rho, r.eta)
        out[n] = iv_today[n] + change
    return out
