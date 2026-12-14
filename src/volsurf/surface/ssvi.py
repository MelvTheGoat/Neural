"""Surface SVI (Gatheral and Jacquier, 2014).

Total implied variance w = sigma^2 * T as a function of log-moneyness k = ln(K/F):

    w(k, T) = theta/2 * (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2))

theta = theta(T) is the ATM total variance and phi = phi(theta) controls curvature.
We use the power-law form

    phi(theta) = eta / (theta^gamma * (1 + theta)^(1 - gamma))

The surface has no static arbitrage when theta is increasing in T and
eta * (1 + |rho|) <= 2 (with 0 < gamma <= 1/2).
"""

from __future__ import annotations

import numpy as np


def ssvi_phi(theta, eta, gamma):
    theta = np.asarray(theta, dtype=float)
    return eta / (np.power(theta, gamma) * np.power(1.0 + theta, 1.0 - gamma))


def ssvi_total_variance(k, theta, rho, eta, gamma=0.5):
    k = np.asarray(k, dtype=float)
    theta = np.asarray(theta, dtype=float)
    phi = ssvi_phi(theta, eta, gamma)
    pk = phi * k
    return 0.5 * theta * (1.0 + rho * pk + np.sqrt((pk + rho) ** 2 + 1.0 - rho**2))


def ssvi_is_arbitrage_free(rho, eta, gamma=0.5) -> bool:
    return bool(abs(rho) < 1 and eta > 0 and 0 < gamma <= 0.5 and eta * (1 + abs(rho)) <= 2.0)
