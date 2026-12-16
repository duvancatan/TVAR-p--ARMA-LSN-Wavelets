"""
coefficients.py -- Time-varying autoregressive coefficient functions phi_i(u), u = t/T in [0, 1],
used in the Monte Carlo study of the article (Scenarios S0, S1 and S2).
"""

import numpy as np                                    # numerical arrays


def scenario_S0(u):
    """S0 (benchmark, constant coefficients): phi1 = 0.6, phi2 = 0.2 -- the classical AR(2) is correctly specified."""
    u = np.asarray(u, dtype=float)                    # rescaled time
    return np.vstack([np.full_like(u, 0.6), np.full_like(u, 0.2)])  # constant functions


def scenario_S1(u):
    """S1 (smooth, periodic; functions in the spirit of Catano et al. 2021):
    phi1(u) = 0.4 cos(3 pi u),  phi2(u) = 0.5 (0.7 sqrt(u) - 0.5 sin(1.2 pi u))."""
    u = np.asarray(u, dtype=float)                    # rescaled time as float array
    phi1 = 0.4 * np.cos(3.0 * np.pi * u)              # one and a half oscillations of the lag-1 coefficient
    phi2 = 0.5 * (0.7 * np.sqrt(u) - 0.5 * np.sin(1.2 * np.pi * u))  # non-monotone drift of the lag-2 coefficient
    return np.vstack([phi1, phi2])                    # array of shape (p, len(u)) with p = 2


def scenario_S2(u):
    """S2 (steep but Lipschitz regime change): phi1 moves from -0.4 to 0.6 through a logistic ramp
    centred at u = 0.5 with width 0.04 (Lipschitz constant 6.25); phi2(u) = 0.3 - 0.5 u (linear drift)."""
    u = np.asarray(u, dtype=float)                    # rescaled time
    phi1 = -0.4 + 1.0 / (1.0 + np.exp(-(u - 0.5) / 0.04))  # logistic ramp: -0.4 -> 0.6 around u = 0.5
    phi2 = 0.3 - 0.5 * u                              # linear drift: 0.3 -> -0.2
    return np.vstack([phi1, phi2])                    # shape (2, len(u))


SCENARIOS = {"S0": scenario_S0, "S1": scenario_S1, "S2": scenario_S2}  # registry used by the scripts


def check_local_stationarity(phi_fun, grid=2001, margin=1e-3):
    """Check Assumption A2: all roots of 1 - sum phi_i(u) z^i lie outside the unit disc for every u."""
    u = np.linspace(0.0, 1.0, grid)                   # fine grid on [0, 1]
    phis = phi_fun(u)                                 # coefficients on the grid, shape (p, grid)
    worst = np.inf                                    # smallest root modulus found so far
    for k in range(grid):                             # loop over grid points
        poly = np.r_[-phis[::-1, k], 1.0]             # coefficients of -phi_p z^p - ... - phi_1 z + 1 (highest first)
        worst = min(worst, np.min(np.abs(np.roots(poly))))  # update the smallest root modulus
    return worst > 1.0 + margin, worst                # (condition satisfied?, smallest modulus)
