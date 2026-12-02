"""
coefficients.py -- Time-varying autoregressive coefficient functions phi_i(u), u = t/T in [0, 1],
used in the Monte Carlo study of the article (Scenarios S1, S2 and S3).
"""

import numpy as np                                    # numerical arrays


def scenario_S0(u):
    """S0 (benchmark, constant coefficients): phi1 = 0.6, phi2 = 0.2 -- the classical AR(2) is correctly specified."""
    u = np.asarray(u, dtype=float)                    # rescaled time
    return np.vstack([np.full_like(u, 0.6), np.full_like(u, 0.2)])  # constant functions


def scenario_S1(u):
    """S1 (smooth, Lipschitz): phi1(u) = 0.5 + 0.3 cos(2 pi u), phi2(u) = -0.2 + 0.3 u."""
    u = np.asarray(u, dtype=float)                    # rescaled time as float array
    phi1 = 0.5 + 0.3 * np.cos(2.0 * np.pi * u)        # periodic smooth variation of the lag-1 coefficient
    phi2 = -0.2 + 0.3 * u                             # linear drift of the lag-2 coefficient
    return np.vstack([phi1, phi2])                    # array of shape (p, len(u)) with p = 2


def scenario_S2(u):
    """S2 (steep but Lipschitz transition): smoothed version of DNvS (1999), Example 1.
    phi1 moves from 1.69 to 1.38 through a logistic ramp centred at u = 0.6 with width 0.02
    (Lipschitz constant about 3.9); phi2 = -0.81 (complex roots of modulus 0.9)."""
    u = np.asarray(u, dtype=float)                    # rescaled time
    phi1 = 1.69 - 0.31 / (1.0 + np.exp(-(u - 0.6) / 0.02))  # logistic ramp: 1.69 -> 1.38 around u = 0.6
    phi2 = np.full_like(u, -0.81)                     # constant phi2 = -0.81 (roots of modulus 0.9)
    return np.vstack([phi1, phi2])                    # shape (2, len(u))


def scenario_S3(u):
    """S3 (robustness check, piecewise smooth with jumps at the dyadic points u = 0.25, 0.75; violates the
    Lipschitz assumption), adapted from DNvS (1999), Example 2, amplitude 1.6 instead of 1.8."""
    u = np.asarray(u, dtype=float)                    # rescaled time
    outer = 1.6 * np.cos(1.5 - np.cos(4 * np.pi * u + np.pi))        # regime used for u <= .25 and u > .75
    inner = 1.6 * np.cos(3.0 - np.cos(4 * np.pi * u + np.pi / 2))    # regime used for .25 < u <= .75
    phi1 = np.where((u > 0.25) & (u <= 0.75), inner, outer)          # glue the two regimes (two jumps)
    phi2 = np.full_like(u, -0.81)                     # constant second coefficient
    return np.vstack([phi1, phi2])                    # shape (2, len(u))


SCENARIOS = {"S0": scenario_S0, "S1": scenario_S1, "S2": scenario_S2, "S3": scenario_S3}  # registry used by the scripts


def check_local_stationarity(phi_fun, grid=2001, margin=1e-3):
    """Check Assumption A2: all roots of 1 - sum phi_i(u) z^i lie outside the unit disc for every u."""
    u = np.linspace(0.0, 1.0, grid)                   # fine grid on [0, 1]
    phis = phi_fun(u)                                 # coefficients on the grid, shape (p, grid)
    worst = np.inf                                    # smallest root modulus found so far
    for k in range(grid):                             # loop over grid points
        poly = np.r_[-phis[::-1, k], 1.0]             # coefficients of -phi_p z^p - ... - phi_1 z + 1 (highest first)
        worst = min(worst, np.min(np.abs(np.roots(poly))))  # update the smallest root modulus
    return worst > 1.0 + margin, worst                # (condition satisfied?, smallest modulus)
