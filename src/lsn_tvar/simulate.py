"""
simulate.py -- Simulation of the TVAR(p)-LSN process

    x_{t,T} = mu + sum_{i=1}^p phi_i(t/T) x_{t-i,T} + eps_t,   eps_t iid LSN(0, omega, alpha).
"""

import numpy as np                                    # numerical arrays
from . import lsn                                     # LSN random number generator and moments


def simulate_tvar_lsn(T, phi_fun, mu, omega, alpha, burn=500, rng=None, T_scale=None):
    """
    Simulate one path of length T.

    Parameters
    ----------
    T       : sample size.
    phi_fun : callable u -> array (p, len(u)) with the coefficient functions on [0, 1].
    mu      : location (threshold) parameter.
    omega, alpha : LSN scale and shape parameters.
    burn    : burn-in length run with the coefficients frozen at phi(0), so that the
              initial values come (approximately) from the stationary AR(p) law at u = 0,
              as required in Dahlhaus, Neumann and von Sachs (1999, Sec. 1).
    rng     : numpy Generator for reproducibility.
    T_scale : length that defines rescaled time, u_t = min(t / T_scale, 1). Default T_scale = T.
              With T_scale < T the observations t > T_scale use the frozen coefficients phi(1), the
              convention phi_i(u) = phi_i(1) for u > 1 used for out-of-sample forecasting (Section 4).

    Returns
    -------
    x   : array (T,) simulated series.
    eps : array (T,) innovations actually used for t = 1..T.
    """
    rng = np.random.default_rng() if rng is None else rng  # default generator
    T_scale = T if T_scale is None else T_scale       # length defining rescaled time
    u = np.minimum(np.arange(1, T + 1) / T_scale, 1.0)  # rescaled time u_t = min(t/T_scale, 1)
    phi = phi_fun(u)                                  # coefficient matrix, shape (p, T)
    p = phi.shape[0]                                  # autoregressive order
    phi0 = phi_fun(np.array([0.0]))[:, 0]             # coefficients at u = 0 for the burn-in
    m1 = lsn.mean(omega, alpha)                       # innovation mean E[eps]
    x0 = (mu + m1) / (1.0 - phi0.sum())               # stationary mean at u = 0 (start value)
    buf = np.full(p, x0)                              # last p values, most recent first
    for _ in range(burn):                             # burn-in loop (coefficients frozen at u = 0)
        new = mu + phi0 @ buf + lsn.rvs(1, omega, alpha, rng)[0]  # one AR(p) step
        buf = np.r_[new, buf[:-1]]                    # shift the buffer
    eps = lsn.rvs(T, omega, alpha, rng)               # innovations for the observed stretch
    x = np.empty(T)                                   # container for the observed series
    for t in range(T):                                # main recursion over t = 1..T (0-based index)
        x[t] = mu + phi[:, t] @ buf + eps[t]          # x_t = mu + sum_i phi_i(t/T) x_{t-i} + eps_t
        buf = np.r_[x[t], buf[:-1]]                   # update the lag buffer
    return x, eps                                     # series and its innovations
