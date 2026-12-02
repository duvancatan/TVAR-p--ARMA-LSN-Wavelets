"""
lsn.py -- The logarithmic skew-normal (LSN) distribution.

A positive random variable E follows LSN(0, omega, alpha) when log(E) ~ SN(0, omega, alpha),
the Azzalini (1985) skew-normal law with location 0, scale omega > 0 and shape alpha.
See Lin and Stoyanov (2009, J. Appl. Prob. 46, 909-916) for the standard case omega = 1.

Every public function below is vectorised over its first argument.
"""

import numpy as np                                    # numerical arrays and elementary functions
from scipy.special import owens_t, log_ndtr           # Owen's T function and a stable log Phi(x)
from scipy.stats import norm                          # standard normal pdf/cdf/ppf

LOG2 = np.log(2.0)                                    # constant log(2), reused in the log-density


def delta_of(alpha):
    """Return delta = alpha / sqrt(1 + alpha^2), the skewness index in (-1, 1)."""
    return alpha / np.sqrt(1.0 + alpha ** 2)          # direct formula from Azzalini (1985)


def logpdf(e, omega, alpha):
    """Log-density of LSN(0, omega, alpha) evaluated at e (returns -inf for e <= 0)."""
    e = np.asarray(e, dtype=float)                    # make sure we work with a float array
    out = np.full(e.shape, -np.inf)                   # support is (0, inf): default value -inf
    pos = e > 0                                       # boolean mask of admissible points
    z = np.log(e[pos]) / omega                        # standardised log-value z = log(e)/omega
    out[pos] = (LOG2 - np.log(omega) - np.log(e[pos])  # log(2) - log(omega) - log(e): Jacobian part
                + norm.logpdf(z)                      # + log phi(z): Gaussian kernel
                + log_ndtr(alpha * z))                # + log Phi(alpha z): skewing factor (stable)
    return out                                        # array of log-density values


def pdf(e, omega, alpha):
    """Density of LSN(0, omega, alpha)."""
    return np.exp(logpdf(e, omega, alpha))            # exponentiate the log-density


def cdf(e, omega, alpha):
    """Distribution function F(e) = Phi(z) - 2 T(z, alpha), z = log(e)/omega, e > 0."""
    e = np.asarray(e, dtype=float)                    # float array
    out = np.zeros(e.shape)                           # F(e) = 0 for e <= 0
    pos = e > 0                                       # admissible points
    z = np.log(e[pos]) / omega                        # standardised log-value
    out[pos] = norm.cdf(z) - 2.0 * owens_t(z, alpha)  # skew-normal cdf via Owen's T function
    return np.clip(out, 0.0, 1.0)                     # guard against tiny rounding outside [0,1]


def rvs(size, omega, alpha, rng=None):
    """Draw LSN(0, omega, alpha) variates with Henze's (1986) stochastic representation."""
    rng = np.random.default_rng() if rng is None else rng  # use a fresh generator if none supplied
    d = delta_of(alpha)                               # skewness index delta
    u0 = np.abs(rng.standard_normal(size))            # half-normal component |U0|
    u1 = rng.standard_normal(size)                    # independent standard normal U1
    z = d * u0 + np.sqrt(1.0 - d ** 2) * u1           # Z ~ SN(0, 1, alpha) (Henze 1986)
    return np.exp(omega * z)                          # E = exp(omega Z) ~ LSN(0, omega, alpha)


def moment(k, omega, alpha):
    """Real-order moment E[E^k] = 2 exp(k^2 omega^2 / 2) Phi(delta k omega), valid for every real k."""
    d = delta_of(alpha)                               # skewness index
    return 2.0 * np.exp(0.5 * (k * omega) ** 2) * norm.cdf(d * k * omega)  # Lin-Stoyanov Prop. 3 rescaled


def mean(omega, alpha):
    """Mean m1 of LSN(0, omega, alpha)."""
    return moment(1.0, omega, alpha)                  # first moment


def var(omega, alpha):
    """Variance m2 - m1^2 of LSN(0, omega, alpha)."""
    return moment(2.0, omega, alpha) - mean(omega, alpha) ** 2  # second central moment


def skewness(omega, alpha):
    """Pearson skewness coefficient of LSN(0, omega, alpha)."""
    m1, m2, m3 = (moment(k, omega, alpha) for k in (1.0, 2.0, 3.0))  # raw moments 1..3
    s2 = m2 - m1 ** 2                                 # variance
    return (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / s2 ** 1.5  # third standardised central moment


def ppf(q, omega, alpha):
    """Quantile function: exp(omega * SN quantile), the SN quantile obtained by root finding."""
    from scipy.optimize import brentq                  # scalar root finder (imported lazily)
    q = np.atleast_1d(np.asarray(q, dtype=float))     # vector of probabilities
    out = np.empty_like(q)                            # container for quantiles
    for i, qi in enumerate(q):                        # loop over probabilities
        f = lambda z: norm.cdf(z) - 2 * owens_t(z, alpha) - qi  # SN cdf minus target probability
        out[i] = brentq(f, -40.0, 40.0)               # SN(0,1,alpha) quantile lies well inside [-40, 40]
    return np.exp(omega * out)                        # map back to the LSN scale
