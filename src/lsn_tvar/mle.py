"""
mle.py -- Stage 2: maximum likelihood estimation of (mu, omega, alpha) from the TVAR residuals
r_t = mu + eps_t, eps_t ~ LSN(0, omega, alpha), i.e. a three-parameter (shifted) LSN law.

Key facts used here (proved in the article):
  * the global supremum of the likelihood is +infinity when mu -> min(r) (as for the
    three-parameter lognormal, Hill 1963), so the estimator is the largest *interior local*
    maximiser (Smith 1985 regular case: the LSN density vanishes faster than any power at 0);
  * the threshold is re-parameterised as mu = r_(1) - exp(eta), which removes the constraint
    mu < r_(1) and makes the optimisation unconstrained;
  * a maximum product of spacings (MPS) estimator (Cheng and Amin 1983) is offered as an
    alternative that is always bounded.
"""

import numpy as np                                    # numerical arrays
from scipy.optimize import minimize                   # quasi-Newton / simplex optimisers
from scipy.special import log_ndtr                    # stable log Phi
from scipy.stats import norm                          # standard normal
from . import lsn                                     # LSN cdf/logpdf
_trapz = getattr(np, "trapezoid", None) or np.trapz   # trapezoidal rule (numpy >= 2 renamed trapz)


# --------------------------------------------------------------------------------------------
# Log-likelihood and score in the natural parameters (mu, omega, alpha)
# --------------------------------------------------------------------------------------------
def loglik(params, r):
    """Total log-likelihood sum_t log g(r_t - mu; omega, alpha); -inf outside the parameter space."""
    mu, omega, alpha = params                         # unpack parameters
    if omega <= 0 or np.any(r <= mu):                 # scale must be positive and every r_t > mu
        return -np.inf                                # outside the support: zero likelihood
    return float(np.sum(lsn.logpdf(r - mu, omega, alpha)))  # sum of LSN log-densities


def _mills(x):
    """W(x) = phi(x) / Phi(x), computed on the log scale for numerical stability."""
    return np.exp(np.clip(norm.logpdf(x) - log_ndtr(x), -700.0, 700.0))  # inverse Mills ratio; clip avoids overflow


def score(params, r):
    """Analytic score vector (d/dmu, d/domega, d/dalpha) of the log-likelihood (article, eq. (score))."""
    mu, omega, alpha = params                         # unpack
    y = r - mu                                        # shifted observations y_t = r_t - mu > 0
    z = np.log(y) / omega                             # z_t = log(y_t)/omega
    W = _mills(alpha * z)                             # W(alpha z_t)
    s_mu = np.sum((1.0 + (z - alpha * W) / omega) / y)  # d l / d mu
    s_om = np.sum(z ** 2 - 1.0 - alpha * z * W) / omega  # d l / d omega
    s_al = np.sum(z * W)                              # d l / d alpha
    return np.array([s_mu, s_om, s_al])               # score vector


def observed_information(params, r, h=1e-5):
    """Observed Fisher information -d^2 l / d theta d theta' by central differences of the analytic score."""
    params = np.asarray(params, dtype=float)          # float copy of the parameter vector
    H = np.zeros((3, 3))                              # Hessian container
    for j in range(3):                                # differentiate the score w.r.t. each parameter
        step = h * max(1.0, abs(params[j]))           # relative step size
        e = np.zeros(3); e[j] = step                  # perturbation direction
        H[:, j] = (score(params + e, r) - score(params - e, r)) / (2 * step)  # central difference
    H = 0.5 * (H + H.T)                               # symmetrise
    return -H                                         # observed information


# --------------------------------------------------------------------------------------------
# Re-parameterisation beta = (eta, kappa, alpha) with mu = r_(1) - exp(eta), omega = exp(kappa)
# --------------------------------------------------------------------------------------------
def _to_natural(beta, rmin):
    """Map unconstrained beta to (mu, omega, alpha)."""
    eta, kappa, alpha = beta                          # unpack
    return np.array([rmin - np.exp(eta), np.exp(kappa), alpha])  # mu < r_(1), omega > 0


def _negll_and_grad(beta, r, rmin):
    """Negative log-likelihood and its gradient in beta (chain rule from the natural score)."""
    th = _to_natural(beta, rmin)                      # natural parameters
    ll = loglik(th, r)                                # log-likelihood
    if not np.isfinite(ll):                           # numerical safeguard
        return 1e300, np.zeros(3)
    g = score(th, r)                                  # natural score
    jac = np.array([-np.exp(beta[0]), th[1], 1.0])    # d(mu,omega,alpha)/d(eta,kappa,alpha) (diagonal)
    return -ll, -(g * jac)                            # objective and gradient for minimisation


def _start_values(r, gap):
    """Moment-type starting values for (kappa, alpha) given a trial gap r_(1) - mu."""
    v = np.log(r - (r.min() - gap))                   # log(r_t - mu) ~ SN(0, omega, alpha)
    om = np.sqrt(np.mean(v ** 2))                     # E[(omega Z)^2] = omega^2 for Z ~ SN(0,1,alpha)
    d = np.clip(np.mean(v) / (om * np.sqrt(2 / np.pi)), -0.95, 0.95)  # E[omega Z] = omega b delta
    return np.log(om), d / np.sqrt(1 - d ** 2)        # (kappa0, alpha0)


def fit_lsn_ml(r, gaps=None, min_rel_gap=1e-8):
    """
    Local maximum likelihood estimator of (mu, omega, alpha).

    Multi-start BFGS over eta = log(r_(1) - mu); solutions with r_(1) - mu < min_rel_gap * sd(r)
    are treated as the spurious boundary (unbounded-likelihood) solution and discarded.
    Returns dict(theta, se, cov, loglik, converged, degenerate).
    """
    r = np.asarray(r, dtype=float)                    # residuals as float array
    rmin, s = r.min(), r.std()                        # smallest residual and scale of the data
    gaps = s * np.array([0.01, 0.05, 0.2, 0.5, 1.0, 2.0]) if gaps is None else gaps  # trial values of r_(1) - mu
    best = None                                       # best admissible local maximum so far
    for gap in gaps:                                  # multi-start loop
        k0, a0 = _start_values(r, gap)                # starting (kappa, alpha)
        beta0 = np.array([np.log(gap), k0, a0])       # starting beta
        res = minimize(_negll_and_grad, beta0, args=(r, rmin), jac=True, method="BFGS",
                       options={"gtol": 1e-6, "maxiter": 500})  # quasi-Newton maximisation
        gap_hat = np.exp(res.x[0])                    # fitted r_(1) - mu
        if not np.isfinite(res.fun) or gap_hat < min_rel_gap * s:  # discard boundary solutions
            continue
        if best is None or res.fun < best.fun:        # keep the highest admissible local maximum
            best = res
    if best is None:                                  # every start ran into the boundary
        return dict(theta=np.full(3, np.nan), se=np.full(3, np.nan), cov=np.full((3, 3), np.nan),
                    loglik=np.nan, converged=False, degenerate=True)
    theta = _to_natural(best.x, rmin)                 # natural-parameter estimate
    info = observed_information(theta, r)             # observed information matrix
    try:
        cov = np.linalg.inv(info)                     # asymptotic covariance (inverse information)
        se = np.sqrt(np.diag(cov))                    # standard errors
    except np.linalg.LinAlgError:                     # singular information (should be rare)
        cov, se = np.full((3, 3), np.nan), np.full(3, np.nan)
    return dict(theta=theta, se=se, cov=cov, loglik=-best.fun, converged=bool(best.success), degenerate=False)


# --------------------------------------------------------------------------------------------
# Maximum product of spacings (Cheng and Amin 1983): bounded alternative for threshold models
# --------------------------------------------------------------------------------------------
def _neg_mps(beta, rs, rmin):
    """Negative MPS objective -sum log(F(y_(i+1)) - F(y_(i))) with F(y_(0)) = 0 and F(y_(n+1)) = 1."""
    mu, omega, alpha = _to_natural(beta, rmin)        # natural parameters
    F = lsn.cdf(rs - mu, omega, alpha)                # cdf at the ordered observations
    D = np.diff(np.r_[0.0, F, 1.0])                   # n + 1 spacings
    return -np.sum(np.log(np.maximum(D, 1e-300)))     # guard log(0) (ties / underflow)


def fit_lsn_mps(r, start=None):
    """MPS estimator of (mu, omega, alpha); returns the natural-parameter vector."""
    rs = np.sort(np.asarray(r, dtype=float))          # order statistics
    rmin, s = rs[0], rs.std()                         # smallest value and scale
    if start is None:                                 # default start: gap of 0.2 standard deviations
        k0, a0 = _start_values(rs, 0.2 * s)
        start = np.array([np.log(0.2 * s), k0, a0])
    else:                                             # convert a natural start into beta
        start = np.array([np.log(rmin - start[0]), np.log(start[1]), start[2]])
    res = minimize(_neg_mps, start, args=(rs, rmin), method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})  # derivative-free search
    return _to_natural(res.x, rmin)                   # (mu, omega, alpha)


def profile_loglik(r, mu_grid):
    """Profile log-likelihood l_p(mu) = max_{omega, alpha} l(mu, omega, alpha) on a grid (for Figure 3)."""
    r = np.asarray(r, dtype=float)                    # data
    out = np.full(len(mu_grid), np.nan)               # profile values
    for g, mu in enumerate(mu_grid):                  # loop over grid points
        if mu >= r.min():                             # outside the admissible region
            continue
        k0, a0 = _start_values(r, r.min() - mu)       # starting values of (kappa, alpha)
        f = lambda b: -loglik([mu, np.exp(b[0]), b[1]], r)  # negative log-likelihood with mu fixed
        res = minimize(f, [k0, a0], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9})
        out[g] = -res.fun                             # profile value
    return out                                        # array of l_p(mu)


# --------------------------------------------------------------------------------------------
# Second-order (k/n) bias of the two-step estimator (Proposition 6 of the article)
# --------------------------------------------------------------------------------------------
def _score_obs(y, omega, alpha):
    """Per-observation score (s_mu, s_omega, s_alpha) as a function of y = r - mu > 0 (array, shape (3, len(y)))."""
    z = np.log(y) / omega                             # standardised log-value
    W = _mills(alpha * z)                             # W(alpha z)
    return np.vstack([(1.0 + (z - alpha * W) / omega) / y,  # s_mu
                      (z ** 2 - 1.0 - alpha * z * W) / omega,  # s_omega
                      z * W])                         # s_alpha


def lsn_expectations(omega, alpha, n_grid=6001, zmax=14.0):
    """
    Expectations under eps ~ LSN(0, omega, alpha), computed by quadrature on z = log(eps)/omega ~ SN(0,1,alpha):
      I      = E[s s']                    (expected Fisher information)
      Es1    = E[d s / d r]               (first derivative of the score w.r.t. the residual)
      Es2    = E[d^2 s / d r^2]           (second derivative)
      Es1eta = E[(d s / d r) (eps - m1)]  (covariance-type term)
    """
    z = np.linspace(-zmax, zmax, n_grid)              # quadrature nodes
    w = 2 * norm.pdf(z) * norm.cdf(alpha * z)         # SN(0,1,alpha) density at the nodes
    w = w / _trapz(w, z)                            # renormalise (removes truncation error)
    y = np.exp(omega * z)                             # eps values at the nodes
    h = 1e-4                                          # relative step for derivatives in y
    s0 = _score_obs(y, omega, alpha)                  # score
    sp = _score_obs(y * (1 + h), omega, alpha)        # score at y(1+h)
    sm = _score_obs(y * (1 - h), omega, alpha)        # score at y(1-h)
    d1 = (sp - sm) / (2 * h * y)                      # d s / d y  (= d s / d r)
    d2 = (sp - 2 * s0 + sm) / (h * y) ** 2            # d^2 s / d y^2
    E = lambda f: _trapz(f * w, z, axis=-1)         # expectation operator
    m1 = E(y)                                         # innovation mean
    I = np.array([[E(s0[i] * s0[j]) for j in range(3)] for i in range(3)])  # Fisher information
    return dict(I=I, Es1=E(d1), Es2=E(d2), Es1eta=E(d1 * (y - m1)), m1=m1, var=E((y - m1) ** 2))


def second_order_bias(theta, k, n):
    """
    Leading k/n bias of the two-step local MLE (Proposition 6):
        b = (k / 2n) I^{-1} [ sigma^2 E(d^2 s/dr^2) - E((d s/dr)(eps - m1)) ].
    Returns the bias vector for (mu, omega, alpha); the corrected estimator is theta - b.
    """
    _, omega, alpha = theta                           # only the shape parameters matter
    ex = lsn_expectations(omega, alpha)               # expectations at the estimate
    g = ex["var"] * ex["Es2"] - ex["Es1eta"]          # bracketed vector
    return (k / (2.0 * n)) * np.linalg.solve(ex["I"], g)  # I^{-1} g scaled by k / 2n
