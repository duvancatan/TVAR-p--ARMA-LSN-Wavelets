"""
jointml.py -- Joint (sieve) maximum likelihood estimation of the TVAR(p)-LSN model.

For a resolution J the coefficient functions are restricted to the wavelet space V_J,
    phi_i(u) = b(u)' theta_i ,
and ALL parameters psi = (theta_1, ..., theta_p, mu, omega, alpha) are estimated by maximising the
exact conditional LSN log-likelihood
    l(psi) = sum_t log g( x_t - mu - sum_i b(t/T)' theta_i x_{t-i} ; omega, alpha ).
The maximisation uses Fisher scoring with the expected information
    I(psi) = sum_t A_t I(xi) A_t',   A_t = [[d_t, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
started from the least-squares/two-step pilot estimator and safeguarded by step halving (the
likelihood must increase and every residual must stay above mu), inside the compact parameter
space of Assumption (A3). The resolution J is chosen by the Bayesian information criterion
    BIC(J) = -2 l(psi_hat_J) + (p 2^J + 3) log n ,
so that J = 0 reproduces the constant-coefficient AR(p)-LSN model (Section 3 of the article).
"""

import warnings                                       # optimisation may emit harmless warnings
import numpy as np                                    # numerical arrays
from . import lsn                                     # LSN log-density
from .wavelets import wavelet_basis, design_matrix, default_resolution  # sieve basis and design
from .mle import fit_lsn_ml, _score_obs, lsn_expectations  # pilot ML, per-observation score, information

OMEGA_BOUNDS = (0.05, 5.0)                             # compact parameter space for omega (Assumption A3)
ALPHA_MAX = 10.0                                       # |alpha| <= ALPHA_MAX (Assumption A3)


def _loglik(y, Dz, theta, xi):
    """Joint conditional log-likelihood; -inf outside the parameter space or if some residual <= mu."""
    mu, omega, alpha = xi                             # innovation parameters
    if not (OMEGA_BOUNDS[0] < omega < OMEGA_BOUNDS[1] and abs(alpha) < ALPHA_MAX):  # compact space
        return -np.inf
    r = y - Dz @ theta                                # r_t = x_t - sum_i phi_i(t/T) x_{t-i}
    if np.any(r <= mu):                               # every innovation r_t - mu must be positive
        return -np.inf
    return float(np.sum(lsn.logpdf(r - mu, omega, alpha)))  # sum of LSN log-densities


def _information(Dz, xi, n):
    """Expected Fisher information of psi = (theta, mu, omega, alpha): sum_t A_t I(xi) A_t'."""
    I = lsn_expectations(xi[1], xi[2], n_grid=2001)["I"]  # 3x3 information of one LSN observation
    k = Dz.shape[1]                                   # number of wavelet coefficients
    H = np.zeros((k + 3, k + 3))                      # full information matrix
    H[:k, :k] = I[0, 0] * (Dz.T @ Dz)                 # theta-theta block: i_mumu sum_t d_t d_t'
    H[:k, k:] = np.outer(Dz.sum(axis=0), I[0, :])     # theta-xi block: sum_t d_t I_{mu,.}
    H[k:, :k] = H[:k, k:].T                           # symmetry
    H[k:, k:] = n * I                                 # xi-xi block: n I(xi)
    return H


def fit_joint_ml_J(x, p, J, wavelet="haar", maxit=200, tol=1e-7):
    """
    Joint ML at a fixed resolution J.

    Returns dict with theta (wavelet coefficients, p*2^J), xi = (mu, omega, alpha), phi (p, T) on t = 1..T,
    loglik, k (number of free parameters), n, cov (inverse expected information), se, iterations, converged.
    """
    x = np.asarray(x, dtype=float)                    # data
    T = len(x)                                        # sample size
    B, _, _ = wavelet_basis(T, J, wavelet, 0)         # basis of V_J evaluated at t/T
    y, D = design_matrix(x, p, B)                     # response and design (first column: intercept)
    n = len(y)                                        # effective sample size
    # ---- pilot: least squares + local ML of xi on variance-corrected residuals (consistent start)
    th_ls, *_ = np.linalg.lstsq(D, y, rcond=None)     # LS coefficients (intercept first)
    e = y - D @ th_ls                                 # LS residuals
    kls = D.shape[1]                                  # number of LS regressors
    r0 = th_ls[0] + np.sqrt(n / max(n - kls, 1)) * e  # variance-corrected residuals ~ mu + eps_t
    xi = fit_lsn_ml(r0)["theta"].copy()               # pilot (mu, omega, alpha)
    Dz = D[:, 1:]                                     # wavelet regressors only: mu plays the role of the intercept
    theta = th_ls[1:].copy()                          # pilot wavelet coefficients
    if not np.all(np.isfinite(xi)):                   # pilot failed: give up at this J
        return None
    xi[1] = np.clip(xi[1], *(b * f for b, f in zip(OMEGA_BOUNDS, (1.01, 0.99))))  # move pilot inside the space
    xi[2] = np.clip(xi[2], -0.99 * ALPHA_MAX, 0.99 * ALPHA_MAX)
    L = _loglik(y, Dz, theta, xi)                     # pilot log-likelihood
    if not np.isfinite(L):
        return None
    k = Dz.shape[1]                                   # number of wavelet coefficients
    it, converged = 0, False                          # iteration counter and flag
    for it in range(1, maxit + 1):                    # Fisher scoring iterations
        r = y - Dz @ theta                            # current residuals
        s = _score_obs(r - xi[0], xi[1], xi[2])       # per-observation score (s_mu, s_omega, s_alpha), shape (3, n)
        grad = np.r_[Dz.T @ s[0], s.sum(axis=1)]      # score of psi: (sum s_mu d_t, sum s_mu, sum s_omega, sum s_alpha)
        H = _information(Dz, xi, n)                   # expected information
        step = np.linalg.solve(H, grad)               # Fisher scoring direction
        lam = 1.0                                     # step length
        while lam > 1e-8:                             # step halving
            th_new, xi_new = theta + lam * step[:k], xi + lam * step[k:]  # candidate
            L_new = _loglik(y, Dz, th_new, xi_new)    # its log-likelihood
            if L_new > L:                             # accept only ascent steps inside the space
                break
            lam /= 2.0
        if lam <= 1e-8:                               # no ascent possible: local maximum reached
            converged = True
            break
        gain = L_new - L                              # improvement
        theta, xi, L = th_new, xi_new, L_new          # update
        if gain < tol:                                # converged
            converged = True
            break
    H = _information(Dz, xi, n)                       # information at the estimate
    cov = np.linalg.inv(H)                            # asymptotic covariance of psi_hat
    Dl = B.shape[1]                                   # 2^J basis functions per coefficient
    phi = np.vstack([B @ theta[i * Dl:(i + 1) * Dl] for i in range(p)])  # phi_hat_i(t/T)
    innov = y - Dz @ theta - xi[0]                    # estimated innovations eps_hat_t (all > 0)
    return dict(theta=theta, xi=xi, phi=phi, loglik=L, k=k + 3, n=n, J=J, B=B, cov=cov, innov=innov,
                se=np.sqrt(np.clip(np.diag(cov), 0, None)), iterations=it, converged=converged)


def fit_sieve_ml(x, p=2, wavelet="haar", Jmax=None, criterion="bic", patience=2):
    """
    Sieve ML with data-driven resolution: fit J = 0, 1, ..., Jmax and return the fit minimising
    BIC (or AIC). The search stops after `patience` consecutive increases of the criterion.
    Returns (best_fit, table, fits): table maps J -> criterion value and fits maps J -> fit
    (fits[0] is the constant-coefficient AR(p)-LSN model estimated by ML).
    """
    x = np.asarray(x, dtype=float)                    # data
    Jmax = default_resolution(len(x)) if Jmax is None else Jmax  # DNvS resolution as the upper bound
    best, table, worse, fits = None, {}, 0, {}        # best fit, criterion values, counter, all fits
    with warnings.catch_warnings():                   # silence numerical warnings of the optimiser
        warnings.simplefilter("ignore")
        for J in range(0, Jmax + 1):                  # increasing resolution
            f = fit_joint_ml_J(x, p, J, wavelet)      # joint ML at J
            if f is None:                             # failed fit: skip this J
                continue
            pen = np.log(f["n"]) if criterion == "bic" else 2.0  # BIC or AIC penalty per parameter
            ic = -2.0 * f["loglik"] + pen * f["k"]    # information criterion
            table[J], fits[J] = ic, f                 # store
            if best is None or ic < best[0]:          # new best
                best, worse = (ic, f), 0
            else:                                     # criterion increased
                worse += 1
                if worse >= patience:                 # early stop
                    break
    return (best[1] if best else None), table, fits


def efficiency_vs_ls(omega, alpha):
    """
    Asymptotic variance ratio Var(LS)/Var(ML) for the slope (wavelet) coefficients: sigma^2 * i_mumu >= 1,
    where i_mumu = E[s_mu^2] is the Fisher information on location of one LSN observation (Proposition 4).
    """
    ex = lsn_expectations(omega, alpha)               # expectations under LSN(0, omega, alpha)
    return float(ex["var"] * ex["I"][0, 0])           # sigma^2 i_mumu (Cramer-Rao: >= 1, = 1 only if Gaussian)
