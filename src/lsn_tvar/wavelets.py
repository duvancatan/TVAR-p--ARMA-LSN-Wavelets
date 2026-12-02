"""
wavelets.py -- Wavelet least-squares estimation of time-varying AR coefficients with
nonlinear (hard/soft) thresholding, following Dahlhaus, Neumann and von Sachs (1999),
Sato, Morettin, Arantes and Amaro (2007) and Catano, Rodriguez-Caballero, Pena and Chiann (2021).

Each coefficient function is expanded as
    phi_i(u) = sum_k a_{lk}^{(i)} varphi_{lk}(u) + sum_{l <= j < J} sum_k b_{jk}^{(i)} psi_{jk}(u),
i.e. it is projected on the approximation space V_J (dimension Delta = 2^J).
"""

import warnings                                       # used to silence pywt "level too high" warnings
from functools import lru_cache                        # cache basis matrices (they depend only on T, J, wavelet)
import numpy as np                                    # numerical arrays
import pywt                                           # PyWavelets: discrete wavelet transforms


def default_resolution(T):
    """DNvS (1999) rule: J such that 2^(J-1) <= sqrt(T) < 2^J, so that Delta = 2^J coefficients per function."""
    return int(np.floor(np.log2(np.sqrt(T)))) + 1     # smallest J with sqrt(T) < 2^J


@lru_cache(maxsize=64)                                # identical (T, J, wavelet, coarse) -> reuse the basis
def wavelet_basis(T, J, wavelet="haar", coarse=0):
    """
    Evaluate the orthonormal periodised wavelet basis of V_J at u_t = t/T, t = 1..T.

    Returns
    -------
    B      : array (T, 2^J). Column order: 2^coarse scaling functions, then details level coarse..J-1.
             Normalisation: (1/M) sum_s B[s, l]^2 = 1 on the dyadic grid, i.e. int_0^1 psi^2 = 1.
    is_det : boolean array (2^J,), True for detail (thresholdable) columns.
    level  : int array (2^J,), resolution level j of each column (-1 for scaling functions).
    """
    m = int(np.ceil(np.log2(T)))                      # dyadic grid size M = 2^m >= T
    M = 2 ** m                                        # number of grid points
    with warnings.catch_warnings():                   # pywt warns when level exceeds its "max level"
        warnings.simplefilter("ignore")               # periodisation keeps the transform orthogonal anyway
        template = pywt.wavedec(np.zeros(M), wavelet, mode="periodization", level=m)  # coefficient layout
    # template[0] is the level-0 approximation (length 1), template[1+j] holds details of level j (length 2^j)
    cols, is_det, level = [], [], []                  # accumulators for the basis columns and their labels
    for k in range(2 ** coarse):                      # scaling functions varphi_{coarse,k}
        coeffs = [np.zeros_like(c) for c in template]  # all-zero coefficient set
        if coarse == 0:                               # coarse level 0: a single scaling function
            coeffs[0][0] = 1.0                        # unit approximation coefficient
            vec = _waverec(coeffs, wavelet)           # synthesise the discrete basis vector
        else:                                         # coarse level > 0: varphi_{coarse,k} spans V_coarse
            vec = _scaling_vector(M, m, coarse, k, wavelet, template)  # helper builds it
        cols.append(vec); is_det.append(False); level.append(-1)  # store as non-thresholded column
    for j in range(coarse, J):                        # detail levels coarse..J-1
        for k in range(2 ** j):                       # translations k = 0..2^j - 1
            coeffs = [np.zeros_like(c) for c in template]  # all-zero coefficient set
            coeffs[1 + j][k] = 1.0                    # unit detail coefficient psi_{jk}
            cols.append(_waverec(coeffs, wavelet))    # discrete basis vector of psi_{jk}
            is_det.append(True); level.append(j)      # mark as detail column of level j
    Bgrid = np.sqrt(M) * np.column_stack(cols)        # rescale: discrete unit vectors -> L2[0,1]-normalised functions
    idx = np.ceil(np.arange(1, T + 1) / T * M).astype(int) - 1  # grid index of u_t = t/T
    return Bgrid[idx, :], np.array(is_det), np.array(level)  # basis evaluated at the sample times


def _waverec(coeffs, wavelet):
    """Inverse periodised DWT without warnings."""
    with warnings.catch_warnings():                   # silence boundary-effect warnings
        warnings.simplefilter("ignore")
        return pywt.waverec(coeffs, wavelet, mode="periodization")  # discrete synthesis


def _scaling_vector(M, m, coarse, k, wavelet, template):
    """Discrete scaling vector varphi_{coarse,k}: inverse DWT of a unit approximation coefficient at level `coarse`."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        layout = pywt.wavedec(np.zeros(M), wavelet, mode="periodization", level=m - coarse)  # stop at level `coarse`
    coeffs = [np.zeros_like(c) for c in layout]       # zero coefficients
    coeffs[0][k] = 1.0                                # unit approximation coefficient at position k
    return _waverec(coeffs, wavelet)                  # synthesise


def design_matrix(x, p, B):
    """
    Regression design for the wavelet LS problem (DNvS 1999, eq. 2.2 with an intercept):
        x_t = c + sum_i sum_l theta_{il} B_l(t/T) x_{t-i} + eta_t,   t = p+1..T.
    Returns y (T-p,), D (T-p, 1 + p*Delta).
    """
    T = len(x)                                        # sample size
    y = x[p:]                                         # response x_t, t = p+1..T
    blocks = [np.ones((T - p, 1))]                    # first column: intercept c = mu + E[eps]
    for i in range(1, p + 1):                         # one block of Delta columns per lag
        lag = x[p - i:T - i]                          # lagged series x_{t-i}
        blocks.append(B[p:, :] * lag[:, None])        # B_l(t/T) * x_{t-i}
    return y, np.hstack(blocks)                       # stacked design matrix


def threshold(c, lam, rule="hard"):
    """Hard: c 1{|c| > lam}; soft: sign(c)(|c| - lam)_+ (Donoho and Johnstone 1994)."""
    if rule == "hard":                                # hard thresholding keeps or kills
        return c * (np.abs(c) > lam)
    if rule == "soft":                                # soft thresholding shrinks towards zero
        return np.sign(c) * np.maximum(np.abs(c) - lam, 0.0)
    if rule == "none":                                # linear (unthresholded) projection estimator
        return c
    raise ValueError("rule must be 'hard', 'soft' or 'none'")


def fit_wavelet_tvar(x, p, J=None, wavelet="haar", coarse=0, rule="hard", thr="individual"):
    """
    Two-step wavelet estimator of phi_1(.), ..., phi_p(.) (Stage 1 of the TVAR(p)-LSN procedure).

    Step 1: least squares on V_J (empirical wavelet coefficients theta_tilde).
    Step 2: nonlinear thresholding of the detail coefficients with
            individual thresholds lam = se * sqrt(2 log #J_T)  (DNvS 1999, eq. 2.3), or
            universal thresholds lam = max(se) * sqrt(2 log #J_T).

    Returns a dict with the estimated intercept, coefficients, functions on the sample grid, etc.
    """
    T = len(x)                                        # sample size
    J = default_resolution(T) if J is None else J     # resolution of the sieve space
    B, is_det, level = wavelet_basis(T, J, wavelet, coarse)  # basis on the sample grid
    D_ = B.shape[1]                                   # Delta = number of basis functions per coefficient
    y, D = design_matrix(x, p, B)                     # LS response and design
    theta, *_ = np.linalg.lstsq(D, y, rcond=None)     # empirical coefficients (LS solution)
    resid = y - D @ theta                             # LS residuals eta_hat
    n, k = D.shape                                    # effective sample size and number of regressors
    s2 = resid @ resid / (n - k)                      # residual variance (estimates Var(eps))
    cov = s2 * np.linalg.pinv(D.T @ D)                # Cov(theta_tilde) = sigma^2 (D'D)^{-1}
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))    # standard errors of the empirical coefficients
    n_det = int(is_det.sum())                         # #J_T: number of detail coefficients per function
    theta_thr = theta.copy()                          # thresholded coefficients (to be filled)
    for i in range(p):                                # loop over coefficient functions
        sl = slice(1 + i * D_, 1 + (i + 1) * D_)      # positions of phi_i's coefficients in theta
        c, s = theta[sl], se[sl]                      # coefficients and their standard errors
        lam = s * np.sqrt(2.0 * np.log(max(n_det, 2)))  # individual thresholds sigma_ijk sqrt(2 log #J_T)
        if thr == "universal":                        # universal threshold: largest standard error
            lam = np.full_like(lam, s[is_det].max() * np.sqrt(2.0 * np.log(max(n_det, 2))))
        cd = c.copy()                                 # copy of phi_i's coefficients
        cd[is_det] = threshold(c[is_det], lam[is_det], rule)  # threshold only the detail part
        theta_thr[sl] = cd                            # store
    phi_hat = np.vstack([B @ theta_thr[1 + i * D_: 1 + (i + 1) * D_] for i in range(p)])  # phi_i(t/T) on t = 1..T
    phi_ls = np.vstack([B @ theta[1 + i * D_: 1 + (i + 1) * D_] for i in range(p)])        # unthresholded version
    r_stage2 = theta[0] + np.sqrt(n / (n - k)) * resid  # variance-corrected LS residuals: c_hat + sqrt(n/(n-k)) eta_hat
    dbar = D[:, 1:].mean(axis=0)                      # average non-intercept regressor d_bar (Proposition 5)
    v_a = float(dbar @ cov[1:, 1:] @ dbar)            # Var(d_bar' theta_tilde): extra variance of mu_hat from Stage 1
    return dict(intercept=theta_thr[0], theta=theta, theta_thr=theta_thr, se=se, sigma2=s2,
                phi=phi_hat, phi_ls=phi_ls, B=B, is_det=is_det, level=level, J=J, p=p,
                r_stage2=r_stage2, v_a=v_a, kept=int(np.sum(theta_thr[1:] != 0)), n_coef=p * D_)  # summary dictionary


def tvar_residuals(x, phi):
    """r_t = x_t - sum_i phi_i(t/T) x_{t-i}, t = p+1..T: estimates of mu + eps_t (input of Stage 2)."""
    p, T = phi.shape                                  # order and sample size
    r = x[p:].copy()                                  # start from x_t
    for i in range(1, p + 1):                         # subtract each autoregressive term
        r -= phi[i - 1, p:] * x[p - i:T - i]          # phi_i(t/T) x_{t-i}
    return r                                          # residual vector of length T - p
