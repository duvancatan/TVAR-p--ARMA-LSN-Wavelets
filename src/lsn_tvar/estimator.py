"""
estimator.py -- Complete two-stage estimator of the TVAR(p)-LSN model

    Stage 1: wavelet least squares + nonlinear thresholding for phi_1(.), ..., phi_p(.)
    Stage 2: local maximum likelihood for (mu, omega, alpha) from the Stage-1 residuals.
"""

import numpy as np                                    # numerical arrays
from .wavelets import fit_wavelet_tvar, tvar_residuals  # Stage 1 tools
from .mle import fit_lsn_ml, fit_lsn_mps, second_order_bias  # Stage 2 tools
from . import lsn                                     # LSN moments


class TVARLSN:
    """Two-stage estimator; mirrors Algorithm 1 of the article."""

    def __init__(self, p=2, J=None, wavelet="haar", coarse=0, rule="hard", thr="individual", method="ml",
                 resid="ls", bias_correct=True):
        self.p, self.J, self.wavelet = p, J, wavelet  # AR order, resolution, wavelet family
        self.coarse, self.rule, self.thr = coarse, rule, thr  # coarse level, threshold rule and type
        self.method = method                          # "ml" (local ML) or "mps" (product of spacings)
        self.bias_correct = bias_correct              # apply Proposition 6 when kappa_hat < 0.5
        self.resid = resid                            # "ls": variance-corrected LS residuals (default);
                                                      # "thr": residuals from the thresholded phi_hat

    def fit(self, x):
        """Fit the model to the series x (1-d array)."""
        x = np.asarray(x, dtype=float)                # data as float array
        self.stage1_ = fit_wavelet_tvar(x, self.p, self.J, self.wavelet, self.coarse, self.rule, self.thr)  # Stage 1
        self.phi_ = self.stage1_["phi"]               # estimated coefficient functions on t = 1..T
        if self.resid == "ls":                        # Stage-2 input: c_hat + sqrt(n/(n-k)) * LS residuals
            self.resid_ = self.stage1_["r_stage2"]
        else:                                         # alternative: r_t = x_t - sum phi_hat_i x_{t-i}
            self.resid_ = tvar_residuals(x, self.phi_)
        if self.method == "ml":                       # Stage 2 by local maximum likelihood
            self.stage2_ = fit_lsn_ml(self.resid_)
        else:                                         # Stage 2 by maximum product of spacings
            th = fit_lsn_mps(self.resid_)
            self.stage2_ = dict(theta=th, se=np.full(3, np.nan), cov=np.full((3, 3), np.nan),
                                loglik=np.nan, converged=True, degenerate=False)
        if self.method == "ml" and np.all(np.isfinite(self.stage2_["cov"])):  # two-step correction (Proposition 5):
            cov = self.stage2_["cov"].copy()          # only Var(mu_hat) is inflated, by v_a, to first order
            cov[0, 0] += self.stage1_["v_a"]
            self.stage2_["cov"], self.stage2_["se"] = cov, np.sqrt(np.diag(cov))
        th = self.stage2_["theta"]                    # two-step estimate (mu, omega, alpha)
        n, k = len(self.resid_), 1 + self.stage1_["n_coef"]  # effective sample size and sieve dimension
        self.kappa_ = np.nan                          # contamination ratio (eq. kappa), NaN if Stage 2 failed
        self.theta_bc_ = th.copy()                    # bias-corrected estimate (default: unchanged)
        if np.all(np.isfinite(th)):
            self.kappa_ = np.sqrt(lsn.var(th[1], th[2]) * k / n) / lsn.ppf(0.01, th[1], th[2])[0]
            if self.bias_correct and self.kappa_ < 0.5:  # Algorithm 1, step 5: correct only for small kappa
                self.theta_bc_ = th - second_order_bias(th, k, n)  # Proposition 6
                th = self.theta_bc_                   # report the corrected values
        self.mu_, self.omega_, self.alpha_ = th       # point estimates
        self.innov_ = self.resid_ - self.mu_          # estimated innovations eps_hat_t (should be > 0)
        return self                                   # allow chaining

    def local_mean(self):
        """Local mean m(u) = (mu + E eps) / (1 - sum_i phi_i(u)) of the approximating stationary process."""
        m1 = lsn.mean(self.omega_, self.alpha_)       # innovation mean
        return (self.mu_ + m1) / (1.0 - self.phi_.sum(axis=0))  # evaluated on t = 1..T

    def forecast(self, x, h=1, n_sim=2000, rng=None):
        """
        h-step-ahead predictive mean and 90% interval by simulation, freezing phi at u = 1
        (convention phi(u) = phi(1) for u > 1). The least-squares fit is used because it is the fit whose
        residuals define the Stage-2 likelihood; the thresholded phi_hat is used for inference on phi(.).
        """
        rng = np.random.default_rng() if rng is None else rng  # random generator
        phi1 = self.stage1_["phi_ls"][:, -1]          # LS coefficients at u = 1: the fit that produced the residuals
        paths = np.empty((n_sim, h))                  # simulated future paths
        for s in range(n_sim):                        # loop over Monte Carlo paths
            buf = np.asarray(x[-1:-self.p - 1:-1], dtype=float).copy()  # last p observations, most recent first
            for k in range(h):                        # recursion over the horizon
                e = lsn.rvs(1, self.omega_, self.alpha_, rng)[0]  # future innovation
                new = self.mu_ + phi1 @ buf + e       # one-step recursion
                paths[s, k] = new                     # store
                buf = np.r_[new, buf[:-1]]            # update lags
        return paths.mean(0), np.quantile(paths, [0.05, 0.95], axis=0)  # mean and 90% band

    def summary(self):
        """Readable summary of the Stage-2 estimates."""
        names = ["mu", "omega", "alpha"]              # parameter labels
        lines = [f"TVAR({self.p})-LSN  wavelet={self.wavelet}  J={self.stage1_['J']}  "
                 f"kept {self.stage1_['kept']}/{self.stage1_['n_coef']} wavelet coefficients"]
        est = [self.mu_, self.omega_, self.alpha_]   # reported (possibly bias-corrected) estimates
        for n, v, s in zip(names, est, self.stage2_["se"]):  # one line per parameter
            lines.append(f"  {n:6s} = {v: .4f}   (s.e. {s:.4f})")
        lines.append(f"  kappa_hat = {self.kappa_:.3f}  (bias correction {'applied' if self.bias_correct and self.kappa_ < 0.5 else 'not applied'})")
        return "\n".join(lines)                       # multi-line string
