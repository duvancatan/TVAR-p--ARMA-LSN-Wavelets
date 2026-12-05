"""
estimator.py -- Estimators of the TVAR(p)-LSN model.

method="joint" (default, Algorithm 1 of the article): sieve maximum likelihood. The wavelet coefficients of
    phi_1(.), ..., phi_p(.) and the LSN parameters (mu, omega, alpha) are estimated jointly by maximising the
    LSN likelihood (Fisher scoring), and the resolution J is chosen by BIC.
method="two-step" (benchmark, Algorithm 2): wavelet least squares + thresholding for phi, then local ML for
    (mu, omega, alpha) from the least-squares residuals, with the second-order bias correction.
"""

import numpy as np                                    # numerical arrays
from .wavelets import fit_wavelet_tvar                # least-squares wavelet estimator (pilot / benchmark)
from .mle import fit_lsn_ml, second_order_bias        # Stage-2 tools of the two-step benchmark
from .jointml import fit_sieve_ml, fit_joint_ml_J     # joint (sieve) maximum likelihood
from . import lsn                                     # LSN moments and random numbers


class TVARLSN:
    """TVAR(p)-LSN estimator (joint sieve ML by default)."""

    def __init__(self, p=2, J=None, wavelet="haar", method="joint", criterion="bic", rule="hard",
                 bias_correct=True):
        self.p, self.J, self.wavelet = p, J, wavelet  # AR order, resolution (None = data-driven), wavelet family
        self.method, self.criterion = method, criterion  # "joint" or "two-step"; "bic" or "aic"
        self.rule, self.bias_correct = rule, bias_correct  # options of the two-step benchmark

    # ------------------------------------------------------------------------------------------
    def fit(self, x):
        """Fit the model to the series x (1-d array)."""
        x = np.asarray(x, dtype=float)                # data as float array
        if self.method == "joint":
            if self.J is None:                        # data-driven resolution (BIC)
                f, self.ic_table_, self.fits_ = fit_sieve_ml(x, self.p, self.wavelet, criterion=self.criterion)
            else:                                     # user-fixed resolution
                f = fit_joint_ml_J(x, self.p, self.J, self.wavelet)
                self.ic_table_, self.fits_ = {}, {self.J: f}
            if f is None:
                raise RuntimeError("joint ML failed at every resolution")
            self.fit_ = f                             # selected fit
            self.J_ = f["J"]                          # selected resolution
            self.phi_ = f["phi"]                      # phi_hat_i(t/T), shape (p, T)
            self.mu_, self.omega_, self.alpha_ = f["xi"]  # innovation parameters
            self.se_ = f["se"][-3:]                   # standard errors of (mu, omega, alpha)
            self.loglik_ = f["loglik"]                # maximised log-likelihood
            self.phi_end_ = f["phi"][:, -1]           # coefficients at u = 1 (used for prediction)
            self.innov_ = f["innov"]                  # estimated innovations eps_hat_t
            return self
        # ---- two-step benchmark ------------------------------------------------------------
        st = fit_wavelet_tvar(x, self.p, self.J, self.wavelet, 0, self.rule)  # LS + thresholding
        self.stage1_ = st                             # keep Stage-1 output
        self.phi_ = st["phi"]                         # thresholded phi_hat
        f2 = fit_lsn_ml(st["r_stage2"])               # Stage 2 on variance-corrected LS residuals
        th, se = f2["theta"], f2["se"].copy()         # estimates and standard errors
        if np.all(np.isfinite(se)):                   # first-order two-step correction (Proposition 7)
            se[0] = np.sqrt(se[0] ** 2 + st["v_a"])
        n, k = len(st["r_stage2"]), 1 + st["n_coef"]  # effective sample size and sieve dimension
        self.kappa_ = np.nan                          # contamination ratio
        if np.all(np.isfinite(th)):
            self.kappa_ = np.sqrt(lsn.var(th[1], th[2]) * k / n) / lsn.ppf(0.01, th[1], th[2])[0]
            if self.bias_correct and self.kappa_ < 0.5:  # second-order correction (Proposition 8)
                th = th - second_order_bias(th, k, n)
        self.mu_, self.omega_, self.alpha_ = th       # innovation parameters
        self.se_ = se                                 # standard errors
        self.J_ = st["J"]                             # resolution
        self.phi_end_ = st["phi_ls"][:, -1]           # LS coefficients at u = 1, coherent with the residuals
        self.innov_ = st["r_stage2"] - th[0]          # estimated innovations eps_hat_t
        return self

    # ------------------------------------------------------------------------------------------
    def local_mean(self):
        """Local mean m(u) = (mu + E eps) / (1 - sum_i phi_i(u)) on t = 1..T."""
        m1 = lsn.mean(self.omega_, self.alpha_)       # innovation mean
        return (self.mu_ + m1) / (1.0 - self.phi_.sum(axis=0))

    def predictive(self, lags, q=(0.05, 0.95)):
        """
        One-step-ahead LSN predictive law given the last p observations (most recent first), with
        phi frozen at u = 1: returns (mean, lower quantile, upper quantile).
        """
        loc = self.mu_ + self.phi_end_ @ np.asarray(lags, dtype=float)  # location of the predictive law
        ql, qu = lsn.ppf(list(q), self.omega_, self.alpha_)  # LSN quantiles
        return loc + lsn.mean(self.omega_, self.alpha_), loc + ql, loc + qu

    def forecast(self, x, h=1, n_sim=2000, rng=None):
        """h-step-ahead predictive mean and 90% band by simulation (phi frozen at u = 1)."""
        rng = np.random.default_rng() if rng is None else rng  # random generator
        paths = np.empty((n_sim, h))                  # simulated future paths
        for s in range(n_sim):                        # Monte Carlo paths
            buf = np.asarray(x[-1:-self.p - 1:-1], dtype=float).copy()  # last p observations, most recent first
            for k in range(h):                        # recursion over the horizon
                new = self.mu_ + self.phi_end_ @ buf + lsn.rvs(1, self.omega_, self.alpha_, rng)[0]
                paths[s, k] = new
                buf = np.r_[new, buf[:-1]]
        return paths.mean(0), np.quantile(paths, [0.05, 0.95], axis=0)

    def summary(self):
        """Readable summary."""
        lines = [f"TVAR({self.p})-LSN  method={self.method}  wavelet={self.wavelet}  J={self.J_}"]
        for n, v, s in zip(["mu", "omega", "alpha"], [self.mu_, self.omega_, self.alpha_], self.se_):
            lines.append(f"  {n:6s} = {v: .4f}   (s.e. {s:.4f})")
        if self.method == "joint":
            lines.append(f"  log-likelihood = {self.loglik_:.2f};  information criterion by J: "
                         + ", ".join(f"{j}:{v:.1f}" for j, v in self.ic_table_.items()))
        return "\n".join(lines)
