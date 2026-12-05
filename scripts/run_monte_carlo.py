"""
run_monte_carlo.py -- Monte Carlo study of Section 4 of the article (extended version).

Design: scenarios S0 (constant AR), S1, S2, S3  x  T in {512, 1024, 2048, 4096}  x  innovation sets P1, P2, P3;
R replications each. Each replication simulates N = T + H observations (H = T/8) with rescaled time
u_t = min(t/T, 1), i.e. the coefficients stay at phi(1) after the estimation sample (convention of Section 4.1),
fits every model on the first T observations and evaluates one-step-ahead forecasts on the last H.

Competing models (all of order p = 2):
  AR-N         classical AR(p) with constant coefficients, OLS, Gaussian predictive law;
  AR-LSN       constant-coefficient AR(p) with LSN innovations, estimated by maximum likelihood (J = 0);
  TVAR-N       wavelet TVAR(p) (Haar, least squares + hard thresholding) with Gaussian predictive law;
  TVAR-LSN-2S  two-step benchmark: wavelet LS + local ML on residuals (+ bias correction, BC);
  TVAR-LSN     the proposed estimator (Algorithm 1): joint sieve maximum likelihood of the wavelet
               coefficients and (mu, omega, alpha), resolution J chosen by BIC.
Recorded per replication: ISE of phi_1, phi_2 (Stage-1 variants and constant AR), Stage-2 estimates and
standard errors (two-step, BC, AR-LSN, oracle) and forecast scores (RMSE relative to the infeasible oracle
forecast, 90% interval coverage, interval score, log score).
Usage:  python scripts/run_monte_carlo.py --reps 200 --workers 2
"""

import argparse                                       # command-line options
import os, sys, time                                  # paths, interpreter, timing
import warnings                                       # silence harmless numerical warnings in workers
from multiprocessing import Pool                      # parallel replications
import numpy as np                                    # numerical arrays
import pandas as pd                                   # tabular results
from scipy.stats import norm                          # Gaussian predictive law

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))  # make the package importable
from lsn_tvar import lsn, coefficients as C, simulate as S  # model components
from lsn_tvar.wavelets import fit_wavelet_tvar, design_matrix  # Stage 1
from lsn_tvar.mle import fit_lsn_ml, second_order_bias  # two-step benchmark
from lsn_tvar.jointml import fit_sieve_ml             # joint sieve maximum likelihood (proposed)

PARAMS = {"P1": dict(mu=1.0, omega=0.5, alpha=2.0),   # right-skewed log-scale, light LSN tail
          "P2": dict(mu=1.0, omega=0.5, alpha=-2.0),  # left-skewed log-scale (mass close to the threshold)
          "P3": dict(mu=1.0, omega=1.0, alpha=2.0)}   # heavy right tail: stress test for the two-step method
SIZES = [512, 1024, 2048, 4096]                        # estimation sample sizes T
BASES = ["haar", "db4"]                                # wavelet families (db4 = 8-tap Daubechies "D8")
RULES = ["none", "hard", "soft"]                       # Stage-1 coefficient rules
P = 2                                                  # autoregressive order of all models
LEVEL = 0.90                                           # nominal level of the prediction intervals
QL, QU = (1 - LEVEL) / 2, (1 + LEVEL) / 2              # lower and upper quantile levels (0.05, 0.95)


def interval_score(lo, hi, y, a=1 - LEVEL):
    """Gneiting-Raftery interval score of the central (1-a) interval [lo, hi] (lower is better)."""
    return (hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)


def forecast_scores(y, mean, lo, hi, logdens, mean_oracle):
    """Forecast metrics for one model over the H evaluation points."""
    return dict(rmse_rel=np.sqrt(np.mean((y - mean) ** 2)) / np.sqrt(np.mean((y - mean_oracle) ** 2)),  # relative RMSE
                cover=np.mean((y >= lo) & (y <= hi)),  # empirical coverage of the 90% interval
                iscore=np.mean(interval_score(lo, hi, y)),  # mean interval score
                logs=np.mean(np.maximum(logdens, -30.0)),  # mean log score, floored at -30 (support violations)
                viol=np.mean(~np.isfinite(logdens)))  # share of points outside the predictive support


def one_replication(args):
    """Run one replication; returns a flat dict of results."""
    warnings.filterwarnings("ignore")                 # numerical warnings are expected in extreme cells
    scen, T, pname, rep, seed = args                  # unpack the task description
    rng = np.random.default_rng(seed)                 # independent stream per replication
    par = PARAMS[pname]                               # true innovation parameters
    phi_fun = C.SCENARIOS[scen]                       # true coefficient functions
    H = T // 8                                        # number of one-step-ahead forecasts
    N = T + H                                         # total simulated length
    xall, eall = S.simulate_tvar_lsn(N, phi_fun, par["mu"], par["omega"], par["alpha"], rng=rng, T_scale=T)  # simulate
    phi_all = phi_fun(np.minimum(np.arange(1, N + 1) / T, 1.0))  # true phi, frozen at phi(1) after t = T
    x, eps = xall[:T], eall[:T]                       # estimation sample
    phi_true = phi_all[:, :T]                         # true phi over the estimation sample
    out = dict(scenario=scen, T=T, param=pname, rep=rep)  # identifiers

    # ---- Stage 1 variants (TVAR) --------------------------------------------------------
    for wav in BASES:                                 # loop over wavelet families
        for rule in RULES:                            # loop over Stage-1 rules
            st = fit_wavelet_tvar(x, P, wavelet=wav, rule=rule)  # Stage-1 fit
            ise = np.mean((st["phi"] - phi_true) ** 2, axis=1)  # ISE of phi_1 and phi_2 (Riemann sum)
            out[f"ise1_{wav}_{rule}"], out[f"ise2_{wav}_{rule}"] = ise  # store both
            if wav == "haar" and rule == "hard":      # default configuration feeds Stage 2 and the forecasts
                tv = st                               # keep the default fit
    out["kept"] = tv["kept"]                          # number of retained coefficients

    # ---- Classical AR(p) by OLS ---------------------------------------------------------
    y_, D_ = design_matrix(x, P, np.ones((T, 1)))     # constant "basis": AR(p) with intercept
    b, *_ = np.linalg.lstsq(D_, y_, rcond=None)       # OLS coefficients (c, phi_1, phi_2)
    e_ar = y_ - D_ @ b                                # OLS residuals
    n_ar, k_ar = D_.shape                             # sample size and number of regressors
    s2_ar = e_ar @ e_ar / (n_ar - k_ar)               # residual variance
    ise_ar = np.mean((b[1:, None] - phi_true) ** 2, axis=1)  # ISE of the constant fit
    out["ise1_ar"], out["ise2_ar"] = ise_ar           # store

    # ---- Stage 2: TVAR-LSN (two-step), BC, AR-LSN and oracle ----------------------------
    names = ["mu", "omega", "alpha"]                  # parameter labels
    f2 = fit_lsn_ml(tv["r_stage2"])                   # two-step local MLE
    th2, se2 = f2["theta"], f2["se"].copy()           # estimates and standard errors
    if np.all(np.isfinite(se2)):                      # two-step variance correction for mu (Proposition 7)
        se2[0] = np.sqrt(se2[0] ** 2 + tv["v_a"])
    n_tv, k_tv = T - P, 1 + tv["n_coef"]              # effective sample size and sieve dimension
    thbc, kap = th2.copy(), np.nan                    # default: no correction
    if np.all(np.isfinite(th2)):
        kap = np.sqrt(lsn.var(th2[1], th2[2]) * k_tv / n_tv) / lsn.ppf(0.01, th2[1], th2[2])[0]  # kappa_hat
        if kap < 0.5:                                 # expansion of Proposition 8 only trusted for small kappa
            try:
                thbc = th2 - second_order_bias(th2, k_tv, n_tv)  # bias-corrected estimator
            except Exception:                         # singular information (degenerate fit)
                pass
    out["kappa_hat"] = kap                            # estimated contamination ratio
    # ---- Joint sieve ML (proposed) and AR-LSN by ML (its J = 0 member) ------------------
    fj, ic_tab, fits = fit_sieve_ml(x, P, "haar")     # joint ML at J = 0, 1, ... and BIC selection
    out["J_ml"] = fj["J"] if fj else np.nan           # selected resolution
    out["it_ml"] = fj["iterations"] if fj else np.nan  # Fisher-scoring iterations at the selected J
    if fj:
        out["ise1_ml"], out["ise2_ml"] = np.mean((fj["phi"] - phi_true) ** 2, axis=1)  # ISE of the ML estimator
    fa0 = fits.get(0)                                 # constant-coefficient AR(p)-LSN fitted by ML
    fa = dict(theta=fa0["xi"] if fa0 else np.full(3, np.nan))  # AR-LSN innovation parameters
    phi_ar_lsn = fa0["phi"][:, -1] if fa0 else b[1:]  # AR-LSN coefficients (constant)
    fo = fit_lsn_ml(par["mu"] + eps[P:])              # oracle ML from the true r_t = mu + eps_t (same n)
    for j, nm in enumerate(names):
        out[f"{nm}_hat"], out[f"{nm}_se"] = th2[j], se2[j]  # two-step estimate and s.e.
        out[f"{nm}_bc"] = thbc[j]                     # bias-corrected estimate
        out[f"{nm}_ar"] = fa["theta"][j]              # AR-LSN estimate
        out[f"{nm}_or"], out[f"{nm}_or_se"] = fo["theta"][j], fo["se"][j]  # oracle estimate and s.e.
        out[f"{nm}_ml"] = fj["xi"][j] if fj else np.nan  # joint ML estimate
        out[f"{nm}_ml_se"] = fj["se"][-3 + j] if fj else np.nan  # joint ML standard error

    # ---- One-step-ahead forecasts on t = T+1..N -----------------------------------------
    idx = np.arange(T, N)                             # 0-based indices of the evaluation points
    lags = np.vstack([xall[idx - i] for i in range(1, P + 1)])  # (P, H) observed lags
    yv = xall[idx]                                    # realised values
    m1_true = lsn.mean(par["omega"], par["alpha"])    # true innovation mean
    mean_or = par["mu"] + m1_true + np.sum(phi_all[:, idx] * lags, axis=0)  # infeasible oracle conditional mean
    z = norm.ppf([QL, QU])                            # Gaussian quantiles
    # AR-N
    m_arn = b[0] + b[1:] @ lags                       # conditional mean
    s_ar = np.sqrt(s2_ar)                             # predictive s.d.
    sc = forecast_scores(yv, m_arn, m_arn + z[0] * s_ar, m_arn + z[1] * s_ar,
                         norm.logpdf(yv, m_arn, s_ar), mean_or)
    out.update({f"{k}_AR-N": v for k, v in sc.items()})
    # TVAR-N: predictive law from the joint LS fit (intercept + full sieve) frozen at u = 1 (Section 3.4)
    phi_end = tv["phi_ls"][:, -1]                     # phi_tilde(1) from the LS fit that produces the residuals
    m_tvn = tv["theta"][0] + phi_end @ lags           # conditional mean
    s_tv = np.sqrt(tv["sigma2"])                      # predictive s.d.
    sc = forecast_scores(yv, m_tvn, m_tvn + z[0] * s_tv, m_tvn + z[1] * s_tv,
                         norm.logpdf(yv, m_tvn, s_tv), mean_or)
    out.update({f"{k}_TVAR-N": v for k, v in sc.items()})
    # LSN predictive laws: x_t = mu + phi'lags + eps, eps ~ LSN(0, omega, alpha)
    ml_xi = fj["xi"] if fj else np.full(3, np.nan)   # joint ML innovation parameters
    ml_phi = fj["phi"][:, -1] if fj else phi_end      # joint ML coefficients at u = 1
    for tag, th, phis, c0 in (("AR-LSN", fa["theta"], phi_ar_lsn, None), ("TVAR-LSN-2S", th2, phi_end, None),
                              ("TVAR-LSN", ml_xi, ml_phi, None)):
        if not np.all(np.isfinite(th)):               # failed Stage 2: record missing scores
            out.update({f"{k}_{tag}": np.nan for k in ("rmse_rel", "cover", "iscore", "logs", "viol")})
            continue
        mu_h, om_h, al_h = th                         # Stage-2 estimates
        loc = mu_h + phis @ lags                      # location of the predictive law
        q = lsn.ppf([QL, QU], om_h, al_h)             # LSN quantiles
        sc = forecast_scores(yv, loc + lsn.mean(om_h, al_h), loc + q[0], loc + q[1],
                             lsn.logpdf(yv - loc, om_h, al_h), mean_or)
        out.update({f"{k}_{tag}": v for k, v in sc.items()})
    return out                                        # one row of the results table


def main():
    ap = argparse.ArgumentParser()                    # parser
    ap.add_argument("--reps", type=int, default=200)  # replications per cell
    ap.add_argument("--workers", type=int, default=2) # number of processes
    ap.add_argument("--seed", type=int, default=20261202)  # master seed
    ap.add_argument("--sizes", type=int, nargs="*", default=SIZES)  # optional subset of T
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "mc_raw.csv"))
    a = ap.parse_args()                               # parse
    ss = np.random.SeedSequence(a.seed)               # reproducible seed tree
    tasks = []                                        # list of replication tasks
    for scen in C.SCENARIOS:                          # scenarios
        for T in a.sizes:                             # sample sizes
            for pname in PARAMS:                      # innovation sets
                for rep in range(a.reps):             # replications
                    tasks.append((scen, T, pname, rep, int(ss.spawn(1)[0].generate_state(1)[0])))
    t0 = time.time()                                  # start clock
    rows = []                                         # results in completion order
    with Pool(a.workers) as pool:                     # process pool
        for i, row in enumerate(pool.imap_unordered(one_replication, tasks, chunksize=2), 1):
            rows.append(row)                          # collect
            if i % 100 == 0:                          # progress report every 100 replications
                print(f"{i}/{len(tasks)} done, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)                           # assemble
    df.to_csv(a.out, index=False)                     # save raw results
    print(f"{len(df)} replications in {time.time() - t0:.0f}s -> {a.out}")  # report


if __name__ == "__main__":                            # script entry point
    main()
