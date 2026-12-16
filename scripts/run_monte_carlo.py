"""
run_monte_carlo.py -- Monte Carlo study of Section 4 of the article.

Design: coefficient scenarios S0 (constant), S1 (smooth, periodic) and S2 (steep regime change)
x sample sizes T in {512, 1024, 2048} x innovation sets P1, P2, P3, with R replications each.
In every replication the TVAR(2)-LSN model is estimated by joint wavelet sieve maximum likelihood
(Algorithm 1) with two wavelet families, Haar and Daubechies D8 ("db4" in PyWavelets), the resolution
being chosen by BIC. The classical constant-coefficient AR(2) fitted by least squares is recorded as a
reference for the coefficient functions, and the oracle MLE of (mu, omega, alpha) computed from the
true innovations as a reference for the innovation law.
For T = 1024 the estimated curves of set P1 are stored to draw the figure of true and estimated functions.
Usage:  python scripts/run_monte_carlo.py --reps 100 --workers 2
"""

import argparse                                       # command-line options
import os, sys, time                                  # paths, interpreter, timing
import warnings                                       # silence harmless numerical warnings in workers
from multiprocessing import Pool                      # parallel replications
import numpy as np                                    # numerical arrays
import pandas as pd                                   # tabular results

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))  # make the package importable
from lsn_tvar import coefficients as C, simulate as S  # scenarios and simulator
from lsn_tvar.mle import fit_lsn_ml                   # oracle MLE of the innovation law
from lsn_tvar.jointml import fit_sieve_ml             # joint sieve maximum likelihood (proposed)

PARAMS = {"P1": dict(mu=1.0, omega=0.5, alpha=2.0),   # moderate right skewness
          "P2": dict(mu=1.0, omega=0.5, alpha=-2.0),  # mass close to the threshold
          "P3": dict(mu=1.0, omega=1.0, alpha=2.0)}   # heavy right tail
SIZES = [512, 1024, 2048]                              # sample sizes T
BASES = {"haar": "haar", "d8": "db4"}                  # label -> PyWavelets name
P = 2                                                  # autoregressive order
CURVE_T, CURVE_SET = 1024, "P1"                        # cells whose estimated curves are stored
OUT = os.path.join(os.path.dirname(__file__), "..", "results")  # output folder


def ar_ols_ise(x, phi_true):
    """ISE of the classical AR(2) least-squares fit (constant coefficients) for each coefficient function."""
    y = x[P:]                                         # responses
    X = np.column_stack([np.ones_like(y)] + [x[P - i:-i] for i in range(1, P + 1)])  # intercept and lags
    b = np.linalg.lstsq(X, y, rcond=None)[0]          # OLS coefficients
    return np.mean((b[1:, None] - phi_true[:, P:]) ** 2, axis=1)  # mean squared distance over t = p+1..T


def one_rep(job):
    """One replication: simulate, fit Haar and D8 joint sieve MLE, oracle MLE and AR(2) OLS."""
    warnings.filterwarnings("ignore")                 # numerical warnings are expected in the optimiser
    scen, pset, T, rep, seed = job                    # cell and seed
    rng = np.random.default_rng(seed)                 # independent random stream
    par = PARAMS[pset]                                # true innovation parameters
    x, eps = S.simulate_tvar_lsn(T, C.SCENARIOS[scen], par["mu"], par["omega"], par["alpha"], rng=rng)  # data
    u = np.arange(1, T + 1) / T                       # rescaled time of the sample
    phi = C.SCENARIOS[scen](u)                        # true coefficient functions, shape (2, T)
    row = dict(scenario=scen, param=pset, T=T, rep=rep)  # identifiers
    ise_ar = ar_ols_ise(x, phi)                       # reference: classical AR(2)
    row.update(ise1_ar=ise_ar[0], ise2_ar=ise_ar[1])
    curves = {}                                       # stored curves (only for the figure cell)
    for lab, wav in BASES.items():                    # Haar and D8 sieves
        try:
            best, _, _ = fit_sieve_ml(x, P, wavelet=wav)  # BIC-selected joint MLE
            ph = best["phi"]                          # estimated coefficient functions on t = 1..T
            ise = np.mean((ph[:, P:] - phi[:, P:]) ** 2, axis=1)  # integrated squared error
            mu, om, al = best["xi"]                   # innovation parameters
            se = best["se"][-3:] if best.get("se") is not None else [np.nan] * 3  # their standard errors
            row.update({f"ise1_{lab}": ise[0], f"ise2_{lab}": ise[1], f"J_{lab}": best["J"],
                        f"mu_{lab}": mu, f"omega_{lab}": om, f"alpha_{lab}": al,
                        f"mu_se_{lab}": se[0], f"omega_se_{lab}": se[1], f"alpha_se_{lab}": se[2],
                        f"conv_{lab}": bool(best.get("converged", True))})
            curves[lab] = ph.astype(np.float32)       # keep the curve for the figure
        except Exception:                             # a failed fit is recorded as missing
            row.update({f"ise1_{lab}": np.nan, f"ise2_{lab}": np.nan, f"J_{lab}": np.nan,
                        f"mu_{lab}": np.nan, f"omega_{lab}": np.nan, f"alpha_{lab}": np.nan})
    try:
        o = fit_lsn_ml(eps + par["mu"])               # oracle: innovations observed (r_t = mu + eps_t)
        row.update(mu_or=o["theta"][0], omega_or=o["theta"][1], alpha_or=o["theta"][2])
    except Exception:
        row.update(mu_or=np.nan, omega_or=np.nan, alpha_or=np.nan)
    keep = (T == CURVE_T and pset == CURVE_SET)       # store curves only for the figure cell
    return row, ((scen, rep, curves) if keep else None)


def main():
    ap = argparse.ArgumentParser()                    # command-line interface
    ap.add_argument("--reps", type=int, default=100)  # replications per cell
    ap.add_argument("--workers", type=int, default=os.cpu_count())  # parallel processes
    ap.add_argument("--seed", type=int, default=20261216)  # master seed
    a = ap.parse_args()
    jobs, ss = [], np.random.SeedSequence(a.seed)     # job list and seed tree
    cells = [(s, p, T) for s in C.SCENARIOS for p in PARAMS for T in SIZES]  # all design cells
    seeds = ss.spawn(len(cells) * a.reps)             # one independent seed per replication
    for k, (s, p, T) in enumerate(cells):
        for r in range(a.reps):
            jobs.append((s, p, T, r, seeds[k * a.reps + r]))
    jobs.sort(key=lambda j: -j[2])                    # largest T first for better load balance
    rows, curves, t0 = [], {}, time.time()            # outputs and timer
    with Pool(a.workers) as pool:
        for i, (row, cur) in enumerate(pool.imap_unordered(one_rep, jobs, chunksize=2), 1):
            rows.append(row)                          # collect the replication
            if cur is not None:
                scen, rep, cv = cur
                for lab, ph in cv.items():
                    curves.setdefault(f"{scen}_{lab}", []).append(ph)  # stack curves by scenario and basis
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} replications, {time.time() - t0:.0f}s", flush=True)  # progress
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).sort_values(["scenario", "param", "T", "rep"]).to_csv(os.path.join(OUT, "mc_raw.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "mc_curves.npz"), **{k: np.array(v) for k, v in curves.items()})  # curves
    print(f"done: {len(jobs)} replications in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
