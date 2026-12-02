"""
summarize_mc.py -- Turn results/mc_raw.csv into the summary tables of Section 4 and Appendix B of the article
(CSV files plus LaTeX tabular bodies).

  tab_mise.tex          MISE x 100 of phi_1/phi_2: classical AR(p) and wavelet variants (set P1).
  tab_stage2_<S>.tex    median (RMSE) of mu, omega, alpha: two-step, bias-corrected (BC), oracle, AR-LSN.
  tab_forecast_<P>.tex  relative RMSE, 90% coverage and interval score of the four competing models.
Usage: python scripts/summarize_mc.py
"""

import os, sys                                        # paths and interpreter
import numpy as np                                    # numerical arrays
import pandas as pd                                   # data frames

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))  # import the package
from lsn_tvar import lsn                              # LSN moments and quantiles

RES = os.path.join(os.path.dirname(__file__), "..", "results")  # results folder
TRUE = {"P1": (1.0, 0.5, 2.0), "P2": (1.0, 0.5, -2.0), "P3": (1.0, 1.0, 2.0)}  # (mu, omega, alpha)
MODELS = ["AR-N", "AR-LSN", "TVAR-N", "TVAR-LSN"]      # competing models (fixed order)
NAMES = ["mu", "omega", "alpha"]                       # innovation parameters


def kappa(pn, T, p=2):
    """Population contamination ratio kappa_T = sigma sqrt(k/n) / q_0.01(eps) (eq. kappa) for set pn and size T."""
    _, om, al = TRUE[pn]                              # true LSN parameters
    J = int(np.floor(np.log2(np.sqrt(T)))) + 1        # DNvS resolution
    k, n = 1 + p * 2 ** J, T - p                      # regressors and effective sample size
    return np.sqrt(lsn.var(om, al) * k / n) / lsn.ppf(0.01, om, al)[0]


def medrmse(v, tv):
    """Median and RMSE of the finite values of v around the true value tv."""
    v = v[np.isfinite(v)]                             # drop failed fits
    return np.median(v), np.sqrt(np.mean((v - tv) ** 2))


def table_mise(df):
    """MISE x 100 (mean ISE over replications) for set P1."""
    rows = []
    for (sc, T), g in df[df.param == "P1"].groupby(["scenario", "T"]):  # one row per scenario and size
        row = dict(scenario=sc, T=T)
        for i in (1, 2):                              # phi_1, phi_2
            row[f"ar_{i}"] = 100 * g[f"ise{i}_ar"].mean()  # classical AR(p)
            for wav in ("haar", "db4"):               # wavelet bases
                for rule in ("none", "hard", "soft"): # rules
                    row[f"{wav}_{rule}_{i}"] = 100 * g[f"ise{i}_{wav}_{rule}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def table_stage2(df):
    """Accuracy of the Stage-2 estimators: two-step (ts), bias-corrected (bc), AR-LSN (ar), oracle (or)."""
    rows = []
    for (pn, sc, T), g in df.groupby(["param", "scenario", "T"]):
        row = dict(param=pn, scenario=sc, T=T, kappa=kappa(pn, T), kappa_hat=np.nanmedian(g["kappa_hat"]))
        for j, nm in enumerate(NAMES):
            tv = TRUE[pn][j]                          # true value
            for tag, col in (("ts", f"{nm}_hat"), ("bc", f"{nm}_bc"), ("ar", f"{nm}_ar"), ("or", f"{nm}_or")):
                row[f"{tag}_{nm}_med"], row[f"{tag}_{nm}_rmse"] = medrmse(g[col].to_numpy(float), tv)
            for tag, est, se in (("ts", f"{nm}_hat", f"{nm}_se"), ("or", f"{nm}_or", f"{nm}_or_se")):
                v, s = g[est].to_numpy(float), g[se].to_numpy(float)  # estimates and standard errors
                ok = np.isfinite(v) & np.isfinite(s)  # usable replications
                row[f"{tag}_{nm}_cp"] = np.mean(np.abs(v[ok] - tv) <= 1.96 * s[ok])  # 95% Wald coverage
        rows.append(row)
    return pd.DataFrame(rows)


def table_forecast(df):
    """Mean forecast scores per model (relative RMSE, 90% coverage, interval score, log score)."""
    rows = []
    for (pn, sc, T), g in df.groupby(["param", "scenario", "T"]):
        row = dict(param=pn, scenario=sc, T=T)
        for m in MODELS:
            row[f"rmse_{m}"] = np.nanmedian(g[f"rmse_rel_{m}"])  # median relative RMSE (robust to blow-ups)
            row[f"cover_{m}"] = np.nanmean(g[f"cover_{m}"])      # mean coverage
            row[f"is_{m}"] = np.nanmedian(g[f"iscore_{m}"])      # median interval score
            row[f"logs_{m}"] = np.nanmedian(g[f"logs_{m}"])      # median log score
            row[f"viol_{m}"] = np.nanmean(g[f"viol_{m}"])        # support violations
        rows.append(row)
    return pd.DataFrame(rows)


def bold_best(vals, fmt, key):
    """Format a list of numbers, bold-facing the best one according to key (a function: smaller is better)."""
    scores = [key(v) if np.isfinite(v) else np.inf for v in vals]  # ranking criterion
    best = int(np.argmin(scores))                     # index of the best value
    return [("\\textbf{" + fmt.format(v) + "}" if i == best else fmt.format(v)) for i, v in enumerate(vals)]


def latex_mise(t):
    lines = []
    for _, r in t.iterrows():
        cells = [r.scenario, f"{int(r['T'])}", f"{r['ar_1']:.2f}/{r['ar_2']:.2f}"]
        for wav in ("haar", "db4"):
            for rule in ("none", "hard", "soft"):
                cells.append(f"{r[f'{wav}_{rule}_1']:.2f}/{r[f'{wav}_{rule}_2']:.2f}")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines)


def latex_stage2(t, scen, tags=("ts", "bc", "or")):
    """Rows: innovation set x T; cells: median (RMSE) for each estimator in tags and each parameter."""
    lines = []
    d = t[t.scenario == scen]
    for pn in ("P1", "P2", "P3"):
        for _, r in d[d.param == pn].iterrows():
            cells = [pn, f"{int(r['T'])}", f"{r['kappa']:.2f}"]
            for tag in tags:
                for nm in NAMES:
                    cells.append(f"{r[f'{tag}_{nm}_med']:.2f} ({r[f'{tag}_{nm}_rmse']:.2f})")
            lines.append(" & ".join(cells) + r" \\")
        if pn != "P3":
            lines.append(r"\midrule")
    return "\n".join(lines)


def latex_forecast(t, pn):
    """Rows: scenario x T; cells: relative RMSE (4 models) and 90% coverage (4 models); best in bold."""
    lines = []
    d = t[t.param == pn]
    for sc in sorted(d.scenario.unique()):
        for _, r in d[d.scenario == sc].iterrows():
            cells = [sc, f"{int(r['T'])}"]
            cells += bold_best([r[f"rmse_{m}"] for m in MODELS], "{:.3f}", lambda v: v)
            cells += bold_best([r[f"cover_{m}"] for m in MODELS], "{:.3f}", lambda v: abs(v - 0.90))
            cells += bold_best([r[f"is_{m}"] for m in MODELS], "{:.2f}", lambda v: v)
            lines.append(" & ".join(cells) + r" \\")
        if sc != "S3":
            lines.append(r"\midrule")
    return "\n".join(lines)


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(RES, "mc_raw.csv"))  # raw replications
    ta, tb, tc = table_mise(df), table_stage2(df), table_forecast(df)  # summaries
    for name, t in (("tab_mise", ta), ("tab_stage2", tb), ("tab_forecast", tc)):
        t.to_csv(os.path.join(RES, f"{name}.csv"), index=False)  # CSV copies
    with open(os.path.join(RES, "tab_mise.tex"), "w") as f:
        f.write(latex_mise(ta))
    for sc in ("S0", "S1", "S2", "S3"):
        with open(os.path.join(RES, f"tab_stage2_{sc}.tex"), "w") as f:
            f.write(latex_stage2(tb, sc))
    with open(os.path.join(RES, "tab_stage2_S0_ar.tex"), "w") as f:  # S0: AR-LSN vs TVAR-LSN vs oracle
        f.write(latex_stage2(tb, "S0", tags=("ar", "ts", "or")))
    for pn in ("P1", "P2", "P3"):
        with open(os.path.join(RES, f"tab_forecast_{pn}.tex"), "w") as f:
            f.write(latex_forecast(tc, pn))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 80)
    print(ta.round(2)); print(tb.round(3)); print(tc.round(3))
