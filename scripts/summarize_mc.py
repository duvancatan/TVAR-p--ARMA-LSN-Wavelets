"""
summarize_mc.py -- Tables of Section 4 from results/mc_raw.csv (written by run_monte_carlo.py).

  tab_mise.tex/.csv          MISE x 100 of the coefficient functions (average of phi_1 and phi_2):
                             classical AR(2), joint sieve MLE with Haar and with D8, for each innovation set.
  tab_params.tex/.csv        median (RMSE) of (mu, omega, alpha) for the Haar and D8 joint sieve MLE.
Usage: python scripts/summarize_mc.py
"""

import os                                             # paths
import numpy as np                                    # numerical arrays
import pandas as pd                                   # tabular results

RES = os.path.join(os.path.dirname(__file__), "..", "results")  # results folder
TRUE = {"P1": (1.0, 0.5, 2.0), "P2": (1.0, 0.5, -2.0), "P3": (1.0, 1.0, 2.0)}  # true (mu, omega, alpha)
SETS, SCEN = ["P1", "P2", "P3"], ["S0", "S1", "S2"]   # innovation sets and scenarios
LABS = ["ar", "haar", "d8"]                           # estimators of the coefficient functions


def mise_table(d):
    """MISE x 100 averaged over phi_1 and phi_2, plus modal selected resolution."""
    rows = []
    for (sc, T), g in d.groupby(["scenario", "T"]):   # one row per scenario and sample size
        r = dict(scenario=sc, T=T)
        for p in SETS:
            h = g[g.param == p]                       # replications of this innovation set
            for lab in LABS:
                r[f"{p}_{lab}"] = 100 * np.nanmean((h[f"ise1_{lab}"] + h[f"ise2_{lab}"]) / 2)  # MISE x 100
            for lab in ("haar", "d8"):
                r[f"{p}_J_{lab}"] = h[f"J_{lab}"].mode().iloc[0]  # modal BIC resolution
        rows.append(r)
    return pd.DataFrame(rows)


def param_table(d):
    """Median and RMSE of the innovation parameters for the Haar and D8 joint sieve MLE (and the oracle)."""
    rows = []
    for (p, sc, T), g in d.groupby(["param", "scenario", "T"]):
        r = dict(param=p, scenario=sc, T=T)
        for k, name in enumerate(["mu", "omega", "alpha"]):
            for lab in ("haar", "d8", "or"):
                v = g[f"{name}_{lab}"].dropna().to_numpy()  # estimates
                r[f"{name}_{lab}_med"] = np.median(v)      # median
                r[f"{name}_{lab}_rmse"] = np.sqrt(np.mean((v - TRUE[p][k]) ** 2))  # RMSE
        rows.append(r)
    return pd.DataFrame(rows)


def latex_mise(t):
    """Rows 'Scen & T & AR Haar D8 (P1) & ... (P3)', best value of each set in bold."""
    out, prev = [], None
    for _, r in t.iterrows():
        if prev is not None and r.scenario != prev:
            out.append(r"\midrule")                   # rule between scenarios
        cells = [r.scenario if r.scenario != prev else "", f"{int(r['T'])}"]
        for p in SETS:
            vals = [r[f"{p}_{lab}"] for lab in LABS]  # AR, Haar, D8
            best = int(np.argmin(vals))               # smallest MISE of the set
            fmt = lambda v: ("%.3f" if v < 0.1 else "%.2f") % v   # three decimals for very small errors
            cells += [(r"\textbf{%s}" if i == best else "%s") % fmt(v) for i, v in enumerate(vals)]
        out.append(" & ".join(cells) + r" \\")
        prev = r.scenario
    return "\n".join(out)


def latex_params(t):
    """Rows 'Set & Scen & T & mu omega alpha (Haar) & mu omega alpha (D8)': median (RMSE)."""
    out, prev_p, prev_s = [], None, None
    for _, r in t.iterrows():
        if prev_p is not None and r.param != prev_p:
            out.append(r"\midrule")                   # rule between innovation sets
        elif prev_s is not None and r.scenario != prev_s:
            out.append(r"\cmidrule{2-9}")             # light rule between scenarios
        cells = [r.param if r.param != prev_p else "", r.scenario if (r.scenario != prev_s or r.param != prev_p) else "", f"{int(r['T'])}"]
        for lab in ("haar", "d8"):
            for name in ("mu", "omega", "alpha"):
                cells.append("%.2f (%.2f)" % (r[f"{name}_{lab}_med"], r[f"{name}_{lab}_rmse"]))
        out.append(" & ".join(cells) + r" \\")
        prev_p, prev_s = r.param, r.scenario
    return "\n".join(out)


def main():
    d = pd.read_csv(os.path.join(RES, "mc_raw.csv"))  # raw replications
    m, q = mise_table(d), param_table(d)              # summaries
    m.to_csv(os.path.join(RES, "tab_mise.csv"), index=False)
    q.to_csv(os.path.join(RES, "tab_params.csv"), index=False)
    with open(os.path.join(RES, "tab_mise.tex"), "w") as f:
        f.write(latex_mise(m))
    with open(os.path.join(RES, "tab_params.tex"), "w") as f:
        f.write(latex_params(q))
    pd.set_option("display.width", 250)
    print(m.round(3).to_string()); print(q.round(2).to_string())
    print("failed fits:", {lab: int(d[f"mu_{lab}"].isna().sum()) for lab in ("haar", "d8")})


if __name__ == "__main__":
    main()
