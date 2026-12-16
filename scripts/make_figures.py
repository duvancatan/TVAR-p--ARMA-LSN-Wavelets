"""
make_figures.py -- Figures of the article (saved as PDF and PNG in figures/).

  fig_lsn_densities : LSN(0, omega, alpha) densities of the innovation laws (Figure 1, Section 4.1).
  fig_functions     : true coefficient functions and joint sieve ML estimates with the Haar and D8 bases,
                      pointwise median and 5-95% band (Figure 2, Section 4.2); reads results/mc_curves.npz,
                      written by run_monte_carlo.py.
Usage: python scripts/make_figures.py
"""

import argparse, os, sys                              # options, paths, interpreter
import numpy as np                                    # numerical arrays
import matplotlib                                     # plotting backend selection
matplotlib.use("Agg")                                 # file-only backend (no display needed)
import matplotlib.pyplot as plt                       # plotting interface
import matplotlib.ticker                              # tick formatters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))  # import the package
from lsn_tvar import lsn, coefficients as C, simulate as S  # model components
from lsn_tvar.wavelets import fit_wavelet_tvar        # Stage 1
from lsn_tvar.mle import fit_lsn_ml, profile_loglik   # residual likelihood tools
from lsn_tvar.jointml import fit_sieve_ml             # joint sieve ML (proposed estimator)

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")  # output folder
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # fixed categorical order: blue, orange, aqua, yellow, magenta
MARKERS = ["o", "s", "^", "D", "v"]                    # secondary encoding so identity is never colour-alone
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"     # text inks and recessive grid colour
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
                     "legend.frameon": False})        # thin marks, recessive axes, no chart junk


def save(fig, name):
    """Save a figure as PDF (for LaTeX) and PNG (for quick viewing)."""
    os.makedirs(FIG, exist_ok=True)                   # make sure the folder exists
    for ext in ("pdf", "png"):                        # both formats
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)                                    # free memory


def fig_lsn_densities():
    """Densities of LSN(0, omega, alpha) for the parameter sets used in the simulations (plus alpha = 0)."""
    e = np.linspace(1e-3, 6, 1200)                    # evaluation grid on (0, 6]
    sets = [(0.5, 0.0, "LN: ω=0.5, α=0"), (0.5, 2.0, "P1: ω=0.5, α=2"),
            (0.5, -2.0, "P2: ω=0.5, α=−2"), (1.0, 2.0, "P3: ω=1, α=2")]  # (omega, alpha, label)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))        # single panel
    for c, (om, al, lab) in zip(SERIES, sets):        # fixed colour order
        ax.plot(e, lsn.pdf(e, om, al), color=c, label=lab)  # density curve
    ax.set_xlabel("e"); ax.set_ylabel("density")      # axis labels
    ax.legend(loc="upper right")                      # legend (4 series)
    save(fig, "fig_lsn_densities")                    # write files


def fig_functions(T=1024):
    """True coefficient functions and joint sieve ML estimates (Haar and D8): pointwise median and 5-95% band
    over the Monte Carlo replications of set P1 (curves stored by run_monte_carlo.py)."""
    cur = np.load(os.path.join(os.path.dirname(__file__), "..", "results", "mc_curves.npz"))  # stored curves
    u = np.arange(1, T + 1) / T                       # rescaled time
    scen = list(C.SCENARIOS)                          # S0, S1, S2
    titles = {"S0": "S0: constant", "S1": "S1: smooth, periodic", "S2": "S2: regime change"}  # row headers
    cols = [(0, "haar", "Haar"), (0, "d8", "D8"), (1, "haar", "Haar"), (1, "d8", "D8")]  # (coefficient, basis, label)
    fig, axes = plt.subplots(len(scen), 4, figsize=(7.2, 5.6), sharex=True)  # rows: scenarios, columns: phi x basis
    for r, sc in enumerate(scen):
        f = C.SCENARIOS[sc](u)                        # true functions
        for c, (i, lab, name) in enumerate(cols):
            ax = axes[r, c]
            est = cur[f"{sc}_{lab}"][:, i, :]         # (reps, T) estimates of phi_i
            lo, med, hi = np.percentile(est, [5, 50, 95], axis=0)  # pointwise quantiles
            ax.fill_between(u, lo, hi, color=SERIES[0], alpha=0.22, lw=0, label="5–95% band of estimates")
            ax.plot(u, med, color=SERIES[0], lw=1.4, label="median estimate")
            ax.plot(u, f[i], color=INK, lw=1.2, ls=(0, (4, 2)), label="true function")
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(f"$\\phi_{i + 1}(u)$, {name}", fontsize=9, loc="left")  # column header
            if r == len(scen) - 1:
                ax.set_xlabel("rescaled time u", fontsize=8)
            ax.margins(x=0)
        for pair in ((0, 1), (2, 3)):                 # same y-limits for Haar and D8 of the same coefficient
            lo_ = min(axes[r, k].get_ylim()[0] for k in pair); hi_ = max(axes[r, k].get_ylim()[1] for k in pair)
            for k in pair:
                axes[r, k].set_ylim(lo_, hi_)
        axes[r, 0].set_ylabel(titles[sc], fontsize=8)   # row header
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.8, w_pad=0.6)
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8)  # one shared legend below the panels
    save(fig, "fig_functions")


if __name__ == "__main__":
    fig_lsn_densities()                               # Figure 1: LSN densities of the innovation sets
    fig_functions()                                   # Figure 2: true and estimated coefficient functions
    print("figures written to", os.path.abspath(FIG))
