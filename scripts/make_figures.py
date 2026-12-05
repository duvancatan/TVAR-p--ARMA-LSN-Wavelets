"""
make_figures.py -- Figures of the article (saved as PDF and PNG in figures/).

  fig_lsn_densities   : LSN(0, omega, alpha) densities for several shapes (Section 4.1).
  fig_example_paths   : one simulated path per scenario with true and estimated phi_1, phi_2 (Section 4.1).
  fig_profile_loglik  : profile log-likelihood in mu showing the interior local maximum (Sections 2.4 and 4.3).
  fig_mc_bands        : pointwise Monte Carlo median and 5-95% band of phi_hat (Section 4.2).
  fig_forecast        : interval score and 90% coverage of the four competing models (Section 4.4),
                        computed from results/tab_forecast.csv (run summarize_mc.py first).
Usage: python scripts/make_figures.py [--reps 100]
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


def fig_example_paths(T=1024, seed=7):
    """One path per scenario (top row) and true vs estimated phi_1 (middle) and phi_2 (bottom)."""
    rng = np.random.default_rng(seed)                 # reproducible stream
    u = np.arange(1, T + 1) / T                       # rescaled time
    fig, axes = plt.subplots(3, len(C.SCENARIOS), figsize=(8.8, 6.0), sharex=True)  # scenarios x 3 rows
    for col, (name, f) in enumerate(C.SCENARIOS.items()):  # loop over scenarios
        x, _ = S.simulate_tvar_lsn(T, f, 1.0, 0.5, 2.0, rng=rng)  # simulate with P1
        st = fit_wavelet_tvar(x, 2)                   # two-step benchmark: Haar LS + hard thresholding
        fj, _, _ = fit_sieve_ml(x, 2)                 # proposed: joint sieve ML (BIC resolution)
        axes[0, col].plot(u, x, color=SERIES[0], lw=0.8)  # the series
        axes[0, col].set_title(name, color=INK)       # scenario name
        for row in (1, 2):                            # phi_1 and phi_2
            ax = axes[row, col]
            ax.plot(u, f(u)[row - 1], color=INK2, lw=2.0, label="true")  # true function
            ax.plot(u, st["phi"][row - 1], color=SERIES[1], lw=1.0, label="two-step (LS + hard threshold)")  # benchmark
            ax.plot(u, fj["phi"][row - 1], color=SERIES[0], lw=2.0, label=f"joint sieve ML")  # proposed
        axes[0, 0].set_ylabel("$x_{t,T}$")            # row labels
        axes[1, 0].set_ylabel(r"$\phi_1(u)$"); axes[2, 0].set_ylabel(r"$\phi_2(u)$")
    for ax in axes[2]: ax.set_xlabel("u = t/T")       # common x label
    h, l = axes[1, 0].get_legend_handles_labels()     # handles of the three curves
    fig.tight_layout(rect=(0, 0.04, 1, 1))            # leave room for the legend below
    fig.legend(h, l, loc="lower center", ncol=3)      # one shared legend under the panels
    save(fig, "fig_example_paths")


def fig_profile_loglik(n=1000, seed=3):
    """Profile log-likelihood l_p(mu) for an iid LSN sample: interior maximum and blow-up near r_(1)."""
    rng = np.random.default_rng(seed)
    r = 1.0 + lsn.rvs(n, 0.5, 2.0, rng)               # r_t = mu + eps_t with mu = 1
    gaps = np.geomspace(1e-6, 1.5, 120)               # distances r_(1) - mu on a log grid
    lp = profile_loglik(r, r.min() - gaps)            # profile values
    fit = fit_lsn_ml(r)                               # local MLE
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))  # full view and zoom on the ridge
    for k, ax in enumerate(axes):                     # same content, different y-range
        ax.plot(r.min() - gaps, lp, color=SERIES[0])  # profile curve
        ax.axvline(fit["theta"][0], color=SERIES[1], lw=1.2, ls="--", label=r"local MLE $\hat\mu$")  # estimate
        ax.axvline(1.0, color=INK2, lw=1.2, ls=":", label=r"true $\mu$")  # truth
        ax.axvline(r.min(), color=INK, lw=0.8, label=r"$r_{(1)}$")  # smallest observation
        ax.set_xlabel(r"$\mu$")
    axes[0].set_ylabel(r"$\ell_p(\mu)$"); axes[0].legend(loc="lower left")
    top = np.nanmax(lp); axes[1].set_ylim(top - 40, top + 5); axes[1].set_xlim(0.7, r.min() + 0.02)  # zoom
    axes[0].set_title("(a) full range", color=INK); axes[1].set_title("(b) zoom on the ridge", color=INK)
    fig.tight_layout()
    save(fig, "fig_profile_loglik")


def _band_one(args):
    """Simulate one path and return the joint sieve ML estimate of phi (worker for fig_mc_bands)."""
    name, seed_seq, T = args                          # scenario name, seed, length
    rng = np.random.default_rng(seed_seq)             # independent stream
    x, _ = S.simulate_tvar_lsn(T, C.SCENARIOS[name], 1.0, 0.5, 2.0, rng=rng)  # P1 path
    return fit_sieve_ml(x, 2)[0]["phi"]               # BIC-selected joint ML estimate


def fig_mc_bands(reps=100, T=1024, seed=11):
    """Pointwise median and 5%-95% band of the joint sieve ML estimator over `reps` replications (P1)."""
    from multiprocessing import Pool                  # replications run in parallel
    ss = np.random.SeedSequence(seed)                 # seed tree
    u = np.arange(1, T + 1) / T
    fig, axes = plt.subplots(2, len(C.SCENARIOS), figsize=(8.8, 4.2), sharex=True)
    for col, (name, f) in enumerate(C.SCENARIOS.items()):
        jobs = [(name, s_, T) for s_ in ss.spawn(reps)]  # one independent seed per replication
        with Pool() as pool:
            est = np.array(pool.map(_band_one, jobs))     # (reps, 2, T) estimated curves
        for row in (0, 1):
            ax = axes[row, col]
            lo, med, hi = np.percentile(est[:, row], [5, 50, 95], axis=0)  # pointwise quantiles
            ax.fill_between(u, lo, hi, color=SERIES[0], alpha=0.25, lw=0, label="5–95% band")
            ax.plot(u, med, color=SERIES[0], lw=1.5, label="median estimate")
            ax.plot(u, f(u)[row], color=INK, lw=1.0, ls="--", label="true")
        axes[0, col].set_title(name, color=INK)
        print("bands", name, "done", flush=True)      # progress
    axes[0, 0].set_ylabel(r"$\phi_1(u)$"); axes[1, 0].set_ylabel(r"$\phi_2(u)$")
    for ax in axes[1]: ax.set_xlabel("u = t/T")
    h, l = axes[1, -1].get_legend_handles_labels()   # one shared legend below the panels
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.legend(h, l, loc="lower center", ncol=3, fontsize=8)
    save(fig, "fig_mc_bands")


def fig_forecast(pn="P1"):
    """Median interval score (top) and 90% coverage (bottom) versus T, one panel per scenario."""
    import pandas as pd                               # tabular input
    path = os.path.join(os.path.dirname(__file__), "..", "results", "tab_forecast.csv")
    if not os.path.exists(path):                      # summary not available yet
        print("skip fig_forecast: run summarize_mc.py first"); return
    t = pd.read_csv(path); t = t[t.param == pn]       # one innovation set
    models = ["AR-N", "AR-LSN", "TVAR-N", "TVAR-LSN-2S", "TVAR-LSN"]  # fixed order -> fixed colours
    scen = sorted(t.scenario.unique())                # S0..S3
    fig, axes = plt.subplots(2, len(scen), figsize=(7.4, 4.4), sharex=True)
    for c, sc in enumerate(scen):
        d = t[t.scenario == sc].sort_values("T")      # rows of this scenario
        for m, col, mk in zip(models, SERIES, MARKERS):  # one line per model, colour + marker
            lab = "TVAR-LSN (joint ML)" if m == "TVAR-LSN" else ("TVAR-LSN (two-step)" if m == "TVAR-LSN-2S" else m)
            axes[0, c].plot(d["T"], d[f"is_{m}"], color=col, marker=mk, ms=4, label=lab)
            axes[1, c].plot(d["T"], d[f"cover_{m}"], color=col, marker=mk, ms=4, label=lab)
        axes[1, c].axhline(0.90, color=INK2, lw=1, ls="--")  # nominal level
        axes[0, c].set_title(sc, color=INK); axes[0, c].set_xscale("log", base=2)
        axes[1, c].set_xlabel("T")
        axes[0, c].set_yscale("log")                  # interval scores differ by orders of magnitude
        fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")  # plain numbers instead of 10^k labels
        vals = d[[f"is_{m}" for m in models]].to_numpy()  # plotted values (to decide on minor labels)
        axes[0, c].yaxis.set_major_formatter(fmt)     # label decades
        wide = vals.max() / vals.min() > 10           # more than one decade: minor labels would overlap
        axes[0, c].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter() if wide else fmt)
        axes[0, c].tick_params(axis="y", which="minor", labelsize=7)  # small labels on minor ticks
    axes[0, 0].set_ylabel("interval score"); axes[1, 0].set_ylabel("coverage (90%)")
    for ax in axes[1]:
        ax.set_ylim(0.5, 1.02)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.legend(h, l, loc="lower center", ncol=5, fontsize=7)
    save(fig, f"fig_forecast_{pn}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=100); a = ap.parse_args()
    fig_lsn_densities(); fig_profile_loglik(); fig_example_paths(); fig_mc_bands(a.reps)  # build all figures
    for pn in ("P1", "P2", "P3"):
        fig_forecast(pn)                              # forecast comparison (needs results/tab_forecast.csv)
    print("figures written to", os.path.abspath(FIG))
