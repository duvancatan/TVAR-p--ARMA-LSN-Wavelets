"""
run_single_example.py -- Minimal end-to-end example: simulate one TVAR(2)-LSN path, fit the model, print
the estimates and save the Stage-2 diagnostics (histogram of estimated innovations vs fitted LSN density).
Usage: python scripts/run_single_example.py --scenario S1 --T 1024
"""

import argparse, os, sys                              # options, paths
import numpy as np                                    # arrays
import matplotlib                                     # backend
matplotlib.use("Agg")                                 # write files only
import matplotlib.pyplot as plt                       # plotting

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))  # package import path
from lsn_tvar import lsn, coefficients as C, simulate as S, TVARLSN  # model and estimator

ap = argparse.ArgumentParser()                        # command-line interface
ap.add_argument("--scenario", default="S1", choices=list(C.SCENARIOS))  # coefficient scenario
ap.add_argument("--T", type=int, default=1024)        # sample size
ap.add_argument("--mu", type=float, default=1.0)      # true location
ap.add_argument("--omega", type=float, default=0.5)   # true LSN scale
ap.add_argument("--alpha", type=float, default=2.0)   # true LSN shape
ap.add_argument("--seed", type=int, default=123)      # random seed
a = ap.parse_args()                                   # parse arguments

rng = np.random.default_rng(a.seed)                   # random generator
x, eps = S.simulate_tvar_lsn(a.T, C.SCENARIOS[a.scenario], a.mu, a.omega, a.alpha, rng=rng)  # data
model = TVARLSN(p=2, wavelet="haar", rule="hard").fit(x)  # joint wavelet sieve ML fit (BIC resolution)
print(model.summary())                                # estimates and standard errors
print(f"true values: mu={a.mu}, omega={a.omega}, alpha={a.alpha}")  # for comparison

e = model.innov_[model.innov_ > 0]                    # estimated innovations (positive part)
grid = np.linspace(1e-3, np.quantile(e, 0.995), 400)  # plotting grid
fig, ax = plt.subplots(figsize=(5, 3))                # one panel
ax.hist(e, bins=60, density=True, color="#cce3fd", edgecolor="white", label="estimated innovations")
ax.plot(grid, lsn.pdf(grid, model.omega_, model.alpha_), color="#257de0", lw=2, label="fitted LSN")
ax.plot(grid, lsn.pdf(grid, a.omega, a.alpha), color="#666666", lw=1.2, ls="--", label="true LSN")
ax.legend(frameon=False); ax.set_xlabel("e")         # legend and label
out = os.path.join(os.path.dirname(__file__), "..", "figures", f"single_example_{a.scenario}.png")
fig.savefig(out, dpi=180, bbox_inches="tight")        # save
print("diagnostic plot:", os.path.abspath(out))       # where it went
