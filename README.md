# TVAR(*p*)-LSN: Time-Varying Autoregressive Models with Logarithmic Skew-Normal Innovations and Their Joint Wavelet Sieve Maximum Likelihood Estimation

Companion repository of the manuscript submitted to ***Mathematics*** (MDPI).

**Authors**

* **Duván Humberto Cataño Salazar**\* — [![ORCID](https://img.shields.io/badge/ORCID-0000--0001--8254--2580-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0001-8254-2580)
* **Raúl Alejandro Morán Vásquez** — [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--4121--7655-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-4121-7655)

Instituto de Matemáticas, Universidad de Antioquia, Medellín, Colombia. \* Corresponding author.

---

## Abstract

We introduce the TVAR(*p*)-LSN model, an autoregression of order *p* whose coefficients are smooth functions of rescaled time and whose innovations follow a logarithmic skew-normal (LSN) law: a positive, right-skewed and heavy-tailed distribution whose moment generating function does not exist. The process is locally stationary in the sense of Dahlhaus. The coefficient functions are expanded in a wavelet basis, and the wavelet coefficients and the location, scale and shape of the LSN law are estimated **jointly by maximum likelihood**, with Fisher scoring on the exact conditional likelihood. The resolution of the wavelet expansion is chosen by BIC, so the constant-coefficient AR(*p*)-LSN model is the coarsest member of the family. Although the likelihood is unbounded at the threshold, for a fixed resolution there is a consistent and asymptotically normal local maximiser, the wavelet coefficients are estimated more efficiently than by least squares, and the BIC selects the true resolution with probability tending to one. A Monte Carlo study with constant, smooth and abrupt coefficient functions, three LSN laws and the Haar and Daubechies D8 wavelets illustrates the finite-sample behaviour of the estimators.

## The model

$$
x_{t,T}=\mu+\sum_{i=1}^{p}\phi_i\!\left(\tfrac{t}{T}\right)x_{t-i,T}+\varepsilon_t,
\qquad \varepsilon_t\overset{iid}{\sim}\mathrm{LSN}(0,\omega,\alpha),\qquad \log\varepsilon_t\sim\mathrm{SN}(0,\omega,\alpha).
$$

**Estimation (Algorithm 1 of the paper: joint sieve maximum likelihood).**
1. For $J=0,1,\dots$ restrict $\phi_i(u)=\boldsymbol b(u)'\boldsymbol\theta_i$ to the wavelet space $V_J$.
2. Maximise the LSN log-likelihood $\ell(\boldsymbol\theta,\mu,\omega,\alpha)=\sum_t\log g\big(x_t-\mu-\boldsymbol d_t'\boldsymbol\theta;\omega,\alpha\big)$ **jointly** over the wavelet coefficients and $(\mu,\omega,\alpha)$. Use Fisher scoring with step halving, starting from least squares.
3. Select $J$ by $\mathrm{BIC}(J)=-2\ell+(p2^J+3)\log n$. $J=0$ is the AR(*p*)-LSN model.
4. Predict with the LSN predictive law, with the coefficients frozen at $u=1$.

The periodised Haar and Daubechies D8 bases are supported. A two-step estimator (wavelet least squares with thresholding, followed by residual ML) is still available in the package (`TVARLSN(method="two-step")`) but is no longer used in the paper.

---

## Repository structure

```
TVAR-p--ARMA-LSN-Wavelets/
├── README.md                 this file
├── LICENSE                   MIT licence
├── requirements.txt          Python dependencies
├── .vscode/                  VS Code settings (PYTHONPATH, pytest) and run configurations
│
├── manuscript/               LaTeX source of the paper (MDPI template)
│   ├── Modelo_TVAR_p_LSN.tex     manuscript
│   ├── Definitions/              MDPI class, bibliography styles and logos
│   └── figures/                  the two figures included in the paper (PDF)
│
├── src/lsn_tvar/             Python package implementing the methodology
│   ├── lsn.py                    LSN law: density, cdf (Owen's T), quantiles, random numbers, moments of any real order
│   ├── coefficients.py           coefficient scenarios S0 (constant), S1 (smooth, periodic), S2 (regime change) and the check of Assumption (A2)
│   ├── simulate.py               simulator of TVAR(p)-LSN paths
│   ├── wavelets.py               wavelet basis, regression design, least squares + thresholding (pilot / benchmark)
│   ├── mle.py                    LSN likelihood, score, information, residual MLE, MPS, profile likelihood, bias correction
│   ├── jointml.py                joint sieve ML: Fisher scoring for (theta, mu, omega, alpha), BIC resolution choice (proposed)
│   └── estimator.py              class TVARLSN: method="joint" (Algorithm 1) or "two-step" (Algorithm 2), prediction
│
├── scripts/                  scripts that produce every numerical result of the paper
│   ├── run_monte_carlo.py        Monte Carlo study of Section 4 (joint sieve ML with Haar and D8, AR(2) and oracle references)
│   ├── summarize_mc.py           Tables 1–2 (CSV + LaTeX bodies)
│   ├── make_figures.py           Figures 1–2
│   └── run_single_example.py     minimal end-to-end example
│
├── results/                  output of the Monte Carlo study (2,700 replications)
│   ├── mc_raw.csv                one row per replication
│   ├── mc_curves.npz             estimated curves for Figure 2 (T = 1024, law P1)
│   ├── mc_log.txt                log of the run
│   ├── tab_mise.*, tab_params.*  aggregated results (CSV) and LaTeX table bodies inserted in the manuscript
│
├── figures/                  all figures (PDF for LaTeX, PNG for quick viewing)
└── tests/                    unit tests (pytest)
```

## Correspondence between the paper and the repository

| Item in the paper | Content | Produced by | Files |
|---|---|---|---|
| Figure 1 | LSN densities of the innovation laws | `scripts/make_figures.py` (`fig_lsn_densities`) | `figures/fig_lsn_densities.*` |
| Figure 2 | True coefficient functions and joint sieve ML estimates (Haar, D8): median and 5–95% band | `scripts/make_figures.py` (`fig_functions`) | `figures/fig_functions.*`, `results/mc_curves.npz` |
| Table 1 | MISE of the coefficient functions: AR(2) least squares, joint sieve ML with Haar and D8 | `scripts/summarize_mc.py` | `results/tab_mise.*` |
| Table 2 | Median (RMSE) of $(\hat\mu,\hat\omega,\hat\alpha)$ with Haar and D8 | `scripts/summarize_mc.py` | `results/tab_params.*` |
| Theorem 2, Remark 2, Proposition 1 | Joint sieve ML, efficiency factor $\sigma^2 i_{\mu\mu}$, BIC resolution | `src/lsn_tvar/jointml.py` (`fit_joint_ml_J`, `fit_sieve_ml`, `efficiency_vs_ls`) | — |

## Simulation design (Section 4)

* **Coefficient scenarios** ($p=2$):
  * S0 (constant): $\phi_1=0.6$, $\phi_2=0.2$;
  * S1 (smooth, periodic): $\phi_1(u)=0.4\cos(3\pi u)$, $\phi_2(u)=0.5\,(0.7\sqrt u-0.5\sin 1.2\pi u)$;
  * S2 (regime change): $\phi_1(u)=-0.4+\{1+e^{-(u-0.5)/0.04}\}^{-1}$, $\phi_2(u)=0.3-0.5u$.
* **Innovation laws:** P1 $(\omega,\alpha)=(0.5,2)$, P2 $(0.5,-2)$, P3 $(1,2)$; $\mu=1$ in all cases.
* **Sample sizes:** $T\in\{512,1024,2048\}$, $R=100$ replications per cell.
* **Estimators:** joint wavelet sieve MLE with the periodised Haar and D8 bases (BIC resolution); references: classical AR(2) by least squares and the oracle MLE of $(\mu,\omega,\alpha)$ from the true innovations.
* **Measures:** MISE of the coefficient functions; median and RMSE of $(\hat\mu,\hat\omega,\hat\alpha)$.

## Reproducing the results

Requirements: Python ≥ 3.10.

```bash
git clone https://github.com/duvancatan/TVAR-p--ARMA-LSN-Wavelets.git
cd TVAR-p--ARMA-LSN-Wavelets
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                                              # unit tests
python scripts/run_monte_carlo.py --reps 100 --workers 2 --seed 20261216   # about 2 hours on 2 cores; writes results/mc_raw.csv
python scripts/summarize_mc.py                         # Tables 1–2
python scripts/make_figures.py                         # Figures 1–2
```

Seeds are fixed (`--seed 20261216`), so `results/` is reproduced exactly. For a quick check, run `python scripts/run_monte_carlo.py --reps 5`. In VS Code, open the folder and use the run configurations in `.vscode/launch.json`.

**Compiling the manuscript.** Run `cd manuscript && pdflatex Modelo_TVAR_p_LSN.tex`, twice, with a full TeX Live / MacTeX installation, or upload the `manuscript/` folder to Overleaf (pdfLaTeX).

**Using the estimator on your own series:**

```python
import numpy as np
from lsn_tvar import TVARLSN            # add src/ to PYTHONPATH
model = TVARLSN(p=2, wavelet="haar").fit(x)   # joint sieve ML; x: 1-d numpy array
print(model.summary())                  # mu, omega, alpha, s.e., selected J, BIC table
phi_hat = model.phi_                    # estimated phi_i(t/T), shape (p, T)
mean, band = model.forecast(x, h=5)     # predictive mean and 90% band
```

## Main references

* Dahlhaus, R. (1997). Fitting time series models to nonstationary processes. *Ann. Stat.* 25, 1–37.
* Dahlhaus, R., Neumann, M.H., von Sachs, R. (1999). Nonlinear wavelet estimation of time-varying autoregressive processes. *Bernoulli* 5, 873–906.
* Sato, J.R., Morettin, P.A., Arantes, P.R., Amaro, E. (2007). Wavelet based time-varying vector autoregressive modelling. *Comput. Stat. Data Anal.* 51, 5847–5866.
* Cataño, D.H., Rodríguez-Caballero, C.V., Peña, D., Chiann, C. (2022). Wavelet estimation for factor models with time-varying loadings. *Int. J. Wavelets Multiresolut. Inf. Process.* 20, 2150033.
* Lin, G.D., Stoyanov, J. (2009). The logarithmic skew-normal distributions are moment-indeterminate. *J. Appl. Probab.* 46, 909–916.
* Sharafi, M., Nematollahi, A.R. (2016). AR(1) model with skew-normal innovations. *Metrika* 79, 1011–1029.
* Azzalini, A. (1985). A class of distributions which includes the normal ones. *Scand. J. Stat.* 12, 171–178.

The full bibliography is in `manuscript/Modelo_TVAR_p_LSN.tex`.

## How to cite

```bibtex
@article{CatanoMoran2026TVARLSN,
  author  = {Cata{\~n}o Salazar, Duv{\'a}n Humberto and Mor{\'a}n V{\'a}squez, Ra{\'u}l Alejandro},
  title   = {{TVAR}(p)-{LSN}: Time-Varying Autoregressive Models with Logarithmic Skew-Normal Innovations
             and Their Joint Wavelet Sieve Maximum Likelihood Estimation},
  journal = {Mathematics},
  year    = {2026},
  note    = {Submitted}
}
```

## Use of generative AI

In accordance with MDPI's policy, the authors disclose that Claude Opus 5.5 (Anthropic) was used to draft text and proofs and to write, test and document the code in this repository. The authors reviewed the output and take full responsibility for the content. Every numerical result is produced by the scripts above with fixed random seeds.

## License

Code: MIT (see `LICENSE`). The MDPI template files in `manuscript/Definitions/` belong to MDPI and are distributed under its own terms.

## Contact

Duván Humberto Cataño Salazar — Instituto de Matemáticas, Universidad de Antioquia — GitHub [@duvancatan](https://github.com/duvancatan).
