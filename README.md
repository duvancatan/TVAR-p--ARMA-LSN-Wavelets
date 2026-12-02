# TVAR(*p*)-LSN: Time-Varying Autoregressive Models with Logarithmic Skew-Normal Innovations, Wavelet Estimation of the Coefficient Functions and Maximum Likelihood Estimation of the Innovation Law

Companion repository of the manuscript submitted to ***Mathematics*** (MDPI).

**Authors**

* **Duván Humberto Cataño Salazar**\* — [![ORCID](https://img.shields.io/badge/ORCID-0000--0001--8254--2580-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0001-8254-2580)
* **Raúl Alejandro Morán Vásquez** — [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--4121--7655-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-4121-7655)

Instituto de Matemáticas, Universidad de Antioquia, Medellín, Colombia. \* Corresponding author.

---

## Abstract

We introduce the TVAR(*p*)-LSN model, an autoregression of order *p* whose coefficients are Lipschitz functions of rescaled time and whose innovations follow a logarithmic skew-normal (LSN) law: a positive, right-skewed distribution with finite moments of every real order, no moment generating function and a moment-indeterminate law. The process is locally stationary in the sense of Dahlhaus. The coefficient functions are estimated by projecting them on a wavelet basis, computing the empirical wavelet coefficients by least squares and applying nonlinear thresholding with coefficient-specific thresholds. The location and the two LSN parameters are then estimated by maximum likelihood from the first-stage residuals. We prove that the likelihood is unbounded at the threshold but that a consistent and asymptotically normal interior local maximiser exists, that the Fisher information is non-singular for every shape value (including the log-normal case), that estimating the coefficient functions inflates only the variance of the location estimator to first order, and we derive the second-order bias induced by the first stage together with a bias-corrected estimator. A Monte Carlo study with four coefficient scenarios, three innovation laws and four sample sizes compares the proposed model with the classical constant-coefficient AR(*p*) model under Gaussian and LSN innovations and with a Gaussian time-varying AR(*p*) model.

## The model

$$
x_{t,T}=\mu+\sum_{i=1}^{p}\phi_i\!\left(\tfrac{t}{T}\right)x_{t-i,T}+\varepsilon_t,
\qquad \varepsilon_t\overset{iid}{\sim}\mathrm{LSN}(0,\omega,\alpha),\qquad \log\varepsilon_t\sim\mathrm{SN}(0,\omega,\alpha).
$$

**Estimation (Algorithm 1 of the paper).**
1. **Stage 1 (wavelets).** Project each $\phi_i$ on $V_J$ with $2^{J-1}\le\sqrt T<2^J$, compute the least-squares wavelet coefficients, and threshold the detail coefficients with individual thresholds $\hat\sigma_{ijk}\sqrt{2\log\#\mathcal J_T}$.
2. **Stage 2 (maximum likelihood).** Estimate $(\mu,\omega,\alpha)$ by the interior local maximiser of the LSN likelihood of the variance-corrected residuals. Report the contamination ratio $\hat\kappa_T$, and apply the second-order bias correction when $\hat\kappa_T<0.5$.
3. **Prediction.** Use the one-step-ahead LSN predictive law with the coefficients frozen at $u=1$.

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
│   └── figures/                  the five figures included in the paper (PDF)
│
├── src/lsn_tvar/             Python package implementing the methodology
│   ├── lsn.py                    LSN law: density, cdf (Owen's T), quantiles, random numbers, moments of any real order
│   ├── coefficients.py           coefficient scenarios S0–S3 and the check of Assumption (A2)
│   ├── simulate.py               simulator of TVAR(p)-LSN paths
│   ├── wavelets.py               wavelet basis, least-squares design, thresholding (Stage 1)
│   ├── mle.py                    likelihood, score, information, local MLE, MPS, profile likelihood, bias correction (Stage 2)
│   └── estimator.py              class TVARLSN: Algorithm 1 and prediction
│
├── scripts/                  scripts that produce every numerical result of the paper
│   ├── run_monte_carlo.py        Monte Carlo study and comparison with classical AR(p) models (Section 4)
│   ├── summarize_mc.py           summary tables (CSV + LaTeX bodies)
│   ├── make_figures.py           Figures 1–5 (+ forecast figures for P2, P3)
│   └── run_single_example.py     minimal end-to-end example
│
├── results/                  output of the Monte Carlo study (9,600 replications)
│   ├── mc_raw.csv                one row per replication
│   ├── tab_*.csv                 aggregated results
│   └── tab_*.tex                 LaTeX table bodies inserted in the manuscript
│
├── figures/                  all figures (PDF for LaTeX, PNG for quick viewing)
└── tests/                    unit tests (pytest)
```

## Correspondence between the paper and the repository

| Item in the paper | Content | Produced by | Files |
|---|---|---|---|
| Figure 1 | LSN densities of the innovation sets | `scripts/make_figures.py` (`fig_lsn_densities`) | `figures/fig_lsn_densities.*` |
| Figure 2 | Simulated paths and estimated $\phi_i(u)$ | `scripts/make_figures.py` (`fig_example_paths`) | `figures/fig_example_paths.*` |
| Figure 3 | Monte Carlo bands of $\hat\phi_i$ | `scripts/make_figures.py` (`fig_mc_bands`) | `figures/fig_mc_bands.*` |
| Figure 4 | Profile log-likelihood of $\mu$ | `scripts/make_figures.py` (`fig_profile_loglik`) | `figures/fig_profile_loglik.*` |
| Figure 5 | Interval score and coverage, set P1 | `scripts/make_figures.py` (`fig_forecast`) | `figures/fig_forecast_P1.*` |
| Table 1 | MISE of $\hat\phi_1,\hat\phi_2$: AR(2) vs wavelet estimators | `scripts/summarize_mc.py` | `results/tab_mise.*` |
| Table 2 | Stage 2 in S1: two-step, bias-corrected, oracle | `scripts/summarize_mc.py` | `results/tab_stage2_S1.tex`, `results/tab_stage2.csv` |
| Table 3 | Stage 2 in S0: AR-LSN vs TVAR-LSN vs oracle | `scripts/summarize_mc.py` | `results/tab_stage2_S0_ar.tex` |
| Table 4 | One-step-ahead forecasts, set P1 | `scripts/summarize_mc.py` | `results/tab_forecast_P1.tex`, `results/tab_forecast.csv` |
| Tables A1–A2 | Stage 2 in S2 and S3 | `scripts/summarize_mc.py` | `results/tab_stage2_S2.tex`, `results/tab_stage2_S3.tex` |
| Table A3 | Misspecified AR-LSN estimator | `scripts/summarize_mc.py` | `results/tab_stage2.csv` (columns `ar_*`) |
| Tables A4–A5 | One-step-ahead forecasts, sets P2 and P3 | `scripts/summarize_mc.py` | `results/tab_forecast_P2.tex`, `results/tab_forecast_P3.tex` |
| Propositions 5–6 | Two-step variance and second-order bias | `src/lsn_tvar/wavelets.py` (`v_a`), `src/lsn_tvar/mle.py` (`second_order_bias`) | — |

## Simulation design (Section 4)

* **Scenarios:** S0 (constant coefficients), S1 (smooth), S2 (steep Lipschitz transition), S3 (jumps; robustness check).
* **Innovation sets:** P1 $(\omega,\alpha)=(0.5,2)$, P2 $(0.5,-2)$, P3 $(1,2)$; in all sets $\mu=1$ and $p=2$.
* **Sample sizes:** $T\in\{512,1024,2048,4096\}$, with $R=200$ replications per cell and $H=T/8$ out-of-sample points.
* **Competing models:** AR-N (classical AR(*p*), OLS, Gaussian), AR-LSN, TVAR-N, and TVAR-LSN (proposed).
* **Measures:** MISE of $\phi_i$; median and RMSE of $(\mu,\omega,\alpha)$; relative RMSE, 90% coverage and interval score of the one-step-ahead forecasts.

## Reproducing the results

Requirements: Python ≥ 3.10.

```bash
git clone https://github.com/duvancatan/TVAR-p--ARMA-LSN-Wavelets.git
cd TVAR-p--ARMA-LSN-Wavelets
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                                              # 9 unit tests
python scripts/run_monte_carlo.py --reps 200 --workers 4   # ~27 min on 2 cores; writes results/mc_raw.csv
python scripts/summarize_mc.py                         # Tables 1–4 and A1–A5
python scripts/make_figures.py --reps 100              # Figures 1–5
```

Seeds are fixed (`--seed 20261202`), so `results/` is reproduced exactly. For a quick check, run `python scripts/run_monte_carlo.py --reps 20 --sizes 512 1024`. In VS Code, open the folder and use the run configurations in `.vscode/launch.json`.

**Compiling the manuscript.** Run `cd manuscript && pdflatex Modelo_TVAR_p_LSN.tex`, twice. This requires a full TeX Live / MacTeX installation.

**Using the estimator on your own series:**

```python
import numpy as np
from lsn_tvar import TVARLSN            # add src/ to PYTHONPATH
model = TVARLSN(p=2, wavelet="haar", rule="hard").fit(x)   # x: 1-d numpy array
print(model.summary())                  # mu, omega, alpha, s.e., kappa_hat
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
  title   = {{TVAR}(p)-{LSN}: Time-Varying Autoregressive Models with Logarithmic Skew-Normal Innovations,
             Wavelet Estimation of the Coefficient Functions and Maximum Likelihood Estimation of the Innovation Law},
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
