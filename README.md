# TVAR(*p*)-LSN: Time-Varying Autoregressive Models with Logarithmic Skew-Normal Innovations and Their Joint Wavelet Sieve Maximum Likelihood Estimation

Companion repository of the manuscript submitted to ***Mathematics*** (MDPI).

**Authors**

* **Duván Humberto Cataño Salazar**\* — [![ORCID](https://img.shields.io/badge/ORCID-0000--0001--8254--2580-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0001-8254-2580)
* **Raúl Alejandro Morán Vásquez** — [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--4121--7655-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-4121-7655)

Instituto de Matemáticas, Universidad de Antioquia, Medellín, Colombia. \* Corresponding author.

---

## Abstract

We introduce the TVAR(*p*)-LSN model, an autoregression of order *p* whose coefficients are Lipschitz functions of rescaled time and whose innovations follow a logarithmic skew-normal (LSN) law. The model is estimated **entirely by maximum likelihood**. The coefficient functions are expanded in a wavelet basis, and the wavelet coefficients and the LSN parameters (location, scale, shape) are estimated **jointly** by Fisher scoring on the exact conditional likelihood. The resolution of the wavelet sieve is chosen by BIC, so the constant-coefficient AR(*p*)-LSN model is its coarsest member. We prove that the likelihood is unbounded at the threshold but that, for a fixed resolution, a consistent and asymptotically normal interior local maximiser exists. We also prove that the BIC selects the true resolution and that the ML estimator of every wavelet coefficient is more efficient than least squares by the factor $\sigma^2 i_{\mu\mu}>1$. A Monte Carlo study compares the joint estimator with a two-step estimator (wavelet least squares + thresholding + residual ML) and with classical AR(*p*) models.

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

The two-step estimator (Algorithm 2: wavelet LS with individual thresholds, followed by residual ML with second-order bias correction) is implemented as a benchmark.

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
│   ├── wavelets.py               wavelet basis, regression design, least squares + thresholding (pilot / benchmark)
│   ├── mle.py                    LSN likelihood, score, information, residual MLE, MPS, profile likelihood, bias correction
│   ├── jointml.py                joint sieve ML: Fisher scoring for (theta, mu, omega, alpha), BIC resolution choice (proposed)
│   └── estimator.py              class TVARLSN: method="joint" (Algorithm 1) or "two-step" (Algorithm 2), prediction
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
| Table 1 | MISE of $\hat\phi_1,\hat\phi_2$: AR(2), least-squares wavelet and joint sieve ML estimators | `scripts/summarize_mc.py` | `results/tab_mise.*` |
| Table 2 | Innovation law in S1: joint ML vs two-step vs oracle | `scripts/summarize_mc.py` | `results/tab_stage2_S1.tex`, `results/tab_stage2.csv` |
| Tables 3–4 | One-step-ahead forecasts (coverage, interval score), sets P1 and P3 | `scripts/summarize_mc.py` | `results/tab_forecast_P1.tex`, `results/tab_forecast_P3.tex`, `results/tab_forecast.csv` |
| Tables A1–A3 | Innovation law in S0, S2, S3 | `scripts/summarize_mc.py` | `results/tab_stage2_S0.tex`, `results/tab_stage2_S2.tex`, `results/tab_stage2_S3.tex` |
| Table A4 | Two-step estimator with and without bias correction | `scripts/summarize_mc.py` | `results/tab_stage2_bc.tex` |
| Table A5 | Misspecified AR(2)-LSN (ML with $J=0$) under time variation | `scripts/summarize_mc.py` | `results/tab_arlsn.tex` |
| Table A6 | One-step-ahead forecasts, set P2 | `scripts/summarize_mc.py` | `results/tab_forecast_P2.tex` |
| Tables A7–A9 | Relative RMSE of point forecasts, sets P1–P3 | `scripts/summarize_mc.py` | `results/tab_forecast_rmse_P*.tex` |
| Theorem 3, Propositions 4–5 | Joint sieve ML, efficiency factor $\sigma^2 i_{\mu\mu}$, BIC resolution | `src/lsn_tvar/jointml.py` (`fit_joint_ml_J`, `fit_sieve_ml`, `efficiency_vs_ls`) | — |
| Propositions 7–8 | Two-step variance and second-order bias (benchmark) | `src/lsn_tvar/wavelets.py` (`v_a`), `src/lsn_tvar/mle.py` (`second_order_bias`) | — |

## Simulation design (Section 4)

* **Scenarios:** S0 (constant coefficients), S1 (smooth), S2 (steep Lipschitz transition), S3 (jumps; robustness check).
* **Innovation sets:** P1 $(\omega,\alpha)=(0.5,2)$, P2 $(0.5,-2)$, P3 $(1,2)$; in all sets $\mu=1$ and $p=2$.
* **Sample sizes:** $T\in\{512,1024,2048,4096\}$, with $R=100$ replications per cell and $H=T/8$ out-of-sample points.
* **Competing models:** AR-N (classical AR(*p*), OLS, Gaussian), AR-LSN (ML, $J=0$), TVAR-N (wavelet LS, Gaussian), TVAR-LSN two-step (benchmark), and TVAR-LSN joint sieve ML (proposed).
* **Measures:** MISE of $\phi_i$; median and RMSE of $(\mu,\omega,\alpha)$; relative RMSE, 90% coverage and interval score of the one-step-ahead forecasts.

## Reproducing the results

Requirements: Python ≥ 3.10.

```bash
git clone https://github.com/duvancatan/TVAR-p--ARMA-LSN-Wavelets.git
cd TVAR-p--ARMA-LSN-Wavelets
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                                              # 12 unit tests
python scripts/run_monte_carlo.py --reps 100 --workers 4 --seed 20261204   # about 1 hour on 2 cores; writes results/mc_raw.csv
python scripts/summarize_mc.py                         # Tables 1–4 and A1–A5
python scripts/make_figures.py --reps 100              # Figures 1–5
```

Seeds are fixed (`--seed 20261204`), so `results/` is reproduced exactly. For a quick check, run `python scripts/run_monte_carlo.py --reps 20 --sizes 512 1024`. In VS Code, open the folder and use the run configurations in `.vscode/launch.json`.

**Compiling the manuscript.** Run `cd manuscript && pdflatex Modelo_TVAR_p_LSN.tex`, twice. This requires a full TeX Live / MacTeX installation.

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
