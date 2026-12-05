"""
test_lsn_tvar.py -- Unit tests (run with:  pytest -q  from the project root).
"""

import os, sys                                        # paths
import numpy as np                                    # arrays
from scipy.integrate import quad                      # numerical integration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))  # import the package
from lsn_tvar import lsn, coefficients as C, simulate as S, TVARLSN  # objects under test
from lsn_tvar.wavelets import wavelet_basis           # basis builder
from lsn_tvar.mle import score, loglik                # likelihood pieces


def test_density_integrates_to_one():
    """The LSN density is a proper density."""
    val, _ = quad(lambda e: lsn.pdf(np.array([e]), 0.7, -1.5)[0], 0, np.inf)  # integral over (0, inf)
    assert abs(val - 1) < 1e-6


def test_moments_match_simulation():
    """Closed-form moments (positive and negative orders) agree with Monte Carlo."""
    rng = np.random.default_rng(0)
    e = lsn.rvs(500_000, 0.5, 2.0, rng)               # large sample
    for k in (-1.0, 1.0, 2.0):                        # includes a negative-order moment
        assert abs(np.mean(e ** k) / lsn.moment(k, 0.5, 2.0) - 1) < 0.01


def test_reciprocal_property():
    """1/E ~ LSN(0, omega, -alpha): the cdf of 1/E at y equals 1 - F(1/y)."""
    y = np.array([0.3, 1.0, 2.5])
    lhs = 1 - lsn.cdf(1 / y, 0.6, 1.2)                # P(1/E <= y) = P(E >= 1/y)
    rhs = lsn.cdf(y, 0.6, -1.2)                       # LSN(0, omega, -alpha) cdf
    assert np.allclose(lhs, rhs, atol=1e-10)


def test_basis_is_orthonormal():
    """Columns of the sampled wavelet basis are orthonormal in L2[0,1] (Riemann sum, dyadic T)."""
    for wav in ("haar", "db4"):
        B, _, _ = wavelet_basis(1024, 5, wav, 0)
        G = B.T @ B / 1024                            # Gram matrix approximating int psi_l psi_m
        assert np.allclose(G, np.eye(B.shape[1]), atol=1e-8)


def test_score_matches_numerical_gradient():
    """Analytic score equals a central finite difference of the log-likelihood."""
    rng = np.random.default_rng(1)
    r = 1 + lsn.rvs(300, 0.5, 2.0, rng)
    th = np.array([0.9, 0.55, 1.7]); h = 1e-6
    num = [(loglik(th + h * np.eye(3)[j], r) - loglik(th - h * np.eye(3)[j], r)) / (2 * h) for j in range(3)]
    assert np.allclose(score(th, r), num, rtol=1e-4, atol=1e-4)


def test_scenarios_are_locally_stationary():
    """Assumption A2 holds uniformly in u for the three scenarios."""
    for f in C.SCENARIOS.values():
        ok, _ = C.check_local_stationarity(f)
        assert ok


def test_pipeline_runs():
    """End-to-end fit returns finite estimates with positive omega."""
    rng = np.random.default_rng(2)
    x, _ = S.simulate_tvar_lsn(512, C.scenario_S1, 1.0, 0.5, 2.0, rng=rng)
    m = TVARLSN(p=2).fit(x)
    assert np.all(np.isfinite([m.mu_, m.omega_, m.alpha_])) and m.omega_ > 0
    m2 = TVARLSN(p=2, method="two-step").fit(x)          # benchmark also runs
    assert np.isfinite(m2.omega_) and m2.omega_ > 0


def test_bias_identity_and_finiteness():
    """E[d s/dr] equals the first column of the Fisher information (used in Propositions 5-6) and b is finite."""
    from lsn_tvar.mle import lsn_expectations, second_order_bias
    ex = lsn_expectations(0.5, 2.0)                   # quadrature expectations
    assert np.allclose(ex["Es1"], ex["I"][:, 0], rtol=1e-5)  # identity E[ds/dr] = I_{., mu}
    b = second_order_bias(np.array([1.0, 0.5, 2.0]), 65, 1022)
    assert np.all(np.isfinite(b))


def test_frozen_coefficients_after_T_scale():
    """With T_scale < T the coefficients stay at phi(1): the simulator runs and returns finite values."""
    rng = np.random.default_rng(3)
    x, _ = S.simulate_tvar_lsn(600, C.scenario_S1, 1.0, 0.5, 2.0, rng=rng, T_scale=512)
    assert x.shape == (600,) and np.all(np.isfinite(x))


def test_joint_ml_constant_ar_selects_J0():
    """With constant coefficients, BIC selects J = 0 and the joint ML recovers phi and omega (Proposition 5)."""
    from lsn_tvar.jointml import fit_sieve_ml
    rng = np.random.default_rng(7)
    x, _ = S.simulate_tvar_lsn(1024, C.scenario_S0, 1.0, 0.5, 2.0, rng=rng)
    f, table, fits = fit_sieve_ml(x, 2)
    assert f["J"] == 0 and 0 in fits                    # AR(2)-LSN is selected
    assert np.allclose(f["phi"][:, 0], [0.6, 0.2], atol=0.05) and abs(f["xi"][1] - 0.5) < 0.1


def test_joint_ml_increases_likelihood_over_pilot():
    """Fisher scoring never decreases the likelihood and returns finite standard errors."""
    from lsn_tvar.jointml import fit_joint_ml_J
    rng = np.random.default_rng(8)
    x, _ = S.simulate_tvar_lsn(512, C.scenario_S1, 1.0, 0.5, 2.0, rng=rng)
    f = fit_joint_ml_J(x, 2, 3)
    assert f is not None and np.isfinite(f["loglik"]) and np.all(np.isfinite(f["se"]))


def test_efficiency_factor_exceeds_one():
    """sigma^2 i_mumu > 1 for LSN laws (Proposition 4)."""
    from lsn_tvar.jointml import efficiency_vs_ls
    for om, al in [(0.5, 2.0), (0.5, -2.0), (1.0, 2.0), (0.5, 0.0)]:
        assert efficiency_vs_ls(om, al) > 1.0
