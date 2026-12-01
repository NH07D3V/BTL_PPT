"""Unit tests Chương 6 (`mlmath.ch6`), đối chiếu NumPy và SciPy."""

import numpy as np
import pytest

from mlmath.ch6 import (
    ci_mean_unknown_var,
    grouped_sample_stats,
    map_beta_bernoulli,
    mle_normal_1d,
    ols_multivariate,
    ols_polynomial,
    sample_mean,
    sample_variance,
)


@pytest.mark.skip(reason="TODO (Ch6): Bỏ skip sau khi cài đặt đặc trưng mẫu và MLE")
def test_sample_stats_and_mle_normal():
    from scipy import stats

    rng = np.random.default_rng(10)
    x = rng.normal(loc=5.0, scale=2.0, size=200)
    assert np.isclose(sample_mean(x), np.mean(x))
    assert np.isclose(sample_variance(x, unbiased=False), np.var(x, ddof=0))
    assert np.isclose(sample_variance(x, unbiased=True), np.var(x, ddof=1))

    mu_hat, var_hat = mle_normal_1d(x)
    mu_sp, std_sp = stats.norm.fit(x)
    assert np.isclose(mu_hat, mu_sp)
    assert np.isclose(var_hat, std_sp ** 2)


@pytest.mark.skip(reason="TODO (Ch6): Bỏ skip sau khi cài đặt ci_mean_unknown_var")
def test_ci_student_coverage_simulation():
    rng = np.random.default_rng(42)
    true_mu = 3.0
    covered = 0
    n_trials = 10_000
    for _ in range(n_trials):
        sample = rng.normal(loc=true_mu, scale=1.5, size=25)
        lo, hi = ci_mean_unknown_var(sample, confidence=0.95, alternative="two-sided")
        if lo <= true_mu <= hi:
            covered += 1
    assert 0.94 <= covered / n_trials <= 0.96

    lo_one, hi_one = ci_mean_unknown_var(rng.normal(loc=true_mu, size=20), alternative="greater")
    assert np.isinf(hi_one) and lo_one < true_mu


@pytest.mark.skip(reason="TODO (Ch6): Bỏ skip sau khi cài đặt ols_multivariate và ols_polynomial")
def test_ols_matches_lstsq_and_polyfit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = 2.0 + 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.1 * rng.normal(size=50)
    w = ols_multivariate(X, y, add_intercept=True)
    X_aug = np.column_stack([np.ones(len(X)), X])
    w_oracle, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    assert np.allclose(w, w_oracle, atol=1e-7)

    x_1d = np.linspace(-2.0, 2.0, 20)
    y_1d = 1.0 - 2.0 * x_1d + 0.5 * x_1d ** 2
    coeffs = ols_polynomial(x_1d, y_1d, degree=2)
    assert np.allclose(coeffs, np.polyfit(x_1d, y_1d, deg=2)[::-1], atol=1e-7)


@pytest.mark.skip(reason="TODO (Ch6): Bỏ skip sau khi cài đặt map_beta_bernoulli")
def test_map_converges_to_mle_when_n_large():
    theta_small = map_beta_bernoulli(7, 10, alpha=5.0, beta=5.0)
    theta_large = map_beta_bernoulli(7000, 10000, alpha=5.0, beta=5.0)
    assert abs(theta_small - 0.7) > abs(theta_large - 0.7)
    assert np.isclose(theta_large, 0.7, atol=1e-3)
