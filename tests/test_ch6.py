"""Unit tests Chương 6 (`mlmath.ch6`), đối chiếu NumPy, SciPy, scikit-learn và Ch5 GD."""

import numpy as np
import pytest

from mlmath.ch3 import grad_least_squares
from mlmath.ch5 import gradient_descent
from mlmath.ch6 import (
    GaussianGenerativeClassifier,
    ci_mean_known_var,
    ci_mean_unknown_var,
    ci_proportion,
    ci_variance,
    grouped_sample_stats,
    map_beta_bernoulli,
    mle_binomial,
    mle_categorical,
    mle_exponential,
    mle_multivariate_normal,
    mle_normal_1d,
    mle_poisson,
    ols_multivariate,
    ols_polynomial,
    ols_simple,
    sample_mean,
    sample_variance,
    sample_vector_mean_cov,
)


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

    X_mat = rng.normal(loc=[1.0, -2.0], scale=[0.5, 1.5], size=(80, 2))
    mu_vec, cov_unbiased = sample_vector_mean_cov(X_mat, unbiased=True)
    _, cov_mle = mle_multivariate_normal(X_mat)
    assert np.allclose(mu_vec, np.mean(X_mat, axis=0))
    assert np.allclose(cov_unbiased, np.cov(X_mat, rowvar=False, ddof=1))
    assert np.allclose(cov_mle, np.cov(X_mat, rowvar=False, ddof=0))


def test_grouped_stats_and_all_confidence_intervals():
    from scipy import stats

    mids = np.array([15.0, 25.0, 35.0])
    counts = np.array([10, 20, 10])
    expanded = np.repeat(mids, counts)
    g = grouped_sample_stats(mids, counts)
    assert np.isclose(g["n"], 40.0)
    assert np.isclose(g["mean"], np.mean(expanded))
    assert np.isclose(g["var"], np.var(expanded, ddof=0))
    assert np.isclose(g["var_unbiased"], np.var(expanded, ddof=1))

    rng = np.random.default_rng(7)
    x = rng.normal(loc=10.0, scale=2.0, size=30)

    # KTC đã biết sigma
    lo_z, hi_z = ci_mean_known_var(x, sigma=2.0, confidence=0.95, alternative="two-sided")
    sp_lo_z, sp_hi_z = stats.norm.interval(0.95, loc=np.mean(x), scale=2.0 / np.sqrt(len(x)))
    assert np.allclose([lo_z, hi_z], [sp_lo_z, sp_hi_z])
    lo_z_less, hi_z_less = ci_mean_known_var(x, sigma=2.0, confidence=0.95, alternative="less")
    assert np.isneginf(lo_z_less) and np.isclose(hi_z_less, np.mean(x) + stats.norm.ppf(0.95) * 2.0 / np.sqrt(30))

    # KTC chưa biết sigma
    lo_t, hi_t = ci_mean_unknown_var(x, confidence=0.95, alternative="two-sided")
    sp_lo_t, sp_hi_t = stats.t.interval(0.95, df=len(x) - 1, loc=np.mean(x), scale=stats.sem(x))
    assert np.allclose([lo_t, hi_t], [sp_lo_t, sp_hi_t])

    # KTC tỷ lệ
    lo_p, hi_p = ci_proportion(60, 100, confidence=0.95, alternative="two-sided")
    z975 = stats.norm.ppf(0.975)
    se_p = np.sqrt(0.6 * 0.4 / 100.0)
    assert np.allclose([lo_p, hi_p], [0.6 - z975 * se_p, 0.6 + z975 * se_p])

    # KTC phương sai (hai phía + một phía)
    lo_v, hi_v = ci_variance(x, confidence=0.95, alternative="two-sided")
    ss = 29.0 * np.var(x, ddof=1)
    assert np.isclose(lo_v, ss / stats.chi2.ppf(0.975, df=29))
    assert np.isclose(hi_v, ss / stats.chi2.ppf(0.025, df=29))
    lo_v_less, hi_v_less = ci_variance(x, confidence=0.95, alternative="less")
    assert lo_v_less == 0.0 and np.isclose(hi_v_less, ss / stats.chi2.ppf(0.05, df=29))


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


def test_ols_matches_lstsq_polyfit_and_ch3_gradient():
    x_s = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_s = np.array([3.0, 5.1, 6.9, 9.2, 10.8])
    a, b = ols_simple(x_s, y_s)
    b_np, a_np = np.polyfit(x_s, y_s, deg=1)
    assert np.isclose(a, a_np) and np.isclose(b, b_np)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = 2.0 + 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.1 * rng.normal(size=50)
    w = ols_multivariate(X, y, add_intercept=True)
    X_aug = np.column_stack([np.ones(len(X)), X])
    w_oracle, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    assert np.allclose(w, w_oracle, atol=1e-7)
    # Tại nghiệm OLS, gradient Ch3 của ||Xw - y||^2 phải xấp xỉ 0
    assert np.allclose(grad_least_squares(X_aug, y, w), np.zeros(4), atol=1e-7)

    x_1d = np.linspace(-2.0, 2.0, 20)
    y_1d = 1.0 - 2.0 * x_1d + 0.5 * x_1d ** 2
    coeffs = ols_polynomial(x_1d, y_1d, degree=2)
    assert np.allclose(coeffs, np.polyfit(x_1d, y_1d, deg=2)[::-1], atol=1e-7)


def test_mle_suite_matches_numerical_loglik_and_map():
    rng = np.random.default_rng(2026)

    # Exponential MLE đối chiếu GD cực tiểu hóa -log L(lam) = -n log(lam) + lam sum(x)
    x_exp = rng.exponential(scale=1.0 / 2.5, size=60)
    lam_hat = mle_exponential(x_exp)
    sum_x = float(np.sum(x_exp))
    n = float(len(x_exp))
    nll = lambda th: -n * np.log(max(float(th[0]), 1e-9)) + float(th[0]) * sum_x
    grad_nll = lambda th: np.array([-n / float(th[0]) + sum_x])
    gd_res = gradient_descent(nll, grad_nll, np.array([1.0]), backtracking=True, max_iter=200, tol=1e-9)
    assert np.isclose(lam_hat, float(gd_res["x_opt"][0]), atol=1e-6)

    assert np.allclose(mle_categorical([2, 3, 5]), [0.2, 0.3, 0.5])
    assert np.isclose(mle_binomial(35, 50), 0.7)
    assert np.isclose(mle_poisson([0, 2, 1, 3, 4]), 2.0)

    # MAP với alpha=beta=1 trùng MLE
    assert np.isclose(map_beta_bernoulli(7, 10, alpha=1.0, beta=1.0), 0.7)
    theta_small = map_beta_bernoulli(7, 10, alpha=5.0, beta=5.0)
    theta_large = map_beta_bernoulli(7000, 10000, alpha=5.0, beta=5.0)
    assert abs(theta_small - 0.7) > abs(theta_large - 0.7)
    assert np.isclose(theta_large, 0.7, atol=1e-3)


def test_gaussian_generative_classifier_and_validation_errors():
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    rng = np.random.default_rng(123)
    X0 = rng.normal(loc=[-2.0, -1.5], scale=[0.8, 1.0], size=(60, 2))
    X1 = rng.normal(loc=[2.0, 1.5], scale=[1.0, 0.7], size=(60, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 60 + [1] * 60)

    clf = GaussianGenerativeClassifier(reg_param=1e-6).fit(X, y)
    probs = clf.predict_proba(X)
    assert np.allclose(np.sum(probs, axis=1), 1.0)
    acc_ours = float(np.mean(clf.predict(X) == y))

    qda = QuadraticDiscriminantAnalysis().fit(X, y)
    acc_sklearn = float(np.mean(qda.predict(X) == y))
    assert acc_ours >= 0.95
    assert abs(acc_ours - acc_sklearn) <= 0.02

    # Các ca biên lỗi
    with pytest.raises(ValueError):
        sample_variance([1.0], unbiased=True)
    with pytest.raises(ValueError):
        ci_mean_known_var([1.0, 2.0], sigma=-1.0)
    with pytest.raises(ValueError):
        mle_exponential([1.0, 0.0, 2.0])
    with pytest.raises(ValueError):
        ols_simple([2.0, 2.0, 2.0], [1.0, 3.0, 5.0])
