"""Unit tests Chương 4 (`mlmath.ch4`), đối chiếu scipy.stats & mô phỏng Monte Carlo."""

import numpy as np
import pytest

from mlmath.ch4 import (
    CategoricalNaiveBayes,
    arrangements_count,
    bayes_posterior,
    binomial_cdf,
    binomial_pmf,
    chebyshev_bound,
    combinations_count,
    discrete_summary,
    exponential_cdf,
    exponential_pdf,
    hypergeometric_pmf,
    joint_discrete_analysis,
    markov_bound,
    normal_cdf,
    normal_pdf,
    permutations_count,
    poisson_cdf,
    poisson_pmf,
    sample_exponential,
    sample_multivariate_normal,
    sample_uniform,
    total_probability,
    uniform_cdf,
    uniform_pdf,
)


def test_combinatorics_and_distributions_vs_scipy():
    from scipy import stats

    assert permutations_count(6) == 720
    assert arrangements_count(10, 3) == 720
    assert combinations_count(50, 25) == 126410606437752

    assert np.isclose(binomial_pmf(3, 10, 0.4), stats.binom.pmf(3, 10, 0.4))
    assert np.isclose(binomial_cdf(4, 10, 0.4), stats.binom.cdf(4, 10, 0.4))
    assert np.isclose(hypergeometric_pmf(2, 20, 7, 5), stats.hypergeom.pmf(2, 20, 7, 5))
    assert np.isclose(poisson_pmf(4, 2.5), stats.poisson.pmf(4, 2.5))
    assert np.isclose(poisson_pmf(120, 100.0), stats.poisson.pmf(120, 100.0))
    assert np.isclose(poisson_cdf(4, 2.5), stats.poisson.cdf(4, 2.5))

    x = np.array([-1.0, 0.0, 1.5])
    assert np.allclose(normal_pdf(x, 0.5, 2.0), stats.norm.pdf(x, loc=0.5, scale=2.0))
    assert np.allclose(normal_cdf(x, 0.5, 2.0), stats.norm.cdf(x, loc=0.5, scale=2.0))
    assert np.allclose(uniform_pdf(np.array([-0.5, 0.5, 2.5]), 0.0, 2.0), stats.uniform.pdf([-0.5, 0.5, 2.5], loc=0.0, scale=2.0))
    assert np.allclose(uniform_cdf(np.array([-0.5, 0.5, 2.5]), 0.0, 2.0), stats.uniform.cdf([-0.5, 0.5, 2.5], loc=0.0, scale=2.0))
    assert np.allclose(exponential_pdf(np.array([-1.0, 0.0, 1.0]), lam=1.5), stats.expon.pdf([-1.0, 0.0, 1.0], scale=1 / 1.5))
    assert np.allclose(exponential_cdf(np.array([0.0, 1.0, 2.0]), lam=1.5), stats.expon.cdf([0.0, 1.0, 2.0], scale=1 / 1.5))


def test_bayes_matches_monte_carlo():
    priors = np.array([0.4, 0.35, 0.25])
    likelihoods = np.array([0.02, 0.03, 0.05])
    p_defective = total_probability(priors, likelihoods)
    post = bayes_posterior(priors, likelihoods)
    assert np.isclose(np.sum(post), 1.0)
    assert np.isclose(p_defective, 0.4 * 0.02 + 0.35 * 0.03 + 0.25 * 0.05)

    # Đối chiếu mô phỏng Monte Carlo N = 100,000
    rng = np.random.default_rng(42)
    N = 100_000
    factory = rng.choice(3, size=N, p=priors)
    defective = rng.random(size=N) < likelihoods[factory]
    mc_p_def = float(np.mean(defective))
    mc_post = np.array([float(np.mean(factory[defective] == i)) for i in range(3)])
    assert np.isclose(p_defective, mc_p_def, atol=0.002)
    assert np.allclose(post, mc_post, atol=0.025)


def test_inverse_samplers_and_bounds():
    rng = np.random.default_rng(123)
    exp_samples = sample_exponential(lam=2.0, size=50000, rng=rng)
    assert np.isclose(np.mean(exp_samples), 0.5, atol=0.02)
    uni_samples = sample_uniform(-1.0, 3.0, size=50000, rng=rng)
    assert np.all((uni_samples >= -1.0) & (uni_samples <= 3.0))
    assert np.isclose(np.mean(uni_samples), 1.0, atol=0.03)
    assert float(np.mean(exp_samples >= 2.0)) <= markov_bound(0.5, 2.0)
    assert float(np.mean(np.abs(exp_samples - 0.5) >= 1.5)) <= chebyshev_bound(0.25, 1.5)


def test_discrete_tables_and_multivariate_normal():
    summ = discrete_summary([10.0, 20.0, 30.0], [0.2, 0.5, 0.3])
    assert np.isclose(summ["mean"], 21.0)
    assert np.isclose(summ["mode"], 20.0)
    assert np.isclose(summ["median"], 20.0)

    joint = joint_discrete_analysis(
        [0.0, 1.0],
        [0.0, 2.0],
        [[0.25, 0.25], [0.15, 0.35]],
    )
    assert np.isclose(joint["EX"], 0.5)
    assert np.isclose(joint["EY"], 1.2)
    assert 0.0 <= joint["optimal_s"] <= 1.0

    rng = np.random.default_rng(7)
    mu = np.array([1.0, -2.0])
    cov = np.array([[2.0, 0.8], [0.8, 1.5]])
    samples = sample_multivariate_normal(mu, cov, size=20000, rng=rng)
    assert np.allclose(np.mean(samples, axis=0), mu, atol=0.05)
    assert np.allclose(np.cov(samples, rowvar=False), cov, atol=0.08)


def test_categorical_naive_bayes_matches_sklearn():
    from sklearn.naive_bayes import CategoricalNB

    rng = np.random.default_rng(0)
    X = rng.integers(0, 4, size=(100, 3))
    y = ((X[:, 0] + X[:, 1]) >= 3).astype(int)

    nb = CategoricalNaiveBayes(alpha=1.0).fit(X, y)
    sk_nb = CategoricalNB(alpha=1.0).fit(X, y)
    assert np.allclose(nb.predict_proba(X[:15]), sk_nb.predict_proba(X[:15]))
    assert np.array_equal(nb.predict(X[:15]), sk_nb.predict(X[:15]))
