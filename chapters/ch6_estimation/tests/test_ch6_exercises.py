"""Tests kiểm chứng độc lập cho đề mẫu & 2 bài tự đặt Chương 6."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chapters.ch6_estimation.src.exercises import (
    lecture_sample_1_365_households,
    lecture_sample_2_ols_line,
    lecture_sample_3_mle_suite,
    lecture_sample_4_map_beta_bernoulli,
    mle_convergence_rate_experiment,
    self_posed_basic_ci_coverage,
    self_posed_ml_gaussian_classifier,
)
from mlmath.ch6 import ci_proportion
from notebooks.visualizations import plot_ch6_map_vs_mle_and_ci_coverage


def test_lecture_samples_ch6():
    from scipy import stats

    hh = lecture_sample_1_365_households()
    expanded = np.repeat(hh["midpoints"], hh["counts"])
    assert hh["stats"]["n"] == 365.0
    assert np.isclose(hh["stats"]["mean"], np.mean(expanded))
    assert np.isclose(hh["stats"]["var"], np.var(expanded, ddof=0))
    assert np.isclose(hh["stats"]["var_unbiased"], np.var(expanded, ddof=1))
    sp_t = stats.t.interval(0.95, df=364, loc=np.mean(expanded), scale=stats.sem(expanded))
    assert np.allclose(hh["ci_mean_95"], sp_t)

    a, b = lecture_sample_2_ols_line()
    x_tbl = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y_tbl = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 11.9])
    b_np, a_np = np.polyfit(x_tbl, y_tbl, deg=1)
    assert np.isclose(a, a_np) and np.isclose(b, b_np)

    mle_res = lecture_sample_3_mle_suite()
    assert np.allclose(mle_res["normal"]["closed"], mle_res["normal"]["gd"], atol=1e-4)
    assert np.isclose(mle_res["binomial"]["closed"], mle_res["binomial"]["gd"], atol=1e-5)
    assert np.isclose(mle_res["poisson"]["closed"], mle_res["poisson"]["gd"], atol=1e-5)
    assert np.isclose(mle_res["exponential"]["closed"], mle_res["exponential"]["gd"], atol=1e-5)

    map_res = lecture_sample_4_map_beta_bernoulli()
    curve = map_res["curve"]
    # Khi n tăng, sai khác |MAP - MLE| giảm đơn điệu và tiên nghiệm Uniform khớp MLE
    assert abs(curve[0]["map_beta_2_8"] - curve[0]["mle"]) > abs(
        curve[-1]["map_beta_2_8"] - curve[-1]["mle"]
    )
    assert np.isclose(curve[0]["map_uniform"], curve[0]["mle"])


@pytest.fixture(scope="module")
def mle_suite() -> dict[str, Any]:
    return lecture_sample_3_mle_suite()


@pytest.mark.parametrize("method", ["closed", "gd"])
def test_multivariate_normal_mle_matches_hand_solution(mle_suite: dict[str, Any], method: str) -> None:
    mu, sigma = mle_suite["multivariate_normal"][method]
    assert np.max(np.abs(mu - np.array([1.0, -2.0]))) < 1e-5
    assert np.max(np.abs(sigma - np.array([[2.0, 1.0], [1.0, 1.0]]))) < 1e-5
    np.testing.assert_array_equal(sigma, sigma.T)
    assert np.all(np.linalg.eigvalsh(sigma) > 0.0)


@pytest.mark.parametrize("method", ["closed", "gd"])
def test_categorical_mle_matches_hand_solution(mle_suite: dict[str, Any], method: str) -> None:
    p = mle_suite["categorical"][method]
    assert np.max(np.abs(p - np.array([0.2, 0.3, 0.5]))) < 1e-5
    assert np.all(p > 0.0)
    assert math.isclose(float(np.sum(p)), 1.0, rel_tol=0.0, abs_tol=1e-12)


@pytest.mark.parametrize(
    ("distribution", "initial_nll", "optimal_nll"),
    [
        ("multivariate_normal", 4 * math.log(2 * math.pi) + 16, 4 * (math.log(2 * math.pi) + 1)),
        ("categorical", 10 * math.log(3), -(2 * math.log(0.2) + 3 * math.log(0.3) + 5 * math.log(0.5))),
    ],
    ids=["multivariate_normal", "categorical"],
)
def test_numerical_mle_converges_and_reduces_nll(
    mle_suite: dict[str, Any], distribution: str, initial_nll: float, optimal_nll: float
) -> None:
    result = mle_suite[distribution]
    assert result["converged"]
    assert result["nll_final"] < result["nll_initial"]
    assert result["nll_initial"] == pytest.approx(initial_nll, rel=0, abs=1e-12)
    assert result["nll_final"] == pytest.approx(optimal_nll, rel=0, abs=1e-10)


@pytest.fixture(scope="module")
def basic_ci_experiment() -> dict[str, Any]:
    return self_posed_basic_ci_coverage()


def test_self_posed_basic_bias_and_10k_coverage(basic_ci_experiment: dict[str, Any]) -> None:
    bias = basic_ci_experiment["bias"]
    # Độ chệch lý thuyết: E[S^2] = 0.9 * 4 = 3.6, E[S'^2] = 4.0
    assert abs(bias["mean_s2_biased"] - bias["expected_biased"]) < 0.08
    assert abs(bias["mean_s2_unbiased"] - bias["true_var"]) < 0.08

    cov = basic_ci_experiment["coverage_10k"]
    assert cov["n_trials"] == 10_000
    assert 0.94 <= cov["z_known_var"] <= 0.96
    assert 0.94 <= cov["t_unknown_var"] <= 0.96
    assert 0.94 <= cov["chi2_variance"] <= 0.96
    assert 0.94 <= cov["t_one_sided_greater"] <= 0.96


@pytest.mark.parametrize(
    ("alternative", "first", "last", "exact_coverage", "expected_hits"),
    [
        ("two-sided", 51, 69, 0.948117979, 9482),
        ("less", 52, 100, 0.957698580, 9558),
        ("greater", 0, 67, 0.938496090, 9379),
    ],
)
def test_wald_proportion_coverage_against_scipy(
    basic_ci_experiment: dict[str, Any], alternative: str, first: int, last: int,
    exact_coverage: float, expected_hits: int,
) -> None:
    from scipy import stats

    n, p, n_trials = 100, 0.6, 10_000
    counts = np.arange(n + 1)
    estimates = counts / n
    errors = np.sqrt(estimates * (1 - estimates) / n)
    if alternative == "two-sided":
        margin = stats.norm.ppf(0.975) * errors
        contains_p = (estimates - margin <= p) & (p <= estimates + margin)
    elif alternative == "less":
        contains_p = p <= estimates + stats.norm.ppf(0.95) * errors
    else:
        contains_p = estimates - stats.norm.ppf(0.95) * errors <= p

    np.testing.assert_array_equal(counts[contains_p], np.arange(first, last + 1))
    assert stats.binom.pmf(counts[contains_p], n, p).sum() == pytest.approx(exact_coverage, rel=0, abs=5e-10)

    successes = np.random.default_rng(2027).binomial(n, p, size=n_trials)
    oracle_hits = int(np.count_nonzero(contains_p[successes]))
    assert oracle_hits == expected_hits
    results = basic_ci_experiment["proportion_coverage_10k"]
    assert (results["n"], results["true_p"], results["n_trials"]) == (n, p, n_trials)
    assert results[alternative] == {"hits": oracle_hits, "coverage": oracle_hits / n_trials}


@pytest.mark.parametrize(("count", "covering_alternative"), [(0, "greater"), (100, "less")])
def test_wald_proportion_coverage_at_extreme_counts(count: int, covering_alternative: str) -> None:
    p = 0.6
    for alternative in ("two-sided", "less", "greater"):
        lower, upper = ci_proportion(count, 100, confidence=0.95, alternative=alternative)
        assert (lower <= p <= upper) == (alternative == covering_alternative)


def test_self_posed_ml_gaussian_classifier_vs_sklearn():
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    res = self_posed_ml_gaussian_classifier()
    qda = QuadraticDiscriminantAnalysis().fit(res["X_train"], res["y_train"])
    acc_qda = float(np.mean(qda.predict(res["X_test"]) == res["y_test"]))
    assert res["test_acc"] >= 0.93
    assert abs(res["test_acc"] - acc_qda) <= 0.03


def test_plot_ch6_generates_png(tmp_path: Path):
    out = tmp_path / "ch6_map_mle_ci.png"
    plot_ch6_map_vs_mle_and_ci_coverage(save_path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 1000


def test_mle_rmse_decays_as_inverse_sqrt_n():
    rows = mle_convergence_rate_experiment()
    # Mỗi lần n tăng 4x, sai số RMSE giảm khoảng 2x và bám sát sigma/sqrt(n)
    for row in rows:
        assert 0.85 <= row["ratio_emp_to_theory"] <= 1.15
    assert rows[0]["rmse_empirical"] > rows[1]["rmse_empirical"] > rows[2]["rmse_empirical"] > rows[3]["rmse_empirical"]
