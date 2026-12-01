"""Tests kiểm chứng độc lập cho đề mẫu & 2 bài tự đặt Chương 6."""

from pathlib import Path

import numpy as np

from chapters.ch6_estimation.src.exercises import (
    lecture_sample_1_365_households,
    lecture_sample_2_ols_line,
    lecture_sample_3_mle_suite,
    lecture_sample_4_map_beta_bernoulli,
    mle_convergence_rate_experiment,
    self_posed_basic_ci_coverage,
    self_posed_ml_gaussian_classifier,
)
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


def test_self_posed_basic_bias_and_10k_coverage():
    res = self_posed_basic_ci_coverage()
    bias = res["bias"]
    # Độ chệch lý thuyết: E[S^2] = 0.9 * 4 = 3.6, E[S'^2] = 4.0
    assert abs(bias["mean_s2_biased"] - bias["expected_biased"]) < 0.08
    assert abs(bias["mean_s2_unbiased"] - bias["true_var"]) < 0.08

    cov = res["coverage_10k"]
    assert cov["n_trials"] == 10_000
    assert 0.94 <= cov["z_known_var"] <= 0.96
    assert 0.94 <= cov["t_unknown_var"] <= 0.96
    assert 0.94 <= cov["chi2_variance"] <= 0.96
    assert 0.94 <= cov["t_one_sided_greater"] <= 0.96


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
