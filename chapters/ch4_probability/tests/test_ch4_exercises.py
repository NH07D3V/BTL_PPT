"""Tests kiểm chứng độc lập cho đề mẫu & 2 bài tự đặt Chương 4."""

from pathlib import Path

import numpy as np

from chapters.ch4_probability.src.exercises import (
    lecture_sample_1_factories_bayes,
    lecture_sample_2_mcq_bernoulli,
    lecture_sample_3_investment_risk,
    lecture_sample_4_portfolio_joint,
    self_posed_basic_monte_carlo,
    self_posed_ml_naive_bayes,
)
from notebooks.visualizations import plot_ch4_lln_clt_and_histograms


def test_lecture_samples_ch4():
    f_res = lecture_sample_1_factories_bayes()
    assert np.isclose(f_res["p_defective"], 0.031)
    assert f_res["most_likely_factory"] == 3

    mcq = lecture_sample_2_mcq_bernoulli()
    assert mcq["best_k"] == 5

    inv = lecture_sample_3_investment_risk()
    assert np.isclose(inv["A"]["mean"], inv["B"]["mean"])
    assert inv["safer_project"] == "A"
    assert inv["A"]["p_loss"] == 0.0 and inv["B"]["p_loss"] == 0.25

    port = lecture_sample_4_portfolio_joint()
    assert 0.0 <= port["optimal_s"] <= 1.0


def test_self_posed_basic_bayes_monte_carlo():
    res = self_posed_basic_monte_carlo()
    # P(bệnh | +) = (0.01*0.95) / (0.01*0.95 + 0.99*0.04) ≈ 0.19348
    assert np.isclose(res["exact_posterior"][0], 0.0095 / (0.0095 + 0.0396))
    # Vì P(+) chỉ ~4.91%, kích thước mẫu điều kiện tại N=100,000 chỉ ~4,910 (SE ~0.0056);
    # tại N=500,000 (~24,550 ca dương tính), sai số giảm rõ < 0.008.
    assert res["mc_errors_by_N"][100_000] < 0.015
    assert res["mc_errors_by_N"][500_000] < 0.008


def test_self_posed_ml_naive_bayes_matches_sklearn():
    from sklearn.naive_bayes import CategoricalNB

    res = self_posed_ml_naive_bayes()
    sk_nb = CategoricalNB(alpha=1.0).fit(res["X_train"], res["y_train"])
    assert np.allclose(res["proba"], sk_nb.predict_proba(res["X_test"]))
    assert np.array_equal(res["preds"], sk_nb.predict(res["X_test"]))


def test_plot_ch4_generates_png(tmp_path: Path):
    out = tmp_path / "ch4_lln_clt.png"
    plot_ch4_lln_clt_and_histograms(save_path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 1000
