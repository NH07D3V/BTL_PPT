"""Tests kiểm chứng độc lập cho đề mẫu & 2 bài tự đặt Chương 3."""

from pathlib import Path

import numpy as np

from chapters.ch3_matrix_calculus.src.exercises import (
    lecture_sample_1_quadratic,
    lecture_sample_2_chain_rule,
    lecture_sample_3_product_rule,
    lecture_sample_4_norms_gradients,
    self_posed_basic,
    self_posed_ml_ridge_and_pd_check,
)
from mlmath.ch3 import numerical_gradient
from notebooks.visualizations import plot_ch3_numerical_diff_error, plot_ch3_taylor_error


def test_lecture_samples_ch3():
    q = lecture_sample_1_quadratic()
    assert np.allclose(q["grad"], np.array([-2.0, 6.0]), atol=1e-6)
    assert np.allclose(q["hess"], np.array([[2.0, -2.0], [-2.0, 4.0]]), atol=1e-5)

    cr = lecture_sample_2_chain_rule()
    assert np.allclose(cr["j_chain"], cr["j_direct"], rtol=1e-6)

    pr = lecture_sample_3_product_rule()
    assert np.allclose(pr["grad_rule"], pr["grad_num"], rtol=1e-6)

    nm = lecture_sample_4_norms_gradients()
    assert np.allclose(nm["ls_analytic"], nm["ls_numeric"], rtol=1e-6)
    assert np.allclose(nm["frob_analytic"], nm["frob_numeric"], rtol=1e-6)


def test_self_posed_basic_matrix_3x3():
    res = self_posed_basic()
    assert np.allclose(res["grad_analytic"], res["grad_numeric"], rtol=1e-5)


def test_self_posed_ml_ridge_and_logistic():
    res = self_posed_ml_ridge_and_pd_check()
    assert res["is_hessian_pd"] is True
    X, y_reg, y_bin, w, lam = res["X"], res["y_reg"], res["y_bin"], res["w"], res["lam"]

    ridge_fn = lambda wt: float(np.mean((X @ wt - y_reg) ** 2) + lam * np.sum(wt ** 2))
    assert np.allclose(res["g_ridge"], numerical_gradient(ridge_fn, w), rtol=1e-6)

    def log_fn(wt):
        z = X @ wt
        p = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p)) + 0.5 * lam * np.sum(wt ** 2))

    assert np.allclose(res["g_log"], numerical_gradient(log_fn, w), rtol=1e-6)


def test_plot_ch3_visuals_generate_png(tmp_path: Path):
    p1 = tmp_path / "diff_err.png"
    p2 = tmp_path / "taylor_err.png"
    plot_ch3_numerical_diff_error(save_path=str(p1), show=False)
    plot_ch3_taylor_error(save_path=str(p2), show=False)
    assert p1.exists() and p1.stat().st_size > 1000
    assert p2.exists() and p2.stat().st_size > 1000
