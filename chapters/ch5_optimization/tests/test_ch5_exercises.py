"""Tests kiểm chứng độc lập cho đề mẫu & 2 bài tự đặt Chương 5."""

from pathlib import Path

import numpy as np

from chapters.ch5_optimization.src.exercises import (
    lecture_sample_1_publisher_lp,
    lecture_sample_2_cutting_stock,
    lecture_sample_3_open_transportation,
    lecture_sample_4_boat_to_island_qp,
    self_posed_basic,
    self_posed_ml_logistic_gd_newton,
)
from notebooks.visualizations import plot_ch5_gd_contours


def test_lecture_samples_ch5():
    pub = lecture_sample_1_publisher_lp()
    assert np.isclose(pub["fun"], 64000.0)

    cut = lecture_sample_2_cutting_stock()
    assert cut["feasible"] is True
    # P1=15, P3=40/3 => trim = 15*10 + (40/3)*10 = 283.333...
    assert np.isclose(cut["fun"], 150.0 + 400.0 / 3.0, atol=1e-6)

    trans = lecture_sample_3_open_transportation()
    assert trans["feasible"] is True
    assert np.isclose(trans["fun"], 64000.0)

    boat = lecture_sample_4_boat_to_island_qp()
    # Điểm gần (5, 4) nhất trên {x1+x2<=4, x1<=3, x>=0} là (2.5, 1.5)
    assert np.allclose(boat["projected_gd"]["x_opt"], np.array([2.5, 1.5]), atol=1e-4)
    assert np.allclose(boat["frank_wolfe"]["x_opt"], np.array([2.5, 1.5]), atol=1e-3)


def test_self_posed_basic_lp_and_convexity():
    res = self_posed_basic()
    # max 40x1 + 30x2 s.t. x1+x2<=12, 2x1+x2<=16 => x* = (4, 8), max = 400
    assert np.allclose(res["lp"]["x"], np.array([4.0, 8.0]), atol=1e-6)
    assert np.isclose(res["lp"]["max_profit"], 400.0)
    assert res["convex_sampling"] is True and res["convex_hessian"] is True
    assert res["nonconvex_sampling"] is False and res["nonconvex_hessian"] is False


def test_self_posed_ml_logistic_matches_scipy_minimize():
    from scipy.optimize import minimize

    res = self_posed_ml_logistic_gd_newton()
    oracle = minimize(res["loss_fn"], np.zeros(3), method="BFGS", options={"gtol": 1e-10})
    assert res["gd"]["converged"] is True and res["newton"]["converged"] is True
    assert np.allclose(res["gd"]["x_opt"], oracle.x, atol=1e-4)
    assert np.allclose(res["newton"]["x_opt"], oracle.x, atol=1e-6)
    assert res["newton"]["n_iter"] < res["gd"]["n_iter"]


def test_plot_ch5_contours_generates_png(tmp_path: Path):
    out = tmp_path / "ch5_contours.png"
    plot_ch5_gd_contours(save_path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 1000
