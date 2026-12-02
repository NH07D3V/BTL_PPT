"""Tests kiểm chứng độc lập cho đề mẫu & 2 bài tự đặt Chương 5."""

from pathlib import Path

import numpy as np
import pytest

from chapters.ch5_optimization.src.exercises import (
    lecture_sample_1_publisher_lp,
    lecture_sample_2_cutting_stock,
    lecture_sample_3_open_transportation,
    lecture_sample_4_boat_to_island_qp,
    self_posed_basic,
    self_posed_ml_logistic_gd_newton,
)
from mlmath.ch5 import nearest_point_polytope, solve_transportation
from notebooks.visualizations import plot_ch5_gd_contours


def test_lecture_linear_programs_in_standard_form():
    pub = lecture_sample_1_publisher_lp()
    assert pub["feasible"] is True
    assert np.allclose(pub["x"], [800, 0, 0, 600])
    assert np.allclose(pub["slack"], [200, 200])
    assert np.isclose(pub["fun"], 64000.0)

    cut = lecture_sample_2_cutting_stock()
    assert cut["feasible"] is True
    assert np.allclose(cut["x"], [15, 0, 40 / 3])
    assert np.allclose(cut["surplus"], [0, 0])
    assert np.isclose(cut["fun"], 850.0 / 3.0)


@pytest.mark.parametrize(
    ("supply", "shipments", "cost", "dummy_source", "dummy_destination"),
    [
        ((800, 600), [[800, 0], [0, 600]], 64000, None, None),
        ((1000, 800), [[800, 0, 200], [0, 600, 200]], 64000, None, 2),
        ((800, 400), [[800, 0], [0, 400], [0, 200]], 56000, 2, None),
    ],
    ids=["balanced", "excess-supply", "shortage"],
)
def test_lecture_transportation_matches_hand_solution(
    supply, shipments, cost, dummy_source, dummy_destination
):
    result = lecture_sample_3_open_transportation(supply=supply)
    plan = result["shipments"]
    assert result["feasible"] is True
    assert result["dummy_source"] == dummy_source
    assert result["dummy_destination"] == dummy_destination
    assert np.allclose(plan, shipments)
    assert np.allclose(np.sum(plan, axis=1), result["supply"])
    assert np.allclose(np.sum(plan, axis=0), result["demand"])
    assert np.all(plan >= 0)
    assert np.isclose(result["fun"], cost)


def test_transportation_validation_and_zero_supply():
    with pytest.raises(ValueError, match="ma trận cước"):
        solve_transportation([1, 2], [3], [[1]])
    with pytest.raises(ValueError, match="không âm"):
        solve_transportation([-1], [2], [[10]])

    result = solve_transportation([0], [2], [[10]])
    assert result["dummy_source"] == 1
    assert np.allclose(result["shipments"], [[0], [2]])
    assert result["fun"] == 0.0


@pytest.mark.parametrize("slanted", [False, True], ids=["lecture-rectangle", "slanted-variant"])
def test_lecture_boat_projection_matches_hand_solution(slanted):
    if slanted:
        expected = [2.5, 1.5]
        distance = 5 / np.sqrt(2)
        G = np.array([[1, 1], [1, 0], [-1, 0], [0, -1]])
    else:
        expected = [4, 3]
        distance = 2 * np.sqrt(2)
        G = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])

    results = lecture_sample_4_boat_to_island_qp(slanted=slanted)
    assert set(results) == {"cvxopt", "projected_gd", "frank_wolfe"}
    for result in results.values():
        assert result["converged"] is True
        assert np.allclose(result["x_opt"], expected, rtol=0, atol=1e-6)
        assert np.isclose(result["distance"], distance, rtol=0, atol=1e-6)
        assert np.all(G @ result["x_opt"] <= np.array([4, 3, 0, 0]) + 1e-6)


@pytest.mark.parametrize(
    ("point", "expected", "distance"),
    [([2, 2], [2, 2], 0), ([2, 5], [2, 3], 2)],
    ids=["inside", "above-edge"],
)
def test_cvxopt_rectangle_projection_edges(point, expected, distance):
    G = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    result = nearest_point_polytope(point, G, [4, 3, 0, 0], method="cvxopt")
    assert np.allclose(result["x_opt"], expected, rtol=0, atol=1e-6)
    assert np.isclose(result["distance"], distance, rtol=0, atol=1e-6)


def test_cvxopt_projection_rejects_invalid_dimensions_and_nonconvergence():
    with pytest.raises(ValueError, match="Kích thước"):
        nearest_point_polytope([6, 5], [[1, 0]], [4, 3], method="cvxopt")
    with pytest.raises(ValueError, match="không trả nghiệm tối ưu"):
        nearest_point_polytope([6, 5], [[1, 0], [0, 1]], [4, 3], method="cvxopt", max_iter=1)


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
