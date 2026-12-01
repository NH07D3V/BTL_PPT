"""Unit tests Chương 5 (`mlmath.ch5`), đối chiếu scipy.optimize."""

import numpy as np
import pytest

from mlmath.ch5 import (
    check_convexity_hessian,
    check_convexity_sampling,
    gradient_descent,
    newton_method,
    solve_lp,
)


@pytest.mark.skip(reason="TODO (Ch5): Bỏ skip sau khi cài đặt kiểm tra tính lồi")
def test_convexity_checks():
    convex_f = lambda x: float(np.sum(x ** 2))
    nonconvex_f = lambda x: float(x[0] ** 2 - x[1] ** 2)
    assert check_convexity_sampling(convex_f, dim=2) is True
    assert check_convexity_sampling(nonconvex_f, dim=2) is False
    pts = np.array([[0.0, 0.0], [1.0, -1.0]])
    assert check_convexity_hessian(convex_f, pts)["is_convex"] is True
    assert check_convexity_hessian(nonconvex_f, pts)["is_convex"] is False


@pytest.mark.skip(reason="TODO (Ch5): Bỏ skip sau khi cài đặt gradient_descent và newton_method")
def test_gd_and_newton_quadratic():
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, 2.0])
    f = lambda x: 0.5 * float(x @ A @ x) - float(b @ x)
    grad = lambda x: A @ x - b
    hess = lambda x: A
    x_exact = np.linalg.solve(A, b)

    res_gd = gradient_descent(f, grad, np.zeros(2), lr=0.1, max_iter=500, tol=1e-7)
    res_nt = newton_method(f, grad, hess, np.zeros(2))
    assert np.allclose(res_gd["x_opt"], x_exact, atol=1e-5)
    assert np.allclose(res_nt["x_opt"], x_exact, atol=1e-8)
    assert res_nt["n_iter"] <= 3


@pytest.mark.skip(reason="TODO (Ch5): Bỏ skip sau khi cài đặt solve_lp")
def test_publisher_lp_sample():
    # Bài nhà xuất bản: C có 1000, D có 800; A cần 800, B cần 600; giá [50, 80, 100, 40]
    c = [50.0, 80.0, 100.0, 40.0]
    A_ub = [[1, 1, 0, 0], [0, 0, 1, 1]]
    b_ub = [1000.0, 800.0]
    A_eq = [[1, 0, 1, 0], [0, 1, 0, 1]]
    b_eq = [800.0, 600.0]
    res = solve_lp(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq)
    # Tối ưu: C->A 800, C->B 0, D->A 0, D->B 600 => chi phí 800*50 + 600*40 = 64000
    assert np.isclose(res["fun"], 64000.0)
