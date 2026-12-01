"""Unit tests Chương 5 (`mlmath.ch5`), đối chiếu scipy.optimize."""

import numpy as np
import pytest

from mlmath.ch5 import (
    check_convexity_hessian,
    check_convexity_sampling,
    gradient_descent,
    lagrange_quadratic_equality,
    nearest_point_polytope,
    newton_method,
    solve_lp,
    verify_lp_constraints,
)


@pytest.mark.parametrize(
    "fn,expected",
    [
        (lambda x: float(x[0] ** 2 + x[1] ** 2), True),            # lồi chặt
        (lambda x: float(3 * x[0] - 2 * x[1] + 1), True),          # lồi (affine)
        (lambda x: float(np.exp(x[0]) + x[1] ** 4), True),         # lồi chặt
        (lambda x: float(np.log(1 + np.exp(x[0])) + x[1] ** 2), True),  # lồi
        (lambda x: float(x[0] ** 2 - x[1] ** 2), False),           # không lồi (yên ngựa)
        (lambda x: float(np.sin(x[0]) + np.cos(x[1])), False),     # không lồi
    ],
)
def test_convexity_checks_six_functions(fn, expected):
    pts = np.array([[0.0, 0.0], [1.0, -1.0], [-1.5, 0.5]])
    assert check_convexity_sampling(fn, dim=2, bounds=(-2.0, 2.0)) is expected
    assert check_convexity_hessian(fn, pts)["is_convex"] is expected


def test_gd_variants_and_newton_quadratic():
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, 2.0])
    f = lambda x: 0.5 * float(x @ A @ x) - float(b @ x)
    grad = lambda x: A @ x - b
    hess = lambda x: A
    x_exact = np.linalg.solve(A, b)

    res_gd = gradient_descent(f, grad, np.zeros(2), lr=0.1, max_iter=500, tol=1e-7)
    res_bt = gradient_descent(f, grad, np.zeros(2), backtracking=True, max_iter=500, tol=1e-7)
    res_mom = gradient_descent(f, grad, np.zeros(2), lr=0.1, momentum=0.7, max_iter=500, tol=1e-7)
    res_nt = newton_method(f, grad, hess, np.zeros(2))

    for res in (res_gd, res_bt, res_mom):
        assert res["converged"] is True
        assert np.allclose(res["x_opt"], x_exact, atol=1e-5)
    assert np.allclose(res_nt["x_opt"], x_exact, atol=1e-8)
    assert res_nt["n_iter"] <= 3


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
    assert verify_lp_constraints(res["x"], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq) is True


def test_lagrange_equality_and_qp_polytope():
    from scipy.optimize import minimize

    # min 0.5*(x1^2 + x2^2) s.t. x1 + x2 = 2 => x* = (1, 1)
    Q = np.eye(2)
    c = np.zeros(2)
    A = np.array([[1.0, 1.0]])
    b = np.array([2.0])
    x_opt, _ = lagrange_quadratic_equality(Q, c, A, b)
    assert np.allclose(x_opt, np.array([1.0, 1.0]))

    # QP tìm điểm gần x0=(4, 4) trên hình vuông [0, 2] x [0, 3] => x* = (2, 3)
    x0 = np.array([4.0, 4.0])
    G = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    h = np.array([2.0, 3.0, 0.0, 0.0])
    res_pgd = nearest_point_polytope(x0, G, h, method="projected_gd")
    res_fw = nearest_point_polytope(x0, G, h, method="frank_wolfe")
    oracle = minimize(
        lambda x: 0.5 * np.sum((x - x0) ** 2),
        x0=np.array([1.0, 1.0]),
        constraints={"type": "ineq", "fun": lambda x: h - G @ x},
    )
    assert np.allclose(res_pgd["x_opt"], oracle.x, atol=1e-4)
    assert np.allclose(res_fw["x_opt"], oracle.x, atol=1e-3)
