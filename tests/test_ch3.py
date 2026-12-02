"""Unit tests Chương 3 (`mlmath.ch3`), kiểm tra đạo hàm số & bảng đạo hàm giải tích."""

import numpy as np
import pytest

from mlmath.ch3 import (
    DERIVATIVE_TABLE_NAMES,
    chain_rule_jacobian,
    grad_bilinear_matrix,
    grad_det,
    grad_frobenius_sq,
    grad_least_squares,
    grad_linear,
    grad_logistic_loss,
    grad_quadratic,
    grad_ridge_loss,
    grad_trace_AX,
    grad_trace_XTAX,
    hess_ridge_loss,
    jacobian_linear_map,
    numerical_gradient,
    numerical_gradient_forward,
    numerical_hessian,
    numerical_jacobian,
    product_rule_grad,
    taylor_first_order,
    taylor_second_order,
)


@pytest.mark.parametrize("delta", [1e-4, 1e-5, 1e-6])
def test_numerical_gradient_oracles_from_spec(delta):
    rng = np.random.default_rng(1)
    a = rng.normal(size=4)
    A = rng.normal(size=(4, 4))
    b = rng.normal(size=4)
    x = rng.normal(size=4)
    x_orig = x.copy()

    g1 = numerical_gradient(lambda v: float(a @ v), x, delta=delta)
    assert np.allclose(g1, grad_linear(a, x), rtol=1e-6)

    g2 = numerical_gradient(lambda v: float(v @ A @ v), x, delta=delta)
    assert np.allclose(g2, grad_quadratic(A, x), rtol=1e-6)

    g3 = numerical_gradient(lambda v: float(np.sum((A @ v - b) ** 2)), x, delta=delta)
    assert np.allclose(g3, grad_least_squares(A, b, x), rtol=1e-6)
    assert np.array_equal(x, x_orig), "Không được sửa mảng x đầu vào!"


def test_numerical_gradient_spec_edge_cases_and_sympy():
    import sympy as sp

    # Biên mục 9.4: n = 1, x chứa 0, f trả về kiểu int
    g_int = numerical_gradient(lambda v: int(round(3 * v[0] ** 2)), np.array([0.0]))
    assert g_int.shape == (1,)
    assert np.isclose(g_int[0], 0.0, atol=1e-6)

    # Đối chiếu SymPy trên f(x1, x2) = x1^2 - 2*x1*x2 + 2*x2^2
    x1, x2 = sp.symbols("x1 x2")
    expr = x1 ** 2 - 2 * x1 * x2 + 2 * x2 ** 2
    sym_grad = [sp.diff(expr, v) for v in (x1, x2)]
    pt = np.array([1.2, -0.7])
    expected = np.array([float(g.subs({x1: pt[0], x2: pt[1]})) for g in sym_grad])
    f_num = lambda v: float(v[0] ** 2 - 2 * v[0] * v[1] + 2 * v[1] ** 2)
    assert np.allclose(numerical_gradient(f_num, pt), expected, rtol=1e-6)

    # Sai phân trung tâm chính xác hơn sai phân tiến trên hàm phi tuyến
    err_fwd = np.linalg.norm(numerical_gradient_forward(lambda v: float(np.exp(v[0])), [1.0], delta=1e-3) - np.e)
    err_ctr = np.linalg.norm(numerical_gradient(lambda v: float(np.exp(v[0])), [1.0], delta=1e-3) - np.e)
    assert err_ctr < err_fwd * 1e-3

    with pytest.raises(ValueError):
        numerical_gradient(f_num, pt, delta=0.0)


def test_numerical_gradient_cubic_truncation_errors() -> None:
    def cubic(x: np.ndarray) -> float:
        value = float(x[0])
        return value * value * value

    x = np.array([1.0])
    exact = 3.0
    for delta in (0.125, 0.0625):
        forward_error = numerical_gradient_forward(cubic, x, delta=delta)[0] - exact
        central_error = numerical_gradient(cubic, x, delta=delta)[0] - exact
        assert forward_error == pytest.approx(3 * delta + delta**2, rel=0, abs=1e-15)
        assert central_error == pytest.approx(delta**2, rel=0, abs=1e-15)


def test_jacobian_linear_map_oracle():
    A = np.array([[1.0, -2.0, 3.0], [0.5, 4.0, -1.0]])
    x = np.array([1.0, 0.0, -2.0])
    assert np.allclose(numerical_jacobian(lambda v: A @ v, x), jacobian_linear_map(A, x), rtol=1e-6)


def test_derivative_table_automated():
    assert len(DERIVATIVE_TABLE_NAMES) >= 8
    rng = np.random.default_rng(7)
    X = rng.normal(size=(3, 3)) + 2.0 * np.eye(3)
    A = rng.normal(size=(3, 3))
    a = rng.normal(size=3)
    b = rng.normal(size=3)
    x = rng.normal(size=3)

    def num_grad_mat(fn, M):
        flat_g = numerical_gradient(lambda v: fn(v.reshape(M.shape)), M.ravel())
        return flat_g.reshape(M.shape)

    table = {
        "linear: a^T x": (grad_linear(a, x), numerical_gradient(lambda v: float(a @ v), x)),
        "linear_map: A x": (jacobian_linear_map(A, x), numerical_jacobian(lambda v: A @ v, x)),
        "quadratic: x^T A x": (grad_quadratic(A, x), numerical_gradient(lambda v: float(v @ A @ v), x)),
        "least_squares: ||Ax - b||_2^2": (grad_least_squares(A, b, x), numerical_gradient(lambda v: float(np.sum((A @ v - b) ** 2)), x)),
        "trace_AX: tr(AX)": (grad_trace_AX(A, X), num_grad_mat(lambda M: float(np.trace(A @ M)), X)),
        "trace_XTAX: tr(X^T A X)": (grad_trace_XTAX(A, X), num_grad_mat(lambda M: float(np.trace(M.T @ A @ M)), X)),
        "bilinear_matrix: a^T X b": (grad_bilinear_matrix(a, b, X), num_grad_mat(lambda M: float(a @ M @ b), X)),
        "frobenius_sq: ||X||_F^2": (grad_frobenius_sq(X), num_grad_mat(lambda M: float(np.sum(M ** 2)), X)),
        "determinant: det(X)": (grad_det(X), num_grad_mat(lambda M: float(np.linalg.det(M)), X)),
    }
    for name in DERIVATIVE_TABLE_NAMES:
        analytic, numeric = table[name]
        assert np.allclose(analytic, numeric, rtol=1e-5), f"Sai lệch ở {name}"


def test_lecture_quadratic_hessian_and_taylor():
    # f(x1, x2) = x1^2 - 2*x1*x2 + 2*x2^2 -> H = [[2, -2], [-2, 4]]
    f = lambda x: float(x[0] ** 2 - 2 * x[0] * x[1] + 2 * x[1] ** 2)
    H = numerical_hessian(f, np.array([1.5, -0.5]))
    assert np.allclose(H, np.array([[2.0, -2.0], [-2.0, 4.0]]), atol=1e-5)

    # Với hàm bậc 2, Taylor bậc 2 phải chính xác tuyệt đối
    x0 = np.array([1.0, -1.0])
    x = np.array([1.5, -0.4])
    t2 = taylor_second_order(
        f,
        lambda v: numerical_gradient(f, v),
        lambda v: numerical_hessian(f, v),
        x0,
        x,
    )
    assert np.isclose(t2, f(x), atol=1e-6)
    t1 = taylor_first_order(f, lambda v: numerical_gradient(f, v), x0, x0 + 1e-3)
    assert abs(t1 - f(x0 + 1e-3)) < 1e-5


def test_chain_product_rules_and_ml_losses():
    # Chain & Product rule
    f_vec = lambda v: np.array([v[1], v[2], v[0]])
    g_vec = lambda u: np.array([u[0] + u[2], u[1] - u[2]])
    x = np.array([1.2, -0.5, 2.1])
    jf = numerical_jacobian(f_vec, x)
    jg = numerical_jacobian(g_vec, f_vec(x))
    assert np.allclose(chain_rule_jacobian(jg, jf), numerical_jacobian(lambda v: g_vec(f_vec(v)), x), rtol=1e-6)

    f_p = lambda v: np.array([v[0] ** 2, v[1] + 1.0])
    g_p = lambda v: np.array([v[0] - v[1], 2.0 * v[1]])
    prod_grad = product_rule_grad(f_p(x[:2]), g_p(x[:2]), numerical_jacobian(f_p, x[:2]), numerical_jacobian(g_p, x[:2]))
    assert np.allclose(prod_grad, numerical_gradient(lambda v: float(f_p(v) @ g_p(v)), x[:2]), rtol=1e-6)

    # ML Ridge & Logistic gradients checked via numerical_gradient
    rng = np.random.default_rng(5)
    X = rng.normal(size=(15, 3))
    y_reg = rng.normal(size=15)
    w = rng.normal(size=3)
    lam = 0.25

    ridge_fn = lambda wt: float(np.mean((X @ wt - y_reg) ** 2) + lam * np.sum(wt ** 2))
    assert np.allclose(grad_ridge_loss(X, y_reg, w, lam=lam), numerical_gradient(ridge_fn, w), rtol=1e-6)
    assert np.allclose(hess_ridge_loss(X, lam=lam), numerical_hessian(ridge_fn, w), atol=1e-5)

    y_bin = rng.integers(0, 2, size=15).astype(float)
    def bce_fn(wt):
        z = X @ wt
        p = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p)) + 0.5 * lam * np.sum(wt ** 2))

    assert np.allclose(grad_logistic_loss(X, y_bin, w, lam=lam), numerical_gradient(bce_fn, w), rtol=1e-6)
