"""Unit tests Chương 3 (`mlmath.ch3`), kiểm tra đạo hàm số & bảng đạo hàm giải tích."""

import numpy as np
import pytest

from mlmath.ch3 import (
    grad_bilinear_matrix,
    grad_det,
    grad_frobenius_sq,
    grad_least_squares,
    grad_linear,
    grad_quadratic,
    grad_trace_AX,
    grad_trace_XTAX,
    numerical_gradient,
    numerical_hessian,
)


@pytest.mark.skip(reason="TODO (Ch3): Bỏ skip sau khi cài đặt numerical_gradient và bảng đạo hàm")
def test_numerical_gradient_oracles_from_spec():
    rng = np.random.default_rng(1)
    a = rng.normal(size=4)
    A = rng.normal(size=(4, 4))
    b = rng.normal(size=4)
    x = rng.normal(size=4)

    g1 = numerical_gradient(lambda v: float(a @ v), x)
    assert np.allclose(g1, grad_linear(a, x), rtol=1e-6)

    g2 = numerical_gradient(lambda v: float(v @ A @ v), x)
    assert np.allclose(g2, grad_quadratic(A, x), rtol=1e-6)

    g3 = numerical_gradient(lambda v: float(np.sum((A @ v - b) ** 2)), x)
    assert np.allclose(g3, grad_least_squares(A, b, x), rtol=1e-6)


@pytest.mark.skip(reason="TODO (Ch3): Bỏ skip sau khi cài đặt các đạo hàm theo ma trận")
def test_matrix_derivatives_against_numerical():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(3, 3)) + 2.0 * np.eye(3)
    A = rng.normal(size=(3, 3))
    a = rng.normal(size=3)
    b = rng.normal(size=3)

    def num_grad_mat(fn, M):
        flat_g = numerical_gradient(lambda v: fn(v.reshape(M.shape)), M.ravel())
        return flat_g.reshape(M.shape)

    assert np.allclose(grad_trace_AX(A, X), num_grad_mat(lambda M: float(np.trace(A @ M)), X), rtol=1e-6)
    assert np.allclose(grad_trace_XTAX(A, X), num_grad_mat(lambda M: float(np.trace(M.T @ A @ M)), X), rtol=1e-6)
    assert np.allclose(grad_bilinear_matrix(a, b, X), num_grad_mat(lambda M: float(a @ M @ b), X), rtol=1e-6)
    assert np.allclose(grad_frobenius_sq(X), num_grad_mat(lambda M: float(np.sum(M ** 2)), X), rtol=1e-6)
    assert np.allclose(grad_det(X), num_grad_mat(lambda M: float(np.linalg.det(M)), X), rtol=1e-5)


@pytest.mark.skip(reason="TODO (Ch3): Bỏ skip sau khi cài đặt numerical_hessian")
def test_lecture_quadratic_hessian():
    # f(x1, x2) = x1^2 - 2*x1*x2 + 2*x2^2 -> H = [[2, -2], [-2, 4]]
    f = lambda x: float(x[0] ** 2 - 2 * x[0] * x[1] + 2 * x[1] ** 2)
    H = numerical_hessian(f, np.array([1.5, -0.5]))
    assert np.allclose(H, np.array([[2.0, -2.0], [-2.0, 4.0]]), atol=1e-5)
