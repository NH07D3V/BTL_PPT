"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 3."""

from __future__ import annotations

from typing import Any

import numpy as np

from mlmath.ch1 import det_triangular, mat_mul, mat_transpose
from mlmath.ch2 import is_positive_definite_sylvester
from mlmath.ch3 import (
    chain_rule_jacobian,
    grad_det,
    grad_frobenius_sq,
    grad_least_squares,
    grad_logistic_loss,
    grad_ridge_loss,
    grad_trace_XTAX,
    hess_ridge_loss,
    numerical_gradient,
    numerical_hessian,
    numerical_jacobian,
    product_rule_grad,
)


def lecture_sample_1_quadratic() -> dict[str, np.ndarray]:
    """Đề mẫu 1: f(x1, x2) = x1^2 - 2 x1 x2 + 2 x2^2 — gradient và Hessian."""
    f = lambda x: float(x[0] ** 2 - 2.0 * x[0] * x[1] + 2.0 * x[1] ** 2)
    x0 = np.array([1.0, 2.0])
    return {"grad": numerical_gradient(f, x0), "hess": numerical_hessian(f, x0)}


def lecture_sample_2_chain_rule() -> dict[str, np.ndarray]:
    """Đề mẫu 2: f(x,y,z)=(y,z,x)^T và g(x,y,z)=(x+z, y-z)^T -> nabla_x g(f(x))."""
    f_vec = lambda v: np.array([v[1], v[2], v[0]])
    g_vec = lambda u: np.array([u[0] + u[2], u[1] - u[2]])
    x = np.array([1.5, -0.5, 2.0])
    jf = numerical_jacobian(f_vec, x)
    jg = numerical_jacobian(g_vec, f_vec(x))
    j_chain = chain_rule_jacobian(jg, jf)
    j_direct = numerical_jacobian(lambda v: g_vec(f_vec(v)), x)
    return {"j_chain": j_chain, "j_direct": j_direct}


def lecture_sample_3_product_rule() -> dict[str, np.ndarray]:
    """Đề mẫu 3: Kiểm chứng quy tắc tích cho f(x)^T g(x) với f, g là hàm vector."""
    f_vec = lambda v: np.array([v[0] ** 2 + v[1], np.sin(v[1])])
    g_vec = lambda v: np.array([2.0 * v[0] - v[1], v[1] ** 2 + 1.0])
    x = np.array([1.0, 0.5])
    grad_rule = product_rule_grad(
        f_vec(x), g_vec(x), numerical_jacobian(f_vec, x), numerical_jacobian(g_vec, x)
    )
    grad_num = numerical_gradient(lambda v: float(np.sum(f_vec(v) * g_vec(v))), x)
    return {"grad_rule": grad_rule, "grad_num": grad_num}


def lecture_sample_4_norms_gradients() -> dict[str, np.ndarray]:
    """Đề mẫu 4: Kiểm chứng nabla ||Ax - b||^2 = 2A^T(Ax - b) và nabla ||X||_F^2 = 2X."""
    A = np.array([[1.0, 2.0], [-1.0, 3.0], [0.5, -2.0]])
    b = np.array([1.0, -2.0, 0.5])
    x = np.array([0.8, -1.2])
    X = np.array([[1.0, -2.0], [3.0, 0.5]])
    return {
        "ls_analytic": grad_least_squares(A, b, x),
        "ls_numeric": numerical_gradient(
            lambda v: float(np.sum((mat_mul(A, v.reshape(2, 1)).ravel() - b) ** 2)), x
        ),
        "frob_analytic": grad_frobenius_sq(X),
        "frob_numeric": numerical_gradient(
            lambda v: float(np.sum(v ** 2)), X.ravel()
        ).reshape(X.shape),
    }


def self_posed_basic() -> dict[str, Any]:
    """Bài tự đặt 3.1 (Cơ bản): Hàm ma trận 3x3 h(X) = tr(X^T A X) + det(X) và so với sai phân số."""
    rng = np.random.default_rng(11)
    A = np.array([[2.0, 0.5, -0.3], [0.5, 1.5, 0.2], [-0.3, 0.2, 3.0]])
    X = rng.normal(size=(3, 3)) + 2.5 * np.eye(3)

    grad_analytic = grad_trace_XTAX(A, X) + grad_det(X)

    def h_scalar(v: np.ndarray) -> float:
        M = v.reshape((3, 3))
        xtax = mat_mul(mat_transpose(M), mat_mul(A, M))
        return float(xtax[0, 0] + xtax[1, 1] + xtax[2, 2] + det_triangular(M))

    grad_numeric = numerical_gradient(h_scalar, X.ravel(), delta=1e-5).reshape((3, 3))
    return {"grad_analytic": grad_analytic, "grad_numeric": grad_numeric}


def self_posed_ml_ridge_and_pd_check() -> dict[str, Any]:
    """Bài tự đặt 3.2 (Ứng dụng ML): Gradient & Hessian Ridge + kiểm tra xác định dương (Ch2), Logistic gradient."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(25, 4))
    y_reg = mat_mul(X, np.array([[1.0], [-2.0], [0.5], [3.0]])).ravel() + 0.1 * rng.normal(size=25)
    w = rng.normal(size=4)
    lam = 0.5

    g_ridge = grad_ridge_loss(X, y_reg, w, lam=lam)
    H_ridge = hess_ridge_loss(X, lam=lam)
    is_pd = is_positive_definite_sylvester(H_ridge)

    y_bin = (y_reg > 0.0).astype(np.float64)
    g_log = grad_logistic_loss(X, y_bin, w, lam=lam)
    return {
        "X": X,
        "y_reg": y_reg,
        "y_bin": y_bin,
        "w": w,
        "lam": lam,
        "g_ridge": g_ridge,
        "H_ridge": H_ridge,
        "is_hessian_pd": is_pd,
        "g_log": g_log,
    }
