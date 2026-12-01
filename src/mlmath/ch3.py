"""Chương 3: Giải tích ma trận (Gradient, Jacobian, Hessian, đạo hàm ma trận, Taylor).

Quy định: Cấm dùng autograd (`torch.autograd`, `jax.grad`, `sympy.diff`) trong thân hàm cài đặt.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

ScalarFunc = Callable[[NDArray[np.float64]], float]
VectorFunc = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def numerical_gradient_forward(
    f: ScalarFunc,
    x: ArrayLike,
    delta: float = 1e-5,
) -> NDArray[np.float64]:
    """Tính gần đúng gradient bằng sai phân tiến: (f(x + delta*e_i) - f(x)) / delta, sai số o(delta)."""
    raise NotImplementedError("TODO (Ch3): Cài đặt numerical_gradient_forward.")


def numerical_gradient(
    f: ScalarFunc,
    x: ArrayLike,
    delta: float = 1e-5,
) -> NDArray[np.float64]:
    """Tính gần đúng gradient bằng sai phân trung tâm: (f(x + delta*e_i) - f(x - delta*e_i)) / (2*delta)."""
    raise NotImplementedError("TODO (Ch3): Cài đặt numerical_gradient.")


def numerical_jacobian(
    f: VectorFunc,
    x: ArrayLike,
    delta: float = 1e-5,
) -> NDArray[np.float64]:
    """Tính ma trận Jacobian J (m x n) của hàm vector f: R^n -> R^m bằng sai phân trung tâm."""
    raise NotImplementedError("TODO (Ch3): Cài đặt numerical_jacobian.")


def numerical_hessian(
    f: ScalarFunc,
    x: ArrayLike,
    delta: float = 1e-4,
) -> NDArray[np.float64]:
    """Tính ma trận Hessian H (n x n) của f: R^n -> R bằng sai phân trung tâm bậc hai."""
    raise NotImplementedError("TODO (Ch3): Cài đặt numerical_hessian.")


# --- Bảng đạo hàm giải tích tối thiểu 8 hàm thường gặp ---

def grad_linear(a: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(x) = a^T x theo x: trả về a."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_linear.")


def jacobian_linear_map(A: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Jacobian của f(x) = A x theo x: trả về A."""
    raise NotImplementedError("TODO (Ch3): Cài đặt jacobian_linear_map.")


def grad_quadratic(A: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(x) = x^T A x theo x: trả về (A + A^T) x."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_quadratic.")


def grad_least_squares(
    A: ArrayLike,
    b: ArrayLike,
    x: ArrayLike,
) -> NDArray[np.float64]:
    """Đạo hàm của f(x) = ||A x - b||_2^2 theo x: trả về 2 A^T (A x - b)."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_least_squares.")


def grad_trace_AX(A: ArrayLike, X: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = tr(A X) theo ma trận X: trả về A^T."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_trace_AX.")


def grad_trace_XTAX(A: ArrayLike, X: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = tr(X^T A X) theo X: trả về (A + A^T) X."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_trace_XTAX.")


def grad_bilinear_matrix(
    a: ArrayLike,
    b: ArrayLike,
    X: ArrayLike,
) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = a^T X b theo ma trận X: trả về a b^T."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_bilinear_matrix.")


def grad_frobenius_sq(X: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = ||X||_F^2 = tr(X^T X) theo X: trả về 2 X."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_frobenius_sq.")


def grad_det(X: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = det(X) theo X (khi khả nghịch): det(X) * (X^{-1})^T."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_det.")


# Bảng đạo hàm cơ bản (>= 8 công thức) để test tự động trong tests/test_ch3.py
DERIVATIVE_TABLE_NAMES: tuple[str, ...] = (
    "linear: a^T x",
    "linear_map: A x",
    "quadratic: x^T A x",
    "least_squares: ||Ax - b||_2^2",
    "trace_AX: tr(AX)",
    "trace_XTAX: tr(X^T A X)",
    "bilinear_matrix: a^T X b",
    "frobenius_sq: ||X||_F^2",
    "determinant: det(X)",
)


# --- Quy tắc tích, Quy tắc chuỗi, Khai triển Taylor & Đạo hàm ứng dụng ML ---

def chain_rule_jacobian(
    jacobian_g_at_fx: ArrayLike,
    jacobian_f_at_x: ArrayLike,
) -> NDArray[np.float64]:
    """Tính Jacobian hợp nabla_x g(f(x)) = J_g(f(x)) @ J_f(x) theo quy tắc chuỗi."""
    raise NotImplementedError("TODO (Ch3): Cài đặt chain_rule_jacobian.")


def product_rule_grad(
    f_val: ArrayLike,
    g_val: ArrayLike,
    jac_f: ArrayLike,
    jac_g: ArrayLike,
) -> NDArray[np.float64]:
    """Quy tắc tích cho h(x) = f(x)^T g(x): nabla h(x) = J_f(x)^T g(x) + J_g(x)^T f(x)."""
    raise NotImplementedError("TODO (Ch3): Cài đặt product_rule_grad.")


def taylor_first_order(
    f: ScalarFunc,
    grad_f: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x0: ArrayLike,
    x: ArrayLike,
) -> float:
    """Xấp xỉ Taylor bậc 1 tại x0: f(x0) + grad_f(x0)^T (x - x0)."""
    raise NotImplementedError("TODO (Ch3): Cài đặt taylor_first_order.")


def taylor_second_order(
    f: ScalarFunc,
    grad_f: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    hess_f: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x0: ArrayLike,
    x: ArrayLike,
) -> float:
    """Xấp xỉ Taylor bậc 2 tại x0: f(x0) + g^T dx + 0.5 * dx^T H dx."""
    raise NotImplementedError("TODO (Ch3): Cài đặt taylor_second_order.")


def grad_ridge_loss(
    X: ArrayLike,
    y: ArrayLike,
    w: ArrayLike,
    lam: float = 0.0,
) -> NDArray[np.float64]:
    """Gradient hàm mất mát Ridge: L(w) = (1/n)||Xw - y||_2^2 + lam * ||w||_2^2 (nêu rõ quy ước 1/n hay không)."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_ridge_loss.")


def hess_ridge_loss(X: ArrayLike, lam: float = 0.0) -> NDArray[np.float64]:
    """Hessian hàm mất mát Ridge L(w) theo w."""
    raise NotImplementedError("TODO (Ch3): Cài đặt hess_ridge_loss.")


def grad_logistic_loss(
    X: ArrayLike,
    y: ArrayLike,
    w: ArrayLike,
    lam: float = 0.0,
) -> NDArray[np.float64]:
    """Gradient hàm mất mát Binary Cross-Entropy có chính quy hóa L2."""
    raise NotImplementedError("TODO (Ch3): Cài đặt grad_logistic_loss.")
