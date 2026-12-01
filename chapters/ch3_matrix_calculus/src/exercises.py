"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 3."""

from __future__ import annotations

import numpy as np

from mlmath.ch3 import (
    chain_rule_jacobian,
    grad_frobenius_sq,
    grad_least_squares,
    grad_ridge_loss,
    hess_ridge_loss,
    numerical_gradient,
    numerical_hessian,
    product_rule_grad,
)


def lecture_sample_1_quadratic() -> tuple[np.ndarray, np.ndarray]:
    """Đề mẫu 1: f(x1, x2) = x1^2 - 2 x1 x2 + 2 x2^2 — gradient và Hessian tại điểm bất kỳ."""
    f = lambda x: float(x[0] ** 2 - 2 * x[0] * x[1] + 2 * x[1] ** 2)
    x0 = np.array([1.0, 2.0])
    return numerical_gradient(f, x0), numerical_hessian(f, x0)


def lecture_sample_2_chain_rule() -> np.ndarray:
    """Đề mẫu 2: f(x,y,z)=(y,z,x)^T và g(x,y,z)=(x+z, y-z)^T -> nabla_x g(f(x))."""
    raise NotImplementedError("TODO (Ch3): Lập J_g, J_f và kiểm chứng qua chain_rule_jacobian.")


def lecture_sample_3_product_rule() -> np.ndarray:
    """Đề mẫu 3: Kiểm chứng quy tắc tích cho f(x)^T g(x) với f, g là hàm vector."""
    raise NotImplementedError("TODO (Ch3): Dùng product_rule_grad và đối chiếu numerical_gradient.")


def self_posed_basic() -> None:
    """Bài tự đặt 3.1 (Cơ bản): Đạo hàm hàm của ma trận 3x3 hoặc hàm hợp nhiều lớp."""
    raise NotImplementedError("TODO (Ch3): Bài tự đặt cơ bản.")


def self_posed_ml_ridge_and_pd_check() -> None:
    """Bài tự đặt 3.2 (Ứng dụng ML): Gradient & Hessian của Ridge loss + kiểm tra xác định dương (Ch2)."""
    raise NotImplementedError("TODO (Ch3): Kết hợp grad_ridge_loss, hess_ridge_loss với mlmath.ch2.")
