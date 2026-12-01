"""Chương 5: Các bài toán tối ưu (Tính lồi, LP, QP, Gradient Descent, Newton, Lagrange).

Được phép dùng `scipy.optimize.linprog` hoặc `cvxopt` cho LP/QP.
Không dùng `scipy.optimize.minimize` hay `sklearn` thay cho Gradient Descent / Newton tự cài.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

ScalarFunc = Callable[[NDArray[np.float64]], float]
GradFunc = Callable[[NDArray[np.float64]], NDArray[np.float64]]
HessFunc = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def check_convexity_sampling(
    f: ScalarFunc,
    dim: int,
    bounds: tuple[float, float] = (-5.0, 5.0),
    n_pairs: int = 500,
    tol: float = 1e-9,
    rng: np.random.Generator | None = None,
) -> bool:
    """Kiểm tra điều kiện hàm lồi bằng bất đẳng thức Jensen trên các cặp điểm ngẫu nhiên."""
    raise NotImplementedError("TODO (Ch5): Cài đặt check_convexity_sampling.")


def check_convexity_hessian(
    f: ScalarFunc,
    sample_points: ArrayLike,
    delta: float = 1e-4,
    tol: float = -1e-7,
) -> dict[str, Any]:
    """Kiểm tra tính lồi bằng Hessian tại nhiều điểm (dùng `mlmath.ch3.numerical_hessian` & `mlmath.ch2`)."""
    raise NotImplementedError("TODO (Ch5): Cài đặt check_convexity_hessian.")


def solve_lp(
    c: ArrayLike,
    A_ub: ArrayLike | None = None,
    b_ub: ArrayLike | None = None,
    A_eq: ArrayLike | None = None,
    b_eq: ArrayLike | None = None,
    bounds: list[tuple[float | None, float | None]] | None = None,
) -> dict[str, Any]:
    """Giải bài toán quy hoạch tuyến tính (tối thiểu hóa c^T x) bằng `scipy.optimize.linprog` / CVXOPT."""
    raise NotImplementedError("TODO (Ch5): Cài đặt solve_lp.")


def verify_lp_constraints(
    x: ArrayLike,
    A_ub: ArrayLike | None = None,
    b_ub: ArrayLike | None = None,
    A_eq: ArrayLike | None = None,
    b_eq: ArrayLike | None = None,
    tol: float = 1e-7,
) -> bool:
    """Kiểm tra nghiệm x thỏa mọi ràng buộc bất đẳng thức (A_ub x <= b_ub), đẳng thức (A_eq x = b_eq), x >= 0."""
    raise NotImplementedError("TODO (Ch5): Cài đặt verify_lp_constraints.")


def gradient_descent(
    f: ScalarFunc,
    grad_f: GradFunc,
    x0: ArrayLike,
    *,
    lr: float = 0.05,
    schedule: str = "constant",
    momentum: float = 0.0,
    backtracking: bool = False,
    alpha: float = 0.3,
    beta: float = 0.8,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Thuật toán Gradient Descent (hỗ trợ constant/decaying step, backtracking line search, momentum).

    Returns:
        Dict gồm `x_opt`, `f_opt`, `history_x`, `history_f`, `history_grad_norm`, `converged`, `n_iter`.
    """
    raise NotImplementedError("TODO (Ch5): Cài đặt gradient_descent.")


def newton_method(
    f: ScalarFunc,
    grad_f: GradFunc,
    hess_f: HessFunc,
    x0: ArrayLike,
    *,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Phương pháp Newton x_{k+1} = x_k - H(x_k)^{-1} grad(x_k) (dùng giải hệ từ Ch1)."""
    raise NotImplementedError("TODO (Ch5): Cài đặt newton_method.")


def lagrange_quadratic_equality(
    Q: ArrayLike,
    c: ArrayLike,
    A: ArrayLike,
    b: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Giải bài toán tối ưu bậc hai có ràng buộc đẳng thức Ax = b bằng hệ KKT nhân tử Lagrange."""
    raise NotImplementedError("TODO (Ch5): Cài đặt lagrange_quadratic_equality.")


def nearest_point_polytope(
    x0: ArrayLike,
    G: ArrayLike,
    h: ArrayLike,
    *,
    method: str = "projected_gd",
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Tìm điểm gần x0 nhất trên đa diện lồi {x : Gx <= h} (QP bằng CVXOPT hoặc Projected GD / Frank-Wolfe)."""
    raise NotImplementedError("TODO (Ch5): Cài đặt nearest_point_polytope.")
