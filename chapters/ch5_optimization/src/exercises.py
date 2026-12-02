"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 5."""

from __future__ import annotations

from typing import Any

import numpy as np

from mlmath.ch1 import mat_mul, mat_transpose
from mlmath.ch3 import grad_logistic_loss
from mlmath.ch5 import (
    check_convexity_hessian,
    check_convexity_sampling,
    gradient_descent,
    nearest_point_polytope,
    newton_method,
    solve_lp,
    solve_transportation,
    verify_lp_constraints,
)


def lecture_sample_1_publisher_lp() -> dict[str, Any]:
    """Đề mẫu 1: Bài nhà xuất bản (800->A, 600->B; kho C 1000, D 800; đơn giá 50,80,100,40)."""
    # Hai biến bù cuối biểu diễn sách còn lại tại kho C và D.
    c = [50.0, 80.0, 100.0, 40.0, 0.0, 0.0]
    A_eq = [
        [1, 1, 0, 0, 1, 0],
        [0, 0, 1, 1, 0, 1],
        [1, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 0],
    ]
    b_eq = [1000.0, 800.0, 800.0, 600.0]
    result = solve_lp(c, A_eq=A_eq, b_eq=b_eq)
    x = result["x"][:4]
    return {
        **result,
        "x": x,
        "slack": result["x"][4:],
        "feasible": verify_lp_constraints(result["x"], A_eq=A_eq, b_eq=b_eq)
        and verify_lp_constraints(
            x,
            A_ub=[[1, 1, 0, 0], [0, 0, 1, 1]], b_ub=b_eq[:2],
            A_eq=[[1, 0, 1, 0], [0, 1, 0, 1]], b_eq=b_eq[2:],
        ),
    }


def lecture_sample_2_cutting_stock() -> dict[str, Any]:
    """Đề mẫu 2: Bài cắt thanh thép 100cm cần >= 30 đoạn 45cm và >= 40 đoạn 30cm, min phần dư."""
    # Các phương án cắt:
    # P1: 2*45 + 0*30 (dư 10)
    # P2: 1*45 + 1*30 (dư 25)
    # P3: 0*45 + 3*30 (dư 10)
    trim = [10.0, 25.0, 10.0, 0.0, 0.0]
    # Trừ đi hai biến dư để chuyển các ngưỡng >= thành đẳng thức.
    A_eq = [[2.0, 1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 3.0, 0.0, -1.0]]
    b_eq = [30.0, 40.0]
    result = solve_lp(trim, A_eq=A_eq, b_eq=b_eq)
    x = result["x"][:3]
    return {
        **result,
        "x": x,
        "surplus": result["x"][3:],
        "feasible": verify_lp_constraints(result["x"], A_eq=A_eq, b_eq=b_eq)
        and verify_lp_constraints(
            x, A_ub=[[-2.0, -1.0, 0.0], [0.0, -1.0, -3.0]], b_ub=[-30.0, -40.0]
        ),
    }


def lecture_sample_3_open_transportation(
    *, supply: tuple[float, float] = (1000.0, 800.0)
) -> dict[str, Any]:
    """Đề mẫu 3: Cầu (800, 600) và cước cố định, thay cung để thử ba ca cân bằng và mở."""
    return solve_transportation(supply, [800.0, 600.0], [[50.0, 80.0], [100.0, 40.0]])


def lecture_sample_4_boat_to_island_qp(*, slanted: bool = False) -> dict[str, Any]:
    """Đề mẫu 4: Tìm điểm gần thuyền nhất trên đảo hình chữ nhật hoặc đảo có cạnh xiên."""
    if slanted:
        x0 = [5.0, 4.0]
        G = [[1.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]]
    else:
        x0 = [6.0, 5.0]
        G = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
    h = [4.0, 3.0, 0.0, 0.0]
    return {
        method: nearest_point_polytope(x0, G, h, method=method)
        for method in ("cvxopt", "projected_gd", "frank_wolfe")
    }


def self_posed_basic() -> dict[str, Any]:
    """Bài tự đặt 5.1 (Cơ bản): LP 2 biến (max 40x1 + 30x2) + kiểm tra 1 hàm lồi & 1 không lồi."""
    c = [-40.0, -30.0]
    A_ub = [[1.0, 1.0], [2.0, 1.0]]
    b_ub = [12.0, 16.0]
    lp_res = solve_lp(c, A_ub=A_ub, b_ub=b_ub)
    lp_res["max_profit"] = -lp_res["fun"]

    f_conv = lambda x: float(2.0 * x[0] ** 2 + x[1] ** 2 + np.exp(0.3 * x[0]))
    f_nonconv = lambda x: float(x[0] ** 3 - 3.0 * x[0] * x[1])
    pts = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, 0.5]])
    return {
        "lp": lp_res,
        "convex_sampling": check_convexity_sampling(f_conv, dim=2),
        "convex_hessian": check_convexity_hessian(f_conv, pts)["is_convex"],
        "nonconvex_sampling": check_convexity_sampling(f_nonconv, dim=2),
        "nonconvex_hessian": check_convexity_hessian(f_nonconv, pts)["is_convex"],
    }


def self_posed_ml_logistic_gd_newton() -> dict[str, Any]:
    """Bài tự đặt 5.2 (Ứng dụng ML): Huấn luyện Logistic Regression L2 bằng GD và Newton."""
    rng = np.random.default_rng(42)
    n, d = 120, 3
    X_raw = rng.normal(size=(n, d - 1))
    X = np.hstack([np.ones((n, 1)), X_raw])
    w_true = np.array([[0.5], [1.8], [-1.5]])
    logits_true = mat_mul(X, w_true).ravel()
    probs_true = 1.0 / (1.0 + np.exp(-logits_true))
    y = (rng.random(n) < probs_true).astype(np.float64)
    lam = 0.05

    def loss_fn(w: np.ndarray) -> float:
        z = np.clip(mat_mul(X, w.reshape(d, 1)).ravel(), -500.0, 500.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        bce = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        return bce + 0.5 * lam * float(np.sum(w * w))

    def grad_fn(w: np.ndarray) -> np.ndarray:
        return grad_logistic_loss(X, y, w, lam=lam)

    def hess_fn(w: np.ndarray) -> np.ndarray:
        z = np.clip(mat_mul(X, w.reshape(d, 1)).ravel(), -500.0, 500.0)
        p = 1.0 / (1.0 + np.exp(-z))
        weights = p * (1.0 - p)
        X_weighted = X * weights.reshape(n, 1)
        return mat_mul(mat_transpose(X), X_weighted) / float(n) + lam * np.eye(d)

    w0 = np.zeros(d, dtype=np.float64)
    res_gd = gradient_descent(loss_fn, grad_fn, w0, backtracking=True, max_iter=500, tol=1e-7)
    res_nt = newton_method(loss_fn, grad_fn, hess_fn, w0, max_iter=50, tol=1e-8)
    return {
        "X": X,
        "y": y,
        "lam": lam,
        "loss_fn": loss_fn,
        "gd": res_gd,
        "newton": res_nt,
    }
