"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 1."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import sympy as sp

from mlmath.ch1 import (
    det_laplace,
    det_triangular,
    inverse_gj,
    mat_add,
    mat_mul,
    mat_power,
    mat_transpose,
    matrix_rank,
    solve_linear_gj,
)


def lecture_sample_1_inverse_3x3() -> np.ndarray:
    """Đề mẫu 1: Khảo sát khả nghịch và tìm A^{-1} của A (det A = 2)."""
    A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)
    return inverse_gj(A)


def lecture_sample_2_rank_3x5() -> int:
    """Đề mẫu 2: Tìm hạng của ma trận 3x5 bằng biến đổi sơ cấp."""
    A = np.array(
        [
            [1.0, 2.0, -1.0, 3.0, 0.0],
            [2.0, 4.0, -2.0, 6.0, 0.0],
            [-1.0, -2.0, 2.0, 1.0, 3.0],
        ]
    )
    return matrix_rank(A)


def lecture_sample_3_param_m_invertible() -> dict[str, Any]:
    """Đề mẫu 3: Tìm điều kiện tham số m để ma trận 3x3 khả nghịch (đối chiếu SymPy)."""
    m = sp.Symbol("m")
    A_sym = sp.Matrix([[1, 1, m], [1, m, 1], [m, 1, 1]])
    det_expr = sp.factor(A_sym.det())
    singular_values = sorted([float(v) for v in sp.solve(det_expr, m)])

    def make_matrix(val: float) -> np.ndarray:
        return np.array([[1.0, 1.0, val], [1.0, val, 1.0], [val, 1.0, 1.0]])

    checks = {
        "m=1": det_triangular(make_matrix(1.0)),
        "m=-2": det_triangular(make_matrix(-2.0)),
        "m=0": det_triangular(make_matrix(0.0)),
        "m=2": det_triangular(make_matrix(2.0)),
    }
    return {
        "det_expr": str(det_expr),
        "singular_m": singular_values,
        "checks": checks,
    }


def lecture_sample_4_matrix_equation() -> dict[str, np.ndarray]:
    """Đề mẫu 4: Giải phương trình (X - A) A^T = B và tính D^4 của ma trận đường chéo."""
    A = np.array([[1.0, 2.0], [0.0, 1.0]])
    B = np.array([[2.0, 3.0], [1.0, 1.0]])
    At_inv = inverse_gj(mat_transpose(A))
    X = mat_add(mat_mul(B, At_inv), A)

    D = np.array([[2.0, 0.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, 0.5]])
    D_pow4 = mat_power(D, 4)
    return {"X": X, "D_pow4": D_pow4}


def benchmark_determinant_runtime(
    sizes: tuple[int, ...] = (3, 5, 7, 8, 9),
) -> list[dict[str, float]]:
    """Đo thời gian chạy giữa det_laplace O(n!) và det_triangular O(n^3)."""
    rng = np.random.default_rng(0)
    results: list[dict[str, float]] = []
    for n in sizes:
        A = rng.normal(size=(n, n))
        t0 = time.perf_counter()
        d_lap = det_laplace(A)
        t_lap = time.perf_counter() - t0

        t0 = time.perf_counter()
        d_tri = det_triangular(A)
        t_tri = time.perf_counter() - t0

        results.append(
            {
                "n": float(n),
                "t_laplace_ms": t_lap * 1000.0,
                "t_triangular_ms": t_tri * 1000.0,
                "speedup": t_lap / max(t_tri, 1e-12),
                "abs_diff": abs(d_lap - d_tri),
            }
        )
    return results


def self_posed_basic() -> dict[str, dict[str, Any]]:
    """Bài tự đặt 1.1 (Cơ bản): Khảo sát hệ 4x4 với 3 trạng thái nghiệm."""
    A_unique = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 2.0, 0.0],
            [2.0, 1.0, -1.0, 1.0],
            [0.0, 2.0, 1.0, -1.0],
        ]
    )
    b_unique = np.array([10.0, 5.0, 5.0, 3.0])

    A_dep = A_unique.copy()
    A_dep[3] = np.array([2.0, 0.0, 3.0, 1.0])
    b_inconsistent = np.array([10.0, 5.0, 5.0, 20.0])
    b_infinite = np.array([10.0, 5.0, 5.0, 15.0])

    return {
        "unique": solve_linear_gj(A_unique, b_unique),
        "inconsistent": solve_linear_gj(A_dep, b_inconsistent),
        "infinite": solve_linear_gj(A_dep, b_infinite),
    }


def self_posed_ml_normal_equation() -> dict[str, np.ndarray]:
    """Bài tự đặt 1.2 (Ứng dụng ML): Giải (X^T X)w = X^T y của hồi quy tuyến tính."""
    rng = np.random.default_rng(42)
    n, d = 30, 3
    X_raw = rng.normal(size=(n, d))
    X = np.hstack([np.ones((n, 1)), X_raw])
    w_true = np.array([1.5, -2.0, 0.5, 3.0])
    y = mat_mul(X, w_true.reshape(d + 1, 1)).ravel() + 0.1 * rng.normal(size=n)

    Xt = mat_transpose(X)
    XtX = mat_mul(Xt, X)
    Xty = mat_mul(Xt, y.reshape(n, 1)).ravel()
    res = solve_linear_gj(XtX, Xty)
    w_hat = res["solution"]
    return {"X": X, "y": y, "w_hat": w_hat, "w_true": w_true}
