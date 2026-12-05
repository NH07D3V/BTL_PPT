"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 2."""

from __future__ import annotations

from typing import Any

import numpy as np

from mlmath.ch1 import mat_mul, mat_transpose
from mlmath.ch2 import (
    change_map_basis,
    change_of_basis_matrix,
    cholesky_decomp,
    extract_basis,
    gram_schmidt,
    is_positive_definite_sylvester,
    linear_map_analysis,
    linear_map_matrix,
    matrix_power_via_diag,
    orthogonal_diagonalize,
)


def lecture_sample_1_gram_schmidt() -> np.ndarray:
    """Đề mẫu 1: Trực chuẩn hóa hệ {(1,1,1), (1,1,0), (0,1,1)} trong R^3."""
    V = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    return gram_schmidt(V, normalize=True, modified=True)


def lecture_sample_2_change_of_basis() -> dict[str, np.ndarray]:
    """Đề mẫu 2: Ma trận chuyển giữa hai cơ sở của R^3 và tọa độ vector trong cơ sở mới."""
    B = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    S = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    P_B_to_S = change_of_basis_matrix(B, S)
    u_S = np.array([2.0, -1.0, 3.0])
    u_B = mat_mul(P_B_to_S, u_S.reshape(3, 1)).ravel()
    return {"P_B_to_S": P_B_to_S, "u_S": u_S, "u_B": u_B, "B": B, "S": S}


def lecture_sample_3_linear_map() -> dict[str, Any]:
    """Đề mẫu 3: f(x, y, z) = (2x, x+y, x-y, x+z) -> ma trận chuẩn, Im f, Ker f."""
    f = lambda v: np.array([2.0 * v[0], v[0] + v[1], v[0] - v[1], v[0] + v[2]])
    A = linear_map_matrix(f, 3)
    analysis = linear_map_analysis(A)
    return {"A": A, **analysis}


def lecture_sample_4_orthogonal_diag() -> dict[str, Any]:
    """Đề mẫu 4: Chéo hóa trực giao B = [[3,-2,0],[-2,3,0],[0,0,5]] và tính B^4."""
    B = np.array([[3.0, -2.0, 0.0], [-2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    P, evals = orthogonal_diagonalize(B)
    B_pow4 = matrix_power_via_diag(B, 4)
    return {"P": P, "evals": evals, "B_pow4": B_pow4}


def lecture_sample_5_positive_definite() -> dict[str, Any]:
    """Đề mẫu 5: Xét tính xác định dương của ma trận đối xứng 2x2 và 3x3."""
    M2_pd = np.array([[4.0, 2.0], [2.0, 3.0]])
    M2_not_pd = np.array([[1.0, 3.0], [3.0, 2.0]])
    M3_pd = np.array([[4.0, 2.0, -2.0], [2.0, 10.0, 2.0], [-2.0, 2.0, 6.0]])
    return {
        "M2_pd": is_positive_definite_sylvester(M2_pd),
        "M2_not_pd": is_positive_definite_sylvester(M2_not_pd),
        "M3_pd": is_positive_definite_sylvester(M3_pd),
        "L3": cholesky_decomp(M3_pd),
    }


def self_posed_basic() -> dict[str, Any]:
    """Bài tự đặt 2.1 (Cơ bản): Không gian đa thức P_2[x] (đẳng cấu R^3) và ánh xạ T(p)(x) = p'(x) + 2p(x)."""
    # p(x) = a0 + a1*x + a2*x^2 <-> [a0, a1, a2]^T
    # T(p)(x) = (2*a0 + a1) + (2*a1 + 2*a2)*x + (2*a2)*x^2
    T = lambda a: np.array([2.0 * a[0] + a[1], 2.0 * a[1] + 2.0 * a[2], 2.0 * a[2]])
    A_std = linear_map_matrix(T, 3)
    # Cơ sở mới B = {1, 1 + x, 1 + x + x^2}
    P = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    basis_check = extract_basis(P)
    analysis = linear_map_analysis(A_std)
    A_in_B = change_map_basis(A_std, P)
    return {
        "A_std": A_std,
        "A_in_B": A_in_B,
        "basis_cols": basis_check.shape[1],
        **analysis,
    }


def self_posed_ml_pca(X: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Bài tự đặt 2.2 (Ứng dụng ML): PCA từ đầu bằng ma trận hiệp phương sai & chéo hóa trực giao."""
    X_arr = np.array(X, dtype=np.float64, copy=True)
    if X_arr.ndim != 2 or X_arr.shape[0] < 2:
        raise ValueError("Dữ liệu PCA X phải là ma trận 2D có ít nhất 2 mẫu (n >= 2).")
    n, d = X_arr.shape
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1 or k > d:
        raise ValueError(f"Số thành phần chính k phải nằm trong [1, {d}], nhận được {k}.")

    mean = np.sum(X_arr, axis=0) / float(n)
    X_centered = X_arr - mean
    cov = mat_mul(mat_transpose(X_centered), X_centered) / float(n - 1)
    P, evals = orthogonal_diagonalize(cov)
    components = np.array(P[:, :k], dtype=np.float64, copy=True)
    X_proj = mat_mul(X_centered, components)
    X_reconstructed = mat_mul(X_proj, mat_transpose(components)) + mean
    total_var = float(np.sum(np.maximum(evals, 0.0)))
    explained_ratio = (
        evals[:k] / total_var if total_var > 0.0 else np.zeros(k, dtype=np.float64)
    )
    return {
        "mean": mean,
        "cov": cov,
        "components": components,
        "explained_variance": evals[:k],
        "explained_variance_ratio": explained_ratio,
        "X_proj": X_proj,
        "X_reconstructed": X_reconstructed,
    }
