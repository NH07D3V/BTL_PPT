"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 2."""

from __future__ import annotations

import numpy as np

from mlmath.ch2 import (
    change_of_basis_matrix,
    cholesky_decomp,
    gram_schmidt,
    is_positive_definite_sylvester,
    linear_map_analysis,
    orthogonal_diagonalize,
)


def lecture_sample_1_gram_schmidt() -> np.ndarray:
    """Đề mẫu 1: Trực chuẩn hóa hệ {(1,1,1), (1,1,0), (0,1,1)} trong R^3."""
    V = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    return gram_schmidt(V, normalize=True)


def lecture_sample_2_change_of_basis() -> np.ndarray:
    """Đề mẫu 2: Ma trận chuyển giữa hai cơ sở của R^3/R^4 và tọa độ vector mới."""
    raise NotImplementedError("TODO (Ch2): Dùng change_of_basis_matrix.")


def lecture_sample_3_linear_map() -> dict:
    """Đề mẫu 3: f(x, y, z) = (2x, x+y, x-y, x+z) -> ma trận chuẩn, Im f, Ker f."""
    A = np.array([[2, 0, 0], [1, 1, 0], [1, -1, 0], [1, 0, 1]], dtype=float)
    return linear_map_analysis(A)


def lecture_sample_4_orthogonal_diag() -> tuple[np.ndarray, np.ndarray]:
    """Đề mẫu 4: Chéo hóa trực giao B = [[3,-2,0],[-2,3,0],[0,0,5]]."""
    B = np.array([[3.0, -2.0, 0.0], [-2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    return orthogonal_diagonalize(B)


def lecture_sample_5_positive_definite() -> None:
    """Đề mẫu 5: Xét tính xác định dương của các ma trận đối xứng 2x2 và 3x3."""
    raise NotImplementedError("TODO (Ch2): Dùng is_positive_definite_sylvester và cholesky_decomp.")


def self_posed_basic() -> None:
    """Bài tự đặt 2.1 (Cơ bản): Cơ sở & ánh xạ tuyến tính trong R^4 hoặc P_n[x]."""
    raise NotImplementedError("TODO (Ch2): Bài tự đặt cơ bản.")


def self_posed_ml_pca(X: np.ndarray, k: int) -> np.ndarray:
    """Bài tự đặt 2.2 (Ứng dụng ML): PCA từ đầu bằng ma trận hiệp phương sai & chéo hóa trực giao."""
    raise NotImplementedError("TODO (Ch2): Cài PCA từ đầu và đối chiếu sklearn.decomposition.PCA.")
