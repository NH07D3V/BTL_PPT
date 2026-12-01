"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 1."""

from __future__ import annotations

import numpy as np

from mlmath.ch1 import (
    det_laplace,
    det_triangular,
    inverse_gj,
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
    raise NotImplementedError("TODO (Ch1): Điền ma trận 3x5 từ bài giảng và gọi matrix_rank.")


def lecture_sample_3_param_m_invertible() -> str:
    """Đề mẫu 3: Tìm điều kiện tham số m để ma trận 3x3 khả nghịch (đối chiếu SymPy)."""
    raise NotImplementedError("TODO (Ch1): Cài đặt và đối chiếu biểu thức định thức theo m.")


def lecture_sample_4_matrix_equation() -> np.ndarray:
    """Đề mẫu 4: Giải phương trình (X - A) A^T = B và tính A^k của ma trận đường chéo."""
    raise NotImplementedError("TODO (Ch1): Giải X = B (A^T)^{-1} + A dùng hàm của ch1.")


def benchmark_determinant_runtime(sizes: tuple[int, ...] = (3, 5, 7, 8, 9)) -> None:
    """Đo thời gian chạy giữa det_laplace O(n!) và det_triangular O(n^3)."""
    raise NotImplementedError("TODO (Ch1): Đo time.perf_counter() cho các kích thước ma trận.")


def self_posed_basic() -> None:
    """Bài tự đặt 1.1 (Cơ bản): Nhóm tự điền đề bài & lời giải từ spec.md."""
    raise NotImplementedError("TODO (Ch1): Bài tự đặt cơ bản.")


def self_posed_ml_normal_equation() -> np.ndarray:
    """Bài tự đặt 1.2 (Ứng dụng ML): Giải (X^T X)w = X^T y của hồi quy tuyến tính bằng Gauss-Jordan."""
    raise NotImplementedError("TODO (Ch1): Tạo dữ liệu (X, y), giải w và so với np.linalg.lstsq.")
