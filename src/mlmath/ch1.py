"""Chương 1: Ma trận – Định thức (tự cài đặt bằng Python/NumPy).

Quy định: Không dùng `@`, `np.dot`, `np.matmul`, `np.linalg.det`, `np.linalg.inv`,
`np.linalg.matrix_rank`, `np.linalg.solve` trong thân các hàm cài đặt ở module này.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def mat_transpose(A: ArrayLike) -> NDArray[Any]:
    """Chuyển vị ma trận A^T (không dùng .T hay np.transpose nếu tự cài theo chỉ số)."""
    raise NotImplementedError("TODO (Ch1): Cài đặt mat_transpose.")


def mat_conjugate_transpose(A: ArrayLike) -> NDArray[Any]:
    """Chuyển vị liên hợp A^H = conj(A^T) cho ma trận thực hoặc phức."""
    raise NotImplementedError("TODO (Ch1): Cài đặt mat_conjugate_transpose.")


def mat_add(A: ArrayLike, B: ArrayLike) -> NDArray[np.float64]:
    """Cộng hai ma trận cùng kích thước (m x n)."""
    raise NotImplementedError("TODO (Ch1): Cài đặt mat_add.")


def mat_mul(A: ArrayLike, B: ArrayLike) -> NDArray[np.float64]:
    """Nhân hai ma trận theo công thức c_ij = sum_k a_ik * b_kj (cấm @, np.dot, np.matmul)."""
    raise NotImplementedError("TODO (Ch1): Cài đặt mat_mul.")


def mat_power(A: ArrayLike, k: int) -> NDArray[np.float64]:
    """Tính lũy thừa ma trận vuông A^k (k >= 0, A^0 = I); khuyến khích binary exponentiation."""
    raise NotImplementedError("TODO (Ch1): Cài đặt mat_power.")


def classify_matrix(A: ArrayLike, tol: float = 1e-9) -> dict[str, bool]:
    """Nhận dạng các dạng ma trận đặc biệt.

    Trả về dict với tối thiểu các khóa:
        `square`, `row_echelon`, `upper_triangular`, `lower_triangular`,
        `diagonal`, `identity`, `symmetric`, `hermitian`.
    """
    raise NotImplementedError("TODO (Ch1): Cài đặt classify_matrix.")


def det_laplace(A: ArrayLike) -> float:
    """Tính định thức ma trận vuông n x n bằng khai triển Laplace đệ quy (O(n!))."""
    raise NotImplementedError("TODO (Ch1): Cài đặt det_laplace.")


def det_triangular(A: ArrayLike, tol: float = 1e-12) -> float:
    """Tính định thức bằng biến đổi sơ cấp về dạng tam giác trên (O(n^3)), theo dõi dấu đổi hàng."""
    raise NotImplementedError("TODO (Ch1): Cài đặt det_triangular.")


def rref(A: ArrayLike, tol: float = 1e-12) -> tuple[NDArray[np.float64], list[int]]:
    """Đưa ma trận về dạng bậc thang rút gọn (RREF) bằng Gauss-Jordan có chọn pivot.

    Returns:
        (R, pivot_cols): Ma trận bậc thang rút gọn R và danh sách chỉ số cột pivot.
    """
    raise NotImplementedError("TODO (Ch1): Cài đặt rref.")


def matrix_rank(A: ArrayLike, tol: float = 1e-12) -> int:
    """Tính hạng của ma trận bằng biến đổi sơ cấp về dạng bậc thang."""
    raise NotImplementedError("TODO (Ch1): Cài đặt matrix_rank.")


def inverse_gj(A: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Tìm ma trận nghịch đảo bằng Gauss-Jordan trên (A | I) có chọn partial pivoting.

    Raises:
        ValueError: Nếu A không vuông hoặc ma trận suy biến (không khả nghịch).
    """
    raise NotImplementedError("TODO (Ch1): Cài đặt inverse_gj.")


def adjugate(A: ArrayLike) -> NDArray[np.float64]:
    """Tính ma trận phụ hợp adj(A) = C^T (chuyển vị của ma trận phần phụ đại số)."""
    raise NotImplementedError("TODO (Ch1): Cài đặt adjugate.")


def inverse_adj(A: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Tìm ma trận nghịch đảo theo công thức A^{-1} = adj(A) / det(A).

    Raises:
        ValueError: Nếu det(A) xấp xỉ 0 (|det(A)| <= tol).
    """
    raise NotImplementedError("TODO (Ch1): Cài đặt inverse_adj.")


def solve_linear_gj(
    A: ArrayLike,
    b: ArrayLike,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Giải hệ phương trình tuyến tính Ax = b bằng Gauss-Jordan trên ma trận mở rộng (A | b).

    Returns:
        Dict mô tả trạng thái nghiệm:
            - `status`: `"unique"` | `"infinite"` | `"inconsistent"`
            - `solution`: nghiệm riêng / duy nhất dạng shape (n,) nếu có, ngược lại `None`
            - `rank_A`, `rank_Ab`
    """
    raise NotImplementedError("TODO (Ch1): Cài đặt solve_linear_gj.")
