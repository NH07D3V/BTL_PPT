"""Phần A7 (Pilot): Bài toán thử nghiệm quy trình Vibe Coding trước khi sang Phần B."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mlmath.utils import as_float_array


def pilot_matmul(A: ArrayLike, B: ArrayLike) -> NDArray[np.float64]:
    """Nhân hai ma trận A và B theo định nghĩa c_ij = sum_{k=0}^{p-1} a_ik * b_kj.

    Args:
        A: Ma trận trái dạng 2D, shape (m, p).
        B: Ma trận phải dạng 2D, shape (p, n).

    Returns:
        Ma trận tích C dạng NDArray[np.float64], shape (m, n).

    Raises:
        ValueError: Nếu A hoặc B không phải mảng 2D, rỗng, chứa NaN/Inf,
            hoặc số cột của A khác số hàng của B.

    Complexity:
        Time: O(m * p * n), Space: O(m * n).
    """
    mat_a = as_float_array(A, ndim=2, name="A")
    mat_b = as_float_array(B, ndim=2, name="B")

    m, p_a = mat_a.shape
    p_b, n = mat_b.shape
    if p_a != p_b:
        raise ValueError(
            f"Không thể nhân ma trận: số cột của A ({p_a}) phải bằng số hàng của B ({p_b})."
        )

    result = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            total = 0.0
            for k in range(p_a):
                total += float(mat_a[i, k] * mat_b[k, j])
            result[i, j] = total
    return result
