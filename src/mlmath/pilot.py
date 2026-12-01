"""Phần A7 (Pilot): Bài toán thử nghiệm quy trình Vibe Coding trước khi sang Phần B."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def pilot_matmul(A: ArrayLike, B: ArrayLike) -> NDArray[np.float64]:
    """Nhân hai ma trận A (m x p) và B (p x n) theo định nghĩa c_ij = sum_k a_ik * b_kj.

    Quy định (RULES.md):
        - KHÔNG dùng `@`, `np.dot`, `np.matmul`, `np.einsum`.
        - Không làm thay đổi mảng A, B truyền vào.
        - Báo `ValueError` nếu không phải ma trận 2D hoặc số cột A != số hàng B.
    """
    raise NotImplementedError("TODO (Phần A7 Pilot): Cài đặt theo flow/pilot_ch0.md.")
