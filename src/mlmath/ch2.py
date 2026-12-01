"""Chương 2: Không gian vector, ánh xạ tuyến tính, chéo hóa & Cholesky.

Có thể tái sử dụng các hàm từ `mlmath.ch1` (ví dụ `rref`, `matrix_rank`, `inverse_gj`,
`det_triangular`, `mat_mul`). Cấm dùng `np.linalg.qr`, `np.linalg.eig/eigh`,
`np.linalg.cholesky`, `scipy.linalg.null_space` thay cho phần tự cài đặt.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mlmath.ch1 import rref
from mlmath.utils import as_float_array, as_numeric_array, validate_vector


def vector_system_rank(vectors: ArrayLike, tol: float = 1e-12) -> int:
    """Tính hạng (số chiều không gian sinh) của hệ vector (mỗi cột là 1 vector).

    Args:
        vectors: Ma trận 2D shape (m, k), gồm k vector trong R^m xếp theo cột.
        tol: Ngưỡng kiểm tra pivot bằng 0.

    Returns:
        Hạng của hệ vector (int).

    Complexity:
        Time: O(m * k * min(m, k)), Space: O(m * k).
    """
    mat = as_float_array(vectors, ndim=2, name="vectors")
    _, pivot_cols = rref(mat, tol=tol)
    return len(pivot_cols)


def is_linearly_independent(vectors: ArrayLike, tol: float = 1e-12) -> bool:
    """Kiểm tra hệ vector (mỗi cột là 1 vector, shape (m, k)) có độc lập tuyến tính.

    Args:
        vectors: Ma trận 2D shape (m, k).
        tol: Ngưỡng kiểm tra pivot bằng 0.

    Returns:
        True nếu hệ độc lập tuyến tính, ngược lại False.
    """
    mat = as_float_array(vectors, ndim=2, name="vectors")
    return vector_system_rank(mat, tol=tol) == mat.shape[1]


def extract_basis(vectors: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Trích cơ sở từ một hệ sinh (lấy đúng các cột gốc tương ứng với cột pivot).

    Args:
        vectors: Ma trận 2D shape (m, k).
        tol: Ngưỡng kiểm tra pivot bằng 0.

    Returns:
        Ma trận shape (m, r) gồm r vector cơ sở độc lập tuyến tính (r = rank).
    """
    mat = as_float_array(vectors, ndim=2, name="vectors")
    _, pivot_cols = rref(mat, tol=tol)
    return np.array(mat[:, pivot_cols], dtype=np.float64, copy=True)


def inner_product(x: ArrayLike, y: ArrayLike) -> float:
    """Tích vô hướng chuẩn Euclid <x, y> = sum_i x_i * y_i (không dùng @ hay np.dot).

    Args:
        x: Vector 1D shape (n,).
        y: Vector 1D shape (n,).

    Returns:
        Giá trị tích vô hướng (float).

    Raises:
        ValueError: Nếu x, y không phải 1D hoặc khác độ dài.
    """
    vx = validate_vector(x, name="x")
    vy = validate_vector(y, name="y")
    if vx.shape[0] != vy.shape[0]:
        raise ValueError(
            f"Hai vector phải cùng độ dài: {vx.shape[0]} vs {vy.shape[0]}."
        )
    return float(np.sum(vx * vy))


def vec_norm_inf(x: ArrayLike) -> float:
    """Chuẩn vô cùng ||x||_inf = max_i |x_i|.

    Args:
        x: Vector 1D shape (n,).

    Returns:
        Chuẩn vô cùng (float).
    """
    vx = validate_vector(x, name="x")
    return float(np.max(np.abs(vx)))


def vec_norm_p(x: ArrayLike, p: float) -> float:
    """Chuẩn l_p ||x||_p = (sum |x_i|^p)^(1/p) với p >= 1 (chuẩn hóa tránh overflow).

    Args:
        x: Vector 1D shape (n,).
        p: Bậc chuẩn (p >= 1, hỗ trợ float('inf')).

    Returns:
        Chuẩn l_p (float).

    Raises:
        ValueError: Nếu p < 1, NaN hoặc kiểu bool.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float, np.number)) or np.isnan(p):
        raise ValueError(f"Tham số p không hợp lệ: {p!r}.")
    p_val = float(p)
    if p_val < 1.0:
        raise ValueError(f"Chuẩn l_p yêu cầu p >= 1, nhận được p={p_val}.")
    if np.isinf(p_val):
        return vec_norm_inf(x)

    vx = validate_vector(x, name="x")
    max_abs = float(np.max(np.abs(vx)))
    if max_abs == 0.0:
        return 0.0
    scaled = np.abs(vx) / max_abs
    return float(max_abs * (float(np.sum(scaled ** p_val)) ** (1.0 / p_val)))


def vec_norm_2(x: ArrayLike) -> float:
    """Chuẩn Euclid ||x||_2 = sqrt(sum x_i^2) (tái sử dụng `vec_norm_p`)."""
    return vec_norm_p(x, 2.0)


def frobenius_norm(A: ArrayLike) -> float:
    """Chuẩn Frobenius ||A||_F = sqrt(sum_{i,j} |a_{ij}|^2) (hỗ trợ thực & phức, tránh overflow).

    Args:
        A: Ma trận 2D shape (m, n).

    Returns:
        Chuẩn Frobenius (float).
    """
    mat = as_numeric_array(A, ndim=2, name="A")
    abs_mat = np.abs(mat)
    max_abs = float(np.max(abs_mat))
    if max_abs == 0.0:
        return 0.0
    scaled = abs_mat / max_abs
    return float(max_abs * float(np.sqrt(np.sum(scaled ** 2))))


def change_of_basis_matrix(
    B: ArrayLike,
    S: ArrayLike,
    tol: float = 1e-12,
) -> NDArray[np.float64]:
    """Tìm ma trận chuyển cơ sở P(B -> S) bằng thuật toán (B* | S*) -> (I | A).

    Đảm bảo đẳng thức tọa độ: [u]_B = A @ [u]_S.
    """
    raise NotImplementedError("TODO (Ch2): Cài đặt change_of_basis_matrix.")


def gram_schmidt(
    V: ArrayLike,
    *,
    normalize: bool = True,
    modified: bool = False,
    tol: float = 1e-12,
) -> NDArray[np.float64]:
    """Trực giao hóa / trực chuẩn hóa Gram-Schmidt các cột của ma trận V (m x k).

    Hỗ trợ cả Classical Gram-Schmidt (`modified=False`) và Modified GS (`modified=True`)
    để so sánh mất mát trực giao trong câu hỏi phản biện.
    """
    raise NotImplementedError("TODO (Ch2): Cài đặt gram_schmidt.")


def linear_map_matrix(
    f: Any,
    domain_dim: int,
) -> NDArray[np.float64]:
    """Từ ánh xạ tuyến tính f: R^n -> R^m lập ma trận A của f trong cặp cơ sở chính tắc (cột j = f(e_j))."""
    raise NotImplementedError("TODO (Ch2): Cài đặt linear_map_matrix.")


def linear_map_analysis(A: ArrayLike, tol: float = 1e-12) -> dict[str, Any]:
    """Phân tích ánh xạ tuyến tính f(x) = Ax: tìm cơ sở Im(f), Ker(f) và kiểm tra dim Im + dim Ker = n."""
    raise NotImplementedError("TODO (Ch2): Cài đặt linear_map_analysis.")


def change_map_basis(A: ArrayLike, P: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Đổi cơ sở ma trận ánh xạ tuyến tính theo công thức A' = P^{-1} A P."""
    raise NotImplementedError("TODO (Ch2): Cài đặt change_map_basis.")


def matrix_trace(A: ArrayLike) -> float:
    """Tính vết ma trận vuông tr(A) = sum_i a_ii."""
    raise NotImplementedError("TODO (Ch2): Cài đặt matrix_trace.")


def characteristic_poly_coeffs(A: ArrayLike) -> NDArray[np.float64]:
    """Tìm hệ số đa thức đặc trưng det(A - lambda*I) hoặc det(lambda*I - A) (quy ước rõ trong spec)."""
    raise NotImplementedError("TODO (Ch2): Cài đặt characteristic_poly_coeffs.")


def eigenspace_basis(
    A: ArrayLike,
    eigenvalue: float,
    tol: float = 1e-9,
) -> NDArray[np.float64]:
    """Tìm cơ sở của không gian riêng N_lambda = Ker(A - lambda * I)."""
    raise NotImplementedError("TODO (Ch2): Cài đặt eigenspace_basis.")


def orthogonal_diagonalize(
    A: ArrayLike,
    tol: float = 1e-9,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Chéo hóa trực giao ma trận đối xứng thực A = P D P^T (với P^T P = I).

    Returns:
        (P, evals): Ma trận trực giao P (n x n) và vector trị riêng giảm dần hoặc tăng dần (n,).
    """
    raise NotImplementedError("TODO (Ch2): Cài đặt orthogonal_diagonalize.")


def matrix_power_via_diag(A: ArrayLike, k: int) -> NDArray[np.float64]:
    """Tính A^k = P D^k P^{-1} cho ma trận chéo hóa được."""
    raise NotImplementedError("TODO (Ch2): Cài đặt matrix_power_via_diag.")


def is_positive_definite_sylvester(A: ArrayLike, tol: float = 1e-12) -> bool:
    """Kiểm tra ma trận đối xứng thực có xác định dương bằng tiêu chuẩn Sylvester (định thức con chính > 0)."""
    raise NotImplementedError("TODO (Ch2): Cài đặt is_positive_definite_sylvester.")


def cholesky_decomp(A: ArrayLike, tol: float = 1e-12) -> NDArray[Any]:
    """Khai triển Cholesky A = L L^H (hoặc L L^T với ma trận thực) cho ma trận xác định dương."""
    raise NotImplementedError("TODO (Ch2): Cài đặt cholesky_decomp.")
