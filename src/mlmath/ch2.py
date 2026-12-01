"""Chương 2: Không gian vector, ánh xạ tuyến tính, chéo hóa & Cholesky.

Có thể tái sử dụng các hàm từ `mlmath.ch1` (ví dụ `rref`, `matrix_rank`, `inverse_gj`,
`det_triangular`, `mat_mul`). Cấm dùng `np.linalg.qr`, `np.linalg.eig/eigh`,
`np.linalg.cholesky`, `scipy.linalg.null_space` thay cho phần tự cài đặt.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def is_linearly_independent(vectors: ArrayLike, tol: float = 1e-12) -> bool:
    """Kiểm tra hệ vector (quy ước mỗi cột là 1 vector, shape (m, k)) có độc lập tuyến tính."""
    raise NotImplementedError("TODO (Ch2): Cài đặt is_linearly_independent.")


def vector_system_rank(vectors: ArrayLike, tol: float = 1e-12) -> int:
    """Tính hạng (số chiều không gian sinh) của một hệ vector (shape (m, k))."""
    raise NotImplementedError("TODO (Ch2): Cài đặt vector_system_rank.")


def extract_basis(vectors: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Trích cơ sở từ một hệ sinh (trả về ma trận các cột cơ sở độc lập tuyến tính)."""
    raise NotImplementedError("TODO (Ch2): Cài đặt extract_basis.")


def inner_product(x: ArrayLike, y: ArrayLike) -> float:
    """Tích vô hướng chuẩn Euclid <x, y> = sum_i x_i * y_i (không dùng @ hay np.dot)."""
    raise NotImplementedError("TODO (Ch2): Cài đặt inner_product.")


def vec_norm_2(x: ArrayLike) -> float:
    """Chuẩn Euclid ||x||_2 = sqrt(sum x_i^2)."""
    raise NotImplementedError("TODO (Ch2): Cài đặt vec_norm_2.")


def vec_norm_inf(x: ArrayLike) -> float:
    """Chuẩn vô cùng ||x||_inf = max_i |x_i|."""
    raise NotImplementedError("TODO (Ch2): Cài đặt vec_norm_inf.")


def vec_norm_p(x: ArrayLike, p: float) -> float:
    """Chuẩn l_p ||x||_p = (sum |x_i|^p)^(1/p) với p >= 1."""
    raise NotImplementedError("TODO (Ch2): Cài đặt vec_norm_p.")


def frobenius_norm(A: ArrayLike) -> float:
    """Chuẩn Frobenius ||A||_F = sqrt(sum_{i,j} |a_ij|^2)."""
    raise NotImplementedError("TODO (Ch2): Cài đặt frobenius_norm.")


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
