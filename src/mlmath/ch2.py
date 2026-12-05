"""Chương 2: Không gian vector, ánh xạ tuyến tính, chéo hóa & Cholesky.

Có thể tái sử dụng các hàm từ `mlmath.ch1` (ví dụ `rref`, `matrix_rank`, `inverse_gj`,
`det_triangular`, `mat_mul`). Cấm dùng `np.linalg.qr`, `np.linalg.eig/eigh`,
`np.linalg.cholesky`, `scipy.linalg.null_space` thay cho phần tự cài đặt.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mlmath.ch1 import (
    det_triangular,
    inverse_gj,
    mat_add,
    mat_conjugate_transpose,
    mat_mul,
    mat_transpose,
    rref,
)
from mlmath.utils import as_float_array, as_numeric_array, validate_square_matrix, validate_vector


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

    Đẳng thức tọa độ: [u]_B = A @ [u]_S (tương đương A = B^{-1} S).

    Args:
        B: Ma trận cơ sở đích (các vector cơ sở xếp theo cột), shape (n, n).
        S: Ma trận cơ sở nguồn (các vector cơ sở xếp theo cột), shape (n, n).
        tol: Ngưỡng kiểm tra độc lập tuyến tính.

    Returns:
        Ma trận chuyển cơ sở A = P(B -> S), shape (n, n).

    Raises:
        ValueError: Nếu B hoặc S không vuông, khác kích thước, hoặc không phải cơ sở.

    Complexity:
        Time: O(n^3), Space: O(n^2).
    """
    mat_b = validate_square_matrix(B, name="B")
    mat_s = validate_square_matrix(S, name="S")
    if mat_b.shape != mat_s.shape:
        raise ValueError(
            f"Hai cơ sở B và S phải cùng kích thước: {mat_b.shape} vs {mat_s.shape}."
        )
    n = mat_b.shape[0]
    if not is_linearly_independent(mat_s, tol=tol):
        raise ValueError("Hệ vector S không độc lập tuyến tính (không phải cơ sở).")

    aug = np.hstack([mat_b, mat_s])
    R, pivot_cols = rref(aug, tol=tol)
    if pivot_cols[:n] != list(range(n)):
        raise ValueError("Hệ vector B không độc lập tuyến tính (không phải cơ sở).")
    return np.array(R[:, n:], dtype=np.float64, copy=True)


def gram_schmidt(
    V: ArrayLike,
    *,
    normalize: bool = True,
    modified: bool = False,
    tol: float = 1e-12,
) -> NDArray[np.float64]:
    """Trực giao hóa / trực chuẩn hóa Gram-Schmidt các cột của ma trận V (m x k).

    Args:
        V: Ma trận shape (m, k) gồm k vector cột đầu vào.
        normalize: True để chuẩn hóa thành hệ trực chuẩn Q^T Q = I_k.
        modified: False dùng Classical GS; True dùng Modified GS ổn định số học hơn.
        tol: Ngưỡng kiểm tra phụ thuộc tuyến tính.

    Returns:
        Ma trận Q shape (m, k) gồm k vector trực giao / trực chuẩn.

    Raises:
        ValueError: Nếu các cột của V phụ thuộc tuyến tính hoặc V không hợp lệ.

    Complexity:
        Time: O(m * k^2), Space: O(m * k).
    """
    if tol < 0:
        raise ValueError(f"Ngưỡng tol phải >= 0, nhận được: {tol}.")
    mat = as_float_array(V, ndim=2, name="V")
    m, k = mat.shape
    Q = np.zeros((m, k), dtype=np.float64)

    for j in range(k):
        v = mat[:, j].copy()
        u = v.copy()
        for i in range(j):
            q_i = Q[:, i]
            denom = inner_product(q_i, q_i)
            ref = u if modified else v
            proj = inner_product(ref, q_i) / denom
            u = u - proj * q_i

        norm_u = vec_norm_2(u)
        if norm_u <= tol:
            raise ValueError(
                f"Hệ vector phụ thuộc tuyến tính (vector cột {j} nằm trong span các cột trước)."
            )
        Q[:, j] = (u / norm_u) if normalize else u

    return Q


def linear_map_matrix(
    f: Any,
    domain_dim: int,
) -> NDArray[np.float64]:
    """Từ ánh xạ tuyến tính f: R^n -> R^m lập ma trận A trong cặp cơ sở chính tắc (cột j = f(e_j)).

    Args:
        f: Hàm nhận vector shape (n,) và trả về vector độ dài m.
        domain_dim: Số chiều miền nguồn n >= 1.

    Returns:
        Ma trận ánh xạ tuyến tính A shape (m, n).
    """
    if isinstance(domain_dim, bool) or not isinstance(domain_dim, (int, np.integer)) or domain_dim < 1:
        raise ValueError(f"domain_dim phải là số nguyên >= 1, nhận được: {domain_dim!r}.")

    n = int(domain_dim)
    cols: list[NDArray[np.float64]] = []
    expected_m: int | None = None
    for j in range(n):
        e_j = np.zeros(n, dtype=np.float64)
        e_j[j] = 1.0
        img = validate_vector(np.asarray(f(e_j), dtype=np.float64).ravel(), name=f"f(e_{j})")
        if expected_m is None:
            expected_m = img.shape[0]
        elif img.shape[0] != expected_m:
            raise ValueError("Ảnh của các vector cơ sở không cùng số chiều.")
        cols.append(img)
    return np.column_stack(cols)


def linear_map_analysis(A: ArrayLike, tol: float = 1e-12) -> dict[str, Any]:
    """Phân tích ánh xạ tuyến tính f(x) = Ax: tìm cơ sở Im(f), Ker(f) và kiểm tra dim Im + dim Ker = n.

    Args:
        A: Ma trận biểu diễn ánh xạ shape (m, n).
        tol: Ngưỡng kiểm tra pivot bằng 0.

    Returns:
        Dict gồm `im_basis` (m, r), `ker_basis` (n, n-r), `rank`, `nullity`, `rank_nullity_holds`.
    """
    mat = as_float_array(A, ndim=2, name="A")
    _, n = mat.shape
    R, pivot_cols = rref(mat, tol=tol)
    im_basis = extract_basis(mat, tol=tol)

    free_cols = [c for c in range(n) if c not in pivot_cols]
    if not free_cols:
        ker_basis = np.zeros((n, 0), dtype=np.float64)
    else:
        ker_vecs: list[NDArray[np.float64]] = []
        for free_c in free_cols:
            vec = np.zeros(n, dtype=np.float64)
            vec[free_c] = 1.0
            for row_idx, piv_c in enumerate(pivot_cols):
                vec[piv_c] = -float(R[row_idx, free_c])
            ker_vecs.append(vec)
        ker_basis = np.column_stack(ker_vecs)

    rank = im_basis.shape[1]
    nullity = ker_basis.shape[1]
    return {
        "im_basis": im_basis,
        "ker_basis": ker_basis,
        "rank": rank,
        "nullity": nullity,
        "rank_nullity_holds": (rank + nullity == n),
    }


def change_map_basis(A: ArrayLike, P: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Đổi cơ sở ma trận ánh xạ tuyến tính theo công thức ma trận đồng dạng A' = P^{-1} A P."""
    mat_a = validate_square_matrix(A, name="A")
    mat_p = validate_square_matrix(P, name="P")
    if mat_a.shape != mat_p.shape:
        raise ValueError(
            f"Ma trận A và ma trận chuyển P phải cùng kích thước: {mat_a.shape} vs {mat_p.shape}."
        )
    p_inv = inverse_gj(mat_p, tol=tol)
    return mat_mul(mat_mul(p_inv, mat_a), mat_p)


def matrix_trace(A: ArrayLike) -> float:
    """Tính vết ma trận vuông tr(A) = sum_{i=0}^{n-1} a_{ii}."""
    mat = validate_square_matrix(A, name="A")
    return float(sum(float(mat[i, i]) for i in range(mat.shape[0])))


def characteristic_poly_coeffs(A: ArrayLike) -> NDArray[np.float64]:
    """Tìm hệ số đa thức đặc trưng p(lambda) = det(lambda*I - A) = sum c_k lambda^k.

    Sử dụng thuật toán Faddeev-LeVerrier, trả về mảng shape (n+1,) theo thứ tự
    bậc giảm dần [1.0, c_{n-1}, ..., c_0] (tương thích trực tiếp với `np.poly(A)` và `np.roots`).
    """
    mat = validate_square_matrix(A, name="A")
    n = mat.shape[0]
    coeffs = np.zeros(n + 1, dtype=np.float64)
    coeffs[0] = 1.0
    M_prev = np.zeros((n, n), dtype=np.float64)
    eye_n = np.eye(n, dtype=np.float64)

    for k in range(1, n + 1):
        M_curr = mat_add(mat_mul(mat, M_prev), coeffs[k - 1] * eye_n)
        AM = mat_mul(mat, M_curr)
        coeffs[k] = -matrix_trace(AM) / float(k)
        M_prev = M_curr

    return coeffs


def eigenspace_basis(
    A: ArrayLike,
    eigenvalue: float,
    tol: float = 1e-9,
) -> NDArray[np.float64]:
    """Tìm cơ sở của không gian riêng N_lambda = Ker(A - lambda * I)."""
    if not np.isfinite(tol) or tol < 0:
        raise ValueError(f"Ngưỡng tol phải hữu hạn và >= 0, nhận được: {tol}.")
    if not np.isfinite(float(eigenvalue)):
        raise ValueError(f"eigenvalue phải hữu hạn, nhận được: {eigenvalue}.")
    mat = validate_square_matrix(A, name="A")
    n = mat.shape[0]
    shifted = mat - float(eigenvalue) * np.eye(n, dtype=np.float64)
    return linear_map_analysis(shifted, tol=tol)["ker_basis"]


def orthogonal_diagonalize(
    A: ArrayLike,
    tol: float = 1e-11,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Chéo hóa trực giao ma trận đối xứng thực A = P D P^T (P^T P = I) bằng phép quay Jacobi.

    Returns:
        (P, evals): Ma trận trực giao P shape (n, n) và vector trị riêng sắp giảm dần shape (n,).

    Raises:
        ValueError: Nếu A không vuông hoặc không đối xứng thực.

    Complexity:
        Time: O(n^3) mỗi sweep, xử lý tốt cả trường hợp có trị riêng bội.
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError(f"Ngưỡng tol phải hữu hạn và >= 0, nhận được: {tol}.")
    mat = validate_square_matrix(A, name="A")
    if not np.allclose(mat, mat_transpose(mat), atol=1e-9):
        raise ValueError("Ma trận phải đối xứng thực mới chéo hóa trực giao được.")

    n = mat.shape[0]
    S = 0.5 * mat_add(mat, mat_transpose(mat))
    V = np.eye(n, dtype=np.float64)

    if n == 1:
        return V, np.array([float(S[0, 0])], dtype=np.float64)

    max_iters = 100 * n * n
    for _ in range(max_iters):
        p, q = 0, 1
        max_off = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(float(S[i, j]))
                if val > max_off:
                    max_off = val
                    p, q = i, j

        if max_off <= tol:
            break

        app = float(S[p, p])
        aqq = float(S[q, q])
        apq = float(S[p, q])
        tau = (aqq - app) / (2.0 * apq)
        sign_tau = 1.0 if tau >= 0.0 else -1.0
        t = sign_tau / (abs(tau) + float(np.sqrt(1.0 + tau * tau)))
        c = 1.0 / float(np.sqrt(1.0 + t * t))
        s = t * c

        for k in range(n):
            if k != p and k != q:
                skp = float(S[k, p])
                skq = float(S[k, q])
                S[k, p] = S[p, k] = c * skp - s * skq
                S[k, q] = S[q, k] = s * skp + c * skq

        S[p, p] = app - t * apq
        S[q, q] = aqq + t * apq
        S[p, q] = S[q, p] = 0.0

        for k in range(n):
            vkp = float(V[k, p])
            vkq = float(V[k, q])
            V[k, p] = c * vkp - s * vkq
            V[k, q] = s * vkp + c * vkq

    raw_evals = np.array([float(S[i, i]) for i in range(n)], dtype=np.float64)
    order = np.argsort(raw_evals)[::-1]
    evals = raw_evals[order]
    P = np.array(V[:, order], dtype=np.float64, copy=True)
    return P, evals


def matrix_power_via_diag(A: ArrayLike, k: int) -> NDArray[np.float64]:
    """Tính A^k = P D^k P^{-1} cho ma trận đối xứng chéo hóa được."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"Số mũ k phải là số nguyên, nhận được: {k!r}.")
    P, evals = orthogonal_diagonalize(A)
    k_int = int(k)
    if k_int < 0 and np.any(np.abs(evals) <= 1e-12):
        raise ValueError("Không thể tính lũy thừa âm vì ma trận có trị riêng bằng 0.")
    d_pow = np.diag(evals ** k_int)
    return mat_mul(mat_mul(P, d_pow), inverse_gj(P))


def is_positive_definite_sylvester(A: ArrayLike, tol: float = 1e-12) -> bool:
    """Kiểm tra ma trận đối xứng thực có xác định dương bằng tiêu chuẩn Sylvester."""
    if tol < 0:
        raise ValueError(f"Ngưỡng tol phải >= 0, nhận được: {tol}.")
    mat = validate_square_matrix(A, name="A")
    if not np.allclose(mat, mat_transpose(mat), atol=1e-9):
        return False
    n = mat.shape[0]
    for k in range(1, n + 1):
        minor = mat[:k, :k]
        if det_triangular(minor, tol=tol * 1e-3) <= tol:
            return False
    return True


def cholesky_decomp(A: ArrayLike, tol: float = 1e-12) -> NDArray[Any]:
    """Khai triển Cholesky A = L L^H (hoặc L L^T với ma trận thực) cho ma trận xác định dương.

    Args:
        A: Ma trận vuông đối xứng thực hoặc Hermitian xác định dương, shape (n, n).
        tol: Ngưỡng kiểm tra giá trị căn bậc hai dương.

    Returns:
        Ma trận tam giác dưới L shape (n, n) sao cho L @ L^H = A.

    Raises:
        ValueError: Nếu A không đối xứng/Hermitian hoặc không xác định dương.

    Complexity:
        Time: O(n^3), Space: O(n^2).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError(f"Ngưỡng tol phải hữu hạn và >= 0, nhận được: {tol}.")
    mat = validate_square_matrix(A, allow_complex=True, name="A")
    if not np.allclose(mat, mat_conjugate_transpose(mat), atol=1e-9):
        raise ValueError("Ma trận phải đối xứng thực hoặc Hermitian để khai triển Cholesky.")

    n = mat.shape[0]
    L = np.zeros((n, n), dtype=mat.dtype)
    for i in range(n):
        for j in range(i + 1):
            acc = sum(L[i, k] * np.conj(L[j, k]) for k in range(j))
            if i == j:
                diag_val = float(np.real(mat[i, i] - acc))
                if diag_val <= tol:
                    raise ValueError("Ma trận không xác định dương (phần tử dưới căn <= 0).")
                L[i, j] = np.sqrt(diag_val)
            else:
                L[i, j] = (mat[i, j] - acc) / L[j, j]
    return L
