"""Chương 1: Ma trận – Định thức (tự cài đặt bằng Python/NumPy).

Quy định: Không dùng `@`, `np.dot`, `np.matmul`, `np.linalg.det`, `np.linalg.inv`,
`np.linalg.matrix_rank`, `np.linalg.solve` trong thân các hàm cài đặt ở module này.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mlmath.utils import (
    as_float_array,
    as_numeric_array,
    validate_square_matrix,
    validate_vector,
)


def mat_transpose(A: ArrayLike) -> NDArray[Any]:
    """Chuyển vị ma trận A^T theo định nghĩa (A^T)_{j, i} = A_{i, j}.

    Args:
        A: Ma trận 2D thực hoặc phức, shape (m, n).

    Returns:
        Ma trận chuyển vị mới, shape (n, m).

    Raises:
        ValueError: Nếu A không phải mảng 2D, rỗng, hoặc chứa NaN/Inf.

    Complexity:
        Time: O(m * n), Space: O(m * n).
    """
    mat = as_numeric_array(A, ndim=2, name="A")
    rows, cols = mat.shape
    out = np.zeros((cols, rows), dtype=mat.dtype)
    for i in range(rows):
        for j in range(cols):
            out[j, i] = mat[i, j]
    return out


def mat_conjugate_transpose(A: ArrayLike) -> NDArray[Any]:
    """Chuyển vị liên hợp A^H = conj(A^T) cho ma trận thực hoặc phức.

    Args:
        A: Ma trận 2D thực hoặc phức, shape (m, n).

    Returns:
        Ma trận chuyển vị liên hợp mới, shape (n, m).

    Raises:
        ValueError: Nếu A không phải mảng 2D, rỗng, hoặc chứa NaN/Inf.

    Complexity:
        Time: O(m * n), Space: O(m * n).
    """
    transposed = mat_transpose(A)
    if not np.iscomplexobj(transposed):
        return transposed
    rows, cols = transposed.shape
    out = np.zeros((rows, cols), dtype=transposed.dtype)
    for i in range(rows):
        for j in range(cols):
            out[i, j] = np.conj(transposed[i, j])
    return out


def mat_add(A: ArrayLike, B: ArrayLike) -> NDArray[np.float64]:
    """Cộng hai ma trận thực cùng kích thước (A + B)_{i, j} = A_{i, j} + B_{i, j}.

    Args:
        A: Ma trận thứ nhất, shape (m, n).
        B: Ma trận thứ hai, shape (m, n).

    Returns:
        Ma trận tổng dạng NDArray[np.float64], shape (m, n).

    Raises:
        ValueError: Nếu A hoặc B không hợp lệ hoặc khác kích thước.

    Complexity:
        Time: O(m * n), Space: O(m * n).
    """
    mat_a = as_float_array(A, ndim=2, name="A")
    mat_b = as_float_array(B, ndim=2, name="B")
    if mat_a.shape != mat_b.shape:
        raise ValueError(
            f"Không thể cộng ma trận khác kích thước: {mat_a.shape} vs {mat_b.shape}."
        )
    rows, cols = mat_a.shape
    out = np.zeros((rows, cols), dtype=np.float64)
    for i in range(rows):
        for j in range(cols):
            out[i, j] = mat_a[i, j] + mat_b[i, j]
    return out


def mat_mul(A: ArrayLike, B: ArrayLike) -> NDArray[np.float64]:
    """Nhân hai ma trận theo công thức c_{ij} = sum_{k=0}^{p-1} a_{ik} * b_{kj}.

    Args:
        A: Ma trận trái, shape (m, p).
        B: Ma trận phải, shape (p, n).

    Returns:
        Ma trận tích dạng NDArray[np.float64], shape (m, n).

    Raises:
        ValueError: Nếu A, B không phải 2D hoặc số cột của A khác số hàng của B.

    Complexity:
        Time: O(m * p * n), Space: O(m * n).
    """
    mat_a = as_float_array(A, ndim=2, name="A")
    mat_b = as_float_array(B, ndim=2, name="B")
    m, p_a = mat_a.shape
    p_b, n = mat_b.shape
    if p_a != p_b:
        raise ValueError(
            f"Không thể nhân ma trận: số cột A ({p_a}) != số hàng B ({p_b})."
        )
    out = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            total = 0.0
            for k in range(p_a):
                total += float(mat_a[i, k] * mat_b[k, j])
            out[i, j] = total
    return out


def mat_power(A: ArrayLike, k: int) -> NDArray[np.float64]:
    """Tính lũy thừa ma trận vuông A^k bằng thuật toán bình phương và nhân (binary exponentiation).

    Args:
        A: Ma trận vuông, shape (n, n).
        k: Số mũ nguyên không âm (k >= 0, A^0 = I_n).

    Returns:
        Ma trận A^k dạng NDArray[np.float64], shape (n, n).

    Raises:
        ValueError: Nếu A không vuông, hoặc k không phải số nguyên không âm.

    Complexity:
        Time: O(n^3 log k), Space: O(n^2).
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError(f"Số mũ k phải là số nguyên >= 0, nhận được: {k!r}.")

    base = validate_square_matrix(A, name="A")
    n = base.shape[0]
    result = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        result[i, i] = 1.0

    exp = int(k)
    while exp > 0:
        if exp % 2 == 1:
            result = mat_mul(result, base)
        exp //= 2
        if exp > 0:
            base = mat_mul(base, base)
    return result


def _is_row_echelon(mat: NDArray[Any], tol: float) -> bool:
    """Kiểm tra ma trận 2D có ở dạng bậc thang (row echelon form) hay không."""
    prev_lead = -1
    seen_zero_row = False
    rows, cols = mat.shape
    for i in range(rows):
        lead = -1
        for j in range(cols):
            if abs(mat[i, j]) > tol:
                lead = j
                break
        if lead == -1:
            seen_zero_row = True
        else:
            if seen_zero_row or lead <= prev_lead:
                return False
            prev_lead = lead
    return True


def classify_matrix(A: ArrayLike, tol: float = 1e-9) -> dict[str, bool]:
    """Nhận dạng các dạng ma trận đặc biệt.

    Args:
        A: Ma trận 2D thực hoặc phức, shape (m, n).
        tol: Ngưỡng dung sai so sánh 0 (tol >= 0).

    Returns:
        Dict gồm: `square`, `row_echelon`, `upper_triangular`, `lower_triangular`,
        `diagonal`, `identity`, `symmetric`, `hermitian`.

    Raises:
        ValueError: Nếu A không hợp lệ hoặc tol < 0.

    Complexity:
        Time: O(m * n), Space: O(m * n).
    """
    if tol < 0:
        raise ValueError(f"Ngưỡng tol phải >= 0, nhận được: {tol}.")

    mat = as_numeric_array(A, ndim=2, name="A")
    rows, cols = mat.shape
    is_square = rows == cols
    is_echelon = _is_row_echelon(mat, tol)

    if not is_square:
        return {
            "square": False,
            "row_echelon": is_echelon,
            "upper_triangular": False,
            "lower_triangular": False,
            "diagonal": False,
            "identity": False,
            "symmetric": False,
            "hermitian": False,
        }

    is_upper = True
    is_lower = True
    is_identity = True
    for i in range(rows):
        for j in range(cols):
            val = mat[i, j]
            if i > j and abs(val) > tol:
                is_upper = False
            if i < j and abs(val) > tol:
                is_lower = False
            if i == j and abs(val - 1.0) > tol:
                is_identity = False

    is_diagonal = is_upper and is_lower
    is_identity = is_diagonal and is_identity
    is_symmetric = bool(np.allclose(mat, mat_transpose(mat), atol=tol, rtol=0.0))
    is_hermitian = bool(
        np.allclose(mat, mat_conjugate_transpose(mat), atol=tol, rtol=0.0)
    )

    return {
        "square": True,
        "row_echelon": is_echelon,
        "upper_triangular": is_upper,
        "lower_triangular": is_lower,
        "diagonal": is_diagonal,
        "identity": is_identity,
        "symmetric": is_symmetric,
        "hermitian": is_hermitian,
    }


def _laplace_recursive(mat: NDArray[np.float64]) -> float:
    """Hàm đệ quy tính định thức bằng khai triển Laplace theo hàng đầu tiên."""
    n = mat.shape[0]
    if n == 1:
        return float(mat[0, 0])
    if n == 2:
        return float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])

    total = 0.0
    sign = 1.0
    for j in range(n):
        coeff = float(mat[0, j])
        if coeff != 0.0:
            cols = [c for c in range(n) if c != j]
            minor = mat[1:, cols]
            total += sign * coeff * _laplace_recursive(minor)
        sign = -sign
    return total


def det_laplace(A: ArrayLike) -> float:
    """Tính định thức ma trận vuông bằng khai triển Laplace đệ quy.

    Công thức: det(A) = sum_{j=0}^{n-1} (-1)^j a_{0j} det(M_{0j}).

    Args:
        A: Ma trận vuông thực, shape (n, n).

    Returns:
        Định thức kiểu float.

    Raises:
        ValueError: Nếu A không vuông hoặc chứa giá trị không hợp lệ.

    Complexity:
        Time: O(n!), Space: O(n^2) theo độ sâu đệ quy.
    """
    mat = validate_square_matrix(A, name="A")
    return _laplace_recursive(mat)


def det_triangular(A: ArrayLike, tol: float = 1e-12) -> float:
    """Tính định thức bằng biến đổi sơ cấp về tam giác trên có partial pivoting.

    Công thức: det(A) = (-1)^s * prod_{k=0}^{n-1} U_{kk} (s là số lần đổi hàng).

    Args:
        A: Ma trận vuông thực, shape (n, n).
        tol: Ngưỡng kiểm tra pivot suy biến (tol >= 0).

    Returns:
        Định thức kiểu float (trả về 0.0 nếu suy biến).

    Raises:
        ValueError: Nếu A không vuông hoặc tol < 0.

    Complexity:
        Time: O(n^3), Space: O(n^2).
    """
    if tol < 0:
        raise ValueError(f"Ngưỡng tol phải >= 0, nhận được: {tol}.")

    u = validate_square_matrix(A, name="A")
    n = u.shape[0]
    sign = 1.0
    det_val = 1.0

    for k in range(n):
        pivot_row = k
        max_abs = abs(u[k, k])
        for r in range(k + 1, n):
            cand = abs(u[r, k])
            if cand > max_abs:
                max_abs = cand
                pivot_row = r

        if max_abs <= tol:
            return 0.0

        if pivot_row != k:
            u[[k, pivot_row]] = u[[pivot_row, k]]
            sign = -sign

        pivot = float(u[k, k])
        det_val *= pivot

        for i in range(k + 1, n):
            factor = u[i, k] / pivot
            u[i, k:] = u[i, k:] - factor * u[k, k:]
            u[i, k] = 0.0

    return float(sign * det_val)


def rref(A: ArrayLike, tol: float = 1e-12) -> tuple[NDArray[np.float64], list[int]]:
    """Đưa ma trận về dạng bậc thang rút gọn (RREF) bằng Gauss-Jordan có partial pivoting.

    Args:
        A: Ma trận thực shape (m, n).
        tol: Ngưỡng kiểm tra pivot bằng 0 (tol >= 0).

    Returns:
        (R, pivot_cols): Ma trận RREF shape (m, n) và danh sách chỉ số cột pivot.

    Raises:
        ValueError: Nếu A không hợp lệ hoặc tol < 0.

    Complexity:
        Time: O(m * n * min(m, n)), Space: O(m * n).
    """
    if tol < 0:
        raise ValueError(f"Ngưỡng tol phải >= 0, nhận được: {tol}.")

    R = as_float_array(A, ndim=2, name="A")
    rows, cols = R.shape
    pivot_cols: list[int] = []
    pivot_row = 0

    for col in range(cols):
        if pivot_row >= rows:
            break

        best_row = pivot_row
        max_abs = abs(R[pivot_row, col])
        for r in range(pivot_row + 1, rows):
            cand = abs(R[r, col])
            if cand > max_abs:
                max_abs = cand
                best_row = r

        if max_abs <= tol:
            continue

        if best_row != pivot_row:
            R[[pivot_row, best_row]] = R[[best_row, pivot_row]]

        pivot_val = float(R[pivot_row, col])
        R[pivot_row, col:] = R[pivot_row, col:] / pivot_val
        R[pivot_row, col] = 1.0

        for r in range(rows):
            if r != pivot_row and abs(R[r, col]) > tol:
                factor = float(R[r, col])
                R[r, col:] = R[r, col:] - factor * R[pivot_row, col:]
                R[r, col] = 0.0

        pivot_cols.append(col)
        pivot_row += 1

    return R, pivot_cols


def matrix_rank(A: ArrayLike, tol: float = 1e-12) -> int:
    """Tính hạng của ma trận bằng biến đổi sơ cấp về dạng bậc thang rút gọn.

    Args:
        A: Ma trận thực shape (m, n).
        tol: Ngưỡng kiểm tra pivot bằng 0.

    Returns:
        Số nguyên hạng của ma trận.

    Complexity:
        Time: O(m * n * min(m, n)), Space: O(m * n).
    """
    _, pivot_cols = rref(A, tol=tol)
    return len(pivot_cols)


def inverse_gj(A: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Tìm ma trận nghịch đảo bằng Gauss-Jordan trên (A | I) có partial pivoting.

    Args:
        A: Ma trận vuông thực shape (n, n).
        tol: Ngưỡng kiểm tra ma trận suy biến.

    Returns:
        Ma trận nghịch đảo A^{-1} shape (n, n).

    Raises:
        ValueError: Nếu A không vuông hoặc ma trận suy biến (không khả nghịch).

    Complexity:
        Time: O(n^3), Space: O(n^2).
    """
    mat = validate_square_matrix(A, name="A")
    n = mat.shape[0]
    aug = np.hstack([mat, np.eye(n, dtype=np.float64)])
    R, pivot_cols = rref(aug, tol=tol)
    if pivot_cols != list(range(n)):
        raise ValueError("Ma trận suy biến, không khả nghịch.")
    return np.array(R[:, n:], dtype=np.float64, copy=True)


def adjugate(A: ArrayLike) -> NDArray[np.float64]:
    """Tính ma trận phụ hợp adj(A) = C^T (chuyển vị ma trận phần bù đại số).

    Args:
        A: Ma trận vuông thực shape (n, n).

    Returns:
        Ma trận phụ hợp shape (n, n).

    Complexity:
        Time: O(n^5) khi dùng `det_triangular`, Space: O(n^2).
    """
    mat = validate_square_matrix(A, name="A")
    n = mat.shape[0]
    if n == 1:
        return np.array([[1.0]], dtype=np.float64)

    cofactor = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        rows = [r for r in range(n) if r != i]
        for j in range(n):
            cols = [c for c in range(n) if c != j]
            minor = mat[np.ix_(rows, cols)]
            sign = 1.0 if (i + j) % 2 == 0 else -1.0
            cofactor[i, j] = sign * det_triangular(minor)
    return np.asarray(mat_transpose(cofactor), dtype=np.float64)


def inverse_adj(A: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Tìm ma trận nghịch đảo theo công thức A^{-1} = adj(A) / det(A).

    Args:
        A: Ma trận vuông thực shape (n, n).
        tol: Ngưỡng kiểm tra |det(A)| <= tol.

    Returns:
        Ma trận nghịch đảo A^{-1} shape (n, n).

    Raises:
        ValueError: Nếu A không vuông hoặc |det(A)| <= tol (không khả nghịch).

    Complexity:
        Time: O(n^5), Space: O(n^2).
    """
    if tol < 0:
        raise ValueError(f"Ngưỡng tol phải >= 0, nhận được: {tol}.")
    mat = validate_square_matrix(A, name="A")
    det_a = det_triangular(mat, tol=tol)
    if abs(det_a) <= tol:
        raise ValueError("Ma trận suy biến, không khả nghịch.")
    return adjugate(mat) / det_a


def solve_linear_gj(
    A: ArrayLike,
    b: ArrayLike,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Giải hệ phương trình tuyến tính Ax = b bằng RREF trên ma trận mở rộng (A | b).

    Args:
        A: Ma trận hệ số shape (m, n).
        b: Vector vế phải shape (m,).
        tol: Ngưỡng kiểm tra pivot bằng 0.

    Returns:
        Dict gồm `status` (`"unique"` | `"infinite"` | `"inconsistent"`),
        `solution` (nghiệm shape `(n,)` nếu có, ngược lại `None`), `rank_A`, `rank_Ab`.

    Raises:
        ValueError: Nếu số hàng của A khác kích thước của b.

    Complexity:
        Time: O(m * n * min(m, n)), Space: O(m * n).
    """
    mat_a = as_float_array(A, ndim=2, name="A")
    vec_b = validate_vector(b, name="b")
    m, n = mat_a.shape
    if vec_b.shape[0] != m:
        raise ValueError(
            f"Số hàng của A ({m}) phải bằng kích thước của b ({vec_b.shape[0]})."
        )

    aug = np.hstack([mat_a, vec_b.reshape(m, 1)])
    R, pivot_cols_ab = rref(aug, tol=tol)
    rank_ab = len(pivot_cols_ab)
    pivot_cols_a = [c for c in pivot_cols_ab if c < n]
    rank_a = len(pivot_cols_a)

    if n in pivot_cols_ab:
        return {
            "status": "inconsistent",
            "solution": None,
            "rank_A": rank_a,
            "rank_Ab": rank_ab,
        }

    if rank_a == n:
        solution = np.array(R[:n, n], dtype=np.float64, copy=True)
        return {
            "status": "unique",
            "solution": solution,
            "rank_A": rank_a,
            "rank_Ab": rank_ab,
        }

    solution = np.zeros(n, dtype=np.float64)
    for row_idx, col_idx in enumerate(pivot_cols_a):
        solution[col_idx] = R[row_idx, n]
    return {
        "status": "infinite",
        "solution": solution,
        "rank_A": rank_a,
        "rank_Ab": rank_ab,
    }
