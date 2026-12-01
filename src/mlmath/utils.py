"""Các hàm tiện ích dùng chung cho toàn bộ thư viện `mlmath`."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def as_float_array(
    x: ArrayLike,
    *,
    ndim: int | None = None,
    name: str = "array",
) -> NDArray[np.float64]:
    """Chuyển đầu vào thành bản sao NumPy float64, không sửa mảng gốc."""
    arr = np.array(x, dtype=np.float64, copy=True)
    if arr.size == 0:
        raise ValueError(f"'{name}' không được rỗng.")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(
            f"'{name}' phải có số chiều ndim={ndim}, nhận được ndim={arr.ndim}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' chứa giá trị NaN hoặc Inf.")
    return arr


def as_numeric_array(
    x: ArrayLike,
    *,
    ndim: int | None = None,
    name: str = "array",
) -> NDArray[Any]:
    """Chuyển đầu vào thành bản sao float64 hoặc complex128 (dùng cho ma trận Hermitian)."""
    raw = np.asarray(x)
    dtype = np.complex128 if np.iscomplexobj(raw) else np.float64
    arr = np.array(raw, dtype=dtype, copy=True)
    if arr.size == 0:
        raise ValueError(f"'{name}' không được rỗng.")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(
            f"'{name}' phải có số chiều ndim={ndim}, nhận được ndim={arr.ndim}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' chứa giá trị NaN hoặc Inf.")
    return arr


def validate_square_matrix(
    A: ArrayLike,
    *,
    allow_complex: bool = False,
    name: str = "A",
) -> NDArray[Any]:
    """Kiểm tra ma trận đầu vào phải 2D và vuông (n x n)."""
    mat = (
        as_numeric_array(A, ndim=2, name=name)
        if allow_complex
        else as_float_array(A, ndim=2, name=name)
    )
    rows, cols = mat.shape
    if rows != cols:
        raise ValueError(
            f"'{name}' phải là ma trận vuông, nhận được kích thước {mat.shape}."
        )
    return mat


def validate_vector(x: ArrayLike, *, name: str = "x") -> NDArray[np.float64]:
    """Kiểm tra đầu vào là vector 1D (shape (n,)) không rỗng."""
    return as_float_array(x, ndim=1, name=name)


def relative_error(
    approx: ArrayLike,
    exact: ArrayLike,
    *,
    eps: float = 1e-12,
) -> float:
    """Tính sai số tương đối ||approx - exact||_2 / max(||exact||_2, eps)."""
    a = np.asarray(approx, dtype=np.float64)
    b = np.asarray(exact, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Sai kích thước khi so sánh: {a.shape} vs {b.shape}.")
    diff_norm = float(np.sqrt(np.sum((a - b) ** 2)))
    exact_norm = float(np.sqrt(np.sum(b ** 2)))
    return diff_norm / max(exact_norm, eps)
