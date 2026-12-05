"""Chương 3: Giải tích ma trận (Gradient, Jacobian, Hessian, đạo hàm ma trận, Taylor).

Quy định: Cấm dùng autograd (`torch.autograd`, `jax.grad`, `sympy.diff`) trong thân hàm cài đặt.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mlmath.ch1 import det_triangular, inverse_gj, mat_add, mat_mul, mat_transpose
from mlmath.ch2 import inner_product
from mlmath.utils import as_float_array, validate_square_matrix, validate_vector

ScalarFunc = Callable[[NDArray[np.float64]], float]
VectorFunc = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def _validate_delta(delta: float) -> float:
    """Kiểm tra bước sai phân delta phải là số thực dương hữu hạn."""
    if isinstance(delta, bool) or not isinstance(delta, (int, float, np.number)):
        raise ValueError(f"Tham số delta không hợp lệ: {delta!r}.")
    d = float(delta)
    if not np.isfinite(d) or d <= 0.0:
        raise ValueError(f"Tham số delta phải > 0 và hữu hạn, nhận được: {d}.")
    return d


def numerical_gradient_forward(
    f: ScalarFunc,
    x: ArrayLike,
    delta: float = 1e-5,
) -> NDArray[np.float64]:
    """Tính gradient bằng sai phân tiến (f(x + delta*e_i) - f(x)) / delta.

    Sai số cắt cụt là O(delta) nếu các đạo hàm riêng bậc hai liên tục
    trong lân cận x. Thuật toán gọi f n + 1 lần và sao chép O(n^2) phần tử.

    Args:
        f: Hàm nhận mảng shape (n,) và trả về một số thực.
        x: Điểm lấy gradient, shape (n,).
        delta: Bước sai phân dương hữu hạn.

    Returns:
        Gradient xấp xỉ dạng mảng float64, shape (n,).

    Raises:
        ValueError: Nếu x không phải vector hợp lệ hoặc delta không hợp lệ.
    """
    d = _validate_delta(delta)
    vx = validate_vector(x, name="x")
    n = vx.shape[0]
    fx = float(f(vx.copy()))
    grad = np.zeros(n, dtype=np.float64)
    for i in range(n):
        x_plus = vx.copy()
        x_plus[i] += d
        grad[i] = (float(f(x_plus)) - fx) / d
    return grad


def numerical_gradient(
    f: ScalarFunc,
    x: ArrayLike,
    delta: float = 1e-5,
) -> NDArray[np.float64]:
    """Tính gradient bằng sai phân trung tâm (f(x + delta*e_i) - f(x - delta*e_i)) / (2*delta).

    Sai số cắt cụt là O(delta^2) nếu các đạo hàm riêng bậc ba liên tục
    trong lân cận x. Thuật toán gọi f 2*n lần và sao chép O(n^2) phần tử.

    Args:
        f: Hàm nhận mảng shape (n,) và trả về một số thực.
        x: Điểm lấy gradient, shape (n,).
        delta: Bước sai phân dương hữu hạn.

    Returns:
        Gradient xấp xỉ dạng mảng float64, shape (n,).

    Raises:
        ValueError: Nếu x không phải vector hợp lệ hoặc delta không hợp lệ.
    """
    d = _validate_delta(delta)
    vx = validate_vector(x, name="x")
    n = vx.shape[0]
    grad = np.zeros(n, dtype=np.float64)
    for i in range(n):
        x_plus = vx.copy()
        x_minus = vx.copy()
        x_plus[i] += d
        x_minus[i] -= d
        grad[i] = (float(f(x_plus)) - float(f(x_minus))) / (2.0 * d)
    return grad


def numerical_jacobian(
    f: VectorFunc,
    x: ArrayLike,
    delta: float = 1e-5,
) -> NDArray[np.float64]:
    """Tính ma trận Jacobian J (m x n) của hàm vector f: R^n -> R^m bằng sai phân trung tâm."""
    d = _validate_delta(delta)
    vx = validate_vector(x, name="x")
    n = vx.shape[0]
    f0 = validate_vector(np.asarray(f(vx.copy()), dtype=np.float64).ravel(), name="f(x)")
    m = f0.shape[0]
    jac = np.zeros((m, n), dtype=np.float64)
    for j in range(n):
        x_plus = vx.copy()
        x_minus = vx.copy()
        x_plus[j] += d
        x_minus[j] -= d
        f_plus = np.asarray(f(x_plus), dtype=np.float64).ravel()
        f_minus = np.asarray(f(x_minus), dtype=np.float64).ravel()
        jac[:, j] = (f_plus - f_minus) / (2.0 * d)
    return jac


def numerical_hessian(
    f: ScalarFunc,
    x: ArrayLike,
    delta: float = 1e-4,
) -> NDArray[np.float64]:
    """Tính ma trận Hessian H (n x n) của f: R^n -> R bằng sai phân trung tâm bậc hai."""
    d = _validate_delta(delta)
    vx = validate_vector(x, name="x")
    n = vx.shape[0]
    fx = float(f(vx.copy()))
    H = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        x_plus = vx.copy()
        x_minus = vx.copy()
        x_plus[i] += d
        x_minus[i] -= d
        H[i, i] = (float(f(x_plus)) - 2.0 * fx + float(f(x_minus))) / (d * d)

        for j in range(i + 1, n):
            x_pp = vx.copy()
            x_pm = vx.copy()
            x_mp = vx.copy()
            x_mm = vx.copy()
            x_pp[i] += d
            x_pp[j] += d
            x_pm[i] += d
            x_pm[j] -= d
            x_mp[i] -= d
            x_mp[j] += d
            x_mm[i] -= d
            x_mm[j] -= d
            hij = (
                float(f(x_pp)) - float(f(x_pm)) - float(f(x_mp)) + float(f(x_mm))
            ) / (4.0 * d * d)
            H[i, j] = hij
            H[j, i] = hij
    return H


# --- Bảng đạo hàm giải tích tối thiểu 8 hàm thường gặp ---

def grad_linear(a: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(x) = a^T x theo x: trả về a."""
    va = validate_vector(a, name="a")
    vx = validate_vector(x, name="x")
    if va.shape != vx.shape:
        raise ValueError(f"a và x phải cùng chiều: {va.shape} vs {vx.shape}.")
    return va


def jacobian_linear_map(A: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Jacobian của f(x) = A x theo x: trả về A."""
    mat_a = as_float_array(A, ndim=2, name="A")
    vx = validate_vector(x, name="x")
    if mat_a.shape[1] != vx.shape[0]:
        raise ValueError(f"Số cột A ({mat_a.shape[1]}) != chiều x ({vx.shape[0]}).")
    return mat_a


def grad_quadratic(A: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(x) = x^T A x theo x: trả về (A + A^T) x."""
    mat_a = validate_square_matrix(A, name="A")
    vx = validate_vector(x, name="x")
    if mat_a.shape[0] != vx.shape[0]:
        raise ValueError(f"Kích thước A {mat_a.shape} không khớp x {vx.shape}.")
    sym = mat_add(mat_a, mat_transpose(mat_a))
    return mat_mul(sym, vx.reshape(vx.shape[0], 1)).ravel()


def grad_least_squares(
    A: ArrayLike,
    b: ArrayLike,
    x: ArrayLike,
) -> NDArray[np.float64]:
    """Đạo hàm của f(x) = ||A x - b||_2^2 theo x: trả về 2 A^T (A x - b)."""
    mat_a = as_float_array(A, ndim=2, name="A")
    vb = validate_vector(b, name="b")
    vx = validate_vector(x, name="x")
    if mat_a.shape[0] != vb.shape[0] or mat_a.shape[1] != vx.shape[0]:
        raise ValueError("Kích thước A, b, x không tương thích trong ||Ax - b||^2.")
    residual = mat_mul(mat_a, vx.reshape(vx.shape[0], 1)) - vb.reshape(vb.shape[0], 1)
    return 2.0 * mat_mul(mat_transpose(mat_a), residual).ravel()


def grad_trace_AX(A: ArrayLike, X: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = tr(A X) theo ma trận X: trả về A^T."""
    mat_a = as_float_array(A, ndim=2, name="A")
    mat_x = as_float_array(X, ndim=2, name="X")
    if mat_a.shape[0] != mat_x.shape[1] or mat_a.shape[1] != mat_x.shape[0]:
        raise ValueError(
            f"A shape {mat_a.shape} và X shape {mat_x.shape} phải tương thích để tr(AX) xác định."
        )
    return np.asarray(mat_transpose(mat_a), dtype=np.float64)


def grad_trace_XTAX(A: ArrayLike, X: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = tr(X^T A X) theo X: trả về (A + A^T) X."""
    mat_a = validate_square_matrix(A, name="A")
    mat_x = as_float_array(X, ndim=2, name="X")
    if mat_a.shape[0] != mat_x.shape[0]:
        raise ValueError(f"Số hàng A ({mat_a.shape[0]}) != số hàng X ({mat_x.shape[0]}).")
    sym = mat_add(mat_a, mat_transpose(mat_a))
    return mat_mul(sym, mat_x)


def grad_bilinear_matrix(
    a: ArrayLike,
    b: ArrayLike,
    X: ArrayLike,
) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = a^T X b theo ma trận X: trả về a b^T."""
    va = validate_vector(a, name="a")
    vb = validate_vector(b, name="b")
    mat_x = as_float_array(X, ndim=2, name="X")
    if mat_x.shape != (va.shape[0], vb.shape[0]):
        raise ValueError(
            f"X shape {mat_x.shape} phải bằng ({va.shape[0]}, {vb.shape[0]})."
        )
    return mat_mul(va.reshape(va.shape[0], 1), vb.reshape(1, vb.shape[0]))


def grad_frobenius_sq(X: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = ||X||_F^2 = tr(X^T X) theo X: trả về 2 X."""
    mat_x = as_float_array(X, ndim=2, name="X")
    return 2.0 * mat_x


def grad_det(X: ArrayLike) -> NDArray[np.float64]:
    """Đạo hàm của f(X) = det(X) theo X (khi khả nghịch): det(X) * (X^{-1})^T."""
    mat_x = validate_square_matrix(X, name="X")
    det_x = det_triangular(mat_x)
    inv_x = inverse_gj(mat_x)
    return det_x * np.asarray(mat_transpose(inv_x), dtype=np.float64)


DERIVATIVE_TABLE_NAMES: tuple[str, ...] = (
    "linear: a^T x",
    "linear_map: A x",
    "quadratic: x^T A x",
    "least_squares: ||Ax - b||_2^2",
    "trace_AX: tr(AX)",
    "trace_XTAX: tr(X^T A X)",
    "bilinear_matrix: a^T X b",
    "frobenius_sq: ||X||_F^2",
    "determinant: det(X)",
)


# --- Quy tắc tích, Quy tắc chuỗi, Khai triển Taylor & Đạo hàm ứng dụng ML ---

def chain_rule_jacobian(
    jacobian_g_at_fx: ArrayLike,
    jacobian_f_at_x: ArrayLike,
) -> NDArray[np.float64]:
    """Tính Jacobian hợp nabla_x g(f(x)) = J_g(f(x)) @ J_f(x) theo quy tắc chuỗi."""
    jg = as_float_array(jacobian_g_at_fx, ndim=2, name="J_g")
    jf = as_float_array(jacobian_f_at_x, ndim=2, name="J_f")
    return mat_mul(jg, jf)


def product_rule_grad(
    f_val: ArrayLike,
    g_val: ArrayLike,
    jac_f: ArrayLike,
    jac_g: ArrayLike,
) -> NDArray[np.float64]:
    """Quy tắc tích cho h(x) = f(x)^T g(x): nabla h(x) = J_f(x)^T g(x) + J_g(x)^T f(x)."""
    vf = validate_vector(f_val, name="f_val")
    vg = validate_vector(g_val, name="g_val")
    if vf.shape != vg.shape:
        raise ValueError(f"f_val và g_val phải cùng chiều: {vf.shape} vs {vg.shape}.")
    jf = as_float_array(jac_f, ndim=2, name="jac_f")
    jg = as_float_array(jac_g, ndim=2, name="jac_g")
    if jf.shape != jg.shape or jf.shape[0] != vf.shape[0]:
        raise ValueError(
            f"Kích thước jac_f {jf.shape} và jac_g {jg.shape} phải khớp chiều f/g ({vf.shape[0]})."
        )
    term1 = mat_mul(mat_transpose(jf), vg.reshape(vg.shape[0], 1)).ravel()
    term2 = mat_mul(mat_transpose(jg), vf.reshape(vf.shape[0], 1)).ravel()
    return term1 + term2


def taylor_first_order(
    f: ScalarFunc,
    grad_f: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x0: ArrayLike,
    x: ArrayLike,
) -> float:
    """Xấp xỉ Taylor bậc 1 tại x0: f(x0) + grad_f(x0)^T (x - x0)."""
    vx0 = validate_vector(x0, name="x0")
    vx = validate_vector(x, name="x")
    if vx0.shape != vx.shape:
        raise ValueError(f"x0 và x phải cùng chiều: {vx0.shape} vs {vx.shape}.")
    dx = vx - vx0
    g0 = validate_vector(grad_f(vx0.copy()), name="grad_f(x0)")
    return float(f(vx0.copy())) + inner_product(g0, dx)


def taylor_second_order(
    f: ScalarFunc,
    grad_f: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    hess_f: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x0: ArrayLike,
    x: ArrayLike,
) -> float:
    """Xấp xỉ Taylor bậc 2 tại x0: f(x0) + g^T dx + 0.5 * dx^T H dx."""
    vx0 = validate_vector(x0, name="x0")
    vx = validate_vector(x, name="x")
    if vx0.shape != vx.shape:
        raise ValueError(f"x0 và x phải cùng chiều: {vx0.shape} vs {vx.shape}.")
    dx = vx - vx0
    g0 = validate_vector(grad_f(vx0.copy()), name="grad_f(x0)")
    H0 = validate_square_matrix(hess_f(vx0.copy()), name="hess_f(x0)")
    h_dx = mat_mul(H0, dx.reshape(dx.shape[0], 1)).ravel()
    return float(f(vx0.copy())) + inner_product(g0, dx) + 0.5 * inner_product(dx, h_dx)


def _validate_nonneg_finite(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"Tham số {name} không hợp lệ: {val!r}.")
    v = float(val)
    if not np.isfinite(v) or v < 0.0:
        raise ValueError(f"Tham số {name} phải hữu hạn và >= 0, nhận được: {v}.")
    return v


def grad_ridge_loss(
    X: ArrayLike,
    y: ArrayLike,
    w: ArrayLike,
    lam: float = 0.0,
) -> NDArray[np.float64]:
    """Gradient hàm mất mát Ridge L(w) = (1/n)||Xw - y||_2^2 + lam * ||w||_2^2.

    Công thức: nabla_w L(w) = (2/n) X^T (Xw - y) + 2 * lam * w.
    """
    lam_val = _validate_nonneg_finite(lam, "lam")
    mat_x = as_float_array(X, ndim=2, name="X")
    vy = validate_vector(y, name="y")
    vw = validate_vector(w, name="w")
    n, d = mat_x.shape
    if vy.shape[0] != n or vw.shape[0] != d:
        raise ValueError("Kích thước X, y, w không tương thích.")
    pred = mat_mul(mat_x, vw.reshape(d, 1)).ravel()
    err = (pred - vy).reshape(n, 1)
    return (2.0 / float(n)) * mat_mul(mat_transpose(mat_x), err).ravel() + 2.0 * lam_val * vw


def hess_ridge_loss(X: ArrayLike, lam: float = 0.0) -> NDArray[np.float64]:
    """Hessian hàm mất mát Ridge L(w) = (1/n)||Xw - y||_2^2 + lam * ||w||_2^2.

    Công thức: H(w) = (2/n) X^T X + 2 * lam * I_d.
    """
    lam_val = _validate_nonneg_finite(lam, "lam")
    mat_x = as_float_array(X, ndim=2, name="X")
    n, d = mat_x.shape
    xtx = mat_mul(mat_transpose(mat_x), mat_x)
    return (2.0 / float(n)) * xtx + 2.0 * lam_val * np.eye(d, dtype=np.float64)


def _stable_sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Tính sigmoid(z) ổn định số học tránh overflow khi |z| lớn."""
    clipped = np.clip(z, -500.0, 500.0)
    return np.where(
        clipped >= 0.0,
        1.0 / (1.0 + np.exp(-clipped)),
        np.exp(clipped) / (1.0 + np.exp(clipped)),
    )


def grad_logistic_loss(
    X: ArrayLike,
    y: ArrayLike,
    w: ArrayLike,
    lam: float = 0.0,
) -> NDArray[np.float64]:
    """Gradient hàm mất mát Binary Cross-Entropy có L2:
    L(w) = -(1/n) sum [y_i log(p_i) + (1 - y_i) log(1 - p_i)] + (lam/2) ||w||_2^2.

    Công thức: nabla_w L(w) = (1/n) X^T (sigmoid(Xw) - y) + lam * w.
    """
    lam_val = _validate_nonneg_finite(lam, "lam")
    mat_x = as_float_array(X, ndim=2, name="X")
    vy = validate_vector(y, name="y")
    vw = validate_vector(w, name="w")
    n, d = mat_x.shape
    if vy.shape[0] != n or vw.shape[0] != d:
        raise ValueError("Kích thước X, y, w không tương thích.")
    logits = mat_mul(mat_x, vw.reshape(d, 1)).ravel()
    probs = _stable_sigmoid(logits)
    diff = (probs - vy).reshape(n, 1)
    return (1.0 / float(n)) * mat_mul(mat_transpose(mat_x), diff).ravel() + lam_val * vw
