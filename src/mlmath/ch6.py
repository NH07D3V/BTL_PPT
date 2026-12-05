"""Chương 6: Các đặc trưng mẫu và Các phương pháp ước lượng (CI, OLS, MLE, MAP).

Tái sử dụng giải hệ / nghịch đảo / nhân ma trận (Ch1) và hỗ trợ liên kết Ch3, Ch4, Ch5.
Không dùng `np.var`, `np.cov`, `np.polyfit`, `np.linalg.*`, `scipy.stats.*.fit`, `sklearn`, hay `@`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaincinv, ndtri, stdtrit

from mlmath.ch1 import det_triangular, inverse_gj, mat_mul, mat_transpose, solve_linear_gj
from mlmath.utils import as_float_array, validate_vector

_VALID_ALTERNATIVES = {"two-sided", "less", "greater"}


def _validate_int_param(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"'{name}' phải là số nguyên, nhận được: {val!r}.")
    return int(val)


def _validate_finite_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"'{name}' phải là số thực hữu hạn, nhận được: {val!r}.")
    v = float(val)
    if not math.isfinite(v):
        raise ValueError(f"'{name}' phải hữu hạn, nhận được: {val!r}.")
    return v


def _validate_confidence_and_alt(confidence: float, alternative: str) -> float:
    """Kiểm tra mức tin cậy gamma in (0, 1) và loại KTC ('two-sided', 'less', 'greater')."""
    conf = _validate_finite_float(confidence, "confidence")
    if not (0.0 < conf < 1.0):
        raise ValueError(f"Mức tin cậy phải nằm trong (0, 1), nhận được: {confidence}.")
    if alternative not in _VALID_ALTERNATIVES:
        raise ValueError(
            f"alternative phải thuộc {_VALID_ALTERNATIVES}, nhận được: {alternative!r}."
        )
    return 1.0 - conf


def _chi2_quantile(df: float, q: float) -> float:
    """Phân vị mức q của phân phối Chi-bình phương df bậc tự do."""
    return float(2.0 * gammaincinv(0.5 * float(df), float(q)))


# --- Đặc trưng mẫu ---

def sample_mean(x: ArrayLike) -> float:
    """Trung bình mẫu X_bar = (1/n) sum_{i=1}^n x_i.

    Args:
        x: Vector mẫu 1D kích thước n >= 1.

    Returns:
        Giá trị trung bình mẫu dạng float.

    Raises:
        ValueError: Nếu x rỗng hoặc không phải mảng 1D hữu hạn.

    Complexity:
        Time: O(n), Space: O(n).
    """
    vx = validate_vector(x, name="x")
    if vx.size == 0:
        raise ValueError("Vector mẫu x không được rỗng.")
    return float(np.sum(vx) / float(vx.shape[0]))


def sample_variance(x: ArrayLike, *, unbiased: bool = False) -> float:
    """Phương sai mẫu S^2 (chia n khi unbiased=False) hoặc S'^2 hiệu chỉnh (chia n-1).

    Công thức:
        S^2 = (1 / n) sum (x_i - X_bar)^2
        S'^2 = (1 / (n - 1)) sum (x_i - X_bar)^2

    Args:
        x: Vector mẫu 1D kích thước n.
        unbiased: False để chia n (MLE), True để chia n - 1 (ước lượng không chệch).

    Returns:
        Phương sai mẫu dạng float.

    Raises:
        ValueError: Nếu x rỗng hoặc unbiased=True khi n < 2.

    Complexity:
        Time: O(n), Space: O(n).
    """
    vx = validate_vector(x, name="x")
    n = vx.shape[0]
    if n == 0:
        raise ValueError("Vector mẫu x không được rỗng.")
    if unbiased and n < 2:
        raise ValueError("Cần ít nhất 2 phần tử để tính phương sai hiệu chỉnh (n - 1 >= 1).")
    mu = float(np.sum(vx) / float(n))
    diff = vx - mu
    denom = float(n - 1 if unbiased else n)
    return float(np.sum(diff * diff) / denom)


def grouped_sample_stats(midpoints: ArrayLike, counts: ArrayLike) -> dict[str, float]:
    """Tính trung bình, phương sai S^2, S'^2 và độ lệch chuẩn từ bảng tần số / bảng khoảng.

    Công thức:
        X_bar = (1/n) sum n_j x_j*,   S^2 = (1/n) sum n_j (x_j* - X_bar)^2,   S'^2 = n/(n-1) S^2.

    Args:
        midpoints: Mảng giá trị đại diện x_j* của các lớp, shape (k,).
        counts: Mảng tần số n_j >= 0 tương ứng, shape (k,), tổng n > 1.

    Returns:
        Dict gồm `n`, `mean`, `var`, `var_unbiased`, `std`, `std_unbiased`.

    Raises:
        ValueError: Nếu kích thước không khớp, có tần số âm hoặc tổng n <= 1.

    Complexity:
        Time: O(k), Space: O(k).
    """
    m = validate_vector(midpoints, name="midpoints")
    c = validate_vector(counts, name="counts")
    if m.shape != c.shape:
        raise ValueError(f"midpoints {m.shape} và counts {c.shape} phải cùng độ dài.")
    if np.any(c < 0.0):
        raise ValueError("Tần số counts không được chứa giá trị âm.")
    n = float(np.sum(c))
    if n <= 1.0:
        raise ValueError(f"Tổng tần số n phải > 1 để tính đủ S^2 và S'^2, nhận được n={n}.")

    mean = float(np.sum(m * c) / n)
    diff = m - mean
    ss = float(np.sum(c * diff * diff))
    var_biased = ss / n
    var_unbiased = ss / (n - 1.0)
    return {
        "n": n,
        "mean": mean,
        "var": var_biased,
        "var_unbiased": var_unbiased,
        "std": math.sqrt(var_biased),
        "std_unbiased": math.sqrt(var_unbiased),
    }


def sample_vector_mean_cov(
    X: ArrayLike,
    *,
    unbiased: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Tính vector trung bình mẫu (d,) và ma trận hiệp phương sai mẫu (d x d).

    Công thức:
        mu_hat = (1/n) sum X_i,   Cov = (1/denom) (X - mu_hat)^T (X - mu_hat).

    Args:
        X: Ma trận dữ liệu shape (n, d) với mỗi hàng là một quan sát.
        unbiased: True chia (n - 1), False chia n (ước lượng MLE).

    Returns:
        Tuple `(mean, cov)` với shape `(d,)` và `(d, d)`.

    Raises:
        ValueError: Nếu X rỗng hoặc unbiased=True khi n < 2.

    Complexity:
        Time: O(n * d^2), Space: O(n * d + d^2).
    """
    mat = as_float_array(X, ndim=2, name="X")
    n, _ = mat.shape
    if n == 0:
        raise ValueError("Ma trận X phải có ít nhất 1 hàng.")
    if unbiased and n < 2:
        raise ValueError("Cần ít nhất 2 quan sát để tính hiệp phương sai hiệu chỉnh (n - 1 >= 1).")
    mu = np.sum(mat, axis=0) / float(n)
    centered = mat - mu
    denom = float(n - 1 if unbiased else n)
    cov = mat_mul(mat_transpose(centered), centered) / denom
    return np.asarray(mu, dtype=np.float64), np.asarray(cov, dtype=np.float64)


# --- Khoảng tin cậy (Confidence Intervals) ---

def ci_mean_known_var(
    x: ArrayLike,
    sigma: float,
    confidence: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình khi đã biết sigma^2 (dùng phân vị chuẩn N(0, 1)).

    Args:
        x: Vector mẫu 1D độ dài n >= 1.
        sigma: Độ lệch chuẩn tổng thể đã biết (> 0).
        confidence: Mức tin cậy gamma trong (0, 1).
        alternative: `'two-sided'`, `'less'` ((-inf, U)), hoặc `'greater'` ((L, +inf)).

    Returns:
        Tuple `(lower, upper)`.

    Raises:
        ValueError: Nếu sigma <= 0, confidence không hợp lệ, hoặc alternative sai.

    Complexity:
        Time: O(n), Space: O(n).
    """
    sig = _validate_finite_float(sigma, "sigma")
    if sig <= 0.0:
        raise ValueError(f"Độ lệch chuẩn sigma phải > 0, nhận được: {sigma}.")
    alpha = _validate_confidence_and_alt(confidence, alternative)
    vx = validate_vector(x, name="x")
    n = vx.shape[0]
    x_bar = sample_mean(vx)
    se = sig / math.sqrt(float(n))

    if alternative == "two-sided":
        z = float(ndtri(1.0 - 0.5 * alpha))
        return (x_bar - z * se, x_bar + z * se)
    z = float(ndtri(1.0 - alpha))
    if alternative == "less":
        return (-math.inf, x_bar + z * se)
    return (x_bar - z * se, math.inf)


def ci_mean_unknown_var(
    x: ArrayLike,
    confidence: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình khi chưa biết sigma^2 (dùng phân vị Student-t df=n-1).

    Args:
        x: Vector mẫu 1D độ dài n >= 2.
        confidence: Mức tin cậy gamma trong (0, 1).
        alternative: `'two-sided'`, `'less'` ((-inf, U)), hoặc `'greater'` ((L, +inf)).

    Returns:
        Tuple `(lower, upper)`.

    Raises:
        ValueError: Nếu n < 2 hoặc tham số confidence/alternative không hợp lệ.

    Complexity:
        Time: O(n), Space: O(n).
    """
    alpha = _validate_confidence_and_alt(confidence, alternative)
    vx = validate_vector(x, name="x")
    n = vx.shape[0]
    if n < 2:
        raise ValueError("Cần ít nhất 2 quan sát để tính khoảng tin cậy Student-t.")
    x_bar = sample_mean(vx)
    s = math.sqrt(sample_variance(vx, unbiased=True))
    se = s / math.sqrt(float(n))
    df = float(n - 1)

    if alternative == "two-sided":
        t_val = float(stdtrit(df, 1.0 - 0.5 * alpha))
        return (x_bar - t_val * se, x_bar + t_val * se)
    t_val = float(stdtrit(df, 1.0 - alpha))
    if alternative == "less":
        return (-math.inf, x_bar + t_val * se)
    return (x_bar - t_val * se, math.inf)


def ci_proportion(
    successes: int,
    n: int,
    confidence: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy xấp xỉ chuẩn cho tỷ lệ mẫu p_hat = successes / n.

    Args:
        successes: Số lần thành công m (0 <= m <= n).
        n: Cỡ mẫu n > 0.
        confidence: Mức tin cậy gamma trong (0, 1).
        alternative: `'two-sided'`, `'less'` ([0, U]), hoặc `'greater'` ([L, 1]).

    Returns:
        Tuple `(lower, upper)` chặn trong đoạn `[0.0, 1.0]`.

    Raises:
        ValueError: Nếu n <= 0, successes ngoài [0, n], hoặc tham số không hợp lệ.

    Complexity:
        Time: O(1), Space: O(1).
    """
    alpha = _validate_confidence_and_alt(confidence, alternative)
    m_int = _validate_int_param(successes, "successes")
    n_int = _validate_int_param(n, "n")
    if n_int <= 0 or m_int < 0 or m_int > n_int:
        raise ValueError(f"Phải có n > 0 và 0 <= successes <= n, nhận được m={successes}, n={n}.")
    p_hat = float(m_int) / float(n_int)
    se = math.sqrt(p_hat * (1.0 - p_hat) / float(n_int))

    if alternative == "two-sided":
        z = float(ndtri(1.0 - 0.5 * alpha))
        return (max(0.0, p_hat - z * se), min(1.0, p_hat + z * se))
    z = float(ndtri(1.0 - alpha))
    if alternative == "less":
        return (0.0, min(1.0, p_hat + z * se))
    return (max(0.0, p_hat - z * se), 1.0)


def ci_variance(
    x: ArrayLike,
    confidence: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy cho phương sai tổng thể sigma^2 dùng phân vị Chi-bình phương df=n-1.

    Pivot: (n - 1) S'^2 / sigma^2 ~ chi^2_{n - 1}.

    Args:
        x: Vector mẫu 1D độ dài n >= 2.
        confidence: Mức tin cậy gamma trong (0, 1).
        alternative: `'two-sided'`, `'less'` ([0, U]), hoặc `'greater'` ([L, +inf)).

    Returns:
        Tuple `(lower, upper)` cho sigma^2.

    Raises:
        ValueError: Nếu n < 2, phương sai mẫu bằng 0 (không xác định khoảng dương), hoặc tham số sai.

    Complexity:
        Time: O(n), Space: O(n).
    """
    alpha = _validate_confidence_and_alt(confidence, alternative)
    vx = validate_vector(x, name="x")
    n = vx.shape[0]
    if n < 2:
        raise ValueError("Cần ít nhất 2 quan sát để tính khoảng tin cậy phương sai.")
    s2_unbiased = sample_variance(vx, unbiased=True)
    if s2_unbiased <= 0.0:
        raise ValueError("Phương sai mẫu bằng 0, không xác định được khoảng tin cậy dương cho sigma^2.")
    ss = float(n - 1) * s2_unbiased
    df = float(n - 1)

    if alternative == "two-sided":
        q_hi = _chi2_quantile(df, 1.0 - 0.5 * alpha)
        q_lo = _chi2_quantile(df, 0.5 * alpha)
        return (ss / q_hi, ss / q_lo)
    if alternative == "less":
        q_lo = _chi2_quantile(df, alpha)
        return (0.0, ss / q_lo)
    q_hi = _chi2_quantile(df, 1.0 - alpha)
    return (ss / q_hi, math.inf)


# --- OLS, MLE, MAP ---

def ols_simple(x: ArrayLike, y: ArrayLike) -> tuple[float, float]:
    """Hồi quy tuyến tính đơn y = a + b*x bằng công thức đóng, trả về (a, b).

    Công thức:
        b = sum (x_i - x_bar)(y_i - y_bar) / sum (x_i - x_bar)^2,   a = y_bar - b x_bar.

    Args:
        x: Biến đầu vào 1D, shape (n,).
        y: Biến mục tiêu 1D, shape (n,).

    Returns:
        Tuple `(a, b)` với `a` là hệ số chặn và `b` là hệ số góc.

    Raises:
        ValueError: Nếu x, y khác độ dài, n < 2, hoặc mọi phần tử x bằng nhau.

    Complexity:
        Time: O(n), Space: O(n).
    """
    vx = validate_vector(x, name="x")
    vy = validate_vector(y, name="y")
    if vx.shape != vy.shape:
        raise ValueError(f"x {vx.shape} và y {vy.shape} phải cùng kích thước.")
    if vx.shape[0] < 2:
        raise ValueError("Cần ít nhất 2 điểm dữ liệu để khớp đường thẳng OLS.")
    x_bar = sample_mean(vx)
    y_bar = sample_mean(vy)
    dx = vx - x_bar
    dy = vy - y_bar
    denom = float(np.sum(dx * dx))
    if denom <= 1e-14:
        raise ValueError("Tất cả giá trị x trùng nhau, không xác định được hệ số góc b.")
    b = float(np.sum(dx * dy) / denom)
    a = y_bar - b * x_bar
    return (a, b)


def ols_multivariate(
    X: ArrayLike,
    y: ArrayLike,
    *,
    add_intercept: bool = True,
) -> NDArray[np.float64]:
    """OLS tổng quát bằng phương trình chuẩn (X^T X) w = X^T y (tái sử dụng `mlmath.ch1`).

    Args:
        X: Ma trận đặc trưng 2D shape (n, d).
        y: Vector mục tiêu 1D shape (n,).
        add_intercept: True để ghép thêm cột 1 ở đầu làm hệ số tự do w_0.

    Returns:
        Vector tham số w dạng 1D shape `(d + 1,)` nếu add_intercept=True, ngược lại `(d,)`.

    Raises:
        ValueError: Nếu số hàng không khớp hoặc ma trận X^T X suy biến.

    Complexity:
        Time: O(n * d^2 + d^3), Space: O(n * d + d^2).
    """
    mat_x = as_float_array(X, ndim=2, name="X")
    vy = validate_vector(y, name="y")
    n, _ = mat_x.shape
    if n != vy.shape[0]:
        raise ValueError(f"Số hàng X ({n}) không khớp độ dài y ({vy.shape[0]}).")

    design = (
        np.column_stack([np.ones((n, 1), dtype=np.float64), mat_x])
        if add_intercept
        else mat_x
    )
    xt = mat_transpose(design)
    xtx = mat_mul(xt, design)
    xty = mat_mul(xt, vy.reshape(n, 1)).ravel()
    res = solve_linear_gj(xtx, xty)
    if res["status"] != "unique" or res["solution"] is None:
        raise ValueError("Ma trận X^T X suy biến hoặc thiếu hạng, không xác định nghiệm OLS duy nhất.")
    return np.asarray(res["solution"], dtype=np.float64)


def ols_polynomial(
    x: ArrayLike,
    y: ArrayLike,
    degree: int,
) -> NDArray[np.float64]:
    """Hồi quy đa thức bậc `degree`: y ≈ c_0 + c_1 x + ... + c_d x^d.

    Args:
        x: Biến đầu vào 1D, shape (n,).
        y: Biến mục tiêu 1D, shape (n,).
        degree: Bậc đa thức nguyên >= 0 (cần n >= degree + 1).

    Returns:
        Hệ số shape `(degree + 1,)` theo thứ tự bậc tăng dần `[c_0, c_1, ..., c_d]`.

    Raises:
        ValueError: Nếu degree < 0, x và y khác độ dài, hoặc n < degree + 1.

    Complexity:
        Time: O(n * degree^2 + degree^3), Space: O(n * degree).
    """
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or degree < 0:
        raise ValueError(f"Bậc đa thức degree phải nguyên >= 0, nhận được: {degree!r}.")
    vx = validate_vector(x, name="x")
    vy = validate_vector(y, name="y")
    if vx.shape != vy.shape:
        raise ValueError(f"x {vx.shape} và y {vy.shape} phải cùng kích thước.")
    n = vx.shape[0]
    deg = int(degree)
    if n < deg + 1:
        raise ValueError(f"Cần ít nhất degree + 1 = {deg + 1} điểm, chỉ có {n}.")

    cols = [vx ** k for k in range(deg + 1)]
    vandermonde = np.column_stack(cols)
    return ols_multivariate(vandermonde, vy, add_intercept=False)


def mle_normal_1d(x: ArrayLike) -> tuple[float, float]:
    """MLE cho N(mu, sigma^2): trả về (mu_hat = X_bar, sigma2_hat = S^2 chia n).

    Args:
        x: Vector mẫu 1D độ dài n >= 1.

    Returns:
        Tuple `(mu_hat, sigma2_hat)`.

    Complexity:
        Time: O(n), Space: O(n).
    """
    vx = validate_vector(x, name="x")
    return (sample_mean(vx), sample_variance(vx, unbiased=False))


def mle_multivariate_normal(X: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """MLE cho N(mu, Lambda): trả về (mu_hat, cov_hat chia n).

    Args:
        X: Ma trận dữ liệu shape `(n, d)`.

    Returns:
        Tuple `(mu_hat, cov_hat)` với `cov_hat` chia `n`.

    Complexity:
        Time: O(n * d^2), Space: O(n * d + d^2).
    """
    return sample_vector_mean_cov(X, unbiased=False)


def mle_categorical(counts: ArrayLike) -> NDArray[np.float64]:
    """MLE cho phân phối Categorical: lambda_i = count_i / sum(counts).

    Args:
        counts: Vector tần số xuất hiện các hạng mục (>= 0, tổng > 0).

    Returns:
        Vector xác suất MLE tổng bằng 1.

    Raises:
        ValueError: Nếu có tần số âm hoặc tổng bằng 0.

    Complexity:
        Time: O(k), Space: O(k).
    """
    c = validate_vector(counts, name="counts")
    if np.any(c < 0.0):
        raise ValueError("counts không được chứa số âm.")
    total = float(np.sum(c))
    if total <= 0.0:
        raise ValueError("Tổng số đếm của phân phối Categorical phải > 0.")
    return np.asarray(c / total, dtype=np.float64)


def mle_binomial(successes: int, n_trials: int) -> float:
    """MLE cho phân phối nhị thức B(n, p): p_hat = successes / n_trials.

    Args:
        successes: Số lần thành công (0 <= successes <= n_trials).
        n_trials: Tổng số phép thử (> 0).

    Returns:
        Ước lượng p_hat trong [0, 1].

    Complexity:
        Time: O(1), Space: O(1).
    """
    m_int = _validate_int_param(successes, "successes")
    n_int = _validate_int_param(n_trials, "n_trials")
    if n_int <= 0 or m_int < 0 or m_int > n_int:
        raise ValueError("Phải có n_trials > 0 và 0 <= successes <= n_trials.")
    return float(m_int) / float(n_int)


def mle_poisson(x: ArrayLike) -> float:
    """MLE cho phân phối Poisson(lambda): lambda_hat = mean(x).

    Args:
        x: Vector mẫu đếm (>= 0).

    Returns:
        Ước lượng lambda_hat >= 0.

    Raises:
        ValueError: Nếu có phần tử âm.

    Complexity:
        Time: O(n), Space: O(n).
    """
    vx = validate_vector(x, name="x")
    if np.any(vx < 0.0):
        raise ValueError("Mẫu Poisson không được chứa giá trị âm.")
    return sample_mean(vx)


def mle_exponential(x: ArrayLike) -> float:
    """MLE cho phân phối mũ Exp(lambda): lambda_hat = 1 / mean(x).

    Args:
        x: Vector mẫu dương (> 0).

    Returns:
        Ước lượng rate lambda_hat > 0.

    Raises:
        ValueError: Nếu có phần tử <= 0.

    Complexity:
        Time: O(n), Space: O(n).
    """
    vx = validate_vector(x, name="x")
    if np.any(vx <= 0.0):
        raise ValueError("Mẫu phân phối mũ Exp(lambda) phải dương hoàn toàn (> 0).")
    return 1.0 / sample_mean(vx)


def map_beta_bernoulli(
    successes: int,
    n: int,
    alpha: float,
    beta: float,
) -> float:
    """MAP cho mô hình Beta-Bernoulli: theta_hat = (m + alpha - 1) / (n + alpha + beta - 2).

    Khi alpha = beta = 1 (tiên nghiệm đều Uniform[0, 1]), MAP trùng với MLE m/n.

    Args:
        successes: Số lần thành công m (0 <= m <= n).
        n: Tổng số phép thử (n >= 0).
        alpha: Tham số tiên nghiệm Beta (> 0).
        beta: Tham số tiên nghiệm Beta (> 0).

    Returns:
        Mode hậu nghiệm theta_MAP trong [0, 1].

    Raises:
        ValueError: Nếu tham số ngoài miền hợp lệ hoặc mẫu số (n + alpha + beta - 2) <= 0.

    Complexity:
        Time: O(1), Space: O(1).
    """
    m_int = _validate_int_param(successes, "successes")
    n_int = _validate_int_param(n, "n")
    a_val = _validate_finite_float(alpha, "alpha")
    b_val = _validate_finite_float(beta, "beta")
    if n_int < 0 or m_int < 0 or m_int > n_int:
        raise ValueError(f"Cần n >= 0 và 0 <= successes <= n, nhận được m={successes}, n={n}.")
    if a_val <= 0.0 or b_val <= 0.0:
        raise ValueError(f"Tham số tiên nghiệm Beta alpha, beta phải > 0, nhận được ({alpha}, {beta}).")
    denom = float(n_int) + a_val + b_val - 2.0
    if denom <= 0.0:
        raise ValueError("Mode MAP không xác định khi n + alpha + beta - 2 <= 0.")
    raw = (float(m_int) + a_val - 1.0) / denom
    return float(min(1.0, max(0.0, raw)))


class GaussianGenerativeClassifier:
    """Bộ phân loại sinh Gaussian: ước lượng pi_k, mu_k, Lambda_k bằng MLE rồi dự đoán theo Bayes."""

    def __init__(self, reg_param: float = 1e-6) -> None:
        reg_val = _validate_finite_float(reg_param, "reg_param")
        if reg_val < 0.0:
            raise ValueError(f"reg_param phải >= 0, nhận được: {reg_param}.")
        self.reg_param = reg_val
        self.classes_: NDArray[Any] | None = None
        self.priors_: list[float] = []
        self.means_: list[NDArray[np.float64]] = []
        self.covs_: list[NDArray[np.float64]] = []
        self.inv_covs_: list[NDArray[np.float64]] = []
        self.log_dets_: list[float] = []

    def fit(self, X: ArrayLike, y: ArrayLike) -> GaussianGenerativeClassifier:
        """Ước lượng tiên nghiệm pi_k và (mu_k, Sigma_k) theo MLE cho từng lớp."""
        mat_x = as_float_array(X, ndim=2, name="X")
        vy = np.asarray(y)
        if vy.ndim != 1 or vy.shape[0] != mat_x.shape[0]:
            raise ValueError(f"y phải là mảng 1D cùng số mẫu với X ({mat_x.shape[0]}).")

        n_samples, n_features = mat_x.shape
        classes = np.unique(vy)
        if classes.size < 2:
            raise ValueError("Cần ít nhất 2 lớp để huấn luyện GaussianGenerativeClassifier.")

        self.classes_ = classes
        self.priors_ = []
        self.means_ = []
        self.covs_ = []
        self.inv_covs_ = []
        self.log_dets_ = []

        eye_d = np.eye(n_features, dtype=np.float64)
        for cls in classes:
            mask = vy == cls
            X_k = mat_x[mask]
            n_k = X_k.shape[0]
            mu_k, cov_k = mle_multivariate_normal(X_k)
            cov_reg = cov_k + self.reg_param * eye_d
            det_val = det_triangular(cov_reg)
            if det_val <= 0.0:
                raise ValueError(f"Ma trận hiệp phương sai của lớp {cls!r} không xác định dương.")
            inv_k = inverse_gj(cov_reg)

            self.priors_.append(float(n_k) / float(n_samples))
            self.means_.append(mu_k)
            self.covs_.append(cov_reg)
            self.inv_covs_.append(inv_k)
            self.log_dets_.append(math.log(det_val))

        return self

    def _log_joint(self, X_arr: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.classes_ is None:
            raise ValueError("Mô hình chưa được fit.")
        n_samples, n_features = X_arr.shape
        if n_features != self.means_[0].shape[0]:
            raise ValueError(f"Số đặc trưng {n_features} != lúc fit {self.means_[0].shape[0]}.")

        n_classes = len(self.classes_)
        log_scores = np.zeros((n_samples, n_classes), dtype=np.float64)
        const_term = float(n_features) * math.log(2.0 * math.pi)
        for k in range(n_classes):
            diff = X_arr - self.means_[k]
            diff_inv = mat_mul(diff, self.inv_covs_[k])
            mahal_sq = np.sum(diff * diff_inv, axis=1)
            log_scores[:, k] = (
                math.log(self.priors_[k]) - 0.5 * (const_term + self.log_dets_[k] + mahal_sq)
            )
        return log_scores

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Tính xác suất hậu nghiệm P(y = k | x) qua chuẩn hóa log-sum-exp."""
        X_arr = as_float_array(X, ndim=2, name="X")
        log_scores = self._log_joint(X_arr)
        max_log = np.max(log_scores, axis=1, keepdims=True)
        exp_scores = np.exp(log_scores - max_log)
        row_sums = np.sum(exp_scores, axis=1, keepdims=True)
        return np.asarray(exp_scores / row_sums, dtype=np.float64)

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        """Dự đoán nhãn có xác suất hậu nghiệm lớn nhất."""
        proba = self.predict_proba(X)
        assert self.classes_ is not None
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]
