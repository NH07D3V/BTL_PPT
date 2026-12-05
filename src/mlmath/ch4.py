"""Chương 4: Tổ hợp và Xác suất (tự học + lập trình mô phỏng & Bayes).

Quy định: Tự cài đặt hàm đếm an toàn số học, PMF/PDF/CDF, sinh mẫu biến đổi ngược,
không dùng `scipy.stats.*.pmf/pdf/cdf/rvs`; tái sử dụng `mlmath.ch2.cholesky_decomp`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mlmath.ch1 import mat_mul, mat_transpose
from mlmath.ch2 import cholesky_decomp
from mlmath.utils import as_float_array, validate_vector


def _validate_nonneg_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or val < 0:
        raise ValueError(f"'{name}' phải là số nguyên >= 0, nhận được: {val!r}.")
    return int(val)


def _validate_probs(probs: ArrayLike, name: str = "probs", tol: float = 1e-9) -> NDArray[np.float64]:
    p = as_float_array(probs, name=name)
    if np.any(p < -tol):
        raise ValueError(f"'{name}' không được chứa xác suất âm.")
    p = np.clip(p, 0.0, None)
    if not np.isclose(float(np.sum(p)), 1.0, atol=1e-7):
        raise ValueError(f"Tổng '{name}' phải bằng 1, nhận được {float(np.sum(p))}.")
    return p


# --- Tổ hợp & Bayes ---

def permutations_count(n: int) -> int:
    """Tính hoán vị P_n = n! bằng số nguyên lớn Python chính xác."""
    n_int = _validate_nonneg_int(n, "n")
    res = 1
    for i in range(2, n_int + 1):
        res *= i
    return res


def arrangements_count(n: int, k: int) -> int:
    """Tính chỉnh hợp A(n, k) = n! / (n - k)! bằng nhân rút gọn tránh tràn số."""
    n_int = _validate_nonneg_int(n, "n")
    k_int = _validate_nonneg_int(k, "k")
    if k_int > n_int:
        raise ValueError(f"k ({k_int}) không được vượt quá n ({n_int}).")
    res = 1
    for i in range(n_int - k_int + 1, n_int + 1):
        res *= i
    return res


def combinations_count(n: int, k: int) -> int:
    """Tính tổ hợp C(n, k) an toàn về số học bằng công thức nhân rút gọn đối xứng."""
    n_int = _validate_nonneg_int(n, "n")
    k_int = _validate_nonneg_int(k, "k")
    if k_int > n_int:
        raise ValueError(f"k ({k_int}) không được vượt quá n ({n_int}).")
    k_eff = min(k_int, n_int - k_int)
    res = 1
    for i in range(1, k_eff + 1):
        res = (res * (n_int - i + 1)) // i
    return res


def total_probability(priors: ArrayLike, likelihoods: ArrayLike) -> float:
    """Công thức xác suất đầy đủ P(B) = sum_i P(A_i) P(B | A_i)."""
    p = _validate_probs(validate_vector(priors, name="priors"), name="priors")
    lik = validate_vector(likelihoods, name="likelihoods")
    if p.shape != lik.shape:
        raise ValueError(f"priors và likelihoods phải cùng chiều: {p.shape} vs {lik.shape}.")
    if np.any((lik < 0.0) | (lik > 1.0)):
        raise ValueError("Mọi likelihood P(B | A_i) phải nằm trong [0, 1].")
    return float(np.sum(p * lik))


def bayes_posterior(priors: ArrayLike, likelihoods: ArrayLike) -> NDArray[np.float64]:
    """Công thức Bayes P(A_i | B) = P(A_i) P(B | A_i) / sum_j P(A_j) P(B | A_j)."""
    p = _validate_probs(validate_vector(priors, name="priors"), name="priors")
    lik = validate_vector(likelihoods, name="likelihoods")
    evidence = total_probability(p, lik)
    if evidence <= 0.0:
        raise ValueError("Xác suất P(B) bằng 0, không xác định được hậu nghiệm.")
    return (p * lik) / evidence


# --- Các phân phối xác suất tự cài ---

def _validate_finite_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"'{name}' phải là số thực hữu hạn, nhận được: {val!r}.")
    v = float(val)
    if not math.isfinite(v):
        raise ValueError(f"'{name}' phải hữu hạn, nhận được: {val!r}.")
    return v


def binomial_pmf(k: int, n: int, p: float) -> float:
    """Hàm khối lượng xác suất phân phối nhị thức B(n, p) tính ổn định theo log-gamma."""
    n_int = _validate_nonneg_int(n, "n")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k phải là số nguyên, nhận được {k!r}.")
    k_int = int(k)
    p_val = _validate_finite_float(p, "p")
    if p_val < 0.0 or p_val > 1.0:
        raise ValueError(f"Xác suất p phải thuộc [0, 1], nhận được {p_val}.")
    if k_int < 0 or k_int > n_int:
        return 0.0
    if p_val == 0.0:
        return 1.0 if k_int == 0 else 0.0
    if p_val == 1.0:
        return 1.0 if k_int == n_int else 0.0

    log_prob = (
        math.lgamma(n_int + 1)
        - math.lgamma(k_int + 1)
        - math.lgamma(n_int - k_int + 1)
        + k_int * math.log(p_val)
        + (n_int - k_int) * math.log1p(-p_val)
    )
    return float(math.exp(log_prob))


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Hàm phân phối tích lũy phân phối nhị thức B(n, p)."""
    n_int = _validate_nonneg_int(n, "n")
    p_val = _validate_finite_float(p, "p")
    if p_val < 0.0 or p_val > 1.0:
        raise ValueError(f"Xác suất p phải thuộc [0, 1], nhận được {p_val}.")
    k_val = _validate_finite_float(k, "k")
    k_int = math.floor(k_val)
    if k_int < 0:
        return 0.0
    if k_int >= n_int:
        return 1.0
    return float(min(1.0, sum(binomial_pmf(i, n_int, p_val) for i in range(k_int + 1))))


def hypergeometric_pmf(k: int, N: int, K: int, n: int) -> float:
    """Hàm khối lượng xác suất phân phối siêu bội H(N, K, n)."""
    N_int = _validate_nonneg_int(N, "N")
    K_int = _validate_nonneg_int(K, "K")
    n_int = _validate_nonneg_int(n, "n")
    if K_int > N_int or n_int > N_int:
        raise ValueError("K và n không được lớn hơn N.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k phải là số nguyên, nhận được {k!r}.")
    k_int = int(k)
    lo = max(0, n_int - (N_int - K_int))
    hi = min(n_int, K_int)
    if k_int < lo or k_int > hi:
        return 0.0
    num = combinations_count(K_int, k_int) * combinations_count(N_int - K_int, n_int - k_int)
    den = combinations_count(N_int, n_int)
    return float(num / den)


def poisson_pmf(k: int, lam: float) -> float:
    """Hàm khối lượng xác suất Poisson(lambda) trong log-space tránh tràn số."""
    lam_val = _validate_finite_float(lam, "lam")
    if lam_val < 0.0:
        raise ValueError(f"Tham số lambda phải >= 0, nhận được {lam_val}.")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k phải là số nguyên, nhận được {k!r}.")
    k_int = int(k)
    if k_int < 0:
        return 0.0
    if lam_val == 0.0:
        return 1.0 if k_int == 0 else 0.0
    return float(math.exp(k_int * math.log(lam_val) - lam_val - math.lgamma(k_int + 1)))


def poisson_cdf(k: int, lam: float) -> float:
    """Hàm phân phối tích lũy Poisson(lambda)."""
    lam_val = _validate_finite_float(lam, "lam")
    if lam_val < 0.0:
        raise ValueError(f"Tham số lambda phải >= 0, nhận được {lam_val}.")
    k_val = _validate_finite_float(k, "k")
    k_int = math.floor(k_val)
    if k_int < 0:
        return 0.0
    return float(min(1.0, sum(poisson_pmf(i, lam_val) for i in range(k_int + 1))))


def _validate_uniform_bounds(a: float, b: float) -> tuple[float, float]:
    a_val = _validate_finite_float(a, "a")
    b_val = _validate_finite_float(b, "b")
    if b_val <= a_val:
        raise ValueError(f"Phải có b > a, nhận được a={a_val}, b={b_val}.")
    return a_val, b_val


def uniform_pdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> NDArray[np.float64]:
    """Hàm mật độ phân phối đều U(a, b)."""
    a_val, b_val = _validate_uniform_bounds(a, b)
    arr = as_float_array(x, name="x")
    density = 1.0 / (b_val - a_val)
    return np.where((arr >= a_val) & (arr <= b_val), density, 0.0).astype(np.float64)


def uniform_cdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> NDArray[np.float64]:
    """Hàm phân phối tích lũy phân phối đều U(a, b)."""
    a_val, b_val = _validate_uniform_bounds(a, b)
    arr = as_float_array(x, name="x")
    return np.clip((arr - a_val) / (b_val - a_val), 0.0, 1.0).astype(np.float64)


def sample_uniform(
    a: float,
    b: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Sinh mẫu U(a, b) bằng biến đổi ngược X = a + (b - a) * U với U ~ U(0, 1)."""
    a_val, b_val = _validate_uniform_bounds(a, b)
    n_int = _validate_nonneg_int(size, "size")
    if n_int < 1:
        raise ValueError("size phải >= 1.")
    gen = rng if rng is not None else np.random.default_rng()
    u = gen.random(size=n_int)
    return (a_val + (b_val - a_val) * u).astype(np.float64)


def exponential_pdf(x: ArrayLike, lam: float) -> NDArray[np.float64]:
    """Hàm mật độ phân phối mũ Exp(lambda) (lam > 0 là tham số rate)."""
    lam_val = _validate_finite_float(lam, "lam")
    if lam_val <= 0.0:
        raise ValueError(f"Tham số rate lam phải > 0, nhận được {lam_val}.")
    arr = as_float_array(x, name="x")
    return np.where(arr >= 0.0, lam_val * np.exp(-lam_val * np.maximum(arr, 0.0)), 0.0).astype(np.float64)


def exponential_cdf(x: ArrayLike, lam: float) -> NDArray[np.float64]:
    """Hàm phân phối tích lũy Exp(lambda)."""
    lam_val = _validate_finite_float(lam, "lam")
    if lam_val <= 0.0:
        raise ValueError(f"Tham số rate lam phải > 0, nhận được {lam_val}.")
    arr = as_float_array(x, name="x")
    return np.where(arr >= 0.0, 1.0 - np.exp(-lam_val * np.maximum(arr, 0.0)), 0.0).astype(np.float64)


def sample_exponential(
    lam: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Sinh mẫu Exp(lambda) bằng biến đổi ngược X = -ln(1 - U) / lambda."""
    lam_val = _validate_finite_float(lam, "lam")
    if lam_val <= 0.0:
        raise ValueError(f"Tham số rate lam phải > 0, nhận được {lam_val}.")
    n_int = _validate_nonneg_int(size, "size")
    if n_int < 1:
        raise ValueError("size phải >= 1.")
    gen = rng if rng is not None else np.random.default_rng()
    u = gen.random(size=n_int)
    u = np.clip(u, 0.0, 1.0 - 1e-16)
    return (-np.log1p(-u) / lam_val).astype(np.float64)


def normal_pdf(
    x: ArrayLike,
    mu: float = 0.0,
    sigma: float = 1.0,
) -> NDArray[np.float64]:
    """Hàm mật độ phân phối chuẩn N(mu, sigma^2)."""
    mu_val = _validate_finite_float(mu, "mu")
    sig = _validate_finite_float(sigma, "sigma")
    if sig <= 0.0:
        raise ValueError(f"Độ lệch chuẩn sigma phải > 0, nhận được {sig}.")
    arr = as_float_array(x, name="x")
    z = (arr - mu_val) / sig
    coeff = 1.0 / (sig * math.sqrt(2.0 * math.pi))
    return (coeff * np.exp(-0.5 * z * z)).astype(np.float64)


def normal_cdf(
    x: ArrayLike,
    mu: float = 0.0,
    sigma: float = 1.0,
) -> NDArray[np.float64]:
    """Hàm phân phối tích lũy N(mu, sigma^2) dùng math.erf (không dùng scipy.stats)."""
    mu_val = _validate_finite_float(mu, "mu")
    sig = _validate_finite_float(sigma, "sigma")
    if sig <= 0.0:
        raise ValueError(f"Độ lệch chuẩn sigma phải > 0, nhận được {sig}.")
    arr = as_float_array(x, name="x")
    z = (arr - mu_val) / (sig * math.sqrt(2.0))
    erf_vec = np.vectorize(math.erf, otypes=[np.float64])
    return (0.5 * (1.0 + erf_vec(z))).astype(np.float64)


# --- Đặc trưng bảng phân phối, bất đẳng thức & vector ngẫu nhiên ---

def discrete_summary(values: ArrayLike, probs: ArrayLike) -> dict[str, float]:
    """Từ bảng phân phối rời rạc tính EX, DX (phương sai), ModX, MedX."""
    vals = validate_vector(values, name="values")
    p = _validate_probs(validate_vector(probs, name="probs"), name="probs")
    if vals.shape != p.shape:
        raise ValueError("values và probs phải cùng độ dài.")

    order = np.argsort(vals)
    vals_s = vals[order]
    p_s = p[order]

    ex = float(np.sum(vals_s * p_s))
    dx = float(np.sum(((vals_s - ex) ** 2) * p_s))
    mode_val = float(vals_s[int(np.argmax(p_s))])

    pos_mask = p_s > 0.0
    vals_pos = vals_s[pos_mask]
    p_pos = p_s[pos_mask]
    cdf = np.cumsum(p_pos)
    idx = int(np.searchsorted(cdf, 0.5 - 1e-12))
    if abs(float(cdf[idx]) - 0.5) < 1e-12 and idx + 1 < len(vals_pos):
        med_val = 0.5 * float(vals_pos[idx] + vals_pos[idx + 1])
    else:
        med_val = float(vals_pos[idx])

    return {
        "mean": ex,
        "var": dx,
        "std": math.sqrt(max(dx, 0.0)),
        "mode": mode_val,
        "median": med_val,
    }


def joint_discrete_analysis(
    values_x: ArrayLike,
    values_y: ArrayLike,
    joint_probs: ArrayLike,
) -> dict[str, Any]:
    """Phân tích vector ngẫu nhiên rời rạc 2D (X, Y)."""
    vx = validate_vector(values_x, name="values_x")
    vy = validate_vector(values_y, name="values_y")
    P = _validate_probs(as_float_array(joint_probs, ndim=2, name="joint_probs"), name="joint_probs")
    if P.shape != (vx.shape[0], vy.shape[0]):
        raise ValueError(
            f"joint_probs shape {P.shape} phải bằng ({vx.shape[0]}, {vy.shape[0]})."
        )

    p_x = np.sum(P, axis=1)
    p_y = np.sum(P, axis=0)
    sum_x = discrete_summary(vx, p_x)
    sum_y = discrete_summary(vy, p_y)
    ex, ey = sum_x["mean"], sum_y["mean"]
    var_x, var_y = sum_x["var"], sum_y["var"]

    dx_grid = (vx - ex).reshape(-1, 1)
    dy_grid = (vy - ey).reshape(1, -1)
    cov_xy = float(np.sum(P * (dx_grid * dy_grid)))
    denom = math.sqrt(max(var_x, 0.0) * max(var_y, 0.0))
    corr_xy = cov_xy / denom if denom > 1e-15 else 0.0

    cond_exp_y_given_x: dict[float, float] = {}
    for i, x_val in enumerate(vx):
        if p_x[i] > 1e-15:
            cond_exp_y_given_x[float(x_val)] = float(np.sum((P[i, :] / p_x[i]) * vy))

    # Var(sX + (1-s)Y) = s^2 VarX + (1-s)^2 VarY + 2s(1-s) CovXY
    opt_denom = var_x + var_y - 2.0 * cov_xy
    if opt_denom <= 1e-15:
        s_star = 0.5
    else:
        s_unbounded = (var_y - cov_xy) / opt_denom
        s_star = float(np.clip(s_unbounded, 0.0, 1.0))

    return {
        "p_x": p_x,
        "p_y": p_y,
        "EX": ex,
        "EY": ey,
        "VarX": var_x,
        "VarY": var_y,
        "CovXY": cov_xy,
        "CorrXY": corr_xy,
        "E_Y_given_X": cond_exp_y_given_x,
        "optimal_s": s_star,
    }


def markov_bound(mean_nonneg: float, a: float) -> float:
    """Cận trên bất đẳng thức Markov P(X >= a) <= E[X] / a (với X >= 0, a > 0)."""
    ex = _validate_finite_float(mean_nonneg, "mean_nonneg")
    a_val = _validate_finite_float(a, "a")
    if ex < 0.0 or a_val <= 0.0:
        raise ValueError("Markov yêu cầu E[X] >= 0 và a > 0.")
    return min(1.0, ex / a_val)


def chebyshev_bound(var: float, eps: float) -> float:
    """Cận trên bất đẳng thức Chebyshev P(|X - mu| >= eps) <= Var(X) / eps^2."""
    v = _validate_finite_float(var, "var")
    e = _validate_finite_float(eps, "eps")
    if v < 0.0 or e <= 0.0:
        raise ValueError("Chebyshev yêu cầu Var(X) >= 0 và eps > 0.")
    return min(1.0, v / (e * e))


def sample_multivariate_normal(
    mean: ArrayLike,
    cov: ArrayLike,
    size: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Sinh mẫu N(mu, Lambda) dùng X = mu + Z @ L^T với L từ `mlmath.ch2.cholesky_decomp`."""
    mu = validate_vector(mean, name="mean")
    L = np.asarray(cholesky_decomp(cov), dtype=np.float64)
    if L.shape[0] != mu.shape[0]:
        raise ValueError(f"Chiều của mean {mu.shape} không khớp cov {L.shape}.")
    n_int = _validate_nonneg_int(size, "size")
    if n_int < 1:
        raise ValueError("size phải >= 1.")

    gen = rng if rng is not None else np.random.default_rng()
    # Sinh chuẩn chuẩn hóa bằng phương pháp Box-Muller từ U(0, 1)
    d = mu.shape[0]
    total_vals = n_int * d
    pairs = (total_vals + 1) // 2
    u1 = np.clip(gen.random(pairs), 1e-16, 1.0)
    u2 = gen.random(pairs)
    r = np.sqrt(-2.0 * np.log(u1))
    theta = 2.0 * math.pi * u2
    z_all = np.concatenate([r * np.cos(theta), r * np.sin(theta)])[:total_vals]
    Z = z_all.reshape(n_int, d)
    return mat_mul(Z, mat_transpose(L)) + mu


class CategoricalNaiveBayes:
    """Bộ phân loại Naive Bayes rời rạc có làm trơn Laplace (bài ứng dụng ML Chương 4)."""

    def __init__(self, alpha: float = 1.0) -> None:
        alpha_val = _validate_finite_float(alpha, "alpha")
        if alpha_val <= 0.0:
            raise ValueError("Tham số làm trơn Laplace alpha phải > 0.")
        self.alpha = alpha_val
        self.classes_: NDArray[Any] | None = None
        self.class_log_prior_: NDArray[np.float64] | None = None
        self.feature_log_prob_: list[NDArray[np.float64]] = []
        self.n_categories_: list[int] = []

    def fit(self, X: ArrayLike, y: ArrayLike) -> CategoricalNaiveBayes:
        """Ước lượng log xác suất tiên nghiệm và log likelihood có làm trơn Laplace."""
        X_arr = np.asarray(X, dtype=np.int64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải 2D và số hàng bằng độ dài y.")
        if np.any(X_arr < 0):
            raise ValueError("Dữ liệu categorical phải được mã hóa thành số nguyên >= 0.")

        classes, counts = np.unique(y_arr, return_counts=True)
        self.classes_ = classes
        n_samples, n_features = X_arr.shape
        self.class_log_prior_ = np.log(counts.astype(np.float64) / float(n_samples))

        self.n_categories_ = [int(np.max(X_arr[:, j])) + 1 for j in range(n_features)]
        self.feature_log_prob_ = []
        for j in range(n_features):
            k_j = self.n_categories_[j]
            log_probs_j = np.zeros((len(classes), k_j), dtype=np.float64)
            for c_idx, c_val in enumerate(classes):
                mask = y_arr == c_val
                col_c = X_arr[mask, j]
                cat_counts = np.bincount(col_c, minlength=k_j).astype(np.float64)
                smoothed = (cat_counts + self.alpha) / (float(np.sum(cat_counts)) + self.alpha * k_j)
                log_probs_j[c_idx, :] = np.log(smoothed)
            self.feature_log_prob_.append(log_probs_j)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Tính xác suất hậu nghiệm P(y = c | x) ổn định bằng log-sum-exp."""
        if self.classes_ is None or self.class_log_prior_ is None:
            raise ValueError("Mô hình chưa được huấn luyện (gọi fit trước).")
        X_arr = np.asarray(X, dtype=np.int64)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_log_prob_):
            raise ValueError("Kích thước đặc trưng của X không khớp tập huấn luyện.")

        n_samples = X_arr.shape[0]
        n_classes = len(self.classes_)
        joint_log = np.tile(self.class_log_prior_, (n_samples, 1))
        for j, log_prob_j in enumerate(self.feature_log_prob_):
            vals = np.clip(X_arr[:, j], 0, self.n_categories_[j] - 1)
            joint_log += log_prob_j[:, vals].T

        max_log = np.max(joint_log, axis=1, keepdims=True)
        exp_shifted = np.exp(joint_log - max_log)
        return exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        """Dự đoán nhãn có xác suất hậu nghiệm lớn nhất."""
        if self.classes_ is None:
            raise ValueError("Mô hình chưa được huấn luyện (gọi fit trước).")
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
