"""Chương 4: Tổ hợp và Xác suất (tự học + lập trình mô phỏng & Bayes).

Quy định: Tự cài đặt hàm đếm an toàn số học, PMF/PDF/CDF, sinh mẫu biến đổi ngược,
và tái sử dụng `mlmath.ch2.cholesky_decomp` cho phân phối chuẩn nhiều chiều.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


# --- Tổ hợp & Bayes ---

def permutations_count(n: int) -> int:
    """Tính hoán vị P_n = n! an toàn (hoặc log-gamma khi cần)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt permutations_count.")


def arrangements_count(n: int, k: int) -> int:
    """Tính chỉnh hợp A(n, k) = n! / (n - k)! tránh tràn số bằng nhân rút gọn."""
    raise NotImplementedError("TODO (Ch4): Cài đặt arrangements_count.")


def combinations_count(n: int, k: int) -> int:
    """Tính tổ hợp C(n, k) an toàn về số học (công thức nhân đối xứng hoặc quy hoạch động Pascal)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt combinations_count.")


def total_probability(priors: ArrayLike, likelihoods: ArrayLike) -> float:
    """Công thức xác suất đầy đủ P(B) = sum_i P(A_i) P(B | A_i)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt total_probability.")


def bayes_posterior(priors: ArrayLike, likelihoods: ArrayLike) -> NDArray[np.float64]:
    """Công thức Bayes P(A_i | B) = P(A_i) P(B | A_i) / sum_j P(A_j) P(B | A_j)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt bayes_posterior.")


# --- Các phân phối xác suất tự cài ---

def binomial_pmf(k: int, n: int, p: float) -> float:
    """Hàm khối lượng xác suất phân phối nhị thức B(n, p)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt binomial_pmf.")


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Hàm phân phối tích lũy phân phối nhị thức B(n, p)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt binomial_cdf.")


def hypergeometric_pmf(k: int, N: int, K: int, n: int) -> float:
    """Hàm khối lượng xác suất phân phối siêu bội H(N, K, n)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt hypergeometric_pmf.")


def poisson_pmf(k: int, lam: float) -> float:
    """Hàm khối lượng xác suất Poisson(lambda), tính ổn định (log-space hoặc truy hồi)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt poisson_pmf.")


def poisson_cdf(k: int, lam: float) -> float:
    """Hàm phân phối tích lũy Poisson(lambda)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt poisson_cdf.")


def uniform_pdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> NDArray[np.float64]:
    """Hàm mật độ phân phối đều U(a, b)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt uniform_pdf.")


def uniform_cdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> NDArray[np.float64]:
    """Hàm phân phối tích lũy phân phối đều U(a, b)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt uniform_cdf.")


def sample_uniform(
    a: float,
    b: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Sinh mẫu U(a, b) bằng biến đổi ngược từ U(0, 1)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt sample_uniform.")


def exponential_pdf(x: ArrayLike, lam: float) -> NDArray[np.float64]:
    """Hàm mật độ phân phối mũ Exp(lambda) (lam > 0 là tham số rate)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt exponential_pdf.")


def exponential_cdf(x: ArrayLike, lam: float) -> NDArray[np.float64]:
    """Hàm phân phối tích lũy Exp(lambda)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt exponential_cdf.")


def sample_exponential(
    lam: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Sinh mẫu Exp(lambda) bằng biến đổi ngược X = -ln(1 - U) / lambda."""
    raise NotImplementedError("TODO (Ch4): Cài đặt sample_exponential.")


def normal_pdf(
    x: ArrayLike,
    mu: float = 0.0,
    sigma: float = 1.0,
) -> NDArray[np.float64]:
    """Hàm mật độ phân phối chuẩn N(mu, sigma^2)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt normal_pdf.")


def normal_cdf(
    x: ArrayLike,
    mu: float = 0.0,
    sigma: float = 1.0,
) -> NDArray[np.float64]:
    """Hàm phân phối tích lũy N(mu, sigma^2) dùng math.erf (không dùng scipy.stats)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt normal_cdf.")


# --- Đặc trưng bảng phân phối, bất đẳng thức & vector ngẫu nhiên ---

def discrete_summary(values: ArrayLike, probs: ArrayLike) -> dict[str, float]:
    """Từ bảng phân phối rời rạc tính EX, DX (phương sai), ModX, MedX."""
    raise NotImplementedError("TODO (Ch4): Cài đặt discrete_summary.")


def joint_discrete_analysis(
    values_x: ArrayLike,
    values_y: ArrayLike,
    joint_probs: ArrayLike,
) -> dict[str, Any]:
    """Phân tích vector ngẫu nhiên rời rạc 2D (X, Y).

    Trả về phân phối biên, EX, EY, VarX, VarY, Cov(X, Y), Corr(X, Y),
    kỳ vọng có điều kiện E[Y | X = x], và tỷ lệ tối ưu s* giảm thiểu Var(sX + (1-s)Y).
    """
    raise NotImplementedError("TODO (Ch4): Cài đặt joint_discrete_analysis.")


def markov_bound(mean_nonneg: float, a: float) -> float:
    """Cận trên bất đẳng thức Markov P(X >= a) <= E[X] / a (với X >= 0, a > 0)."""
    raise NotImplementedError("TODO (Ch4): Cài đặt markov_bound.")


def chebyshev_bound(var: float, eps: float) -> float:
    """Cận trên bất đẳng thức Chebyshev P(|X - mu| >= eps) <= Var(X) / eps^2."""
    raise NotImplementedError("TODO (Ch4): Cài đặt chebyshev_bound.")


def sample_multivariate_normal(
    mean: ArrayLike,
    cov: ArrayLike,
    size: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Sinh mẫu N(mu, Lambda) dùng X = mu + Z @ L^T với L từ `mlmath.ch2.cholesky_decomp`."""
    raise NotImplementedError("TODO (Ch4): Cài đặt sample_multivariate_normal.")


class CategoricalNaiveBayes:
    """Bộ phân loại Naive Bayes rời rạc có làm trơn Laplace (bài ứng dụng ML Chương 4)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, X: ArrayLike, y: ArrayLike) -> CategoricalNaiveBayes:
        raise NotImplementedError("TODO (Ch4): Cài đặt CategoricalNaiveBayes.fit.")

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        raise NotImplementedError("TODO (Ch4): Cài đặt CategoricalNaiveBayes.predict_proba.")

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        raise NotImplementedError("TODO (Ch4): Cài đặt CategoricalNaiveBayes.predict.")
