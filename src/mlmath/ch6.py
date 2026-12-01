"""Chương 6: Các đặc trưng mẫu và Các phương pháp ước lượng (CI, OLS, MLE, MAP).

Tái sử dụng nghịch đảo/giải hệ (Ch1), gradient/Hessian (Ch3), phân phối/Bayes (Ch4), tối ưu (Ch5).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


# --- Đặc trưng mẫu ---

def sample_mean(x: ArrayLike) -> float:
    """Trung bình mẫu X_bar = (1/n) sum x_i."""
    raise NotImplementedError("TODO (Ch6): Cài đặt sample_mean.")


def sample_variance(x: ArrayLike, *, unbiased: bool = False) -> float:
    """Phương sai mẫu S^2 (chia n khi unbiased=False) hoặc S'^2 hiệu chỉnh (chia n-1)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt sample_variance.")


def grouped_sample_stats(midpoints: ArrayLike, counts: ArrayLike) -> dict[str, float]:
    """Tính trung bình, phương sai S^2, S'^2 và độ lệch chuẩn từ bảng tần số / bảng khoảng."""
    raise NotImplementedError("TODO (Ch6): Cài đặt grouped_sample_stats.")


def sample_vector_mean_cov(
    X: ArrayLike,
    *,
    unbiased: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Tính vector trung bình mẫu (d,) và ma trận hiệp phương sai mẫu (d x d)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt sample_vector_mean_cov.")


# --- Khoảng tin cậy (Confidence Intervals) ---

def ci_mean_known_var(
    x: ArrayLike,
    sigma: float,
    confidence: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình khi đã biết sigma^2 (dùng phân vị chuẩn N(0, 1))."""
    raise NotImplementedError("TODO (Ch6): Cài đặt ci_mean_known_var.")


def ci_mean_unknown_var(
    x: ArrayLike,
    confidence: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình khi chưa biết sigma^2 (dùng phân vị Student-t)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt ci_mean_unknown_var.")


def ci_proportion(
    successes: int,
    n: int,
    confidence: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy xấp xỉ chuẩn cho tỷ lệ mẫu."""
    raise NotImplementedError("TODO (Ch6): Cài đặt ci_proportion.")


def ci_variance(
    x: ArrayLike,
    confidence: float = 0.95,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy cho phương sai tổng thể sigma^2 (dùng phân vị Chi-bình phương)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt ci_variance.")


# --- OLS, MLE, MAP ---

def ols_simple(x: ArrayLike, y: ArrayLike) -> tuple[float, float]:
    """Hồi quy tuyến tính đơn y = a + b*x bằng công thức đóng, trả về (a, b)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt ols_simple.")


def ols_multivariate(
    X: ArrayLike,
    y: ArrayLike,
    *,
    add_intercept: bool = True,
) -> NDArray[np.float64]:
    """OLS tổng quát bằng phương trình chuẩn (X^T X) w = X^T y (dùng hàm Ch1)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt ols_multivariate.")


def ols_polynomial(
    x: ArrayLike,
    y: ArrayLike,
    degree: int,
) -> NDArray[np.float64]:
    """Hồi quy đa thức bậc `degree`: y ≈ c_0 + c_1 x + ... + c_d x^d.

    Returns:
        Hệ số shape (degree + 1,) theo thứ tự bậc tăng dần [c_0, c_1, ..., c_d]
        (khi đối chiếu `np.polyfit(x, y, degree)` cần đảo ngược `[::-1]`).
    """
    raise NotImplementedError("TODO (Ch6): Cài đặt ols_polynomial.")


def mle_normal_1d(x: ArrayLike) -> tuple[float, float]:
    """MLE cho N(mu, sigma^2): trả về (mu_hat = X_bar, sigma2_hat = S^2 chia n)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt mle_normal_1d.")


def mle_multivariate_normal(X: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """MLE cho N(mu, Lambda): trả về (mu_hat, cov_hat chia n)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt mle_multivariate_normal.")


def mle_categorical(counts: ArrayLike) -> NDArray[np.float64]:
    """MLE cho phân phối Categorical: lambda_i = count_i / sum(counts)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt mle_categorical.")


def mle_binomial(successes: int, n_trials: int) -> float:
    """MLE cho phân phối nhị thức B(n, p): p_hat = successes / n_trials."""
    raise NotImplementedError("TODO (Ch6): Cài đặt mle_binomial.")


def mle_poisson(x: ArrayLike) -> float:
    """MLE cho phân phối Poisson(lambda): lambda_hat = mean(x)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt mle_poisson.")


def mle_exponential(x: ArrayLike) -> float:
    """MLE cho phân phối mũ Exp(lambda): lambda_hat = 1 / mean(x)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt mle_exponential.")


def map_beta_bernoulli(
    successes: int,
    n: int,
    alpha: float,
    beta: float,
) -> float:
    """MAP cho mô hình Beta-Bernoulli: theta_hat = (m + alpha - 1) / (n + alpha + beta - 2)."""
    raise NotImplementedError("TODO (Ch6): Cài đặt map_beta_bernoulli.")


class GaussianGenerativeClassifier:
    """Bộ phân loại sinh Gaussian: ước lượng mu_k, Lambda_k bằng MLE rồi dự đoán theo quy tắc Bayes."""

    def fit(self, X: ArrayLike, y: ArrayLike) -> GaussianGenerativeClassifier:
        raise NotImplementedError("TODO (Ch6): Cài đặt GaussianGenerativeClassifier.fit.")

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        raise NotImplementedError("TODO (Ch6): Cài đặt GaussianGenerativeClassifier.predict_proba.")

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        raise NotImplementedError("TODO (Ch6): Cài đặt GaussianGenerativeClassifier.predict.")
