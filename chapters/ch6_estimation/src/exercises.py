"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 6."""

from __future__ import annotations

import numpy as np

from mlmath.ch6 import (
    GaussianGenerativeClassifier,
    ci_mean_unknown_var,
    grouped_sample_stats,
    map_beta_bernoulli,
    mle_exponential,
    mle_normal_1d,
    mle_poisson,
    ols_simple,
)


def lecture_sample_1_365_households() -> dict:
    """Đề mẫu 1: Thu nhập hộ gia đình theo bảng khoảng (365 hộ) -> thống kê mẫu & KTC."""
    raise NotImplementedError("TODO (Ch6): Điền bảng khoảng 365 hộ, gọi grouped_sample_stats & KTC.")


def lecture_sample_2_ols_line() -> tuple[float, float]:
    """Đề mẫu 2: Xấp xỉ f(x) = a + bx bằng OLS từ bảng số liệu."""
    raise NotImplementedError("TODO (Ch6): Điền (x_i, y_i) và gọi ols_simple.")


def lecture_sample_3_mle_suite() -> None:
    """Đề mẫu 3: MLE cho Chuẩn, Nhị thức, Poisson, Mũ (đối chiếu tối ưu log-likelihood số)."""
    raise NotImplementedError("TODO (Ch6): Gọi các hàm mle_* và đối chiếu ch5.gradient_descent.")


def lecture_sample_4_map_beta_bernoulli() -> None:
    """Đề mẫu 4: MAP cho Bernoulli với tiên nghiệm Beta(alpha, beta)."""
    raise NotImplementedError("TODO (Ch6): Minh họa ảnh hưởng tiên nghiệm khi n nhỏ vs n lớn.")


def self_posed_basic_ci_coverage() -> None:
    """Bài tự đặt 6.1 (Cơ bản): Khoảng tin cậy & mô phỏng độ phủ >= 10,000 mẫu."""
    raise NotImplementedError("TODO (Ch6): Bài tự đặt cơ bản.")


def self_posed_ml_gaussian_classifier() -> None:
    """Bài tự đặt 6.2 (Ứng dụng ML): GaussianGenerativeClassifier (MLE theo lớp + Bayes Ch4)."""
    raise NotImplementedError("TODO (Ch6): Huấn luyện và đối chiếu với scikit-learn.")
