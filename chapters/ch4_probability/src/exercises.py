"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 4."""

from __future__ import annotations

import numpy as np

from mlmath.ch4 import (
    CategoricalNaiveBayes,
    bayes_posterior,
    binomial_pmf,
    discrete_summary,
    joint_discrete_analysis,
)


def lecture_sample_1_factories_bayes() -> np.ndarray:
    """Đề mẫu 1: Chọn sản phẩm ngẫu nhiên từ 3 phân xưởng, tìm xác suất hậu nghiệm phế phẩm."""
    raise NotImplementedError("TODO (Ch4): Điền tỷ lệ sản lượng & phế phẩm rồi gọi bayes_posterior.")


def lecture_sample_2_mcq_bernoulli() -> int:
    """Đề mẫu 2: Bài trắc nghiệm nhiều câu chọn ngẫu nhiên — tìm số câu đúng khả dĩ nhất."""
    raise NotImplementedError("TODO (Ch4): Dùng binomial_pmf tìm argmax k.")


def lecture_sample_3_investment_risk() -> dict[str, float]:
    """Đề mẫu 3: Bảng phân phối lãi suất dự án -> kỳ vọng, độ lệch chuẩn, xác suất lỗ."""
    raise NotImplementedError("TODO (Ch4): Dùng discrete_summary so sánh hai dự án.")


def lecture_sample_4_portfolio_joint() -> dict:
    """Đề mẫu 4: Cổ phiếu & trái phiếu (X, Y) -> tỷ lệ đầu tư kỳ vọng max & rủi ro min."""
    raise NotImplementedError("TODO (Ch4): Dùng joint_discrete_analysis.")


def self_posed_basic_monte_carlo() -> None:
    """Bài tự đặt 4.1 (Cơ bản): Bài Bayes / phân phối kèm mô phỏng Monte Carlo đối chiếu."""
    raise NotImplementedError("TODO (Ch4): Bài tự đặt cơ bản.")


def self_posed_ml_naive_bayes() -> None:
    """Bài tự đặt 4.2 (Ứng dụng ML): Phân loại dữ liệu rời rạc bằng CategoricalNaiveBayes."""
    raise NotImplementedError("TODO (Ch4): Cài thử nghiệm và đối chiếu sklearn.naive_bayes.CategoricalNB.")
