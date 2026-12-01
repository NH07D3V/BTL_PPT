"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 4."""

from __future__ import annotations

from typing import Any

import numpy as np

from mlmath.ch4 import (
    CategoricalNaiveBayes,
    bayes_posterior,
    binomial_pmf,
    discrete_summary,
    joint_discrete_analysis,
    total_probability,
)


def lecture_sample_1_factories_bayes() -> dict[str, Any]:
    """Đề mẫu 1: 3 phân xưởng (40%, 35%, 25% sản lượng; phế phẩm 2%, 3%, 5%)."""
    priors = np.array([0.40, 0.35, 0.25])
    likelihoods = np.array([0.02, 0.03, 0.05])
    p_def = total_probability(priors, likelihoods)
    post = bayes_posterior(priors, likelihoods)
    most_likely_factory = int(np.argmax(post)) + 1
    return {
        "p_defective": p_def,
        "posterior": post,
        "most_likely_factory": most_likely_factory,
    }


def lecture_sample_2_mcq_bernoulli() -> dict[str, Any]:
    """Đề mẫu 2: Trắc nghiệm 20 câu, mỗi câu 4 phương án (p=0.25) -> số câu đúng khả dĩ nhất."""
    n, p = 20, 0.25
    probs = [binomial_pmf(k, n, p) for k in range(n + 1)]
    best_k = int(np.argmax(probs))
    return {"best_k": best_k, "max_prob": probs[best_k], "probs": probs}


def lecture_sample_3_investment_risk() -> dict[str, Any]:
    """Đề mẫu 3: So sánh 2 dự án đầu tư cùng kỳ vọng (8%) nhưng khác rủi ro."""
    rates_a = np.array([2.0, 8.0, 14.0])
    probs_a = np.array([0.2, 0.6, 0.2])
    rates_b = np.array([-10.0, 8.0, 26.0])
    probs_b = np.array([0.25, 0.5, 0.25])

    sum_a = discrete_summary(rates_a, probs_a)
    sum_b = discrete_summary(rates_b, probs_b)
    p_loss_a = float(np.sum(probs_a[rates_a < 0.0]))
    p_loss_b = float(np.sum(probs_b[rates_b < 0.0]))
    safer = "A" if sum_a["std"] < sum_b["std"] else "B"
    return {
        "A": {**sum_a, "p_loss": p_loss_a},
        "B": {**sum_b, "p_loss": p_loss_b},
        "safer_project": safer,
    }


def lecture_sample_4_portfolio_joint() -> dict[str, Any]:
    """Đề mẫu 4: Cổ phiếu X và trái phiếu Y từ bảng đồng thời -> tỷ lệ đầu tư s* tối ưu."""
    values_x = np.array([-5.0, 10.0, 20.0])  # Cổ phiếu (%)
    values_y = np.array([4.0, 8.0])          # Trái phiếu (%)
    joint = np.array([[0.15, 0.15], [0.20, 0.25], [0.15, 0.10]])
    info = joint_discrete_analysis(values_x, values_y, joint)
    s_max_return = 1.0 if info["EX"] >= info["EY"] else 0.0
    return {**info, "s_max_return": s_max_return}


def self_posed_basic_monte_carlo() -> dict[str, Any]:
    """Bài tự đặt 4.1 (Cơ bản): Xét nghiệm y tế Bayes & kiểm chứng sai số Monte Carlo ~ 1/sqrt(N)."""
    priors = np.array([0.01, 0.99])       # 1% mắc bệnh, 99% không mắc
    likelihoods = np.array([0.95, 0.04])  # P(+ | bệnh)=0.95, P(+ | khỏe)=0.04
    exact_post = bayes_posterior(priors, likelihoods)

    rng = np.random.default_rng(42)
    errors: dict[int, float] = {}
    for N in (1_000, 10_000, 100_000, 500_000):
        disease = rng.random(N) < priors[0]
        pos = np.where(disease, rng.random(N) < likelihoods[0], rng.random(N) < likelihoods[1])
        mc_p_disease_given_pos = float(np.mean(disease[pos]))
        errors[N] = abs(mc_p_disease_given_pos - float(exact_post[0]))

    return {"exact_posterior": exact_post, "mc_errors_by_N": errors}


def self_posed_ml_naive_bayes() -> dict[str, Any]:
    """Bài tự đặt 4.2 (Ứng dụng ML): Phân loại dữ liệu rời rạc bằng CategoricalNaiveBayes."""
    rng = np.random.default_rng(42)
    X_train = rng.integers(0, 4, size=(160, 4))
    y_train = ((X_train[:, 0] + X_train[:, 1] >= 4) | (X_train[:, 2] == 3)).astype(int)
    X_test = rng.integers(0, 4, size=(40, 4))
    y_test = ((X_test[:, 0] + X_test[:, 1] >= 4) | (X_test[:, 2] == 3)).astype(int)

    clf = CategoricalNaiveBayes(alpha=1.0).fit(X_train, y_train)
    preds = clf.predict(X_test)
    proba = clf.predict_proba(X_test)
    acc = float(np.mean(preds == y_test))
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "preds": preds,
        "proba": proba,
        "accuracy": acc,
    }
