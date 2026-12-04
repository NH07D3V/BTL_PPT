"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 6."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mlmath.ch1 import mat_mul, mat_transpose
from mlmath.ch3 import numerical_gradient
from mlmath.ch5 import gradient_descent
from mlmath.ch6 import (
    GaussianGenerativeClassifier,
    ci_mean_known_var,
    ci_mean_unknown_var,
    ci_proportion,
    ci_variance,
    grouped_sample_stats,
    map_beta_bernoulli,
    mle_binomial,
    mle_categorical,
    mle_exponential,
    mle_multivariate_normal,
    mle_normal_1d,
    mle_poisson,
    ols_simple,
    sample_variance,
)


def lecture_sample_1_365_households() -> dict[str, Any]:
    """Đề mẫu 1: Thu nhập hộ gia đình (triệu đồng/tháng) theo bảng khoảng (365 hộ)."""
    midpoints = np.array([12.0, 16.0, 20.0, 24.0, 28.0, 32.0], dtype=np.float64)
    counts = np.array([25, 65, 115, 90, 50, 20], dtype=np.int64)
    stats = grouped_sample_stats(midpoints, counts)
    expanded = np.repeat(midpoints, counts)
    ci_mean_95 = ci_mean_unknown_var(expanded, confidence=0.95, alternative="two-sided")
    ci_var_95 = ci_variance(expanded, confidence=0.95, alternative="two-sided")
    return {
        "midpoints": midpoints,
        "counts": counts,
        "stats": stats,
        "ci_mean_95": ci_mean_95,
        "ci_var_95": ci_var_95,
    }


def lecture_sample_2_ols_line() -> tuple[float, float]:
    """Đề mẫu 2: Xấp xỉ f(x) = a + bx bằng OLS từ bảng 6 cặp số liệu."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    y = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 11.9], dtype=np.float64)
    return ols_simple(x, y)


def _multivariate_normal_mle_example() -> dict[str, Any]:
    """Tối ưu NLL chuẩn hai chiều trên 4 quan sát, với Sigma = L L^T.

    Trả về hai cặp (mu, Sigma) có shape (2,) và (2, 2), trạng thái hội tụ
    và NLL đầu/cuối. Mỗi lần tính NLL dùng O(n) thời gian và bộ nhớ cho n
    quan sát hai chiều. Mỗi gradient sai phân dùng 10 lần tính NLL.
    """
    samples = np.array([[3.0, -1.0], [-1.0, -3.0], [1.0, -1.0], [1.0, -3.0]])
    n = samples.shape[0]

    def lower_factor(theta: np.ndarray) -> np.ndarray:
        log_l11, l21, log_l22 = theta[2:]
        return np.array([[np.exp(log_l11), 0.0], [l21, np.exp(log_l22)]])

    def nll(theta: np.ndarray) -> float:
        lower = lower_factor(theta)
        diff = samples - theta[:2]
        # Thế tiến theo từng hàng cho L z_i = x_i - mu.
        z1 = diff[:, 0] / lower[0, 0]
        z2 = (diff[:, 1] - lower[1, 0] * z1) / lower[1, 1]
        half_log_det = theta[2] + theta[4]
        return float(n * (math.log(2.0 * math.pi) + half_log_det) + 0.5 * np.sum(z1**2 + z2**2))

    result = gradient_descent(
        nll, lambda theta: numerical_gradient(nll, theta), np.zeros(5), backtracking=True, tol=1e-7
    )
    theta = result["x_opt"]
    lower = lower_factor(theta)
    return {
        "closed": mle_multivariate_normal(samples),
        "gd": (theta[:2], mat_mul(lower, mat_transpose(lower))),
        "converged": result["converged"],
        "nll_initial": float(result["history_f"][0]),
        "nll_final": result["f_opt"],
    }


def _categorical_mle_example() -> dict[str, Any]:
    """Tối ưu -sum(counts * log(p)) theo hai logit tự do, logit cuối bằng 0.

    Trả về hai vector p có shape (3,), trạng thái hội tụ và NLL đầu/cuối.
    Mỗi lần tính NLL dùng O(k) thời gian và bộ nhớ cho k hạng mục.
    Mỗi gradient sai phân dùng 4 lần tính NLL với 3 hạng mục cố định.
    """
    counts = np.array([2.0, 3.0, 5.0])

    def log_probabilities(free_logits: np.ndarray) -> np.ndarray:
        logits = np.append(free_logits, 0.0)
        shifted = logits - np.max(logits)
        return shifted - math.log(float(np.sum(np.exp(shifted))))

    def nll(free_logits: np.ndarray) -> float:
        return -float(np.sum(counts * log_probabilities(free_logits)))

    result = gradient_descent(
        nll, lambda logits: numerical_gradient(nll, logits), np.zeros(2), backtracking=True, tol=1e-7
    )
    return {
        "closed": mle_categorical(counts),
        "gd": np.exp(log_probabilities(result["x_opt"])),
        "converged": result["converged"],
        "nll_initial": float(result["history_f"][0]),
        "nll_final": result["f_opt"],
    }


def lecture_sample_3_mle_suite() -> dict[str, Any]:
    """Đề mẫu 3: Đối chiếu MLE của sáu phân phối bằng cách cực tiểu hóa -log L."""
    rng = np.random.default_rng(42)

    # 1. Phân phối Chuẩn N(mu, sigma^2): cực tiểu hóa NLL theo (mu, tau = sigma^2)
    x_norm = rng.normal(loc=4.5, scale=1.8, size=80)
    mu_hat, var_hat = mle_normal_1d(x_norm)
    n_norm = float(len(x_norm))

    def norm_nll(th: np.ndarray) -> float:
        mu, tau = float(th[0]), max(float(th[1]), 1e-6)
        diff = x_norm - mu
        return 0.5 * n_norm * math.log(tau) + 0.5 * float(np.sum(diff * diff)) / tau

    def norm_grad(th: np.ndarray) -> np.ndarray:
        mu, tau = float(th[0]), max(float(th[1]), 1e-6)
        diff = x_norm - mu
        g_mu = -float(np.sum(diff)) / tau
        g_tau = 0.5 * n_norm / tau - 0.5 * float(np.sum(diff * diff)) / (tau * tau)
        return np.array([g_mu, g_tau], dtype=np.float64)

    gd_norm = gradient_descent(
        norm_nll, norm_grad, np.array([3.0, 2.0]), backtracking=True, max_iter=300, tol=1e-7
    )

    # 2. Nhị thức B(n, p): m = 42, n = 60
    m_bin, n_bin = 42, 60
    p_hat = mle_binomial(m_bin, n_bin)
    binom_nll = lambda th: -m_bin * math.log(np.clip(float(th[0]), 1e-8, 1 - 1e-8)) - (
        n_bin - m_bin
    ) * math.log(np.clip(1.0 - float(th[0]), 1e-8, 1 - 1e-8))
    binom_grad = lambda th: np.array(
        [
            -m_bin / np.clip(float(th[0]), 1e-8, 1 - 1e-8)
            + (n_bin - m_bin) / np.clip(1.0 - float(th[0]), 1e-8, 1 - 1e-8)
        ],
        dtype=np.float64,
    )
    gd_bin = gradient_descent(binom_nll, binom_grad, np.array([0.5]), lr=0.001, max_iter=500, tol=1e-8)

    # 3. Poisson(lambda)
    x_pois = rng.poisson(lam=3.4, size=60).astype(np.float64)
    lam_pois = mle_poisson(x_pois)
    sum_p, n_p = float(np.sum(x_pois)), float(len(x_pois))
    pois_nll = lambda th: n_p * float(th[0]) - sum_p * math.log(max(float(th[0]), 1e-8))
    pois_grad = lambda th: np.array([n_p - sum_p / max(float(th[0]), 1e-8)], dtype=np.float64)
    gd_pois = gradient_descent(pois_nll, pois_grad, np.array([2.0]), backtracking=True, max_iter=200, tol=1e-8)

    # 4. Mũ Exp(lambda)
    x_exp = rng.exponential(scale=1.0 / 2.2, size=80)
    lam_exp = mle_exponential(x_exp)
    sum_e, n_e = float(np.sum(x_exp)), float(len(x_exp))
    exp_nll = lambda th: -n_e * math.log(max(float(th[0]), 1e-8)) + float(th[0]) * sum_e
    exp_grad = lambda th: np.array([-n_e / max(float(th[0]), 1e-8) + sum_e], dtype=np.float64)
    gd_exp = gradient_descent(exp_nll, exp_grad, np.array([1.5]), backtracking=True, max_iter=200, tol=1e-8)

    return {
        "normal": {"closed": (mu_hat, var_hat), "gd": tuple(float(v) for v in gd_norm["x_opt"])},
        "binomial": {"closed": p_hat, "gd": float(gd_bin["x_opt"][0])},
        "poisson": {"closed": lam_pois, "gd": float(gd_pois["x_opt"][0])},
        "exponential": {"closed": lam_exp, "gd": float(gd_exp["x_opt"][0])},
        "multivariate_normal": _multivariate_normal_mle_example(),
        "categorical": _categorical_mle_example(),
    }


def lecture_sample_4_map_beta_bernoulli() -> dict[str, Any]:
    """Đề mẫu 4: MAP Beta(alpha=5, beta=5) tiến về MLE p=0.75 khi n tăng."""
    ns = [10, 50, 200, 1000, 5000]
    true_mle = 0.75
    rows = []
    for n in ns:
        m = int(round(true_mle * n))
        mle_val = mle_binomial(m, n)
        map_sym = map_beta_bernoulli(m, n, alpha=5.0, beta=5.0)
        map_skew = map_beta_bernoulli(m, n, alpha=2.0, beta=8.0)
        map_uniform = map_beta_bernoulli(m, n, alpha=1.0, beta=1.0)
        rows.append(
            {
                "n": n,
                "m": m,
                "mle": mle_val,
                "map_beta_5_5": map_sym,
                "map_beta_2_8": map_skew,
                "map_uniform": map_uniform,
            }
        )
    return {"true_p": true_mle, "curve": rows}


def self_posed_basic_ci_coverage() -> dict[str, Any]:
    """Mô phỏng độ chệch phương sai mẫu và độ phủ khoảng tin cậy 95%.

    Phần Wald dùng 10.000 số đếm K nhị thức, với p_hat = K / n và sai số
    chuẩn sqrt(p_hat * (1 - p_hat) / n). Độ phủ là tỷ lệ L <= p <= U.

    Returns:
        Ba mục độ chệch, độ phủ mẫu chuẩn và độ phủ tỷ lệ. Mỗi kiểu
        khoảng Wald có số lần phủ và tỷ lệ phủ, đều là giá trị vô hướng.

    Complexity:
        Phần Wald dùng O(R + n) thời gian và bộ nhớ cho R mẫu cỡ n.
    """
    # Phần A: Chứng minh E[S^2] = (n - 1)/n * sigma^2 và E[S'^2] = sigma^2
    rng_bias = np.random.default_rng(42)
    n_bias = 10
    true_var = 4.0
    n_bias_trials = 5_000
    s2_biased = np.empty(n_bias_trials, dtype=np.float64)
    s2_unbiased = np.empty(n_bias_trials, dtype=np.float64)
    for i in range(n_bias_trials):
        x = rng_bias.normal(loc=5.0, scale=math.sqrt(true_var), size=n_bias)
        s2_biased[i] = sample_variance(x, unbiased=False)
        s2_unbiased[i] = sample_variance(x, unbiased=True)

    # Phần B: Độ phủ 10.000 mẫu chuẩn của 4 KTC mức tin cậy 95%.
    rng_cov = np.random.default_rng(2026)
    true_mu = 3.0
    true_sigma = 2.0
    true_var_cov = true_sigma ** 2
    n_sample = 20
    n_cov_trials = 10_000
    hits_z = 0
    hits_t = 0
    hits_var = 0
    hits_t_greater = 0
    for _ in range(n_cov_trials):
        s = rng_cov.normal(loc=true_mu, scale=true_sigma, size=n_sample)
        lo_z, hi_z = ci_mean_known_var(s, sigma=true_sigma, confidence=0.95, alternative="two-sided")
        lo_t, hi_t = ci_mean_unknown_var(s, confidence=0.95, alternative="two-sided")
        lo_v, hi_v = ci_variance(s, confidence=0.95, alternative="two-sided")
        lo_tg, hi_tg = ci_mean_unknown_var(s, confidence=0.95, alternative="greater")
        if lo_z <= true_mu <= hi_z:
            hits_z += 1
        if lo_t <= true_mu <= hi_t:
            hits_t += 1
        if lo_v <= true_var_cov <= hi_v:
            hits_var += 1
        if lo_tg <= true_mu <= hi_tg:
            hits_t_greater += 1

    # Phần C: Ba khoảng Wald dùng chung 10.000 số lần thành công.
    rng_proportion = np.random.default_rng(2027)
    n_proportion = 100
    true_p = 0.6
    successes = rng_proportion.binomial(n_proportion, true_p, size=n_cov_trials)
    frequencies = np.bincount(successes, minlength=n_proportion + 1)
    proportion_results: dict[str, Any] = {"n": n_proportion, "true_p": true_p, "n_trials": n_cov_trials}
    for alternative in ("two-sided", "less", "greater"):
        hits = 0
        for count, frequency in enumerate(frequencies):
            lower, upper = ci_proportion(count, n_proportion, confidence=0.95, alternative=alternative)
            if lower <= true_p <= upper:
                hits += int(frequency)
        proportion_results[alternative] = {"hits": hits, "coverage": hits / n_cov_trials}

    return {
        "bias": {
            "n": n_bias,
            "true_var": true_var,
            "expected_biased": (n_bias - 1) / n_bias * true_var,
            "mean_s2_biased": float(np.mean(s2_biased)),
            "mean_s2_unbiased": float(np.mean(s2_unbiased)),
        },
        "coverage_10k": {
            "n_trials": n_cov_trials,
            "z_known_var": hits_z / n_cov_trials,
            "t_unknown_var": hits_t / n_cov_trials,
            "chi2_variance": hits_var / n_cov_trials,
            "t_one_sided_greater": hits_t_greater / n_cov_trials,
        },
        "proportion_coverage_10k": proportion_results,
    }


def self_posed_ml_gaussian_classifier() -> dict[str, Any]:
    """Bài tự đặt 6.2 (Ứng dụng ML): GaussianGenerativeClassifier trên dữ liệu 3 lớp 2D."""
    rng = np.random.default_rng(42)
    X0 = rng.normal(loc=[-2.2, -1.5], scale=[0.9, 0.7], size=(80, 2))
    X1 = rng.normal(loc=[2.0, -1.0], scale=[0.7, 1.1], size=(80, 2))
    X2 = rng.normal(loc=[0.0, 2.3], scale=[1.0, 0.8], size=(80, 2))

    X_train = np.vstack([X0[:60], X1[:60], X2[:60]])
    y_train = np.array([0] * 60 + [1] * 60 + [2] * 60)
    X_test = np.vstack([X0[60:], X1[60:], X2[60:]])
    y_test = np.array([0] * 20 + [1] * 20 + [2] * 20)

    clf = GaussianGenerativeClassifier(reg_param=1e-6).fit(X_train, y_train)
    probs = clf.predict_proba(X_test)
    y_pred = clf.predict(X_test)
    train_acc = float(np.mean(clf.predict(X_train) == y_train))
    test_acc = float(np.mean(y_pred == y_test))
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "probs": probs,
        "train_acc": train_acc,
        "test_acc": test_acc,
    }


def mle_convergence_rate_experiment() -> list[dict[str, float]]:
    """Kiểm chứng thực nghiệm sai số RMSE của ước lượng MLE giảm theo tốc độ O(1/sqrt(n))."""
    rng = np.random.default_rng(77)
    true_mu, true_sigma = 4.0, 2.0
    n_repeats = 400
    rows: list[dict[str, float]] = []
    for n in (50, 200, 800, 3200):
        sq_errs = np.empty(n_repeats, dtype=np.float64)
        for i in range(n_repeats):
            sample = rng.normal(loc=true_mu, scale=true_sigma, size=n)
            mu_hat, _ = mle_normal_1d(sample)
            sq_errs[i] = (mu_hat - true_mu) ** 2
        rmse = math.sqrt(float(np.mean(sq_errs)))
        theoretical = true_sigma / math.sqrt(float(n))
        rows.append(
            {
                "n": float(n),
                "rmse_empirical": rmse,
                "rmse_theoretical": theoretical,
                "ratio_emp_to_theory": rmse / theoretical,
            }
        )
    return rows
