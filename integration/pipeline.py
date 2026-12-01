"""Phần C1: Mini-Pipeline ML tích hợp từ `mlmath.ch1` đến `mlmath.ch6`.

Luồng end-to-end (không rò rỉ dữ liệu, không dùng scikit-learn hay toán tử `@`):
    1. Chuẩn hóa Z-score trên tập train (`ch6.sample_mean`, `sample_variance`).
    2. Giảm chiều PCA (`ch6.sample_vector_mean_cov` + `ch2.orthogonal_diagonalize` + `ch1.mat_mul`).
    3. Huấn luyện Logistic Regression L2 (`ch3.grad_logistic_loss` + `ch5.gradient_descent`).
    4. Đối chiếu mô hình sinh Gaussian (`ch6.GaussianGenerativeClassifier`, nối Ch1 + Ch4 + Ch6).
    5. Đánh giá độ chính xác kèm khoảng tin cậy 95% (`ch6.ci_proportion`) và MAP (`ch6.map_beta_bernoulli`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mlmath.ch1 import mat_mul
from mlmath.ch2 import orthogonal_diagonalize, vec_norm_2
from mlmath.ch3 import grad_logistic_loss
from mlmath.ch5 import gradient_descent
from mlmath.ch6 import (
    GaussianGenerativeClassifier,
    ci_proportion,
    map_beta_bernoulli,
    sample_mean,
    sample_variance,
    sample_vector_mean_cov,
)
from mlmath.utils import as_float_array, validate_vector


def _sigmoid_stable(z: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def run_mini_pipeline(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_test: ArrayLike,
    y_test: ArrayLike,
    *,
    n_components: int = 2,
    lr: float = 0.1,
    lam: float = 0.01,
    max_iter: int = 500,
) -> dict[str, Any]:
    """Chạy luồng Standardize -> PCA (Ch2) -> Logistic GD (Ch3+Ch5) -> Gaussian MLE & CI (Ch4+Ch6).

    Args:
        X_train: Ma trận đặc trưng huấn luyện shape `(n_train, d)`.
        y_train: Nhãn nhị phân `{0, 1}` tập huấn luyện shape `(n_train,)`.
        X_test: Ma trận đặc trưng kiểm thử shape `(n_test, d)`.
        y_test: Nhãn nhị phân `{0, 1}` tập kiểm thử shape `(n_test,)`.
        n_components: Số thành phần chính giữ lại (`1 <= n_components <= d`).
        lr: Bước học ban đầu cho Gradient Descent.
        lam: Hệ số chính quy hóa L2 (>= 0).
        max_iter: Số vòng lặp tối đa của Gradient Descent.

    Returns:
        Dict chứa `pca_components`, `explained_variance_ratio`, `X_train_pca`, `X_test_pca`,
        `weights`, `gd_result`, `grad_norm_final`, `y_pred_logistic`, `probs_logistic`,
        `train_accuracy`, `test_accuracy`, `accuracy_ci_95`, `accuracy_map_beta22`,
        `gaussian_test_accuracy`, `gaussian_ci_95`.

    Raises:
        ValueError: Nếu shape không khớp hoặc `n_components` ngoài `[1, d]`.
    """
    X_tr = as_float_array(X_train, ndim=2, name="X_train")
    X_te = as_float_array(X_test, ndim=2, name="X_test")
    y_tr = validate_vector(y_train, name="y_train")
    y_te = validate_vector(y_test, name="y_test")

    n_tr, d = X_tr.shape
    n_te, d_te = X_te.shape
    if d != d_te:
        raise ValueError(f"Số đặc trưng train ({d}) != test ({d_te}).")
    if y_tr.shape[0] != n_tr or y_te.shape[0] != n_te:
        raise ValueError("Số mẫu giữa X và y không khớp.")
    if not (1 <= n_components <= d):
        raise ValueError(f"n_components phải nằm trong [1, {d}], nhận được {n_components}.")
    if lam < 0.0:
        raise ValueError(f"Hệ số chính quy hóa lam phải >= 0, nhận được {lam}.")

    # 1. Chuẩn hóa Z-score chỉ khớp trên X_train (chống rò rỉ dữ liệu)
    means = np.array([sample_mean(X_tr[:, j]) for j in range(d)], dtype=np.float64)
    stds = np.array(
        [math.sqrt(sample_variance(X_tr[:, j], unbiased=True)) for j in range(d)],
        dtype=np.float64,
    )
    stds = np.where(stds <= 1e-12, 1.0, stds)
    X_tr_std = (X_tr - means) / stds
    X_te_std = (X_te - means) / stds

    # 2. Giảm chiều PCA bằng hiệp phương sai (Ch6) + Jacobi chéo hóa trực giao (Ch2) + mat_mul (Ch1)
    _, cov_tr = sample_vector_mean_cov(X_tr_std, unbiased=True)
    P, evals = orthogonal_diagonalize(cov_tr)
    order = np.argsort(evals)[::-1]
    evals_sorted = evals[order]
    P_sorted = P[:, order]

    W_pca = np.array(P_sorted[:, :n_components], dtype=np.float64, copy=True)
    total_var = float(np.sum(np.maximum(evals_sorted, 0.0)))
    explained_ratio = (
        evals_sorted[:n_components] / total_var
        if total_var > 0.0
        else np.zeros(n_components, dtype=np.float64)
    )
    Z_tr_pca = mat_mul(X_tr_std, W_pca)
    Z_te_pca = mat_mul(X_te_std, W_pca)

    # 3. Huấn luyện Logistic Regression L2 (Ch1 + Ch3 + Ch5)
    Z_tr_aug = np.column_stack([np.ones((n_tr, 1), dtype=np.float64), Z_tr_pca])
    Z_te_aug = np.column_stack([np.ones((n_te, 1), dtype=np.float64), Z_te_pca])
    p_dim = n_components + 1

    def loss_fn(w: NDArray[np.float64]) -> float:
        logits = mat_mul(Z_tr_aug, w.reshape(p_dim, 1)).ravel()
        probs = np.clip(_sigmoid_stable(logits), 1e-12, 1.0 - 1e-12)
        bce = -float(np.mean(y_tr * np.log(probs) + (1.0 - y_tr) * np.log(1.0 - probs)))
        return bce + 0.5 * float(lam) * float(np.sum(w * w))

    def grad_fn(w: NDArray[np.float64]) -> NDArray[np.float64]:
        return grad_logistic_loss(Z_tr_aug, y_tr, w, lam=lam)

    w0 = np.zeros(p_dim, dtype=np.float64)
    gd_res = gradient_descent(
        loss_fn, grad_fn, w0, lr=lr, backtracking=True, max_iter=max_iter, tol=1e-7
    )
    w_opt = gd_res["x_opt"]
    grad_norm_final = vec_norm_2(grad_fn(w_opt))

    probs_tr = _sigmoid_stable(mat_mul(Z_tr_aug, w_opt.reshape(p_dim, 1)).ravel())
    probs_te = _sigmoid_stable(mat_mul(Z_te_aug, w_opt.reshape(p_dim, 1)).ravel())
    pred_tr = (probs_tr >= 0.5).astype(np.float64)
    pred_te = (probs_te >= 0.5).astype(np.float64)

    n_correct_tr = int(np.sum(pred_tr == y_tr))
    n_correct_te = int(np.sum(pred_te == y_te))
    train_acc = float(n_correct_tr) / float(n_tr)
    test_acc = float(n_correct_te) / float(n_te)
    acc_ci_95 = ci_proportion(n_correct_te, n_te, confidence=0.95, alternative="two-sided")
    acc_map = map_beta_bernoulli(n_correct_te, n_te, alpha=2.0, beta=2.0)

    # 4. Mô hình phân loại sinh Gaussian (MLE Ch6 + Bayes Ch4 + det/inv Ch1) trên cùng không gian PCA
    g_clf = GaussianGenerativeClassifier(reg_param=1e-5).fit(Z_tr_pca, y_tr.astype(np.int64))
    g_pred = g_clf.predict(Z_te_pca)
    g_correct = int(np.sum(g_pred == y_te.astype(np.int64)))
    g_acc = float(g_correct) / float(n_te)
    g_ci_95 = ci_proportion(g_correct, n_te, confidence=0.95, alternative="two-sided")

    return {
        "scaler_mean": means,
        "scaler_std": stds,
        "pca_components": W_pca,
        "explained_variance_ratio": explained_ratio,
        "X_train_pca": Z_tr_pca,
        "X_test_pca": Z_te_pca,
        "weights": w_opt,
        "gd_result": gd_res,
        "grad_norm_final": grad_norm_final,
        "y_pred_logistic": pred_te,
        "probs_logistic": probs_te,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "accuracy_ci_95": acc_ci_95,
        "accuracy_map_beta22": acc_map,
        "gaussian_test_accuracy": g_acc,
        "gaussian_ci_95": g_ci_95,
    }
