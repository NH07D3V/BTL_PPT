"""Kiểm thử tích hợp Phần C1, đối chiếu độc lập với scikit-learn trên dữ liệu tổng hợp & Breast Cancer."""

import numpy as np
import pytest

from integration.pipeline import run_mini_pipeline


def test_integration_pipeline_matches_sklearn():
    from sklearn.datasets import make_classification
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    X, y = make_classification(
        n_samples=200,
        n_features=6,
        n_informative=4,
        n_clusters_per_class=1,
        class_sep=1.5,
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    res = run_mini_pipeline(X_tr, y_tr, X_te, y_te, n_components=3, lam=0.01)

    X_tr_sk = (X_tr - np.mean(X_tr, axis=0)) / np.std(X_tr, axis=0, ddof=1)
    X_te_sk = (X_te - np.mean(X_tr, axis=0)) / np.std(X_tr, axis=0, ddof=1)
    pca_sk = PCA(n_components=3).fit(X_tr_sk)
    assert np.allclose(res["explained_variance_ratio"], pca_sk.explained_variance_ratio_, atol=1e-6)

    Z_tr_sk = pca_sk.transform(X_tr_sk)
    Z_te_sk = pca_sk.transform(X_te_sk)
    lr_sk = LogisticRegression(C=1.0 / (0.01 * len(X_tr)), max_iter=1000).fit(Z_tr_sk, y_tr)
    sk_lr_acc = float(np.mean(lr_sk.predict(Z_te_sk) == y_te))

    qda_sk = QuadraticDiscriminantAnalysis().fit(Z_tr_sk, y_tr)
    sk_qda_acc = float(np.mean(qda_sk.predict(Z_te_sk) == y_te))

    assert res["gd_result"]["converged"] is True
    assert res["grad_norm_final"] < 1e-6
    assert res["test_accuracy"] > 0.85
    assert abs(res["test_accuracy"] - sk_lr_acc) <= 0.05
    assert abs(res["gaussian_test_accuracy"] - sk_qda_acc) <= 0.05

    lo, hi = res["accuracy_ci_95"]
    assert 0.0 <= lo <= res["test_accuracy"] <= hi <= 1.0
    assert 0.0 < res["accuracy_map_beta22"] < 1.0


def test_integration_pipeline_breast_cancer_real_dataset():
    from sklearn.datasets import load_breast_cancer
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    data = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.3, random_state=42, stratify=data.target
    )
    res = run_mini_pipeline(X_tr, y_tr, X_te, y_te, n_components=5, lam=0.01)

    X_tr_sk = (X_tr - np.mean(X_tr, axis=0)) / np.std(X_tr, axis=0, ddof=1)
    X_te_sk = (X_te - np.mean(X_tr, axis=0)) / np.std(X_tr, axis=0, ddof=1)
    pca_sk = PCA(n_components=5).fit(X_tr_sk)
    assert np.allclose(res["explained_variance_ratio"], pca_sk.explained_variance_ratio_, atol=1e-5)

    lr_sk = LogisticRegression(C=1.0 / (0.01 * len(X_tr)), max_iter=1000).fit(
        pca_sk.transform(X_tr_sk), y_tr
    )
    sk_lr_acc = float(np.mean(lr_sk.predict(pca_sk.transform(X_te_sk)) == y_te))
    qda_sk = QuadraticDiscriminantAnalysis().fit(pca_sk.transform(X_tr_sk), y_tr)
    sk_qda_acc = float(np.mean(qda_sk.predict(pca_sk.transform(X_te_sk)) == y_te))

    assert res["test_accuracy"] >= 0.95
    assert abs(res["test_accuracy"] - sk_lr_acc) <= 0.02
    assert abs(res["gaussian_test_accuracy"] - sk_qda_acc) <= 0.02


def test_integration_pipeline_validation_and_no_leakage():
    rng = np.random.default_rng(7)
    X_tr = rng.normal(loc=10.0, scale=2.0, size=(40, 4))
    y_tr = (X_tr[:, 0] > 10.0).astype(float)
    X_te = rng.normal(loc=50.0, scale=5.0, size=(20, 4))
    y_te = (X_te[:, 0] > 50.0).astype(float)

    res = run_mini_pipeline(X_tr, y_tr, X_te, y_te, n_components=2)
    assert np.allclose(res["scaler_mean"], np.mean(X_tr, axis=0), atol=1e-10)
    assert np.allclose(res["scaler_std"], np.std(X_tr, axis=0, ddof=1), atol=1e-10)

    with pytest.raises(ValueError):
        run_mini_pipeline(X_tr, y_tr, X_te, y_te, n_components=5)
    with pytest.raises(ValueError):
        run_mini_pipeline(X_tr, y_tr, X_te[:, :3], y_te, n_components=2)
