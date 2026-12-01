"""Tests kiểm chứng độc lập cho đề mẫu & 2 bài tự đặt Chương 2."""

from pathlib import Path

import numpy as np

from chapters.ch2_vector_spaces.src.exercises import (
    lecture_sample_1_gram_schmidt,
    lecture_sample_2_change_of_basis,
    lecture_sample_3_linear_map,
    lecture_sample_4_orthogonal_diag,
    lecture_sample_5_positive_definite,
    self_posed_basic,
    self_posed_ml_pca,
)
from notebooks.visualizations import plot_ch2_unit_balls


def test_lecture_samples_ch2():
    Q = lecture_sample_1_gram_schmidt()
    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-10)

    cob = lecture_sample_2_change_of_basis()
    assert np.allclose(cob["B"] @ cob["u_B"], cob["S"] @ cob["u_S"])

    lm = lecture_sample_3_linear_map()
    assert lm["rank"] == 3 and lm["nullity"] == 0

    diag_res = lecture_sample_4_orthogonal_diag()
    B = np.array([[3.0, -2.0, 0.0], [-2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    assert np.allclose(diag_res["B_pow4"], np.linalg.matrix_power(B, 4), atol=1e-6)

    pd_res = lecture_sample_5_positive_definite()
    assert pd_res["M2_pd"] is True
    assert pd_res["M2_not_pd"] is False
    assert pd_res["M3_pd"] is True
    M3 = np.array([[4.0, 2.0, -2.0], [2.0, 10.0, 2.0], [-2.0, 2.0, 6.0]])
    assert np.allclose(pd_res["L3"] @ pd_res["L3"].T, M3)


def test_self_posed_basic_polynomial_space():
    res = self_posed_basic()
    assert res["basis_cols"] == 3
    assert res["rank"] == 3 and res["nullity"] == 0
    assert np.allclose(np.diag(res["A_std"]), [2.0, 2.0, 2.0])
    assert np.isclose(np.trace(res["A_in_B"]), np.trace(res["A_std"]))


def test_self_posed_ml_pca_matches_sklearn():
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(42)
    Z_latent = rng.normal(size=(80, 2))
    W_mix = np.array([[2.0, 1.0, -0.5, 0.3], [-1.0, 1.5, 2.0, 0.2]])
    X = Z_latent @ W_mix + 0.05 * rng.normal(size=(80, 4))

    res = self_posed_ml_pca(X, k=2)
    sk_pca = PCA(n_components=2).fit(X)
    X_sk_recon = sk_pca.inverse_transform(sk_pca.transform(X))

    assert np.allclose(res["explained_variance"], sk_pca.explained_variance_, rtol=1e-6)
    assert np.allclose(res["explained_variance_ratio"], sk_pca.explained_variance_ratio_, rtol=1e-6)
    assert np.allclose(res["X_reconstructed"], X_sk_recon, atol=1e-6)


def test_plot_ch2_unit_balls_generates_png(tmp_path: Path):
    out = tmp_path / "unit_balls.png"
    plot_ch2_unit_balls(save_path=str(out), show=False)
    assert out.exists() and out.stat().st_size > 1000
