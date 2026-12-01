"""Unit tests Chương 2 (`mlmath.ch2`), đối chiếu với NumPy/SciPy."""

import numpy as np
import pytest

from mlmath.ch2 import (
    change_of_basis_matrix,
    cholesky_decomp,
    gram_schmidt,
    is_positive_definite_sylvester,
    linear_map_analysis,
    orthogonal_diagonalize,
)


@pytest.mark.skip(reason="TODO (Ch2): Bỏ skip sau khi cài đặt gram_schmidt")
def test_gram_schmidt_lecture_sample():
    # Đề mẫu bài giảng: {(1, 1, 1), (1, 1, 0), (0, 1, 1)} đặt theo cột
    V = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    Q = gram_schmidt(V, normalize=True)
    Q_qr, _ = np.linalg.qr(V)
    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-10)
    assert np.allclose(np.abs(Q), np.abs(Q_qr), atol=1e-8)
    assert np.linalg.matrix_rank(np.hstack([V, Q])) == 3


@pytest.mark.skip(reason="TODO (Ch2): Bỏ skip sau khi cài đặt change_of_basis_matrix")
def test_change_of_basis_identity():
    B = np.array([[1.0, 0.0], [1.0, 1.0]])
    S = np.array([[2.0, 1.0], [0.0, 1.0]])
    P_B_to_S = change_of_basis_matrix(B, S)
    u_S = np.array([3.0, -1.0])
    u = S @ u_S
    u_B = P_B_to_S @ u_S
    assert np.allclose(B @ u_B, u)


@pytest.mark.skip(reason="TODO (Ch2): Bỏ skip sau khi cài đặt linear_map_analysis")
def test_rank_nullity_lecture_map():
    from scipy.linalg import null_space

    # f(x, y, z) = (2x, x+y, x-y, x+z)
    A = np.array([[2, 0, 0], [1, 1, 0], [1, -1, 0], [1, 0, 1]], dtype=float)
    info = linear_map_analysis(A)
    ns_oracle = null_space(A)
    assert info["im_basis"].shape[1] + info["ker_basis"].shape[1] == 3
    assert info["ker_basis"].shape[1] == ns_oracle.shape[1]


@pytest.mark.skip(reason="TODO (Ch2): Bỏ skip sau khi cài đặt orthogonal_diagonalize")
def test_orthogonal_diagonalize_lecture_B():
    B = np.array([[3.0, -2.0, 0.0], [-2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    P, evals = orthogonal_diagonalize(B)
    evals_oracle, _ = np.linalg.eigh(B)
    assert np.allclose(P.T @ P, np.eye(3), atol=1e-8)
    assert np.allclose(P.T @ B @ P, np.diag(evals), atol=1e-8)
    assert np.allclose(np.sort(evals), np.sort(evals_oracle), atol=1e-8)
    for i in range(3):
        assert np.allclose(B @ P[:, i], evals[i] * P[:, i], atol=1e-8)
    assert np.isclose(np.sum(evals), np.trace(B))
    assert np.isclose(np.prod(evals), np.linalg.det(B))


@pytest.mark.skip(reason="TODO (Ch2): Bỏ skip sau khi cài đặt Sylvester & Cholesky")
def test_cholesky_and_sylvester():
    A = np.array([[4.0, 2.0, -2.0], [2.0, 10.0, 2.0], [-2.0, 2.0, 6.0]])
    assert is_positive_definite_sylvester(A) is True
    L = cholesky_decomp(A)
    assert np.allclose(L, np.linalg.cholesky(A))
    assert np.allclose(L @ L.T, A)
