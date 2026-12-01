"""Unit tests Chương 2 (`mlmath.ch2`), đối chiếu với NumPy/SciPy."""

import numpy as np
import pytest

from mlmath.ch2 import (
    change_of_basis_matrix,
    cholesky_decomp,
    extract_basis,
    frobenius_norm,
    gram_schmidt,
    inner_product,
    is_linearly_independent,
    is_positive_definite_sylvester,
    linear_map_analysis,
    orthogonal_diagonalize,
    vec_norm_2,
    vec_norm_inf,
    vec_norm_p,
    vector_system_rank,
)


def test_vector_system_independence_and_basis():
    V_dep = np.array(
        [
            [1.0, 2.0, 0.0, 3.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 2.0],
        ]
    )
    V_orig = V_dep.copy()
    assert vector_system_rank(V_dep) == np.linalg.matrix_rank(V_dep) == 2
    assert is_linearly_independent(V_dep) is False
    basis = extract_basis(V_dep)
    assert basis.shape == (3, 2)
    assert np.linalg.matrix_rank(basis) == 2
    assert np.linalg.matrix_rank(np.hstack([V_dep, basis])) == 2
    assert np.array_equal(V_dep, V_orig)

    V_indep = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 1.0], [1.0, 1.0, 0.0]])
    assert is_linearly_independent(V_indep) is True


def test_inner_product_and_norms_vs_numpy():
    rng = np.random.default_rng(10)
    x = rng.normal(size=6)
    y = rng.normal(size=6)
    assert np.isclose(inner_product(x, y), float(np.dot(x, y)))
    assert np.isclose(vec_norm_2(x), float(np.linalg.norm(x, 2)))
    assert np.isclose(vec_norm_inf(x), float(np.linalg.norm(x, np.inf)))
    for p in (1.0, 2.0, 4.0, float("inf")):
        assert np.isclose(vec_norm_p(x, p), float(np.linalg.norm(x, p)))

    A_real = rng.normal(size=(3, 4))
    A_complex = np.array([[1 + 2j, -1j], [3.0, 2 - 1j]])
    assert np.isclose(frobenius_norm(A_real), float(np.linalg.norm(A_real, "fro")))
    assert np.isclose(frobenius_norm(A_complex), float(np.linalg.norm(A_complex, "fro")))


def test_norms_overflow_safe_and_errors():
    big = np.array([3e200, 4e200])
    assert np.isclose(vec_norm_2(big), 5e200)
    assert vec_norm_p([0.0, 0.0, 0.0], 3.0) == 0.0
    assert frobenius_norm(np.zeros((2, 3))) == 0.0

    with pytest.raises(ValueError):
        inner_product([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        vec_norm_p([1.0, 2.0], 0.5)
    with pytest.raises(ValueError):
        vec_norm_p([1.0, 2.0], True)  # type: ignore[arg-type]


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
