"""Unit tests Chương 2 (`mlmath.ch2`), đối chiếu với NumPy/SciPy."""

import numpy as np
import pytest

from mlmath.ch2 import (
    change_map_basis,
    change_of_basis_matrix,
    characteristic_poly_coeffs,
    cholesky_decomp,
    eigenspace_basis,
    extract_basis,
    frobenius_norm,
    gram_schmidt,
    inner_product,
    is_linearly_independent,
    is_positive_definite_sylvester,
    linear_map_analysis,
    linear_map_matrix,
    matrix_power_via_diag,
    matrix_trace,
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


def test_gram_schmidt_lecture_sample():
    # Đề mẫu bài giảng: {(1, 1, 1), (1, 1, 0), (0, 1, 1)} đặt theo cột
    V = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    V_orig = V.copy()
    Q = gram_schmidt(V, normalize=True)
    Q_mod = gram_schmidt(V, normalize=True, modified=True)
    Q_qr, _ = np.linalg.qr(V)
    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-10)
    assert np.allclose(Q_mod.T @ Q_mod, np.eye(3), atol=1e-10)
    assert np.allclose(np.abs(Q), np.abs(Q_qr), atol=1e-8)
    assert np.linalg.matrix_rank(np.hstack([V, Q])) == 3
    assert np.array_equal(V, V_orig)

    # Hệ phụ thuộc tuyến tính phải báo ValueError
    with pytest.raises(ValueError):
        gram_schmidt(np.array([[1.0, 2.0], [2.0, 4.0]]))


def test_change_of_basis_identity():
    B = np.array([[1.0, 0.0], [1.0, 1.0]])
    S = np.array([[2.0, 1.0], [0.0, 1.0]])
    P_B_to_S = change_of_basis_matrix(B, S)
    u_S = np.array([3.0, -1.0])
    u = S @ u_S
    u_B = P_B_to_S @ u_S
    assert np.allclose(B @ u_B, u)

    with pytest.raises(ValueError):
        change_of_basis_matrix(np.array([[1.0, 2.0], [2.0, 4.0]]), S)


def test_rank_nullity_lecture_map():
    from scipy.linalg import null_space

    # f(x, y, z) = (2x, x+y, x-y, x+z)
    f = lambda v: np.array([2 * v[0], v[0] + v[1], v[0] - v[1], v[0] + v[2]])
    A = linear_map_matrix(f, 3)
    expected_A = np.array([[2, 0, 0], [1, 1, 0], [1, -1, 0], [1, 0, 1]], dtype=float)
    assert np.allclose(A, expected_A)

    info = linear_map_analysis(A)
    ns_oracle = null_space(A)
    assert info["rank_nullity_holds"] is True
    assert info["im_basis"].shape[1] + info["ker_basis"].shape[1] == 3
    assert info["ker_basis"].shape[1] == ns_oracle.shape[1]

    # Map có kernel không tầm thường
    A_ker = np.array([[1.0, 2.0, -1.0], [2.0, 4.0, -2.0]])
    info_ker = linear_map_analysis(A_ker)
    assert info_ker["rank"] == 1 and info_ker["nullity"] == 2
    assert np.allclose(A_ker @ info_ker["ker_basis"], 0.0)

    # Đổi cơ sở ma trận ánh xạ A' = P^{-1} A P
    A_sq = np.array([[2.0, 1.0], [0.0, 3.0]])
    P = np.array([[1.0, 1.0], [0.0, 1.0]])
    A_prime = change_map_basis(A_sq, P)
    assert np.allclose(A_prime, np.linalg.inv(P) @ A_sq @ P)


def test_orthogonal_diagonalize_lecture_B():
    B = np.array([[3.0, -2.0, 0.0], [-2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    P, evals = orthogonal_diagonalize(B)
    evals_oracle, _ = np.linalg.eigh(B)
    assert np.allclose(P.T @ P, np.eye(3), atol=1e-8)
    assert np.allclose(P.T @ B @ P, np.diag(evals), atol=1e-8)
    assert np.allclose(np.sort(evals), np.sort(evals_oracle), atol=1e-8)
    for i in range(3):
        assert np.allclose(B @ P[:, i], evals[i] * P[:, i], atol=1e-8)
    assert np.isclose(np.sum(evals), matrix_trace(B))
    assert np.isclose(np.prod(evals), np.linalg.det(B))

    # Đa thức đặc trưng và không gian riêng ứng với trị riêng bội 5
    coeffs = characteristic_poly_coeffs(B)
    assert np.allclose(coeffs, np.poly(B), atol=1e-8)
    basis_5 = eigenspace_basis(B, 5.0)
    assert basis_5.shape[1] == 2
    assert np.allclose((B - 5.0 * np.eye(3)) @ basis_5, 0.0)

    # Lũy thừa A^k qua chéo hóa
    assert np.allclose(matrix_power_via_diag(B, 4), np.linalg.matrix_power(B, 4), atol=1e-6)
    with pytest.raises(ValueError):
        orthogonal_diagonalize(np.array([[1.0, 2.0], [0.0, 1.0]]))


def test_cholesky_and_sylvester():
    A = np.array([[4.0, 2.0, -2.0], [2.0, 10.0, 2.0], [-2.0, 2.0, 6.0]])
    assert is_positive_definite_sylvester(A) is True
    L = cholesky_decomp(A)
    assert np.allclose(L, np.linalg.cholesky(A))
    assert np.allclose(L @ L.T, A)

    # Ma trận Hermitian phức xác định dương
    H = np.array([[4.0, 1.0 - 1.0j], [1.0 + 1.0j, 3.0]])
    L_h = cholesky_decomp(H)
    assert np.allclose(L_h @ L_h.conj().T, H)

    # Không xác định dương
    not_pd = np.array([[1.0, 2.0], [2.0, 1.0]])
    assert is_positive_definite_sylvester(not_pd) is False
    with pytest.raises(ValueError):
        cholesky_decomp(not_pd)
