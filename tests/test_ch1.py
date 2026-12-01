"""Unit tests Chương 1 (`mlmath.ch1`), gồm mẫu test mục 9.5 và các oracle đối chiếu."""

import numpy as np
import pytest

from mlmath.ch1 import (
    classify_matrix,
    det_laplace,
    det_triangular,
    inverse_adj,
    inverse_gj,
    mat_add,
    mat_conjugate_transpose,
    mat_mul,
    mat_power,
    mat_transpose,
    matrix_rank,
    solve_linear_gj,
)


def test_mat_transpose_and_conjugate_transpose():
    A_real = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    A_orig = A_real.copy()
    assert np.allclose(mat_transpose(A_real), A_real.T)
    assert np.allclose(mat_transpose(mat_transpose(A_real)), A_real)
    assert np.allclose(mat_conjugate_transpose(A_real), A_real.T)
    assert np.array_equal(A_real, A_orig)

    A_complex = np.array([[1 + 2j, 3 - 4j], [5 + 0j, -1j]])
    assert np.allclose(mat_conjugate_transpose(A_complex), A_complex.conj().T)


def test_mat_add_oracle_and_errors():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(3, 4))
    assert np.allclose(mat_add(A, B), A + B)
    with pytest.raises(ValueError):
        mat_add(np.ones((2, 3)), np.ones((3, 2)))


def test_mat_mul_matches_oracle():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(4, 2))
    prod = mat_mul(A, B)
    assert np.allclose(prod, A @ B)
    assert np.allclose(mat_transpose(prod), mat_mul(mat_transpose(B), mat_transpose(A)))

    assert np.allclose(mat_mul([[2.0]], [[3.5]]), [[7.0]])
    with pytest.raises(ValueError):
        mat_mul(np.ones((2, 3)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        mat_mul(np.ones((3,)), np.ones((3, 1)))


@pytest.mark.parametrize("k", [0, 1, 2, 5])
def test_mat_power_oracle_and_errors(k):
    A = np.array([[2.0, -1.0, 0.0], [0.5, 1.5, 1.0], [0.0, 0.0, -3.0]])
    assert np.allclose(mat_power(A, k), np.linalg.matrix_power(A, k))

    with pytest.raises(ValueError):
        mat_power(A, -1)
    with pytest.raises(ValueError):
        mat_power(A, True)
    with pytest.raises(ValueError):
        mat_power(A, 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mat_power(np.ones((2, 3)), 2)


def test_classify_matrix_cases():
    rect_echelon = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 5.0, 6.0], [0.0, 0.0, 0.0, 0.0]])
    c_rect = classify_matrix(rect_echelon)
    assert c_rect["square"] is False
    assert c_rect["row_echelon"] is True
    assert c_rect["identity"] is False

    not_echelon = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    assert classify_matrix(not_echelon)["row_echelon"] is False

    eye3 = np.eye(3)
    c_eye = classify_matrix(eye3)
    assert all(c_eye.values())

    herm = np.array([[2.0, 1.0 - 1.0j], [1.0 + 1.0j, 3.0]])
    c_herm = classify_matrix(herm)
    assert c_herm["hermitian"] is True
    assert c_herm["symmetric"] is False


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_determinants_match_oracle(n):
    rng = np.random.default_rng(n)
    A = rng.normal(size=(n, n))
    B = rng.normal(size=(n, n))
    expected = float(np.linalg.det(A))
    assert np.isclose(det_laplace(A), expected, atol=1e-8)
    assert np.isclose(det_triangular(A), expected, atol=1e-8)
    assert np.isclose(det_triangular(A @ B), det_triangular(A) * det_triangular(B), atol=1e-7)
    assert np.isclose(det_triangular(A.T), expected, atol=1e-8)


def test_determinants_row_swap_and_singular():
    A_swap = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [4.0, 5.0, 6.0]])
    A_orig = A_swap.copy()
    expected = float(np.linalg.det(A_swap))
    assert np.isclose(det_laplace(A_swap), expected)
    assert np.isclose(det_triangular(A_swap), expected)
    assert np.array_equal(A_swap, A_orig)

    A_sing = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
    assert np.isclose(det_laplace(A_sing), 0.0)
    assert np.isclose(det_triangular(A_sing), 0.0)


@pytest.mark.skip(reason="TODO (Ch1): Bỏ skip sau khi cài đặt inverse_gj")
def test_inverse_near_singular_condition_error():
    eps = 1e-6
    A = np.array([[1.0, 1.0], [1.0, 1.0 + eps]])
    inv_A = inverse_gj(A)
    err = float(np.linalg.norm(A @ inv_A - np.eye(2)))
    assert err < 1e-4


@pytest.mark.skip(reason="TODO (Ch1): Bỏ skip sau khi cài đặt matrix_rank")
def test_matrix_rank_3x5():
    A = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, 4.0, 6.0, 8.0, 10.0],
            [1.0, 0.0, 1.0, 0.0, 1.0],
        ]
    )
    assert matrix_rank(A) == np.linalg.matrix_rank(A)


# --- Mẫu test từ mục 9.5 của đề bài ---

@pytest.mark.skip(reason="TODO (Ch1): Bỏ skip sau khi cài đặt inverse_gj")
@pytest.mark.parametrize("n", [2, 3, 5])
def test_inverse_random(n):
    rng = np.random.default_rng(0)
    A = rng.normal(size=(n, n))
    assert np.allclose(A @ inverse_gj(A), np.eye(n), atol=1e-8)


@pytest.mark.skip(reason="TODO (Ch1): Bỏ skip sau khi cài đặt inverse_gj và inverse_adj")
def test_inverse_known():
    A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)
    assert np.isclose(np.linalg.det(A), 2.0)
    assert np.allclose(inverse_gj(A), np.linalg.inv(A))
    assert np.allclose(inverse_adj(A), np.linalg.inv(A))


@pytest.mark.skip(reason="TODO (Ch1): Bỏ skip sau khi cài đặt inverse_gj")
def test_needs_row_swap():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(inverse_gj(A), A)


@pytest.mark.skip(reason="TODO (Ch1): Bỏ skip sau khi cài đặt inverse_gj")
def test_singular_raises():
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(ValueError):
        inverse_gj(A)


@pytest.mark.skip(reason="TODO (Ch1): Bỏ skip sau khi cài đặt solve_linear_gj")
def test_solve_linear_cases():
    A_unique = np.array([[2.0, 1.0], [1.0, -1.0]])
    b_unique = np.array([5.0, 1.0])
    res = solve_linear_gj(A_unique, b_unique)
    assert res["status"] == "unique"
    assert np.allclose(res["solution"], np.linalg.solve(A_unique, b_unique))

    A_inconsistent = np.array([[1.0, 1.0], [1.0, 1.0]])
    b_inconsistent = np.array([2.0, 3.0])
    assert solve_linear_gj(A_inconsistent, b_inconsistent)["status"] == "inconsistent"
