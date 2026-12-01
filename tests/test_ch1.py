"""Unit tests Chương 1 (`mlmath.ch1`), gồm mẫu test mục 9.5 và các oracle đối chiếu."""

import numpy as np
import pytest

from mlmath.ch1 import (
    det_laplace,
    det_triangular,
    inverse_adj,
    inverse_gj,
    mat_mul,
    matrix_rank,
    solve_linear_gj,
)


@pytest.mark.skip(reason="TODO (Ch1): Bỏ skip sau khi cài đặt mat_mul")
def test_mat_mul_matches_oracle():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(4, 2))
    assert np.allclose(mat_mul(A, B), A @ B)


@pytest.mark.skip(reason="TODO (Ch1): Bỏ skip sau khi cài đặt det_laplace và det_triangular")
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_determinants_match_oracle(n):
    rng = np.random.default_rng(n)
    A = rng.normal(size=(n, n))
    B = rng.normal(size=(n, n))
    expected = float(np.linalg.det(A))
    assert np.isclose(det_laplace(A), expected, atol=1e-8)
    assert np.isclose(det_triangular(A), expected, atol=1e-8)
    assert np.isclose(det_triangular(A @ B), det_triangular(A) * det_triangular(B), atol=1e-7)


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
