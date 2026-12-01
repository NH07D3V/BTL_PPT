"""Tests kiểm chứng độc lập cho đề mẫu & 2 bài tự đặt Chương 1."""

import numpy as np

from chapters.ch1_linear_algebra.src.exercises import (
    benchmark_determinant_runtime,
    lecture_sample_1_inverse_3x3,
    lecture_sample_2_rank_3x5,
    lecture_sample_3_param_m_invertible,
    lecture_sample_4_matrix_equation,
    self_posed_basic,
    self_posed_ml_normal_equation,
)


def test_lecture_sample_1_inverse():
    A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)
    inv_A = lecture_sample_1_inverse_3x3()
    assert np.allclose(inv_A, np.linalg.inv(A))


def test_lecture_sample_2_rank():
    assert lecture_sample_2_rank_3x5() == 2


def test_lecture_sample_3_param_m():
    res = lecture_sample_3_param_m_invertible()
    assert res["singular_m"] == [-2.0, 1.0]
    assert np.isclose(res["checks"]["m=1"], 0.0)
    assert np.isclose(res["checks"]["m=-2"], 0.0)
    assert np.isclose(res["checks"]["m=0"], -2.0)
    assert np.isclose(res["checks"]["m=2"], -4.0)


def test_lecture_sample_4_equation_and_diag_power():
    res = lecture_sample_4_matrix_equation()
    A = np.array([[1.0, 2.0], [0.0, 1.0]])
    B = np.array([[2.0, 3.0], [1.0, 1.0]])
    X = res["X"]
    assert np.allclose(X, np.array([[-3.0, 5.0], [-1.0, 2.0]]))
    assert np.allclose((X - A) @ A.T, B)
    assert np.allclose(res["D_pow4"], np.diag([16.0, 81.0, 0.0625]))


def test_benchmark_determinant_runtime_runs():
    rows = benchmark_determinant_runtime(sizes=(3, 5, 7))
    assert len(rows) == 3
    for row in rows:
        assert row["abs_diff"] < 1e-10
    assert rows[-1]["t_triangular_ms"] < rows[-1]["t_laplace_ms"]


def test_self_posed_basic_4x4_systems():
    res = self_posed_basic()
    assert res["unique"]["status"] == "unique"
    assert np.allclose(res["unique"]["solution"], np.array([1.0, 2.0, 3.0, 4.0]))
    assert res["inconsistent"]["status"] == "inconsistent"
    assert res["inconsistent"]["solution"] is None
    assert res["infinite"]["status"] == "infinite"
    assert res["infinite"]["rank_A"] == 3 and res["infinite"]["rank_Ab"] == 3


def test_self_posed_ml_normal_equation_matches_lstsq():
    res = self_posed_ml_normal_equation()
    w_oracle, *_ = np.linalg.lstsq(res["X"], res["y"], rcond=None)
    assert np.allclose(res["w_hat"], w_oracle, atol=1e-8)
