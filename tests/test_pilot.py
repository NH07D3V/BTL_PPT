"""Tests cho Phần A7 Pilot (`mlmath.pilot.pilot_matmul`)."""

import numpy as np
import pytest

from mlmath.pilot import pilot_matmul


def test_pilot_matmul_hand_calculated():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0, 6.0], [7.0, 8.0]])
    expected = np.array([[19.0, 22.0], [43.0, 50.0]])
    assert np.allclose(pilot_matmul(A, B), expected)


@pytest.mark.parametrize("shape_a,shape_b", [((1, 1), (1, 1)), ((2, 3), (3, 4)), ((4, 2), (2, 5))])
def test_pilot_matmul_matches_numpy_oracle(shape_a, shape_b):
    rng = np.random.default_rng(42)
    A = rng.normal(size=shape_a)
    B = rng.normal(size=shape_b)
    A_orig = A.copy()
    B_orig = B.copy()

    res = pilot_matmul(A, B)
    assert np.allclose(res, A @ B)
    assert np.array_equal(A, A_orig), "Không được sửa mảng A đầu vào!"
    assert np.array_equal(B, B_orig), "Không được sửa mảng B đầu vào!"


def test_pilot_matmul_algebraic_properties():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(4, 2))
    C = rng.normal(size=(2, 3))

    assert np.allclose(pilot_matmul(A, np.eye(4)), A)
    left = pilot_matmul(pilot_matmul(A, B), C)
    right = pilot_matmul(A, pilot_matmul(B, C))
    assert np.allclose(left, right)


def test_pilot_matmul_invalid_shapes_and_values():
    with pytest.raises(ValueError):
        pilot_matmul(np.ones((2, 3)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        pilot_matmul(np.ones((3,)), np.ones((3, 1)))
    with pytest.raises(ValueError):
        pilot_matmul([], [[1.0]])
    with pytest.raises(ValueError):
        pilot_matmul([[1.0, np.nan]], [[1.0], [2.0]])
