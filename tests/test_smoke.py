"""Smoke tests kiểm tra cấu trúc package `mlmath` và các hàm tiện ích `mlmath.utils`.

Tệp này tương thích cả với `pytest` và `python -m unittest`.
"""

import unittest
import numpy as np

import mlmath
from mlmath import utils


class TestPackageAndUtils(unittest.TestCase):
    def test_submodules_importable(self):
        for name in ("utils", "pilot", "ch1", "ch2", "ch3", "ch4", "ch5", "ch6"):
            self.assertTrue(hasattr(mlmath, name), f"Thiếu submodule {name}")

    def test_as_float_array_does_not_mutate_input(self):
        orig = np.array([[1, 2], [3, 4]], dtype=np.int64)
        copied = utils.as_float_array(orig, ndim=2, name="A")
        copied[0, 0] = 999.0
        self.assertEqual(orig[0, 0], 1)
        self.assertEqual(copied.dtype, np.float64)

    def test_as_float_array_rejects_empty_and_nan(self):
        with self.assertRaises(ValueError):
            utils.as_float_array([])
        with self.assertRaises(ValueError):
            utils.as_float_array([1.0, np.nan])

    def test_validate_square_matrix(self):
        sq = utils.validate_square_matrix([[1, 2], [3, 4]])
        self.assertEqual(sq.shape, (2, 2))
        with self.assertRaises(ValueError):
            utils.validate_square_matrix([[1, 2, 3], [4, 5, 6]])

    def test_relative_error(self):
        err = utils.relative_error([1.0, 2.0], [1.0, 2.0])
        self.assertEqual(err, 0.0)
        err2 = utils.relative_error([1.0 + 1e-7, 2.0], [1.0, 2.0])
        self.assertLess(err2, 1e-6)


if __name__ == "__main__":
    unittest.main()
