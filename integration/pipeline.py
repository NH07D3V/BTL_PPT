"""Phần C1: Khung Mini-Pipeline ML tích hợp từ `mlmath.ch1` đến `mlmath.ch6`."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def run_mini_pipeline(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_test: ArrayLike,
    y_test: ArrayLike,
    *,
    n_components: int = 2,
    lr: float = 0.1,
    lam: float = 0.01,
    max_iter: int = 500,
) -> dict[str, Any]:
    """Chạy luồng Standardize -> PCA (Ch2) -> Logistic GD (Ch3+Ch5) -> CI đánh giá (Ch6)."""
    raise NotImplementedError("TODO (Phần C1): Cài đặt sau khi hoàn thành Chương 1–6.")
