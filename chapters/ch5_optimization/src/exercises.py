"""Bài giải đề mẫu bài giảng và 2 bài tự đặt Chương 5."""

from __future__ import annotations

import numpy as np

from mlmath.ch5 import (
    gradient_descent,
    nearest_point_polytope,
    newton_method,
    solve_lp,
)


def lecture_sample_1_publisher_lp() -> dict:
    """Đề mẫu 1: Bài nhà xuất bản (800->A, 600->B; kho C 1000, D 800; đơn giá 50,80,100,40)."""
    c = [50.0, 80.0, 100.0, 40.0]
    A_ub = [[1, 1, 0, 0], [0, 0, 1, 1]]
    b_ub = [1000.0, 800.0]
    A_eq = [[1, 0, 1, 0], [0, 1, 0, 1]]
    b_eq = [800.0, 600.0]
    return solve_lp(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq)


def lecture_sample_2_cutting_stock() -> dict:
    """Đề mẫu 2: Bài cắt thanh vật liệu sao cho tổng phần dư nhỏ nhất."""
    raise NotImplementedError("TODO (Ch5): Lập mô hình biến phương án cắt & giải bằng solve_lp.")


def lecture_sample_3_open_transportation() -> dict:
    """Đề mẫu 3: Bài vận tải cân bằng và vận tải mở (thêm điểm phát/thu giả)."""
    raise NotImplementedError("TODO (Ch5): Cài đặt bài toán vận tải mở.")


def lecture_sample_4_boat_to_island_qp() -> dict:
    """Đề mẫu 4: Đường đi ngắn nhất từ con thuyền tới đảo trong vùng đa giác lồi."""
    raise NotImplementedError("TODO (Ch5): Dùng nearest_point_polytope.")


def self_posed_basic() -> None:
    """Bài tự đặt 5.1 (Cơ bản): LP 2 biến kèm vẽ vùng chấp nhận + kiểm tra 1 hàm lồi, 1 hàm không lồi."""
    raise NotImplementedError("TODO (Ch5): Bài tự đặt cơ bản.")


def self_posed_ml_logistic_gd_newton() -> None:
    """Bài tự đặt 5.2 (Ứng dụng ML): Huấn luyện Logistic Regression L2 bằng GD và Newton."""
    raise NotImplementedError("TODO (Ch5): Nối mlmath.ch3.grad_logistic_loss với gradient_descent/newton_method.")
