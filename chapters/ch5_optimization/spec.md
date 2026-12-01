# Spec Chương 5: Các bài toán tối ưu

## 1. Các hàm cài đặt bắt buộc (trong `src/mlmath/ch5.py`)
- **Kiểm tra tính lồi:** `check_convexity_sampling` (Jensen) và `check_convexity_hessian` (dùng `mlmath.ch3.numerical_hessian` + `mlmath.ch2`). Thử ít nhất **6 hàm** (lồi, lồi chặt, không lồi).
- **Quy hoạch tuyến tính (LP):** `solve_lp` mô hình hóa $\ge 2$ bài toán thực tế về dạng chuẩn, giải bằng `scipy.optimize.linprog` (hoặc `cvxopt`) và kiểm tra nghiệm thỏa mọi ràng buộc.
- **Gradient Descent & Newton:** `gradient_descent` (bước cố định, bước giảm dần, backtracking line search, momentum) và `newton_method`; vẽ đường đồng mức + quỹ đạo hội tụ trong `notebooks/`.
- **Tối ưu có ràng buộc đẳng thức (Lagrange):** `lagrange_quadratic_equality` đối chiếu nghiệm giải tích và nghiệm số.
- **Quy hoạch toàn phương (QP):** `nearest_point_polytope` tìm điểm gần nhất trên đa diện lồi $\{x : Gx \le h\}$ (CVXOPT hoặc Projected GD / Frank–Wolfe).
  - *Ràng buộc:* Cấm dùng `scipy.optimize.minimize` hay `sklearn` thay cho GD / Newton tự cài.

## 2. Oracle kiểm chứng
- Đối chiếu nghiệm LP với `scipy.optimize.linprog` / tính tay.
- Đối chiếu nghiệm GD / Newton với nghiệm đóng hoặc `scipy.optimize.minimize`; kiểm tra $\|\nabla f(x_k)\| \to 0$ và $f(x_k)$ giảm đơn điệu.

## 3. Đề mẫu từ bài giảng
1. **Bài nhà xuất bản:** 800 cuốn tới A, 600 cuốn tới B từ kho C (1000) và D (800); đơn giá `[50, 80, 100, 40]` nghìn đồng.
2. Bài cắt thanh vật liệu sao cho tổng phần dư nhỏ nhất.
3. Bài vận tải cân bằng và vận tải mở (thêm điểm phát/thu giả).
4. Bài đường đi ngắn nhất từ con thuyền tới đảo trong vùng đa giác lồi (QP).

## 4. Hai bài tập tự đặt
### Bài 5.1 (Cơ bản): `[LP 2 biến kèm đồ thị vùng chấp nhận; 1 hàm lồi + 1 hàm không lồi]`
- **Đầu vào & Oracle:** `[...]`

### Bài 5.2 (Ứng dụng ML): `[Huấn luyện Logistic Regression có chính quy hóa L2 bằng GD (Ch5 + Ch3) và Newton, đối chiếu scipy.optimize.minimize / sklearn]`
- **Dữ liệu & Oracle:** `[...]`
