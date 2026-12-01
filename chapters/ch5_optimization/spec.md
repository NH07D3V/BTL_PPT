# Spec Chương 5: Các bài toán tối ưu

> Đặc tả chi tiết cho `src/mlmath/ch5.py`. Được dùng `scipy.optimize.linprog` / `cvxopt` cho LP và QP; cấm dùng `scipy.optimize.minimize` thay cho GD/Newton tự cài.

---

## 1. Đặc tả các hàm bắt buộc (`mlmath.ch5`)

### Spec 5.1: Kiểm tra tính lồi (`check_convexity_sampling`, `check_convexity_hessian`)
- **Mục tiêu:** Kiểm tra hàm lồi bằng bất đẳng thức Jensen $f(\theta x + (1-\theta)y) \le \theta f(x) + (1-\theta)f(y)$ và bằng điều kiện bậc hai $H(x) \succeq 0$ (tái sử dụng `mlmath.ch3.numerical_hessian` + trị riêng / tiêu chuẩn Sylvester từ `mlmath.ch2`).
- **Yêu cầu thử nghiệm:** Thử trên **ít nhất 6 hàm** gồm lồi, lồi chặt và không lồi.

### Spec 5.2: Quy hoạch tuyến tính (`solve_lp`, `verify_lp_constraints`)
- **Mục tiêu:** Mô hình hóa bài toán thực tế về dạng chuẩn, giải bằng `scipy.optimize.linprog` (hoặc `cvxopt`), và xác nhận nghiệm thỏa mọi ràng buộc ($A_{ub} x \le b_{ub}$, $A_{eq} x = b_{eq}$, $x \ge 0$).

### Spec 5.3: Gradient Descent & Phương pháp Newton (`gradient_descent`, `newton_method`)
- **Mục tiêu:** Cài đặt GD hỗ trợ bước cố định (`constant`), bước giảm dần (`decay`), `backtracking` line search (Armijo) và `momentum`; cài Newton $x_{k+1} = x_k - H(x_k)^{-1} \nabla f(x_k)$ (giải hệ bằng `mlmath.ch1.solve_linear_gj`).
- **Trường hợp biên:** Kiểm tra tràn số / phân kỳ khi `lr` quá lớn; dừng khi $\|\nabla f(x_k)\|_2 < \text{tol}$ hoặc đạt `max_iter`.
- **Trực quan hóa:** Vẽ đường đồng mức cùng quỹ đạo hội tụ và so sánh số vòng lặp trong `notebooks/visualizations.py`.

### Spec 5.4: Tối ưu có ràng buộc (`lagrange_quadratic_equality`, `nearest_point_polytope`)
- **Mục tiêu:** Giải bài toán có ràng buộc đẳng thức bằng hệ KKT nhân tử Lagrange; và bài toán QP tìm điểm gần nhất trên đa diện lồi $\{x : Gx \le h\}$ (CVXOPT hoặc Projected GD / Frank–Wolfe).
- **Oracle:** Đối chiếu nghiệm giải tích tính tay và `scipy.optimize.minimize` (SLSQP/trust-constr).

---

## 2. Đề mẫu từ bài giảng (`chapters/ch5_optimization/src/exercises.py`)
1. **Bài nhà xuất bản:** chuyển 800 cuốn tới A, 600 tới B từ kho C (1000) và D (800); đơn giá `[50, 80, 100, 40]` nghìn đồng.
2. Bài cắt thanh vật liệu sao cho tổng phần dư nhỏ nhất.
3. Bài vận tải cân bằng và vận tải mở (thêm trạm phát hoặc trạm thu giả).
4. Bài đường đi ngắn nhất từ vị trí con thuyền tới đảo trong vùng đa giác lồi (QP).

---

## 3. Hai bài tập tự đặt

### Bài 5.1 (Cơ bản): LP 2 biến & kiểm tra tính lồi
- **Đầu vào cụ thể:**
  - LP: $\max 40x_1 + 30x_2$ với ràng buộc $x_1 + x_2 \le 12$, $2x_1 + x_2 \le 16$, $x_1, x_2 \ge 0$.
  - Kiểm tra lồi: $f_{\text{conv}}(x) = 2x_1^2 + x_2^2 + e^{0.3 x_1}$ và $f_{\text{nonconv}}(x) = x_1^3 - 3x_1 x_2$ tại bộ điểm thử `[[0, 0], [1, 1], [-1, 0.5]]`.
- **Đáp án & Oracle đối chiếu:** Điểm đỉnh tối ưu giải tích $x^* = (4, 8)$, giá trị mục tiêu cực đại $400.0$ (khớp `scipy.optimize.linprog`); $f_{\text{conv}}$ đạt `True` trên cả `check_convexity_sampling` và `check_convexity_hessian`, $f_{\text{nonconv}}$ đạt `False`.

### Bài 5.2 (Ứng dụng ML): Huấn luyện Logistic Regression có chính quy hóa L2 bằng GD và Newton (nối Ch3 + Ch5)
- **Dữ liệu đầu vào cụ thể:** Sinh $n=120$ mẫu, $d=3$ (`X = [1, x1, x2]`, `seed=42`) từ mô hình xác suất logistic với $w_{\text{true}} = (0.5, 1.8, -1.5)^T$, hệ số phạt $L_2$ $\lambda = 0.05$, khởi tạo $w_0 = (0, 0, 0)^T$. Dùng `mlmath.ch3.grad_logistic_loss` kết hợp `gradient_descent` (`backtracking=True, tol=1e-7`) và `newton_method` (`tol=1e-8`, Hessian giải tích tính qua `mlmath.ch1.mat_mul`, `mat_transpose`).
- **Đáp án & Oracle đối chiếu:** `newton_method` hội tụ sau **4 bước**, `gradient_descent` sau **99 bước** về $w^* \approx (0.34096891, 1.09016976, -0.74941277)^T$ với loss `0.536578`, sai khác tối đa `1.46e-08` so với oracle `scipy.optimize.minimize(..., method="BFGS", options={"gtol": 1e-10})`.
