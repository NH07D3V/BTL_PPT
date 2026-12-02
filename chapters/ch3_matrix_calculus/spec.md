# Spec Chương 3: Giải tích ma trận

> Bám sát mẫu đặc tả Mục 9.4 cho `src/mlmath/ch3.py`.

---

## 1. Spec chuẩn: `numerical_gradient` (theo Mẫu Mục 9.4)
- **Mục tiêu:** Tính xấp xỉ gradient của $f: \mathbb{R}^n \to \mathbb{R}$ bằng sai phân trung tâm.
- **Công thức:** $\frac{\partial f}{\partial x_i} \approx \frac{f(x + \delta e_i) - f(x - \delta e_i)}{2\delta}$. Sai số cắt cụt là $O(\delta^2)$ nếu $f$ có đạo hàm riêng bậc ba liên tục trong lân cận $x$.
- **Đầu vào:** `f` (`Callable`, nhận mảng shape `(n,)`, trả số thực); `x` (shape `(n,)`, `float64`); `delta` (mặc định `1e-5`).
- **Đầu ra:** Mảng shape `(n,)`, `float64`.
- **Ràng buộc:** Chỉ dùng NumPy; **không sửa mảng `x` truyền vào**; có type hint và docstring; cấm autograd (`torch.autograd`, `jax.grad`, `sympy.diff`).
- **Trường hợp biên:** `n = 1`; `x` chứa số `0`; `f` trả về kiểu `int`; `delta <= 0` (`ValueError`).
- **Oracle kiểm chứng:**
  1. $f(x) = a^T x \implies \nabla f = a$.
  2. $f(x) = x^T A x \implies \nabla f = (A + A^T) x$.
  3. $f(x) = \|Ax - b\|_2^2 \implies \nabla f = 2 A^T (Ax - b)$.
- **Tiêu chí xong (Definition of Done):** Sai số tương đối $< 10^{-6}$ trên 3 oracle; test pass; đã tự giải thích lại được vì sao dùng sai phân trung tâm thay vì sai phân tiến.

---

## 2. Đặc tả các hàm còn lại (`mlmath.ch3`)

### Spec 3.2: Sai phân tiến, Jacobian & Hessian số (`numerical_gradient_forward`, `numerical_jacobian`, `numerical_hessian`)
- **Mục tiêu:** Tính gần đúng đạo hàm bậc 1 bằng sai phân tiến, ma trận Jacobian $(m \times n)$ và ma trận Hessian $(n \times n)$ của hàm nhiều biến. Sai số cắt cụt của sai phân tiến là $O(\delta)$ nếu $f$ có đạo hàm riêng bậc hai liên tục trong lân cận điểm lấy đạo hàm.
- **Thực nghiệm:** Vẽ sai số theo $\delta \in [10^{-12}, 10^{-1}]$ trên thang log-log (`notebooks/visualizations.py`) để quan sát các bậc $O(\delta)$ và $O(\delta^2)$ khi sai số cắt cụt chiếm ưu thế, cùng hiện tượng triệt tiêu số học khi $\delta$ quá nhỏ.
- **Oracle:** Với $f(x)=x^3$ tại $x=1$, hai thương sai phân tiến và trung tâm trừ $f'(1)=3$ lần lượt bằng $3\delta+\delta^2$ và $\delta^2$ trong số học chính xác. Kiểm tra cả hai công thức tại $\delta=0.125$ và $\delta=0.0625$. Đối chiếu Jacobian và Hessian với SymPy `Matrix.jacobian` và `sympy.hessian`.

### Spec 3.3: Bảng đạo hàm giải tích (`DERIVATIVE_TABLE` $\ge 8$ hàm) + Quy tắc chuỗi/tích
- **Các hàm:** `grad_linear`, `jacobian_linear_map`, `grad_quadratic`, `grad_least_squares`, `grad_trace_AX`, `grad_trace_XTAX`, `grad_bilinear_matrix`, `grad_frobenius_sq`, `grad_det`, `chain_rule_jacobian`, `product_rule_grad`.
- **Oracle:** Kiểm tra tự động toàn bộ bảng đạo hàm bằng `numerical_gradient` (`rtol < 1e-6`) và SymPy.

### Spec 3.4: Taylor & Loss ML (`taylor_first_order`, `taylor_second_order`, `grad_ridge_loss`, `hess_ridge_loss`, `grad_logistic_loss`)
- **Ràng buộc ổn định số học:** Trong `grad_logistic_loss`, dùng tính sigmoid ổn định tránh overflow khi $z = Xw$ rất âm/dương; ghi rõ quy ước có chia cho `n` hay không.
- **Oracle:** `numerical_gradient`, `numerical_hessian`, kiểm tra Hessian Ridge xác định dương bằng `mlmath.ch2.is_positive_definite_sylvester`.

---

## 3. Đề mẫu từ bài giảng (`chapters/ch3_matrix_calculus/src/exercises.py`)
1. $f(x_1, x_2) = x_1^2 - 2x_1 x_2 + 2x_2^2$: tính gradient và Hessian, kiểm tra bằng số.
2. $f(x, y, z) = (y, z, x)^T$ và $g(x, y, z) = (x+z, y-z)^T$: tính $\nabla_x g(f(x))$ bằng quy tắc chuỗi.
3. Quy tắc tích cho $f(x)^T g(x)$ với $f, g$ là hàm vector.
4. $\nabla \|Ax - b\|^2 = 2A^T(Ax - b)$ và $\nabla \|X\|_F^2 = 2X$.

---

## 4. Hai bài tập tự đặt

### Bài 3.1 (Cơ bản): Hàm của ma trận $3\times 3$ $h(X) = \operatorname{tr}(X^T A X) + \det(X)$
- **Đầu vào cụ thể:** $A$ đối xứng dương $3\times 3$, $X = R + 2.5 I_3$ (`default_rng(11)`).
- **Yêu cầu:** Tính $\nabla_X h(X) = (A + A^T)X + \det(X)(X^{-1})^T$ bằng `grad_trace_XTAX` và `grad_det`.
- **Đáp án & Oracle đối chiếu:** Sai phân trung tâm `numerical_gradient` trên vector duỗi `X.ravel()` (`rtol < 1e-5`).

### Bài 3.2 (Ứng dụng ML): Gradient & Hessian của Ridge loss và Gradient Logistic loss
- **Dữ liệu đầu vào cụ thể:** $X \in \mathbb{R}^{25 \times 4}$, $y_{\text{reg}}, y_{\text{bin}}$, `default_rng(42)`, hệ số chính quy hóa $\lambda = 0.5$.
- **Yêu cầu:** Tính `grad_ridge_loss`, `hess_ridge_loss` (xác nhận xác định dương bằng `mlmath.ch2.is_positive_definite_sylvester`), và `grad_logistic_loss`.
- **Đáp án & Oracle đối chiếu:** `numerical_gradient` với sai số tương đối $< 10^{-6}$.
