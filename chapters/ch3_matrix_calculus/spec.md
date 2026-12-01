# Spec Chương 3: Giải tích ma trận

## 1. Các hàm cài đặt bắt buộc (trong `src/mlmath/ch3.py`)
- **Đạo hàm số:** `numerical_gradient_forward` ($o(\delta)$), `numerical_gradient` ($o(\delta^2)$), `numerical_jacobian`, `numerical_hessian` + vẽ đồ thị sai số theo $\delta \in [10^{-12}, 10^{-1}]$ trên thang log.
- **Bảng đạo hàm giải tích ($\ge 8$ hàm):** `grad_linear`, `jacobian_linear_map`, `grad_quadratic`, `grad_least_squares`, `grad_trace_AX`, `grad_trace_XTAX`, `grad_bilinear_matrix`, `grad_frobenius_sq`, `grad_det`.
- **Taylor bậc 1 & 2:** `taylor_first_order`, `taylor_second_order` + đồ thị sai số xấp xỉ khi $x \to x_0$.
- **Gradient/Hessian ML:** `grad_ridge_loss`, `hess_ridge_loss`, `grad_logistic_loss`.
  - *Ràng buộc:* Cấm `torch.autograd`, `jax.grad`, `sympy.diff` trong thân hàm cài đặt.

## 2. Oracle kiểm chứng
- Sai số tương đối giữa đạo hàm giải tích và sai phân trung tâm (`delta = 1e-5`) nhỏ hơn `1e-6`.
- Đối chiếu SymPy (`sympy.diff`, `Matrix.jacobian`, `hessian`) trong file test.

## 3. Đề mẫu từ bài giảng
1. $f(x_1, x_2) = x_1^2 - 2 x_1 x_2 + 2 x_2^2$: tính gradient và Hessian, kiểm tra bằng số.
2. $f(x, y, z) = (y, z, x)^T$ và $g(x, y, z) = (x+z, y-z)^T$: kiểm chứng $\nabla_x g(f(x))$ bằng quy tắc chuỗi.
3. Quy tắc tích cho $f(x)^T g(x)$ với $f, g$ là hàm vector.
4. $\nabla \|Ax - b\|^2 = 2A^T(Ax - b)$ và $\nabla \|X\|_F^2 = 2X$.

## 4. Hai bài tập tự đặt
### Bài 3.1 (Cơ bản): `[Hàm ma trận 3x3 hoặc hàm hợp nhiều lớp]`
- **Đầu vào & Oracle:** `[...]`

### Bài 3.2 (Ứng dụng ML): `[Gradient & Hessian của hàm mất mát Ridge L(w) = ||Xw - y||^2 + lambda ||w||^2, kiểm tra Hessian xác định dương bằng Ch2; hoặc gradient Logistic/Softmax]`
- **Dữ liệu & Oracle:** `[...]`
