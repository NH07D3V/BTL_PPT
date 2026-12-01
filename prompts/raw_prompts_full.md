# Kho lưu trữ Nguyên văn Prompt đầy đủ (`prompts/raw_prompts_full.md`)

> **Sinh viên thực hiện:** Nguyễn Lê Gia Huy — MSSV: `038207000704`  
> **Mục đích:** Lưu giữ bản nguyên văn không rút gọn của toàn bộ **18 prompt** trong quá trình thực hiện Bài tập lớn (từ Pilot Phần A7 → Chương 1–6 → Phần C1), đối ứng 1–1 với nhật ký phân tích và kiểm chứng tại [PROMPT_LOG.md](../PROMPT_LOG.md).

---

## [Pilot-01] Pilot A7 — Nhân hai ma trận `pilot_matmul`

```text
Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt quy tắc trong @flow/RULES.md.

Bối cảnh:
Tôi đang thực hiện bước Pilot (Phần A7) bằng cách cài đặt hàm `pilot_matmul(A, B)` trong `src/mlmath/pilot.py` bằng Python 3.10+ và NumPy.
- CẤM DÙNG: `@`, `np.dot`, `np.matmul`, `np.einsum`.
- ĐƯỢC TÁI SỬ DỤNG: `mlmath.utils.as_float_array`.

Bài toán:
- Công thức: c_ij = sum_{k=0}^{p-1} a_ik * b_kj với A shape (m, p) và B shape (p, n).
- Đầu vào: A (ArrayLike 2D), B (ArrayLike 2D).
- Đầu ra: ma trận C dạng NDArray[np.float64] shape (m, n), tuyệt đối không làm thay đổi A, B đầu vào.
- Trường hợp biên cần xử lý:
  1. Ma trận 1x1 và ma trận chữ nhật (2x3 nhân 3x4).
  2. Mảng không phải 2D, mảng rỗng, chứa NaN/Inf, hoặc số cột A != số hàng B thì phải raise ValueError rõ ràng.

Yêu cầu:
- Type hint đầy đủ, docstring nêu rõ công thức toán, Args (kèm shape), Returns (kèm shape), Raises và độ phức tạp O(m * p * n).
- Định dạng đầu ra mong muốn: chỉ viết đúng 1 hàm `pilot_matmul` này.

Trước khi viết mã: nêu các bước thuật toán, giả định về chiều ma trận và rủi ro lỗi số học/shape hay gặp.
Sau khi viết mã: đề xuất 5 test case độc lập (gồm ví dụ tính tay, oracle A @ B, tính chất A @ I = A, và 2 trường hợp biên lỗi).
```

## [Ch1-01] Chương 1 Cụm 1 — 5 phép toán ma trận cơ bản (`Spec 1.1`)

```text
Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt @flow/RULES.md và @chapters/ch1_linear_algebra/spec.md (Spec 1.1).

Bối cảnh: Tôi bắt đầu cài đặt Chương 1 trong `src/mlmath/ch1.py`.
- CẤM DÙNG: `@`, `np.dot`, `np.matmul`, `np.einsum`, `.T`, `np.transpose`, `np.linalg.matrix_power`.
- ĐƯỢC TÁI SỬ DỤNG: `mlmath.utils` (`as_float_array`, `as_numeric_array`, `validate_square_matrix`).

Bài toán: Cài đặt 5 hàm phép toán ma trận theo Spec 1.1:
1. `mat_transpose(A)`
2. `mat_conjugate_transpose(A)` (hỗ trợ cả ma trận thực và phức)
3. `mat_add(A, B)`
4. `mat_mul(A, B)` theo công thức c_ij = sum_k a_ik * b_kj
5. `mat_power(A, k)` (k = 0 trả về I_n, k < 0 raise ValueError, dùng lũy thừa nhị phân O(n^3 log k))

Yêu cầu: Type hint đầy đủ, docstring nêu công thức & độ phức tạp, tuyệt đối không sửa mảng đầu vào in-place.
Trước khi viết mã: nêu thuật toán từng hàm, giả định và các trường hợp biên.
Sau khi viết mã: đề xuất bộ test case độc lập đối chiếu `A @ B`, `A.conj().T`, `np.linalg.matrix_power` và các ca biên lỗi.
```

## [Ch1-02] Chương 1 Cụm 2 — Nhận dạng ma trận & Định thức (`Spec 1.2 & 1.3`)

```text
Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt @flow/RULES.md và @chapters/ch1_linear_algebra/spec.md (Spec 1.2 & Spec 1.3).

Bối cảnh: Tôi tiếp tục cài đặt Cụm 2 Chương 1 trong `src/mlmath/ch1.py`.
- CẤM DÙNG: `np.linalg.det`, `scipy.linalg.lu`, `@`, `np.dot`, `np.matmul`, `.T`.
- ĐƯỢC TÁI SỬ DỤNG: `mlmath.utils` (`as_float_array`, `as_numeric_array`, `validate_square_matrix`) và `mat_conjugate_transpose` / `mat_transpose` trong `ch1.py`.

Bài toán: Cài đặt 3 hàm:
1. `classify_matrix(A, tol=1e-9) -> dict[str, bool]`: kiểm tra `square`, `row_echelon`, `upper_triangular`, `lower_triangular`, `diagonal`, `identity`, `symmetric`, `hermitian`. Lưu ý ma trận chữ nhật vẫn kiểm tra được `row_echelon`, còn các tính chất ma trận vuông trả về `False` nếu không vuông.
2. `det_laplace(A) -> float`: định thức bằng khai triển Laplace đệ quy O(n!).
3. `det_triangular(A, tol=1e-12) -> float`: định thức bằng biến đổi sơ cấp đưa về dạng tam giác trên O(n^3), nhớ theo dõi dấu (-1)^s khi đổi chỗ hai hàng (chọn pivot khác 0 theo cột bằng |pivot| lớn nhất, nếu cột dưới đường chéo đều <= tol thì det = 0.0).

Yêu cầu: Type hint đầy đủ, docstring nêu công thức & độ phức tạp, tuyệt đối không sửa A in-place.
Trước khi viết mã: nêu thuật toán từng hàm, giả định và rủi ro sai dấu / pivot = 0 / mất ổn định số học.
Sau khi viết mã: đề xuất 5 test case độc lập (gồm ma trận chữ nhật bậc thang, ma trận Hermitian phức, n=1, ma trận cần đổi hàng, và det(AB) = det(A)det(B)).
```

## [Ch1-03] Chương 1 Cụm 3 — RREF, Hạng, Nghịch đảo & Giải hệ (`Spec 1.4`)

```text
Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt @flow/RULES.md và @chapters/ch1_linear_algebra/spec.md (Spec 1.4).

Bối cảnh: Tôi cài đặt Cụm 3 (cuối) của `src/mlmath/ch1.py`.
- CẤM DÙNG: `np.linalg.inv`, `np.linalg.solve`, `np.linalg.matrix_rank`, `np.linalg.det`, `@`, `np.dot`, `np.matmul`, `.T`.
- ĐƯỢC TÁI SỬ DỤNG: `mlmath.utils` (`as_float_array`, `validate_square_matrix`, `validate_vector`) và các hàm đã cài trong `ch1.py` (`det_triangular`, `mat_transpose`, `mat_mul`).

Bài toán: Cài đặt 6 hàm sau theo Spec 1.4:
1. `rref(A, tol=1e-12) -> tuple[NDArray[np.float64], list[int]]`: đưa A (m x n) về dạng bậc thang rút gọn bằng Gauss-Jordan có partial pivoting, trả về (R, pivot_cols).
2. `matrix_rank(A, tol=1e-12) -> int`: đếm số cột pivot từ `rref`.
3. `inverse_gj(A, tol=1e-12) -> NDArray[np.float64]`: tìm A^{-1} bằng Gauss-Jordan trên (A | I) có partial pivoting; báo `ValueError("Ma trận suy biến, không khả nghịch.")` khi pivot <= tol.
4. `adjugate(A) -> NDArray[np.float64]`: tính ma trận phụ hợp adj(A) = C^T (dùng `det_triangular` cho phần bù đại số để tránh O(n!)).
5. `inverse_adj(A, tol=1e-12) -> NDArray[np.float64]`: tính A^{-1} = adj(A) / det(A), báo `ValueError` khi |det(A)| <= tol.
6. `solve_linear_gj(A, b, tol=1e-12) -> dict[str, Any]`: giải Ax = b bằng `rref` trên ma trận mở rộng (A | b), trả về `status` (`"unique"` | `"infinite"` | `"inconsistent"`), `solution` (nghiêm riêng cho `"infinite"` khi đặt ẩn tự do = 0, `None` nếu vô nghiệm), `rank_A`, `rank_Ab`.

Yêu cầu: Type hint đầy đủ, docstring rõ công thức & độ phức tạp, không sửa A, b in-place.
Trước khi viết mã: nêu thuật toán và các rủi ro (pivot = 0, hệ vô nghiệm/vô số nghiệm, ma trận 1x1).
Sau khi viết mã: đề xuất 5 test case độc lập.
```

## [Ch1-04] Chương 1 — Đề mẫu bài giảng, Benchmark & 2 Bài tự đặt (`exercises.py`)

```text
Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt @flow/RULES.md và @chapters/ch1_linear_algebra/spec.md.

Bối cảnh: Tôi đã cài xong toàn bộ hàm lõi trong `src/mlmath/ch1.py`. Bây giờ tôi muốn hoàn thiện phần bài tập & hồ sơ Chương 1 trong:
- `chapters/ch1_linear_algebra/src/exercises.py`
- `chapters/ch1_linear_algebra/tests/test_ch1_exercises.py`

Yêu cầu cài đặt (chỉ gọi lại các hàm trong `mlmath.ch1`, KHÔNG viết lại thuật toán hay gọi `np.linalg.inv`/`solve` trong phần tự giải):
1. Hoàn thiện 4 đề mẫu bài giảng trong `exercises.py`:
   - Đề mẫu 1: nghịch đảo ma trận 3x3 bài giảng (det = 2).
   - Đề mẫu 2: hạng ma trận 3x5 bất kỳ tự chọn cụ thể.
   - Đề mẫu 3: khảo sát tham số m để ma trận 3x3 chứa m khả nghịch (tính det(A(m)) bằng SymPy đối chiếu nghiệm m và kiểm tra bằng `det_triangular` tại một vài giá trị m).
   - Đề mẫu 4: giải phương trình ma trận (X - A) A^T = B (suy ra X = B (A^T)^{-1} + A dùng `mat_transpose`, `inverse_gj`, `mat_mul`, `mat_add`) và tính A^k của một ma trận đường chéo 3x3.
2. Hoàn thiện `benchmark_determinant_runtime` đo thời gian `det_laplace` vs `det_triangular` cho n = 3, 5, 7, 8, 9.
3. Hoàn thiện 2 bài tự đặt (cập nhật cả số liệu vào `chapters/ch1_linear_algebra/spec.md`):
   - `self_posed_basic`: khảo sát 1 hệ phương trình tuyến tính 4x4 (và biến thể vô nghiệm / vô số nghiệm) bằng `solve_linear_gj`.
   - `self_posed_ml_normal_equation`: tạo dữ liệu hồi quy tuyến tính (n=30, d=3, seed=42), thêm cột bias 1, giải phương trình chuẩn (X^T X)w = X^T y bằng `mat_transpose`, `mat_mul`, `solve_linear_gj` (hoặc `inverse_gj`), đối chiếu trực tiếp với `np.linalg.lstsq`.
4. Viết test kiểm chứng độc lập cho tất cả các hàm trên trong `chapters/ch1_linear_algebra/tests/test_ch1_exercises.py`.

Trước khi viết mã: nêu rõ số liệu cụ thể của Đề mẫu 2, 3, 4 và 2 bài tự đặt kèm đáp án Oracle đối chiếu.
```

## [Ch2-01] Chương 2 Cụm 1 — Hệ vector, Tích vô hướng & Chuẩn (`Spec 2.1 & 2.2`)

```text
Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt @flow/RULES.md và @chapters/ch2_vector_spaces/spec.md (Spec 2.1 & Spec 2.2).

Bối cảnh: Tôi bắt đầu cài đặt Cụm 1 Chương 2 trong `src/mlmath/ch2.py`.
- CẤM DÙNG: `np.linalg.norm`, `np.linalg.matrix_rank`, `@`, `np.dot`, `np.matmul`, `.T`.
- ĐƯỢC TÁI SỬ DỤNG: `mlmath.utils` (`as_float_array`, `validate_vector`) và `mlmath.ch1.rref`.

Bài toán: Cài đặt 8 hàm sau theo Spec 2.1 & Spec 2.2:
1. `vector_system_rank(vectors, tol=1e-12) -> int`: với `vectors` shape (m, k) (mỗi cột là 1 vector), dùng `rref` đếm số cột pivot.
2. `is_linearly_independent(vectors, tol=1e-12) -> bool`: trả về `True` khi và chỉ khi `vector_system_rank(vectors, tol) == k`.
3. `extract_basis(vectors, tol=1e-12) -> NDArray[np.float64]`: dùng các chỉ số cột pivot từ `rref(vectors)` để trích đúng các cột gốc độc lập tuyến tính của `vectors` làm cơ sở (shape (m, r)).
4. `inner_product(x, y) -> float`: tích vô hướng chuẩn Euclid sum_i x_i * y_i (báo ValueError nếu khác độ dài).
5. `vec_norm_2(x) -> float`, `vec_norm_inf(x) -> float`, `vec_norm_p(x, p) -> float` (p >= 1, chuẩn hóa chia cho max|x_i| để tránh overflow), `frobenius_norm(A) -> float`.

Yêu cầu: Type hint đầy đủ, docstring rõ công thức & độ phức tạp, không sửa input in-place.
Trước khi viết mã: nêu thuật toán và mẹo tránh overflow trong `vec_norm_p`.
Sau khi viết mã: đề xuất 5 test case độc lập đối chiếu `np.linalg.matrix_rank`, `np.linalg.norm`, `np.dot` và các ca biên lỗi.
```

## [Ch2-02] Chương 2 Cụm 2 — Đổi cơ sở, Gram–Schmidt & Ánh xạ tuyến tính (`Spec 2.3 & 2.4`)

```text
Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt @flow/RULES.md và @chapters/ch2_vector_spaces/spec.md (Spec 2.3 & Spec 2.4).

Bối cảnh: Tôi tiếp tục cài đặt Cụm 2 Chương 2 trong `src/mlmath/ch2.py`.
- CẤM DÙNG: `np.linalg.qr`, `scipy.linalg.null_space`, `np.linalg.inv`, `@`, `np.dot`, `np.matmul`, `.T`.
- ĐƯỢC TÁI SỬ DỤNG: `mlmath.utils`, `mlmath.ch1` (`rref`, `inverse_gj`, `mat_mul`, `mat_transpose`) và Cụm 1 `mlmath.ch2` (`inner_product`, `vec_norm_2`, `extract_basis`).

Bài toán: Cài đặt 5 hàm sau theo Spec 2.3 & Spec 2.4:
1. `change_of_basis_matrix(B, S, tol=1e-12) -> NDArray[np.float64]`: tìm ma trận chuyển P(B -> S) theo thuật toán (B* | S*) -> (I | A) dùng `rref`, bảo đảm đẳng thức [u]_B = A @ [u]_S (báo ValueError nếu B không vuông hoặc suy biến).
2. `gram_schmidt(V, *, normalize=True, modified=False, tol=1e-12) -> NDArray[np.float64]`: trực giao hóa / trực chuẩn hóa các cột của V (hỗ trợ cả Classical GS `modified=False` và Modified GS `modified=True`, báo ValueError nếu hệ cột phụ thuộc tuyến tính).
3. `linear_map_matrix(f, domain_dim) -> NDArray[np.float64]`: từ ánh xạ tuyến tính f: R^n -> R^m lập ma trận chuẩn A (cột j = f(e_j)).
4. `linear_map_analysis(A, tol=1e-12) -> dict[str, Any]`: trả về `im_basis` (từ `extract_basis`), `ker_basis` (giải các biến tự do từ `rref(A)` thành các vector cơ sở của Ker f), `rank`, `nullity` và kiểm tra `rank + nullity == n`.
5. `change_map_basis(A, P, tol=1e-12) -> NDArray[np.float64]`: tính A' = P^{-1} A P dùng `inverse_gj` và `mat_mul`.

Yêu cầu: Type hint đầy đủ, docstring nêu công thức & độ phức tạp, không sửa input in-place.
Trước khi viết mã: nêu thuật toán và giải thích cách tránh nhầm P(B->S) với P(S->B) cũng như điểm khác nhau giữa Classical vs Modified Gram-Schmidt.
Sau khi viết mã: đề xuất 5 test case độc lập.
```

## [Ch2-03] Chương 2 Cụm 3 — Trị riêng, Chéo hóa trực giao, Sylvester & Cholesky (`Spec 2.5`)

```text
Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt @flow/RULES.md và @chapters/ch2_vector_spaces/spec.md (Spec 2.5).

Bối cảnh: Hoàn thiện Cụm 3 Chương 2 trong `src/mlmath/ch2.py`.
- CẤM DÙNG: `np.linalg.eig`, `np.linalg.eigh`, `np.linalg.cholesky`, `np.linalg.qr`, `@`, `np.dot`, `np.matmul`, `.T`.
- ĐƯỢC TÁI SỬ DỤNG: `mlmath.utils`, `mlmath.ch1` (`rref`, `det_triangular`, `mat_mul`, `mat_transpose`, `inverse_gj`) và Cụm 1–2 `mlmath.ch2`.

Bài toán: Cài đặt 7 hàm sau theo Spec 2.5:
1. `matrix_trace(A) -> float`: vết của ma trận vuông.
2. `characteristic_poly_coeffs(A) -> NDArray[np.float64]`: hệ số đa thức đặc trưng det(lambda I - A) bằng thuật toán Faddeev–LeVerrier.
3. `eigenspace_basis(A, eigenvalue, tol=1e-9) -> NDArray[np.float64]`: tìm cơ sở không gian riêng N_lambda = Ker(A - lambda I).
4. `orthogonal_diagonalize(A, *, max_iter=500, tol=1e-10) -> tuple[NDArray, NDArray]`: chéo hóa trực giao ma trận đối xứng thực bằng thuật toán quay Jacobi (xử lý được trị riêng bội).
5. `matrix_power_via_diag(A, k) -> NDArray[np.float64]`: tính A^k = P D^k P^T qua chéo hóa trực giao.
6. `is_positive_definite_sylvester(A, tol=1e-12) -> bool`: kiểm tra xác định dương bằng định thức các ma trận con chính dẫn đầu.
7. `cholesky_decomp(A, tol=1e-12) -> NDArray`: khai triển Cholesky A = L L^H cho ma trận đối xứng / Hermitian xác định dương.

Yêu cầu: Type hint đầy đủ, docstring nêu công thức & độ phức tạp, không sửa input in-place. Kiểm chứng đối chiếu `np.linalg.eigh`, `np.poly`, `np.linalg.cholesky`, tổng trị riêng = vết và tích trị riêng = định thức.
```

## [Ch2-04] Chương 2 — Đề mẫu bài giảng, PCA từ đầu, Đồ thị hình cầu đơn vị & CGS vs MGS

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ nghiêm ngặt @flow/RULES.md và @chapters/ch2_vector_spaces/spec.md.

Bối cảnh: Hoàn thiện `chapters/ch2_vector_spaces/src/exercises.py`, `chapters/ch2_vector_spaces/tests/test_ch2_exercises.py`, hàm vẽ `plot_ch2_unit_balls` trong `notebooks/visualizations.py`, và hồ sơ `spec.md`, `analysis.md`, `prompts.md`.

Yêu cầu:
1. Giải đủ 5 đề mẫu bài giảng (Gram–Schmidt hệ 3 vector, đổi cơ sở, ánh xạ f(x,y,z), chéo hóa trực giao B, xét xác định dương 2x2/3x3).
2. Bài tự đặt 2.1 (cơ bản): không gian đa thức P_2[x] và ánh xạ T(p) = p' + 2p.
3. Bài tự đặt 2.2 (ML): cài PCA từ đầu bằng `mat_transpose`, `mat_mul`, `orthogonal_diagonalize` (không dùng `np.cov`, `sklearn`), đối chiếu sai số tái tạo với `sklearn.decomposition.PCA`.
4. Đo thực nghiệm mất trực giao Classical vs Modified Gram–Schmidt trên ma trận Läuchli với epsilon = 1e-4, 1e-6, 1e-8.
5. Vẽ hình cầu đơn vị l_1, l_2, l_4, l_inf trong R^2 lưu ra `docs/ch2_unit_balls.png`.
```

## [Ch3-01] Chương 3 Lõi — Đạo hàm số, Bảng 9 đạo hàm giải tích, Taylor & Gradient ML

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ nghiêm ngặt @flow/RULES.md và @chapters/ch3_matrix_calculus/spec.md.

Bối cảnh: Cài đặt toàn bộ module `src/mlmath/ch3.py` (cấm `torch.autograd`, `jax.grad`, `sympy.diff`, `@`) và mở toàn bộ test kiểm chứng trong `tests/test_ch3.py`.

Bài toán:
1. Đạo hàm số: `numerical_gradient_forward`, `numerical_gradient` (sai phân trung tâm, không sửa input `x`, hỗ trợ `n=1`, `x` chứa `0`, `f` trả `int`), `numerical_jacobian`, `numerical_hessian`.
2. Bảng 9 đạo hàm giải tích (`DERIVATIVE_TABLE_NAMES`): `grad_linear`, `jacobian_linear_map`, `grad_quadratic`, `grad_least_squares`, `grad_trace_AX`, `grad_trace_XTAX`, `grad_bilinear_matrix`, `grad_frobenius_sq`, `grad_det`.
3. Quy tắc & ứng dụng: `chain_rule_jacobian`, `product_rule_grad`, `taylor_first_order`, `taylor_second_order`, `grad_ridge_loss`, `hess_ridge_loss`, `grad_logistic_loss` (sigmoid ổn định số học).

Kiểm chứng: đối chiếu toàn bộ 9 công thức bằng `numerical_gradient` (`rtol < 1e-6`) và SymPy.
```

## [Ch3-02] Chương 3 — Đề mẫu, Bài tự đặt, Sweep sai số theo delta & Đồ thị Taylor

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ @flow/RULES.md và @chapters/ch3_matrix_calculus/spec.md.

Yêu cầu:
1. Hoàn thiện 4 đề mẫu bài giảng và 2 bài tự đặt trong `chapters/ch3_matrix_calculus/src/exercises.py` (hàm ma trận 3x3 tr(X^T A X) + det(X); Ridge & Logistic loss + xác nhận Hessian Ridge xác định dương bằng `mlmath.ch2.is_positive_definite_sylvester`).
2. Vẽ 2 đồ thị log-log `plot_ch3_numerical_diff_error` (sweep delta từ 1e-1 đến 1e-14 thấy o(delta), o(delta^2) và triệt tiêu số học) và `plot_ch3_taylor_error` (bậc 1 vs bậc 2) lưu vào `docs/`.
3. Viết test độc lập trong `chapters/ch3_matrix_calculus/tests/test_ch3_exercises.py` và hoàn thiện `spec.md`, `analysis.md`, `prompts.md`.
```

## [Ch4-01] Chương 4 Lõi — Tổ hợp an toàn, Bayes, Các phân phối tự viết & Naive Bayes

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ @flow/RULES.md và @chapters/ch4_probability/spec.md.

Bối cảnh: Cài đặt `src/mlmath/ch4.py` KHÔNG dùng `scipy.stats.*.pmf/pdf/cdf/rvs` hay `sklearn`; tái sử dụng `mlmath.ch2.cholesky_decomp`.

Bài toán:
1. Đếm an toàn số học: `permutations_count`, `arrangements_count`, `combinations_count` (nhân rút gọn nguyên, tránh tràn số).
2. Xác suất đầy đủ & Bayes: `total_probability`, `bayes_posterior`.
3. Phân phối & sinh mẫu biến đổi ngược: `binomial_pmf/cdf`, `hypergeometric_pmf`, `poisson_pmf/cdf` (log-gamma chống overflow), `uniform_pdf/cdf`, `sample_uniform`, `exponential_pdf/cdf` (tham số rate `lam`), `sample_exponential`, `normal_pdf/cdf` (`math.erf`).
4. Bảng phân phối 1D/2D (`discrete_summary`, `joint_discrete_analysis` có tối ưu `s*`), cận `markov_bound`, `chebyshev_bound`, sinh chuẩn nhiều chiều `sample_multivariate_normal` (Cholesky + Box–Muller) và `CategoricalNaiveBayes` (Laplace smoothing + log-sum-exp).

Kiểm chứng: đối chiếu `scipy.stats`, `math.comb`, `sklearn.naive_bayes.CategoricalNB` và mô phỏng Monte Carlo trong `tests/test_ch4.py`.
```

## [Ch4-02] Chương 4 — Đề mẫu, Bayes bệnh hiếm Monte Carlo, LLN/CLT & Hồ sơ tự học

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ @flow/RULES.md và @chapters/ch4_probability/spec.md.

Yêu cầu:
1. Hoàn thiện 4 đề mẫu (3 phân xưởng Bayes, trắc nghiệm Bernoulli, so sánh rủi ro 2 dự án, danh mục cổ phiếu–trái phiếu tối ưu `s*`) và 2 bài tự đặt (xét nghiệm bệnh hiếm Bayes + Monte Carlo, `CategoricalNaiveBayes` đối chiếu `sklearn`).
2. Vẽ `plot_ch4_lln_clt_and_histograms` trong `notebooks/visualizations.py` lưu ra `docs/ch4_lln_clt_histograms.png`.
3. Đo thực nghiệm độ lỏng của cận Chebyshev tại k = 1.5, 2.0, 3.0 và phản ví dụ Cov(X, Y) = 0 nhưng không độc lập ($X \sim U(-1,1), Y = X^2$).
4. Viết test trong `chapters/ch4_probability/tests/test_ch4_exercises.py` và hoàn thiện `spec.md`, `selfstudy.md`, `analysis.md`, `prompts.md`.
```

## [Ch5-01] Chương 5 Lõi — Kiểm tra lồi, LP, Gradient Descent/Newton, Lagrange KKT & QP đa diện

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ @flow/RULES.md và @chapters/ch5_optimization/spec.md.

Bối cảnh: Cài đặt `src/mlmath/ch5.py` (được dùng `scipy.optimize.linprog` cho LP; cấm `scipy.optimize.minimize`, `sklearn`, `@`); tái sử dụng `mlmath.ch1`, `mlmath.ch2`, `mlmath.ch3`.

Bài toán:
1. `check_convexity_sampling` (Jensen) và `check_convexity_hessian` (`numerical_hessian` + trị riêng/Sylvester Ch2), thử trên ít nhất 6 hàm (lồi, lồi chặt, không lồi).
2. `solve_lp` (HiGHS) và `verify_lp_constraints`.
3. `gradient_descent` hỗ trợ `constant`, `decay`, `backtracking` (Armijo), `momentum` + phát hiện phân kỳ khi `lr` quá lớn; `newton_method` giải $H d = -g$ bằng `mlmath.ch1.solve_linear_gj`.
4. `lagrange_quadratic_equality` (giải hệ KKT bằng `solve_linear_gj`) và `nearest_point_polytope` (Projected GD Dykstra & Frank–Wolfe).

Kiểm chứng: đối chiếu `scipy.optimize.minimize` (BFGS/SLSQP) và tính chất hội tụ trong `tests/test_ch5.py`.
```

## [Ch5-02] Chương 5 — Đề mẫu LP/QP, Logistic Regression L2 & Đồ thị đường đồng mức

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ @flow/RULES.md và @chapters/ch5_optimization/spec.md.

Yêu cầu:
1. Hoàn thiện 4 đề mẫu bài giảng (nhà xuất bản, cắt thanh thép 100cm, vận tải mở thêm trạm thu giả, thuyền tới đảo đa giác lồi) và trình bày đưa bài LP về dạng chuẩn $Ax = b, x \ge 0$.
2. Bài tự đặt 5.1: LP 2 biến max 40x1 + 30x2 kèm kiểm tra hàm lồi & không lồi; Bài tự đặt 5.2: huấn luyện Logistic Regression L2 nối `mlmath.ch3.grad_logistic_loss` với `gradient_descent` và `newton_method`, đối chiếu `scipy.optimize.minimize`.
3. Vẽ `plot_ch5_gd_contours` (so sánh constant, decay, backtracking, momentum, Newton + vùng chấp nhận LP) lưu ra `docs/ch5_gd_contours.png`, chẩn đoán phân kỳ khi `lr > 2/lambda_max`.
```

## [Ch6-01] Chương 6 Lõi — Đặc trưng mẫu, Khoảng tin cậy, OLS, MLE/MAP & GaussianClassifier

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ @flow/RULES.md và @chapters/ch6_estimation/spec.md.

Bối cảnh: Cài đặt `src/mlmath/ch6.py` KHÔNG dùng `np.var`, `np.cov`, `np.polyfit`, `np.linalg.*`, `scipy.stats.*.fit`, `sklearn`, `@`; tái sử dụng `mlmath.ch1` (`mat_transpose`, `mat_mul`, `solve_linear_gj`, `det_triangular`, `inverse_gj`).

Bài toán:
1. Đặc trưng mẫu: `sample_mean`, `sample_variance(unbiased=False/True)`, `grouped_sample_stats`, `sample_vector_mean_cov`.
2. Khoảng tin cậy hỗ trợ đủ `two-sided`, `less`, `greater`: `ci_mean_known_var`, `ci_mean_unknown_var`, `ci_proportion`, `ci_variance`.
3. Hồi quy OLS: `ols_simple`, `ols_multivariate` (phương trình chuẩn dùng Ch1), `ols_polynomial`.
4. MLE & MAP: `mle_normal_1d`, `mle_multivariate_normal`, `mle_categorical`, `mle_binomial`, `mle_poisson`, `mle_exponential`, `map_beta_bernoulli`, và `GaussianGenerativeClassifier`.

Kiểm chứng: đối chiếu `np.var`, `np.cov`, `scipy.stats`, mô phỏng độ phủ 10,000 mẫu, `grad_least_squares == 0`, cực đại hóa log-likelihood số bằng Ch5 GD và `sklearn.QDA` trong `tests/test_ch6.py`.
```

## [Ch6-02] Chương 6 — Đề mẫu 365 hộ, Độ chệch S^2, Độ phủ 10k, Tốc độ 1/sqrt(n) & Đồ thị MAP/CI

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ @flow/RULES.md và @chapters/ch6_estimation/spec.md.

Yêu cầu:
1. Hoàn thiện 4 đề mẫu (bảng khoảng 365 hộ gia đình, OLS đơn, đối chiếu MLE bằng `ch5.gradient_descent`, hội tụ MAP Beta–Bernoulli).
2. Bài tự đặt 6.1: mô phỏng chứng minh độ chệch E[S^2] = (n-1)/n * sigma^2, mô phỏng độ phủ 10,000 lần lặp cho KTC Z/Student-t/Chi-square và kiểm chứng tốc độ giảm sai số MLE theo O(1/sqrt(n)).
3. Bài tự đặt 6.2: huấn luyện `GaussianGenerativeClassifier` trên 3 lớp 2D đối chiếu `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis`.
4. Vẽ `plot_ch6_map_vs_mle_and_ci_coverage` lưu ra `docs/ch6_map_mle_ci.png` và hoàn thiện `spec.md`, `analysis.md`, `prompts.md`.
```

## [C1-01] Phần C1 — Mini-Pipeline ML tích hợp toàn bộ 6 chương (`integration/pipeline.py`)

```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ @flow/RULES.md và @integration/README.md.

Bối cảnh: Cài đặt `run_mini_pipeline` trong `integration/pipeline.py` kết nối trực tiếp các hàm đã tự cài từ Chương 1 đến Chương 6 (KHÔNG dùng `sklearn`, `@`, `np.var`, `np.cov`, `np.linalg.*`; đảm bảo không rò rỉ dữ liệu giữa train và test).

Luồng xử lý:
1. Chuẩn hóa Z-score chỉ fit trên `X_train` (`ch6.sample_mean`, `sample_variance`).
2. Giảm chiều PCA (`ch6.sample_vector_mean_cov` + `ch2.orthogonal_diagonalize` + `ch1.mat_mul`).
3. Huấn luyện Logistic Regression L2 (`ch3.grad_logistic_loss` + `ch5.gradient_descent` backtracking + kiểm tra `ch2.vec_norm_2`).
4. Huấn luyện song song `ch6.GaussianGenerativeClassifier` (MLE Ch6 + Bayes Ch4 + `det_triangular`/`inverse_gj` Ch1), tính khoảng tin cậy 95% (`ci_proportion`) và ước lượng MAP (`map_beta_bernoulli`).

Kiểm chứng: bỏ skip trong `integration/test_integration.py`, đối chiếu `scikit-learn` trên cả dữ liệu tổng hợp lẫn bộ dữ liệu thật Breast Cancer (`569 x 30`), kiểm tra test chống data leakage và vẽ đồ thị `docs/c1_integration_pipeline.png`.
```
