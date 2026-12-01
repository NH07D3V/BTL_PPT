# Spec Chương 1: Ma trận – Định thức

> Đặc tả chi tiết theo mẫu chuẩn Mục 9.4 trước khi gọi AI sinh mã trong `src/mlmath/ch1.py`.

---

## 1. Đặc tả các hàm bắt buộc (`mlmath.ch1`)

### Spec 1.1: Phép toán ma trận (`mat_transpose`, `mat_conjugate_transpose`, `mat_add`, `mat_mul`, `mat_power`)
- **Mục tiêu:** Tự cài phép toán đại số ma trận từ định nghĩa.
- **Công thức:** $(AB)_{ij} = \sum_{k=0}^{p-1} a_{ik} b_{kj}$; $A^H = \overline{A^T}$; $A^0 = I_n$.
- **Đầu vào:** `A`, `B` (mảng 2D thực hoặc phức cho `mat_conjugate_transpose`), `k >= 0` cho `mat_power`.
- **Đầu ra:** Mảng NumPy mới (không sửa input in-place).
- **Ràng buộc:** Cấm `@`, `np.dot`, `np.matmul`, `np.einsum`, `np.linalg.matrix_power`; có type hint và docstring.
- **Trường hợp biên:** Ma trận $1 \times 1$; ma trận chữ nhật $(m \times p) \cdot (p \times n)$; $k = 0$; sai kích thước hoặc `k < 0` phải `raise ValueError`.
- **Oracle kiểm chứng:** Đối chiếu trực tiếp `A @ B`, `A.conj().T`, `np.linalg.matrix_power(A, k)`, và tính chất $(AB)^T = B^T A^T$.

### Spec 1.2: Nhận dạng dạng ma trận (`classify_matrix`)
- **Mục tiêu:** Kiểm tra ma trận thuộc các dạng đặc biệt: `square`, `row_echelon`, `upper_triangular`, `lower_triangular`, `diagonal`, `identity`, `symmetric`, `hermitian`.
- **Đầu vào:** `A` (mảng 2D, thực hoặc phức), `tol = 1e-9`.
- **Đầu ra:** `dict[str, bool]`.
- **Trường hợp biên:** Ma trận không vuông (không thể là tam giác/đối xứng/đơn vị nhưng vẫn kiểm tra được `row_echelon`); sai số dấu phẩy động trong phạm vi `tol`.

### Spec 1.3: Định thức (`det_laplace`, `det_triangular`)
- **Mục tiêu:** Tính $\det(A)$ bằng 2 phương pháp để so sánh độ phức tạp $O(n!)$ và $O(n^3)$.
- **Công thức:**
  - Laplace: $\det(A) = \sum_{j=0}^{n-1} (-1)^j a_{0j} \det(M_{0j})$.
  - Tam giác: đưa về dạng tam giác trên $U$ bằng biến đổi sơ cấp, $\det(A) = (-1)^{s} \prod_{i=0}^{n-1} u_{ii}$ ($s$ là số lần đổi chỗ hai hàng).
- **Đầu vào:** Ma trận vuông $n \times n$ (`float64`), `tol = 1e-12`.
- **Đầu ra:** Số thực `float`.
- **Trường hợp biên:** $n = 1$; phần tử đường chéo bằng `0` buộc đổi hàng; hàng toàn 0 ($\det = 0$); không vuông (`ValueError`).
- **Oracle kiểm chứng:** Khớp `np.linalg.det(A)`; $\det(AB) = \det(A)\det(B)$; $\det(A^T) = \det(A)$.

### Spec 1.4: Hạng & Gauss–Jordan (`rref`, `matrix_rank`, `inverse_gj`, `adjugate`, `inverse_adj`, `solve_linear_gj`)
- **Mục tiêu:** Khử Gauss–Jordan có partial pivoting để tìm RREF, hạng, ma trận nghịch đảo trên $(A \mid I)$ và giải hệ $Ax = b$; đối chiếu với công thức phụ hợp $A^{-1} = \operatorname{adj}(A)/\det(A)$.
- **Đầu vào:** `A` (shape `(m, n)` hoặc `(n, n)`), `b` (shape `(n,)` cho `solve_linear_gj`), `tol = 1e-12`.
- **Đầu ra:** `inverse_gj` trả mảng `(n, n)`; `matrix_rank` trả `int`; `solve_linear_gj` trả dict trạng thái (`unique` / `infinite` / `inconsistent`).
- **Trường hợp biên:** Cần đổi hàng (ví dụ `[[0, 1], [1, 0]]`); ma trận suy biến $\det(A) = 0$ phải báo `ValueError` ("không khả nghịch"); ma trận gần suy biến.
- **Oracle kiểm chứng:** `A @ inverse_gj(A) ≈ I` (`atol=1e-8`), khớp `np.linalg.inv`, `np.linalg.matrix_rank`, `np.linalg.solve`.
- **Tiêu chí xong (DoD):** Mọi test trong `tests/test_ch1.py` pass; giải thích được ý nghĩa partial pivoting.

---

## 2. Đề mẫu từ bài giảng (`chapters/ch1_linear_algebra/src/exercises.py`)
1. Khảo sát khả nghịch và tìm $A^{-1}$ của $A = \begin{pmatrix} 1 & 2 & -1 \\ 1 & 2 & 1 \\ 2 & 3 & 0 \end{pmatrix}$ ($\det A = 2$).
2. Tìm hạng của ma trận $3 \times 5$ bằng biến đổi sơ cấp.
3. Tìm tham số $m$ để ma trận $3 \times 3$ chứa $m$ khả nghịch (đối chiếu SymPy).
4. Giải phương trình ma trận $(X - A)A^T = B$; tính $A^k$ của ma trận đường chéo.

---

## 3. Hai bài tập tự đặt (Nhóm điền dữ liệu & đáp án cụ thể)

### Bài 1.1 (Cơ bản): `[Tên bài, VD: Hệ 4x4 khảo sát 3 trường hợp nghiệm / Ma trận 4x4 chứa tham số]`
- **Đầu vào cụ thể:** `[Ghi rõ ma trận A, vector b hoặc ma trận tham số]`
- **Yêu cầu:** `[...]`
- **Đáp án & Oracle đối chiếu:** `[Tính tay / SymPy / np.linalg]`

### Bài 1.2 (Ứng dụng ML): `[VD: Giải hệ phương trình chuẩn (X^T X)w = X^T y của Hồi quy tuyến tính bằng Gauss–Jordan]`
- **Dữ liệu đầu vào cụ thể:** `[Mô tả bộ dữ liệu X, y cụ thể và seed]`
- **Yêu cầu:** `[Tính w bằng `mat_mul`, `mat_transpose`, `solve_linear_gj` tự cài]`
- **Đáp án & Oracle đối chiếu:** `np.linalg.lstsq(X, y, rcond=None)`
