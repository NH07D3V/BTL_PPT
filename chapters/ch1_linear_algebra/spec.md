# Spec Chương 1: Ma trận – Định thức

## 1. Các hàm cài đặt bắt buộc (trong `src/mlmath/ch1.py`)
- **Phép toán ma trận cơ bản:** `mat_transpose`, `mat_conjugate_transpose`, `mat_add`, `mat_mul` ($c_{ij} = \sum_k a_{ik} b_{kj}$), `mat_power`.
  - *Ràng buộc:* Cấm dùng `@`, `np.dot`, `np.matmul`, `np.linalg.*`. Không sửa input in-place.
- **Nhận dạng dạng ma trận:** `classify_matrix` (bậc thang, tam giác trên/dưới, chéo, đơn vị, đối xứng, Hermitian).
- **Định thức:** `det_laplace` (khai triển Laplace đệ quy $O(n!)$) và `det_triangular` (biến đổi sơ cấp về tam giác $O(n^3)$, theo dõi dấu đổi hàng).
- **Hạng & RREF:** `rref`, `matrix_rank`.
- **Nghịch đảo & Giải hệ:** `inverse_gj` trên $(A \mid I)$ có chọn partial pivot, `adjugate`, `inverse_adj`, `solve_linear_gj`.
  - *Điều kiện biên:* Báo `ValueError` khi $A$ không vuông, rỗng, hoặc suy biến ($\det(A) \approx 0$).

## 2. Oracle kiểm chứng (chốt trước khi code)
1. $A \cdot A^{-1} \approx I$, sai số $< 10^{-8}$.
2. `det_laplace(A)` $\approx$ `det_triangular(A)` $\approx$ `np.linalg.det(A)`, và $\det(AB) = \det(A)\det(B)$.
3. `matrix_rank(A) == np.linalg.matrix_rank(A)`.
4. Ma trận $1 \times 1$, ma trận cần đổi hàng (hàng đầu có phần tử `0`), ma trận suy biến và gần suy biến (theo dõi số điều kiện $\kappa(A)$).

## 3. Đề mẫu từ bài giảng (giải trong `src/exercises.py`)
1. Khảo sát khả nghịch và tìm $A^{-1}$ của $A = \begin{pmatrix} 1 & 2 & -1 \\ 1 & 2 & 1 \\ 2 & 3 & 0 \end{pmatrix}$ ($\det A = 2$).
2. Tìm hạng của ma trận $3 \times 5$ bằng biến đổi sơ cấp.
3. Tìm điều kiện tham số $m$ để ma trận $3 \times 3$ chứa $m$ khả nghịch (đối chiếu SymPy).
4. Giải phương trình ma trận $(X - A) A^T = B$; tính $A^k$ của ma trận đường chéo.

## 4. Hai bài tập tự đặt (Nhóm tự điền dữ liệu cụ thể & đáp án đối chiếu)
### Bài 1.1 (Cơ bản): `[Tên bài, vd: Khảo sát hệ phương trình 4x4 / ma trận chứa tham số]`
- **Đầu vào cụ thể:** `[...]`
- **Yêu cầu:** `[...]`
- **Oracle đối chiếu:** `[...]`

### Bài 1.2 (Ứng dụng ML): `[VD: Giải hệ phương trình chuẩn (X^T X)w = X^T y của Hồi quy tuyến tính bằng Gauss-Jordan]`
- **Dữ liệu đầu vào cụ thể:** `[...]`
- **Yêu cầu:** `[...]`
- **Oracle đối chiếu:** `np.linalg.lstsq(X, y, rcond=None)`
