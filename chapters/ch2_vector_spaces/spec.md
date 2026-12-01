# Spec Chương 2: Không gian vector, Ánh xạ tuyến tính, Chéo hóa & Cholesky

## 1. Các hàm cài đặt bắt buộc (trong `src/mlmath/ch2.py`)
- **Hệ vector:** `is_linearly_independent`, `extract_basis` (dùng `rref` từ Chương 1).
- **Chuẩn & hình cầu đơn vị:** `vec_norm_2`, `vec_norm_inf`, `vec_norm_p`, `frobenius_norm` + script vẽ hình cầu đơn vị trong $\mathbb{R}^2$ cho $p \in \{1, 2, 4, \infty\}$ lưu ở `notebooks/`.
- **Đổi cơ sở:** `change_of_basis_matrix(B, S)` theo thuật toán $(B^* \mid S^*) \to (I \mid A)$.
- **Gram–Schmidt:** `gram_schmidt` (hỗ trợ cả Classical GS và Modified GS).
- **Ánh xạ tuyến tính:** `linear_map_analysis` (cơ sở $\operatorname{Im} f$, $\operatorname{Ker} f$, kiểm tra định lý hạng – số khuyết), `change_map_basis` ($A' = P^{-1} A P$).
- **Trị riêng, chéo hóa & Cholesky:** `matrix_trace`, `characteristic_poly_coeffs`, `eigenspace_basis`, `orthogonal_diagonalize`, `matrix_power_via_diag`, `is_positive_definite_sylvester`, `cholesky_decomp`.
  - *Ràng buộc:* Cấm `np.linalg.qr`, `np.linalg.eig`, `np.linalg.eigh`, `np.linalg.cholesky`, `scipy.linalg.null_space` làm thân hàm cài đặt.

## 2. Oracle kiểm chứng
- $Q^T Q \approx I$; không gian sinh không đổi ($\operatorname{rank}([V \mid Q]) = \operatorname{rank}(V)$).
- Đối chiếu `np.linalg.qr`, `np.linalg.eigh`, `np.linalg.cholesky`, `scipy.linalg.null_space`.
- $A v = \lambda v$; $\sum \lambda_i = \operatorname{tr}(A)$; $\prod \lambda_i = \det(A)$.
- $[u]_B = P_{B \to S} [u]_S \implies B [u]_B = S [u]_S$.

## 3. Đề mẫu từ bài giảng
1. Trực chuẩn hóa hệ $\{(1,1,1), (1,1,0), (0,1,1)\}$ trong $\mathbb{R}^3$ bằng Gram–Schmidt.
2. Tìm ma trận chuyển giữa hai cơ sở của $\mathbb{R}^3$ hoặc $\mathbb{R}^4$ và tọa độ của một vector trong cơ sở mới.
3. Với $f: \mathbb{R}^3 \to \mathbb{R}^4$, $f(x, y, z) = (2x, x+y, x-y, x+z)$: lập ma trận, tìm $\operatorname{Im} f$, $\operatorname{Ker} f$.
4. Tìm trị riêng, vector riêng và chéo hóa trực giao $B = \begin{pmatrix} 3 & -2 & 0 \\ -2 & 3 & 0 \\ 0 & 0 & 5 \end{pmatrix}$.
5. Xét tính xác định dương của các ma trận đối xứng $2 \times 2$ và $3 \times 3$.

## 4. Hai bài tập tự đặt
### Bài 2.1 (Cơ bản): `[Cơ sở và ánh xạ tuyến tính trong R^4 hoặc P_n[x]]`
- **Đầu vào & yêu cầu:** `[...]`
- **Oracle:** `[...]`

### Bài 2.2 (Ứng dụng ML): `[VD: PCA từ đầu — ma trận hiệp phương sai, chéo hóa trực giao, chiếu dữ liệu lên k thành phần chính]`
- **Dữ liệu đầu vào:** `[...]`
- **Oracle:** `sklearn.decomposition.PCA` hoặc SVD/eigh của NumPy.
