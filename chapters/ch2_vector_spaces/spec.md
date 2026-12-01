# Spec Chương 2: Không gian vector, Ánh xạ tuyến tính, Chéo hóa & Cholesky

> Đặc tả chi tiết theo mẫu chuẩn Mục 9.4 cho module `src/mlmath/ch2.py`.

---

## 1. Đặc tả các hàm bắt buộc (`mlmath.ch2`)

### Spec 2.1: Hệ vector, Cơ sở & Số chiều (`is_linearly_independent`, `vector_system_rank`, `extract_basis`)
- **Mục tiêu:** Kiểm tra độc lập tuyến tính, tìm hạng hệ vector và trích cơ sở từ hệ sinh (tái sử dụng `mlmath.ch1.rref`).
- **Quy ước chiều:** Ma trận `V` shape `(m, k)` trong đó **mỗi cột** là 1 vector thuộc $\mathbb{R}^m$.
- **Trường hợp biên:** Hệ chứa vector 0; số vector $k > m$ (chắc chắn phụ thuộc tuyến tính); hệ chỉ có 1 vector khác 0.
- **Oracle:** `np.linalg.matrix_rank(V)` và kiểm tra không gian sinh không đổi.

### Spec 2.2: Chuẩn & Tích vô hướng (`inner_product`, `vec_norm_2`, `vec_norm_inf`, `vec_norm_p`, `frobenius_norm`)
- **Công thức:** $\langle x, y \rangle = \sum x_i y_i$; $\|x\|_p = (\sum |x_i|^p)^{1/p}$ ($p \ge 1$); $\|A\|_F = \sqrt{\sum_{i,j} |a_{ij}|^2}$.
- **Ràng buộc:** Cấm `np.linalg.norm`, `@`, `np.dot`; `p < 1` phải `raise ValueError`; kiểm tra ổn định tránh overflow khi thành phần lớn (chia cho $\max |x_i|$).
- **Trực quan hóa:** Vẽ hình cầu đơn vị trong $\mathbb{R}^2$ cho $p \in \{1, 2, 4, \infty\}$ tại `notebooks/visualizations.py`.
- **Oracle:** `np.linalg.norm`.

### Spec 2.3: Đổi cơ sở & Gram–Schmidt (`change_of_basis_matrix`, `gram_schmidt`)
- **Công thức:** $(B^* \mid S^*) \to (I \mid A)$ sao cho $[u]_B = A \cdot [u]_S$; trực giao hóa $q_k = v_k - \sum_{j<k} \frac{\langle v_k, u_j \rangle}{\|u_j\|^2} u_j$.
- **Trường hợp biên:** Hệ đầu vào phụ thuộc tuyến tính trong Gram–Schmidt phải `raise ValueError`; hệ có cột chuẩn rất nhỏ; so sánh Classical vs Modified Gram–Schmidt.
- **Oracle:** $Q^T Q \approx I$; `np.linalg.qr`; đẳng thức $B [u]_B = S [u]_S$.

### Spec 2.4: Ánh xạ tuyến tính (`linear_map_matrix`, `linear_map_analysis`, `change_map_basis`)
- **Mục tiêu:** Từ công thức $f$, lập ma trận trong cặp cơ sở chính tắc, tìm cơ sở $\operatorname{Im} f$, $\operatorname{Ker} f$, kiểm tra $\dim \operatorname{Im} f + \dim \operatorname{Ker} f = n$, và đổi cơ sở $A' = P^{-1} A P$.
- **Oracle:** `scipy.linalg.null_space(A)`; kiểm tra $A v \approx 0$ với mọi vector cơ sở của $\operatorname{Ker} f$.

### Spec 2.5: Trị riêng, Chéo hóa trực giao & Cholesky (`matrix_trace`, `characteristic_poly_coeffs`, `eigenspace_basis`, `orthogonal_diagonalize`, `matrix_power_via_diag`, `is_positive_definite_sylvester`, `cholesky_decomp`)
- **Ràng buộc:** Cấm `np.linalg.qr`, `np.linalg.eig`/`eigh`, `np.linalg.cholesky`.
- **Trường hợp biên:** Ma trận không đối xứng truyền vào `orthogonal_diagonalize` / `cholesky_decomp` hoặc ma trận không xác định dương phải `raise ValueError`; trị riêng bội.
- **Oracle:** `np.linalg.eigh`, `np.linalg.cholesky`, `A @ v = lam * v`, $\sum \lambda_i = \operatorname{tr}(A)$, $\prod \lambda_i = \det(A)$.

---

## 2. Đề mẫu từ bài giảng (`chapters/ch2_vector_spaces/src/exercises.py`)
1. Trực chuẩn hóa $\{(1,1,1), (1,1,0), (0,1,1)\}$ trong $\mathbb{R}^3$.
2. Tìm ma trận chuyển cơ sở trong $\mathbb{R}^3/\mathbb{R}^4$ và tọa độ vector mới.
3. Với $f(x, y, z) = (2x, x+y, x-y, x+z)$: chứng minh tuyến tính, lập ma trận, tìm $\operatorname{Im} f, \operatorname{Ker} f$.
4. Trị riêng, vector riêng và chéo hóa trực giao $B = \begin{pmatrix} 3 & -2 & 0 \\ -2 & 3 & 0 \\ 0 & 0 & 5 \end{pmatrix}$.
5. Xét tính xác định dương của các ma trận đối xứng $2\times 2$ và $3\times 3$.

---

## 3. Hai bài tập tự đặt

### Bài 2.1 (Cơ bản): `[Cơ sở và ánh xạ tuyến tính trong R^4 hoặc không gian đa thức P_n[x]]`
- **Đầu vào cụ thể:** `[...]`
- **Đáp án & Oracle đối chiếu:** `[...]`

### Bài 2.2 (Ứng dụng ML): `[PCA từ đầu: ma trận hiệp phương sai -> orthogonal_diagonalize -> chiếu lên k thành phần chính]`
- **Dữ liệu đầu vào cụ thể:** `[...]`
- **Đáp án & Oracle đối chiếu:** `sklearn.decomposition.PCA` / `np.linalg.eigh`
