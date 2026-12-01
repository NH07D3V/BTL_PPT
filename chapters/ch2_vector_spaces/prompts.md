# Trích Prompt tiêu biểu — Chương 2 (Không gian vector & Ánh xạ tuyến tính)

> Trích 2 prompt tiêu biểu từ [PROMPT_LOG.md](../../PROMPT_LOG.md), gồm 1 prompt đạt chuẩn và 1 phần phát hiện hạn chế số học khi kiểm chứng thực nghiệm.

## Prompt 1 (Đạt chuẩn): `[Ch2-02]` Đổi cơ sở, Gram–Schmidt & Ánh xạ tuyến tính
- **Mục tiêu:** Cài đặt `change_of_basis_matrix`, `gram_schmidt`, `linear_map_matrix`, `linear_map_analysis`, `change_map_basis` trong `src/mlmath/ch2.py`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt `@flow/RULES.md` và `@chapters/ch2_vector_spaces/spec.md` (Spec 2.3 & Spec 2.4)... Cài đặt 5 hàm `change_of_basis_matrix` theo `(B*|S*) -> (I|A)`, `gram_schmidt` (`modified=False/True`), `linear_map_matrix`, `linear_map_analysis` ($\operatorname{Im} f$, $\operatorname{Ker} f$), `change_map_basis` ($A' = P^{-1}AP$)..."
- **Tự giải thích (Gate 2):** Vì $B[u]_B = S[u]_S$, khử $(B \mid S) \to (I \mid B^{-1}S)$ cho đúng ma trận chuyển $P(B \to S)$.
- **Kiểm chứng (Gate 3):** `pytest tests/test_ch2.py -v` pass **6/6** test tương ứng (khớp `np.linalg.qr`, `scipy.linalg.null_space`).

## Prompt 2 (Phát hiện hạn chế số học CGS & Lựa chọn thuật toán chéo hóa): `[Ch2-03]` & `[Ch2-04]`
- **Mục tiêu:** Kiểm tra độ ổn định số học của `gram_schmidt` (CGS vs MGS) và chéo hóa trực giao cho ma trận có trị riêng bội (`B = [[3,-2,0],[-2,3,0],[0,0,5]]`).
- **Vấn đề phát hiện khi kiểm chứng (Bước 6):**
  1. Mặc định dùng Classical Gram–Schmidt (`modified=False`) khi gặp ma trận Läuchli $\epsilon = 10^{-8}$ bị mất trực giao nghiêm trọng ($\|Q^T Q - I\|_F = 7.07 \times 10^{-1}$).
  2. Các hàm giải trị riêng đơn giản như Power Iteration không tách được không gian riêng 2 chiều ứng với trị riêng bội $\lambda = 5$ của ma trận bài giảng $B$.
- **Cách xử lý & Bài học:** Chuyển các bài ứng dụng (`lecture_sample_1_gram_schmidt`) sang dùng `modified=True` (sai số giảm xuống `1.15e-08`), và dùng thuật toán quay Jacobi đối xứng cho `orthogonal_diagonalize` (khớp `np.linalg.eigh`, tái tạo PCA lệch `sklearn` chỉ `2.80e-14`).
