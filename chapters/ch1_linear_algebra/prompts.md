# Trích Prompt tiêu biểu — Chương 1 (Ma trận – Định thức)

> Trích 2 prompt tiêu biểu từ [PROMPT_LOG.md](../../PROMPT_LOG.md), gồm 1 prompt đạt chuẩn ngay lần đầu và 1 prompt có điểm chưa tốt được phát hiện ở Gate 2.

## Prompt 1 (Đạt chuẩn): `[Ch1-03]` Cụm 3 (`rref`, `matrix_rank`, `inverse_gj`, `adjugate`, `inverse_adj`, `solve_linear_gj`)
- **Mục tiêu:** Cài đặt 6 hàm cuối Spec 1.4 trong `src/mlmath/ch1.py` không dùng `np.linalg.*` hay `@`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt `@flow/RULES.md` và `@chapters/ch1_linear_algebra/spec.md` (Spec 1.4)... Cài đặt `rref`, `matrix_rank`, `inverse_gj`, `adjugate`, `inverse_adj`, `solve_linear_gj` (hỗ trợ 3 trạng thái nghiệm), không dùng `np.linalg.*` hay `@`..."
- **Kết quả AI:** Thiết kế `rref` có partial pivoting làm lõi dùng chung cho `matrix_rank`, `inverse_gj` trên `(A | I)`, và `solve_linear_gj` trên `(A | b)`; xử lý riêng `n = 1` trong `adjugate`.
- **Tự giải thích (Gate 2):** Nếu ma trận $A$ khả nghịch thì khi chạy `rref` trên `(A | I)`, toàn bộ $n$ cột đầu đều có pivot (`pivot_cols == list(range(n))`). Nếu khuyết cột pivot ở nửa trái tức $A$ suy biến.
- **Kiểm chứng (Gate 3):** `pytest tests/test_ch1.py -v` đạt **23/23 PASSED** (`0` skipped), sai số nghịch đảo trên ma trận mẫu bài giảng $= 0.0$ → **ĐẠT**.

## Prompt 2 (Chưa tốt / Bị nhắc ở Gate 2): `[Ch1-04]` Đề mẫu & 2 bài tự đặt (`exercises.py`)
- **Mục tiêu:** Hoàn thiện 4 đề mẫu bài giảng, `benchmark_determinant_runtime` và 2 bài tự đặt trong `chapters/ch1_linear_algebra/src/exercises.py`.
- **Prompt ban đầu:**
  > "...Hoàn thiện 4 đề mẫu bài giảng, benchmark và 2 bài tự đặt (`self_posed_basic`, `self_posed_ml_normal_equation`) chỉ gọi lại hàm trong `mlmath.ch1`, không dùng `@` hay `np.linalg.inv`/`solve`..."
- **Điểm chưa tốt của AI:** Trong bản code đề xuất đầu tiên cho `self_posed_ml_normal_equation`, AI vẫn viết `y = X @ w_true + 0.1 * rng.normal(size=n)` ở bước sinh dữ liệu đầu vào (dù không dùng `@` khi giải phương trình chuẩn).
- **Cách phát hiện (Gate 2):** Khi đọc kiểm tra quy tắc cấm `@` trong toàn bộ `chapters/*/src/` theo `flow/RULES.md`, phát hiện còn dấu `@` ở dòng tạo `y`.
- **Cách sửa:** Đổi thành `y = mat_mul(X, w_true.reshape(d + 1, 1)).ravel() + 0.1 * rng.normal(size=n)` trước khi ghi file và chạy kiểm chứng.
- **Kết quả cuối & Bài học:** `pytest chapters/ch1_linear_algebra/tests/test_ch1_exercises.py -v` đạt **7/7 PASSED** (sai số vs `np.linalg.lstsq` là `2.28e-15`). Bài học: phải rà soát cả phần tạo dữ liệu giả lập để đảm bảo không sót toán tử bị cấm.
