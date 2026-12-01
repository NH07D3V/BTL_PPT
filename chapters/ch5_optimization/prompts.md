# Trích Prompt tiêu biểu — Chương 5 (Các bài toán tối ưu)

> Yêu cầu nộp tối thiểu **2 prompt** trích từ `PROMPT_LOG.md`, trong đó **bắt buộc có ít nhất 1 prompt AI trả lời sai / chưa tốt**.

## Prompt 1 (Đạt chuẩn): `[Ch5-XX] Tên hàm`
- **Mục tiêu:** `[...]`
- **Prompt:**
  > "..."
- **Kết quả AI (tóm tắt):** `[...]`
- **Tự giải thích (Gate 2):** `[...]`
- **Kiểm chứng (Gate 3):** `[Đối chiếu `linprog` / `scipy.optimize.minimize`, ||grad|| -> 0 → ĐẠT]`

## Prompt 2 (AI sai / chưa tốt & Quá trình gỡ lỗi): `[Ch5-YY] Tên hàm`
- **Mục tiêu:** `[VD: gradient_descent / open_transportation / nearest_point_polytope]`
- **Prompt ban đầu:**
  > "..."
- **Lỗi AI mắc phải:** `[VD: Sai điều kiện Armijo trong backtracking / không thêm trạm giả trong vận tải mở / quên bước chiếu trong PGD]`
- **Cách phát hiện & Nguyên nhân gốc (Bước 6–7):** `[...]`
- **Prompt sửa lỗi:**
  > "..."
- **Kết quả cuối & Bài học:** `[...]`
