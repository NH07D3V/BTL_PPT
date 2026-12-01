# Trích Prompt tiêu biểu — Chương 1 (Ma trận – Định thức)

> Yêu cầu nộp tối thiểu **2 prompt** trích từ `PROMPT_LOG.md`, trong đó **bắt buộc có ít nhất 1 prompt AI trả lời sai / chưa tốt**.

## Prompt 1 (Đạt chuẩn): `[Ch1-XX] Tên hàm`
- **Mục tiêu:** `[...]`
- **Prompt:**
  > "..."
- **Kết quả AI (tóm tắt):** `[...]`
- **Tự giải thích (Gate 2):** `[...]`
- **Kiểm chứng (Gate 3):** `[Đối chiếu `np.linalg.*`, sai số ... → ĐẠT]`

## Prompt 2 (AI sai / chưa tốt & Quá trình gỡ lỗi): `[Ch1-YY] Tên hàm`
- **Mục tiêu:** `[VD: det_triangular / inverse_gj]`
- **Prompt ban đầu:**
  > "..."
- **Lỗi AI mắc phải:** `[VD: Quên đổi dấu định thức khi hoán vị hai hàng / Không chọn partial pivot nên chia cho 0 / Lén dùng @]`
- **Cách phát hiện (Bước nào của Flow):** `[VD: Test `test_needs_row_swap` ở Bước 6 báo `ZeroDivisionError`]`
- **Nguyên nhân gốc (Bước 7):** `[...]`
- **Prompt sửa lỗi:**
  > "..."
- **Kết quả cuối & Bài học:** `[Đạt, sai số ..., commit ...; bài học: ...]`
