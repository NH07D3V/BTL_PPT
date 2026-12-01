# Trích Prompt tiêu biểu — Chương 3 (Giải tích ma trận)

> Yêu cầu nộp tối thiểu **2 prompt** trích từ `PROMPT_LOG.md`, trong đó **bắt buộc có ít nhất 1 prompt AI trả lời sai / chưa tốt**.

## Prompt 1 (Đạt chuẩn): `[Ch3-XX] Tên hàm`
- **Mục tiêu:** `[...]`
- **Prompt:**
  > "..."
- **Kết quả AI (tóm tắt):** `[...]`
- **Tự giải thích (Gate 2):** `[...]`
- **Kiểm chứng (Gate 3):** `[Gradient checking sai số tương đối < 1e-6, đối chiếu SymPy → ĐẠT]`

## Prompt 2 (AI sai / chưa tốt & Quá trình gỡ lỗi): `[Ch3-YY] Tên hàm`
- **Mục tiêu:** `[VD: grad_logistic_loss / grad_trace_AX / numerical_hessian]`
- **Prompt ban đầu:**
  > "..."
- **Lỗi AI mắc phải:** `[VD: Quên chia cho n / nhầm dấu / trả về A thay vì A^T ở grad tr(AX) / sửa mảng x in-place]`
- **Cách phát hiện & Nguyên nhân gốc (Bước 6–7):** `[Gradient checking sai số 3e-2 → SAI]`
- **Prompt sửa lỗi:**
  > "..."
- **Kết quả cuối & Bài học:** `[Đạt, sai số ..., luôn bắt AI viết rõ công thức & quy ước shape trước khi code]`
