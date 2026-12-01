# Trích Prompt tiêu biểu — Chương 4 (Tổ hợp & Xác suất)

> Yêu cầu nộp tối thiểu **2 prompt** trích từ `PROMPT_LOG.md`, trong đó **bắt buộc có ít nhất 1 prompt AI trả lời sai / chưa tốt**.

## Prompt 1 (Đạt chuẩn): `[Ch4-XX] Tên hàm`
- **Mục tiêu:** `[...]`
- **Prompt:**
  > "..."
- **Kết quả AI (tóm tắt):** `[...]`
- **Tự giải thích (Gate 2):** `[...]`
- **Kiểm chứng (Gate 3):** `[Đối chiếu `scipy.stats` và Monte Carlo N=10^5 → ĐẠT]`

## Prompt 2 (AI sai / chưa tốt & Quá trình gỡ lỗi): `[Ch4-YY] Tên hàm`
- **Mục tiêu:** `[VD: combinations_count / exponential_cdf / bayes_posterior]`
- **Prompt ban đầu:**
  > "..."
- **Lỗi AI mắc phải:** `[VD: Tính n! gây tràn số / nhầm `scale = lam` thay vì `1/lam` của phân phối mũ / đảo P(A|B) thành P(B|A)]`
- **Cách phát hiện & Nguyên nhân gốc (Bước 6–7):** `[...]`
- **Prompt sửa lỗi:**
  > "..."
- **Kết quả cuối & Bài học:** `[...]`
