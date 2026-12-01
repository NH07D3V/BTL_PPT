# Trích Prompt tiêu biểu — Chương 6 (Đặc trưng mẫu & Ước lượng)

> Yêu cầu nộp tối thiểu **2 prompt** trích từ `PROMPT_LOG.md`, trong đó **bắt buộc có ít nhất 1 prompt AI trả lời sai / chưa tốt**.

## Prompt 1 (Đạt chuẩn): `[Ch6-XX] Tên hàm`
- **Mục tiêu:** `[...]`
- **Prompt:**
  > "..."
- **Kết quả AI (tóm tắt):** `[...]`
- **Tự giải thích (Gate 2):** `[...]`
- **Kiểm chứng (Gate 3):** `[Đối chiếu `np.var`, `scipy.stats`, `np.linalg.lstsq` → ĐẠT]`

## Prompt 2 (AI sai / chưa tốt & Quá trình gỡ lỗi): `[Ch6-YY] Tên hàm`
- **Mục tiêu:** `[VD: mle_normal_1d / ci_mean_unknown_var / map_beta_bernoulli]`
- **Prompt ban đầu:**
  > "..."
- **Lỗi AI mắc phải:** `[VD: Nhầm chia n-1 (ddof=1) cho MLE phương sai / quên bậc tự do n-1 ở Student-t / sai dấu -1,-2 trong Beta-Bernoulli MAP]`
- **Cách phát hiện & Nguyên nhân gốc (Bước 6–7):** `[...]`
- **Prompt sửa lỗi:**
  > "..."
- **Kết quả cuối & Bài học:** `[...]`
