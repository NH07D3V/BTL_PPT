# Báo cáo Phản tư Vibe Coding — Bản Markdown đối chiếu (`reflection.pdf`, 4 trang)

> Phiên bản PDF chính thức dài **4 trang A4** đã được xuất tại thư mục gốc: [reflection.pdf](../reflection.pdf).  
> Báo cáo tổng hợp toàn bộ dự án (7 trang) lưu tại [docs/report_summary.pdf](report_summary.pdf).

## 1. Thống kê định lượng quá trình Vibe Coding (từ [PROMPT_LOG.md](../PROMPT_LOG.md))
- **Tổng số prompt có cấu trúc:** `18` (`Pilot: 1`, `Ch1: 4`, `Ch2: 4`, `Ch3: 2`, `Ch4: 2`, `Ch5: 2`, `Ch6: 2`, `C1: 1`)
- **Tỷ lệ mã AI sinh đúng ngay lần đầu:** **`61.1%`** (`11 / 18`)
- **Phân loại 7 lỗi phát hiện & xử lý triệt để:**
  - Lỗi toán học thuần túy (sai công thức gốc): **`0`**
  - Lỗi số học / kích thước / kiểm thử: **`5`** (`Ch2` CGS mất trực giao `7.07e-1` trên Läuchli; `Ch4` Monte Carlo biến cố hiếm `N=100k`; `Ch5` oracle `BFGS` mặc định `gtol=1e-5`; `Ch6` thiếu import cục bộ hàm vẽ; `C1` tập `make_classification` mặc định 2 cụm/lớp)
  - Lỗi API / phạm luật `RULES.md`: **`2`** (`Ch1` dùng `@` trong bước sinh dữ liệu `exercises.py`; `Ch6` nhầm `solve_linear_gj` trả `dict`)
- **Hiệu quả phát hiện theo Quality Gate:** Bước 5 (Gate 2 — đọc mã thủ công) bắt **`1/7` lỗi (`14.3%`)**; Bước 6 (Gate 3 — test tự động & Oracle) bắt **`6/7` lỗi (`85.7%`)**.

## 2. Top 5 lỗi đáng nhớ nhất của AI
1. **`[Ch1-04]` Phạm luật dùng `@` trong đoạn tạo dữ liệu giả lập** — phát hiện tại Gate 2, sửa sang `mat_mul` và thêm bước quét regex cấm thư viện.
2. **`[Ch2-04]` Mất trực giao Classical Gram–Schmidt (`7.07e-01`) trên ma trận Läuchli $\epsilon = 10^{-8}$** — phát hiện tại Gate 3, bổ sung Modified GS (`modified=True`) hạ sai số còn `1.15e-08`.
3. **`[Ch4-02]` Monte Carlo bài Bayes bệnh hiếm FAIL ở `N = 100,000`** — do chỉ có `~4,910` mẫu dương tính hiệu dụng (`P(+) ≈ 4.91%`), nâng lên `N = 500,000` sai số giảm còn `9.38e-04`.
4. **`[Ch5-02]` Oracle `BFGS` mặc định dừng sớm hơn phương pháp Newton tự cài** — `gtol=1e-5` gây lệch `2.94e-5`; siết `options={"gtol": 1e-10}` giảm sai khác còn `1.46e-08`.
5. **`[Ch6-01]` Nhầm kiểu trả về `dict` của `mlmath.ch1.solve_linear_gj` trong `ols_multivariate`** — gây `TypeError`, sửa kiểm tra `res["status"] == "unique"` và trích `res["solution"]`.

## 3. Cải tiến Flow & Ranh giới Con người – AI
- **3 cải tiến thực tế cho Flow Phần A:** (1) bổ sung quét regex thư viện/toán tử cấm ở Gate 2; (2) đọc xác nhận chữ ký hàm liên chương trước Bước 3; (3) kiểm định ngược cả cấu hình dung sai & dữ liệu của Oracle khi test fail ở Bước 6.
- **Ranh giới rõ ràng:** Con người nắm giữ bản chất toán học, `spec.md`, chọn Oracle độc lập, kiểm tra ổn định số học và khả năng giải thích vấn đáp; AI tăng tốc chuyển hóa thuật toán đã chốt thành mã sạch, viết bộ test biên đa dạng và dựng biểu đồ trực quan.

---

## 4. Chuẩn bị Vấn đáp Cá nhân (Phần C3)
Mỗi hàm lõi trong `src/mlmath/ch1.py`–`ch6.py` và `integration/pipeline.py` đều đã có ghi chú giải thích tại Gate 2 trong [PROMPT_LOG.md](../PROMPT_LOG.md) và lời giải cho đủ 18 câu hỏi phản biện trong 6 file `chapters/*/analysis.md`.
