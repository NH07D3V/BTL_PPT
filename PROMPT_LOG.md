# Nhật ký Prompt (PROMPT_LOG.md)

> **Quy định bắt buộc:** Không có prompt log sẽ bị **trừ 30% điểm chương**. Hãy ghi lại **ngay sau mỗi phiên làm việc** với AI, giữ trung thực cả những lần AI trả lời sai hoặc gặp ảo giác API/toán học.

## Thống kê tổng hợp (cập nhật dần để phục vụ Phần C2 – Báo cáo phản tư)

| Chương | Tổng số prompt | Số lần AI đúng ngay lần đầu | Số lỗi toán học | Số lỗi số học / shape | Số lỗi bịa API / phạm luật | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| Pilot (Phần A) | 0 | 0 | 0 | 0 | 0 | Chưa bắt đầu |
| Chương 1 | 0 | 0 | 0 | 0 | 0 | |
| Chương 2 | 0 | 0 | 0 | 0 | 0 | |
| Chương 3 | 0 | 0 | 0 | 0 | 0 | |
| Chương 4 | 0 | 0 | 0 | 0 | 0 | |
| Chương 5 | 0 | 0 | 0 | 0 | 0 | |
| Chương 6 | 0 | 0 | 0 | 0 | 0 | |
| Phần C1 (Integration) | 0 | 0 | 0 | 0 | 0 | |
| **Tổng cộng** | **0** | **0** | **0** | **0** | **0** | |

---

## Mẫu ghi 1 mục (copy và điền theo mẫu chuẩn mục 9.1 đề bài)

```markdown
### [ChX-01] Tên hàm / Bài toán
- **Người thực hiện:** [Tên thành viên]
- **Ngày & Công cụ AI:** [YYYY-MM-DD | VD: Gemini / Claude / Cursor + phiên bản]
- **Mục tiêu:** [Sinh hàm gì / Gỡ lỗi gì / Giải thích gì]
- **Prompt:**
  > "..."
- **Kết quả AI (tóm tắt / đoạn mã chính):**
  ```python
  ...
  ```
- **Kiểm chứng (Oracle & Test):** [Chạy test gì, đối chiếu hàm chuẩn nào, sai số bao nhiêu → ĐẠT / SAI]
- **Nguyên nhân (nếu SAI hoặc chưa tối ưu):** [...]
- **Prompt sửa lỗi / cải thiện (nếu có):**
  > "..."
- **Kết quả cuối:** [Đạt, sai số `...`, link commit `...`]
- **Bài học rút ra:** [...]
```

---

## Nhật ký chi tiết

### [Pilot-01] Ví dụ khởi đầu (sẽ điền khi chạy A7 Pilot)
*(Xóa dòng này và điền kết quả thật khi nhóm chạy thử flow ở Phần A7 — xem [flow/pilot_ch0.md](flow/pilot_ch0.md))*
