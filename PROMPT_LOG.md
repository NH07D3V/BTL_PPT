# Nhật ký Prompt (PROMPT_LOG.md)

> **Quy định bắt buộc:** Không có prompt log bị **trừ 30% điểm chương**. Ghi lại ngay sau mỗi phiên làm việc với AI, giữ trung thực cả các lần AI làm sai hoặc gặp ảo giác để dùng cho `chapters/*/prompts.md` và báo cáo `reflection.pdf` (Phần C2).

## 1. Bảng thống kê tổng hợp (phục vụ Phần C2)

| Giai đoạn / Chương | Tổng số prompt | Đúng ngay lần 1 | Lỗi toán học | Lỗi số học / shape | Lỗi bịa API / phạm luật | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| Phần A7 (Pilot) | 0 | 0 | 0 | 0 | 0 | Chưa chạy |
| Chương 1 | 0 | 0 | 0 | 0 | 0 | |
| Chương 2 | 0 | 0 | 0 | 0 | 0 | |
| Chương 3 | 0 | 0 | 0 | 0 | 0 | |
| Chương 4 | 0 | 0 | 0 | 0 | 0 | |
| Chương 5 | 0 | 0 | 0 | 0 | 0 | |
| Chương 6 | 0 | 0 | 0 | 0 | 0 | |
| Phần C1 (Integration) | 0 | 0 | 0 | 0 | 0 | |
| **Tổng cộng** | **0** | **0** | **0** | **0** | **0** | |

---

## 2. Mẫu ghi 1 mục chuẩn (theo Phụ lục 9.1 + Bước 5 & Bước 7 của Flow)

```markdown
### [ChX-01] Tên hàm / Bài toán
- **Người thực hiện & Công cụ AI:** [Tên SV] | [Công cụ + Phiên bản] | [YYYY-MM-DD]
- **Mục tiêu:** [Sinh hàm / Giải thích / Gỡ lỗi / Refactor]
- **Prompt:**
  > "..."
- **Kết quả AI:** (tóm tắt thuật toán / đoạn mã chính)
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** [Giải thích ngắn gọn từng bước bằng lời mình và xác nhận không dùng hàm cấm]
- **Kiểm chứng (Bước 6 – Gate 3):** [Chạy test nào, đối chiếu Oracle nào, sai số thực tế → ĐẠT / SAI]
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7 – nếu SAI):** [Đầu vào tối thiểu gây lỗi + nguyên nhân gốc]
- **Prompt sửa lỗi (nếu có):**
  > "..."
- **Kết quả cuối & Commit:** [Đạt, sai số `...`, commit `...`]
- **Bài học rút ra (Bước 9):** [...]
```

---

## 3. Nhật ký chi tiết

*(Bắt đầu điền từ `[Pilot-01]` khi nhóm chạy thử Phần A7 tại [flow/pilot_ch0.md](flow/pilot_ch0.md))*
