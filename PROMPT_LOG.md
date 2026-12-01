# Nhật ký Prompt (PROMPT_LOG.md)

> **Quy định bắt buộc:** Không có prompt log bị **trừ 30% điểm chương**. Ghi lại ngay sau mỗi phiên làm việc với AI, giữ trung thực cả các lần AI làm sai hoặc gặp ảo giác để dùng cho `chapters/*/prompts.md` và báo cáo `reflection.pdf` (Phần C2).

## 1. Bảng thống kê tổng hợp (phục vụ Phần C2)

| Giai đoạn / Chương | Tổng số prompt | Đúng ngay lần 1 | Lỗi toán học | Lỗi số học / shape | Lỗi bịa API / phạm luật | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| Phần A7 (Pilot) | 1 | 1 | 0 | 0 | 0 | Đã pass 6/6 test (`pilot_matmul`) |
| Chương 1 | 0 | 0 | 0 | 0 | 0 | |
| Chương 2 | 0 | 0 | 0 | 0 | 0 | |
| Chương 3 | 0 | 0 | 0 | 0 | 0 | |
| Chương 4 | 0 | 0 | 0 | 0 | 0 | |
| Chương 5 | 0 | 0 | 0 | 0 | 0 | |
| Chương 6 | 0 | 0 | 0 | 0 | 0 | |
| Phần C1 (Integration) | 0 | 0 | 0 | 0 | 0 | |
| **Tổng cộng** | **1** | **1** | **0** | **0** | **0** | |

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

### [Pilot-01] `pilot_matmul` — Nhân hai ma trận theo định nghĩa (Phần A7)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Sinh hàm `pilot_matmul(A, B)` trong `src/mlmath/pilot.py` không dùng `@`, `np.dot`, `np.matmul`, `np.einsum`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt quy tắc trong `@flow/RULES.md`. Bối cảnh: Tôi đang thực hiện bước Pilot (Phần A7) bằng cách cài đặt hàm `pilot_matmul(A, B)` trong `src/mlmath/pilot.py` bằng Python 3.10+ và NumPy. CẤM DÙNG: `@`, `np.dot`, `np.matmul`, `np.einsum`. ĐƯỢC TÁI SỬ DỤNG: `mlmath.utils.as_float_array`. Bài toán: $c_{ij} = \sum_{k=0}^{p-1} a_{ik} b_{kj}$ với A shape `(m, p)` và B shape `(p, n)`... xử lý `1x1`, ma trận chữ nhật, sai số chiều/rỗng/NaN/Inf/1D raise `ValueError`. Trước khi viết mã: nêu thuật toán & rủi ro. Sau khi viết mã: đề xuất 5 test case."
- **Kết quả AI:** Sinh phần giải thích thuật toán $O(m \cdot p \cdot n)$ và hàm `pilot_matmul` dùng `as_float_array(..., ndim=2)` để kiểm tra và sao chép mảng, kiểm tra `p_a != p_b`, và dùng 3 vòng lặp `i, j, k` tính tổng tích từng phần tử.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** `as_float_array` ép mảng về bản sao `float64` 2D và chặn sẵn mảng rỗng/`NaN`/`Inf` để không làm hỏng input truyền vào; vòng lặp ngoài duyệt vị trí `(i, j)` của ma trận kết quả, vòng lặp `k` tính tích vô hướng hàng `i` của `A` với cột `j` của `B`. Không sử dụng toán tử hay hàm thư viện nhân ma trận nào bị cấm.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_pilot.py -v` → **6/6 test PASSED** (tính tay 2×2, oracle `A @ B` trên 3 cặp shape, bất biến `A@I=A` & tính kết hợp, kiểm tra không sửa input, và 4 ca biên lỗi `ValueError`). Sai số tương đối trên ma trận ngẫu nhiên `(4, 5) @ (5, 3)`: `4.10e-17` → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt, sai số `4.10e-17` (chi tiết xem [flow/pilot_ch0.md](flow/pilot_ch0.md)).
- **Bài học rút ra (Bước 9):** Khi `spec` ghi rõ ràng buộc chiều, loại ngoại lệ cần ném (`ValueError`) và helper tái sử dụng (`mlmath.utils`), AI sinh code đúng chuẩn ngay lần đầu và không lách luật.
