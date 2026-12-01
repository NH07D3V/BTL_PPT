# Phần A7: Báo cáo Pilot — Chạy thử Flow trên bài toán nhỏ

> **Mục tiêu:** Chứng minh quy trình 9 bước ở Phần A thực sự vận hành trước khi bước sang Phần B (Chương 1–6).
> **Bài toán Pilot gợi ý:** Nhân hai ma trận $A \in \mathbb{R}^{m \times p}$ và $B \in \mathbb{R}^{p \times n}$ theo định nghĩa $c_{ij} = \sum_{k=1}^{p} a_{ik} b_{kj}$ (không dùng `@`, `np.dot`, `np.matmul`) — hoặc hàm tính trung bình và phương sai mẫu.
> **File mã tương ứng:** [src/mlmath/pilot.py](../src/mlmath/pilot.py) và [tests/test_pilot.py](../tests/test_pilot.py).

---

## Trạng thái thực hiện Pilot (Nhóm tự chạy và điền đầy đủ theo 9 bước)

- **Người thực hiện Pilot:** `[Tên thành viên]`
- **Ngày thực hiện:** `[YYYY-MM-DD]`
- **Công cụ AI sử dụng:** `[Tên công cụ + phiên bản]`

### Bước 1: Đặc tả bài toán (`spec`)
- **Tên hàm:** `pilot_matmul(A, B)`
- **Công thức:** $(AB)_{ij} = \sum_{k=0}^{p-1} A_{ik} B_{kj}$
- **Đầu vào:** `A` shape `(m, p)`, `B` shape `(p, n)` kiểu số thực (`float64`), `m, p, n >= 1`.
- **Đầu ra:** Ma trận `C` shape `(m, n)`, `dtype=float64`, không làm thay đổi `A, B`.
- **Trường hợp biên:** `1x1`, ma trận không vuông (`2x3` nhân `3x4`), số cột của `A` khác số hàng của `B` (phải báo `ValueError`), mảng 1D truyền vào sai số chiều (`ValueError`).

### Bước 2: Oracle kiểm chứng (xác lập trước khi viết mã)
1. **Tính tay:**
   $$A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix},\quad B = \begin{pmatrix} 5 & 6 \\ 7 & 8 \end{pmatrix} \implies AB = \begin{pmatrix} 19 & 22 \\ 43 & 50 \end{pmatrix}$$
2. **Thư viện chuẩn:** `A @ B` / `np.matmul(A, B)` trên ma trận ngẫu nhiên nhiều kích thước.
3. **Tính chất toán học:** $A I = A$, $(AB)C = A(BC)$ (tính kết hợp).

### Bước 3: Prompt đã gửi cho AI
> *(Dán nguyên văn prompt nhóm đã dùng theo Mẫu 1 trong `prompt_templates.md`)*

### Bước 4: Mã AI sinh ra (lần 1)
> *(Dán tóm tắt hoặc code lần đầu AI trả về)*

### Bước 5: Đọc – Hiểu – Giải thích bằng lời mình (Quality Gate 2)
> *(Viết 4–5 câu tự giải thích vòng lặp/biểu thức chỉ số, xác nhận không dùng `@` hay `np.dot`, không sửa input in-place)*

### Bước 6 & 7: Kiểm chứng & Gỡ lỗi (nếu có)
> *(Chạy `pytest tests/test_pilot.py` và dán kết quả thực tế. Nếu lần 1 có lỗi — ví dụ AI quên kiểm tra `ndim == 2` hoặc dùng `np.dot` — ghi rõ nguyên nhân và prompt sửa lỗi)*

### Bước 8 & 9: Hoàn thiện, Commit & Phản tư Pilot
- **Mã commit Pilot:** `[git commit hash]`
- **Bài học rút ra cho Phần B:** `[Flow có bước nào rườm rà hoặc cần bổ sung vào RULES.md không?]`
