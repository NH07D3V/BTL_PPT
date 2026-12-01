# Phần A7: Báo cáo Pilot — Chạy thử Flow trên bài toán nhỏ

> **Mục tiêu:** Chứng minh quy trình 9 bước ở Phần A thực sự vận hành trước khi bước sang Phần B (Chương 1–6).
> **File mã tương ứng:** [src/mlmath/pilot.py](../src/mlmath/pilot.py) và [tests/test_pilot.py](../tests/test_pilot.py).

---

## Hồ sơ thực hiện Pilot (Đã chạy thử thành công)

- **Người thực hiện Pilot:** `Nguyễn Lê Gia Huy` — MSSV: `038207000704` (`NH07D3V`)
- **Ngày thực hiện:** `2026-12-02`
- **Công cụ AI sử dụng:** `Antigravity (Gemini 4 Hydrogen)`

### Bước 1: Đặc tả bài toán (`spec`)
- **Tên hàm:** `pilot_matmul(A, B)`
- **Công thức:** $(AB)_{ij} = \sum_{k=0}^{p-1} A_{ik} B_{kj}$
- **Đầu vào:** `A` shape `(m, p)`, `B` shape `(p, n)` kiểu số thực (`float64`), `m, p, n >= 1`.
- **Đầu ra:** Ma trận `C` shape `(m, n)`, `dtype=float64`, không làm thay đổi `A, B`.
- **Trường hợp biên:** `1x1`, ma trận không vuông (`2x3` nhân `3x4`), số cột của `A` khác số hàng của `B` (báo `ValueError`), mảng 1D/rỗng/chứa `NaN`/`Inf` (báo `ValueError`).
- **Ràng buộc:** Cấm dùng `@`, `np.dot`, `np.matmul`, `np.einsum`.

### Bước 2: Oracle kiểm chứng (xác lập trước khi viết mã)
1. **Tính tay:**
   $$A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix},\quad B = \begin{pmatrix} 5 & 6 \\ 7 & 8 \end{pmatrix} \implies AB = \begin{pmatrix} 19 & 22 \\ 43 & 50 \end{pmatrix}$$
2. **Thư viện chuẩn:** `A @ B` trên `(1, 1)`, `(2, 3) @ (3, 4)`, `(4, 2) @ (2, 5)`.
3. **Tính chất toán học:** $A I_p = A$, $(AB)C = A(BC)$ (tính kết hợp).

### Bước 3: Prompt đã gửi cho AI
> Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt quy tắc trong `@flow/RULES.md`.
> Bối cảnh: Tôi đang thực hiện bước Pilot (Phần A7) bằng cách cài đặt hàm `pilot_matmul(A, B)` trong `src/mlmath/pilot.py` bằng Python 3.10+ và NumPy. CẤM DÙNG `@`, `np.dot`, `np.matmul`, `np.einsum`. ĐƯỢC TÁI SỬ DỤNG `mlmath.utils.as_float_array`.
> Bài toán: $c_{ij} = \sum_{k=0}^{p-1} a_{ik} b_{kj}$; xử lý `1x1`, chữ nhật, sai số chiều/NaN/Inf/1D `raise ValueError`; nêu thuật toán trước khi code và đề xuất 5 test case sau khi code.

### Bước 4: Mã AI sinh ra (lần 1)
AI trình bày công thức, các bước thuật toán $O(mpn)$ và rủi ro shape/làm tròn trước, sau đó sinh đúng hàm `pilot_matmul` dùng `as_float_array(..., ndim=2)` để tạo bản sao và 3 vòng lặp `i, j, k` cộng dồn `mat_a[i, k] * mat_b[k, j]` vào `result[i, j]`.

### Bước 5: Đọc – Hiểu – Giải thích bằng lời mình (Quality Gate 2)
- `as_float_array(A, ndim=2)` giúp kiểm tra mảng đủ 2 chiều, không rỗng, không chứa `NaN/Inf` và copy ra mảng `float64` mới để không làm biến đổi dữ liệu gốc của người dùng.
- Sau khi kiểm tra điều kiện tương thích chiều `p_a == p_b`, mỗi phần tử `result[i, j]` chính là tích vô hướng của hàng thứ `i` của `A` và cột thứ `j` của `B`, tính bằng vòng lặp `k` cộng dồn hoàn toàn thủ công (đã kiểm tra không có `@`, `np.dot`, `np.matmul`).
*(Ghi chú: thành viên phụ trách cần tự đọc lại 3 vòng lặp để sẵn sàng giải thích miệng khi vấn đáp).*

### Bước 6 & 7: Kiểm chứng & Gỡ lỗi (Quality Gate 3)
- Chạy `.\.venv\Scripts\pytest.exe tests/test_pilot.py -v`: **6/6 test PASSED trong 0.09s** (`test_pilot_matmul_hand_calculated`, 3 case `test_pilot_matmul_matches_numpy_oracle`, `test_pilot_matmul_algebraic_properties`, `test_pilot_matmul_invalid_shapes_and_values`).
- Sai số tương đối đối chiếu `A @ B` trên ma trận ngẫu nhiên `(4, 5) @ (5, 3)`: **`4.10e-17`** (mức epsilon máy).
- Lỗi gặp phải ở lần 1: **Không có lỗi logic** (đã rà soát đủ biên từ Bước 1–2 nhờ `utils.as_float_array`).

### Bước 8 & 9: Hoàn thiện, Commit & Phản tư Pilot
- **Mã commit Pilot:** `[Sẽ điền hash sau khi chạy git commit bước này]`
- **Bài học rút ra cho Phần B:**
  1. Khóa chặt quy ước `ndim=2` và tái sử dụng `mlmath.utils` ngay từ `spec` giúp AI không quên xử lý mảng 1D/rỗng/`NaN`.
  2. Tách quy trình thành **Prompt trước → Đọc hiểu duyệt Gate 2 → Ghi file & Chạy test Gate 3** giúp kiểm soát hoàn toàn code sinh ra thay vì copy mù quáng.
