# Phân tích & Phản biện — Chương 1 (Ma trận – Định thức)

## 1. Kết quả thực nghiệm & Đối chiếu sai số

### 1.1. So sánh thời gian chạy $O(n!)$ vs $O(n^3)$ (`benchmark_determinant_runtime`)
Đo thực tế bằng `time.perf_counter()` trên máy chạy Python 3.12 (`.venv`):

| Kích thước $n$ | `det_laplace` (ms) | `det_triangular` (ms) | Tăng tốc | Sai lệch $|\det_1 - \det_2|$ |
|---:|---:|---:|---:|---:|
| 3 | 0.096 | 0.085 | 1.1× | `0.00e+00` |
| 5 | 0.230 | 0.037 | 6.2× | `4.44e-16` |
| 7 | 8.920 | 0.094 | 94.9× | `5.33e-14` |
| 8 | 69.912 | 0.112 | 627.0× | `0.00e+00` |
| 9 | 602.503 | 0.136 | 4436.7× | `2.13e-14` |

### 1.2. Sai số nghịch đảo theo số điều kiện $\kappa(A)$ (Ma trận Hilbert $H_n$)
Thử nghiệm `inverse_gj` trên ma trận Hilbert $H_{i,j} = \frac{1}{i+j+1}$ (nổi tiếng điều kiện xấu):

| Kích thước $n$ | Số điều kiện $\kappa(H_n)$ | Sai số $\|H_n H_n^{-1} - I\|_F$ |
|---:|---:|---:|
| 2 | `1.93e+01` | `3.70e-17` |
| 4 | `1.55e+04` | `3.41e-13` |
| 6 | `1.50e+07` | `8.45e-10` |
| 8 | `1.53e+10` | `1.26e-06` |

Sai số tăng tỷ lệ thuận với $\kappa(H_n) \cdot \epsilon_{\text{mach}}$ ($\approx 2.22 \times 10^{-16}$). Với bài ML phương trình chuẩn $(X^T X)w = X^T y$, `solve_linear_gj` cho $\hat{w} = [1.468452, -2.039257, 0.477148, 3.037293]$, lệch so với `np.linalg.lstsq` chỉ `2.28e-15`.

---

## 2. Trả lời các câu hỏi phản biện Chương 1

1. **Vì sao khai triển Laplace không dùng được khi $n$ lớn?**
   Vì độ phức tạp thời gian của khai triển Laplace đệ quy là $O(n!)$ (với $n=9$ đã tốn `602.5 ms` và phải tạo tới hàng trăm nghìn ma trận con; nếu $n=20$ thì $20! \approx 2.43 \times 10^{18}$ phép gọi, bất khả thi). Trong khi đó biến đổi sơ cấp về tam giác chỉ mất $O(n^3)$ (`0.136 ms` tại $n=9$, nhanh hơn >4400 lần).

2. **Chọn pivot lớn nhất (partial pivoting) có ý nghĩa gì với sai số làm tròn?**
   Trong phép khử Gauss, hệ số nhân ở bước khử là $\text{factor} = a_{ik} / a_{kk}$. Nếu chọn pivot $|a_{kk}|$ quá nhỏ (gần $0$), hệ số nhân $|\text{factor}| \gg 1$ sẽ khuếch đại sai số dấu phẩy động của hàng pivot lên các hàng còn lại. Chọn hàng có $|a_{rk}|$ lớn nhất ở cột hiện tại đảm bảo $|\text{factor}| \le 1$, giữ ổn định số học.

3. **Mã AI sinh ra đã xử lý trường hợp pivot bằng 0 chưa?**
   Trong quy trình của nhóm, phần đặc tả `spec.md` và `RULES.md` đã ràng buộc ngay từ Bước 1–3 phải chọn partial pivoting và ném `ValueError` khi `max_abs <= tol`, nên mã `det_triangular`, `rref` và `inverse_gj` đều đã xử lý đúng ca `[[0, 1], [1, 0]]` (test `test_needs_row_swap` pass) và ma trận suy biến (test `test_singular_raises` pass). Tuy nhiên ở lượt sinh `exercises.py`, AI từng dùng `@` ở bước tạo dữ liệu mẫu trước khi được phát hiện và thay bằng `mat_mul` ở Gate 2.
