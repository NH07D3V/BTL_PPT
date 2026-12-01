# Phân tích & Phản biện — Chương 3 (Giải tích ma trận)

## 1. Kết quả thực nghiệm & Đồ thị
- **Bảng sai số đạo hàm số theo bước $\delta$** (hàm thử $f(x_1, x_2) = e^{x_1}\sin(x_2) + x_1^3$ tại $x_0 = (0.8, 0.6)$, đồ thị log-log lưu tại [docs/ch3_numerical_diff_error.png](../../docs/ch3_numerical_diff_error.png)):

| Bước $\delta$ | Sai phân tiến $o(\delta)$ | Sai phân trung tâm $o(\delta^2)$ | Nhận xét |
|---:|---:|---:|---|
| `1e-1` | `3.22e-01` | `1.25e-02` | Sai số cắt cụt lớn |
| `1e-3` | `3.09e-03` | `1.25e-06` | Trung tâm giảm bậc 2 rõ rệt |
| `1e-5` | `3.09e-05` | **`1.23e-10`** | Điểm tối ưu cho sai phân trung tâm |
| `1e-8` | `3.35e-08` | `2.10e-08` | Sai số làm tròn bắt đầu vượt sai số cắt cụt |
| `1e-11` | `2.91e-05` | `1.30e-05` | Mất chữ số có nghĩa (cancellation) |
| `1e-14` | `2.85e-02` | `6.31e-03` | Triệt tiêu số học nghiêm trọng |

- **Bảng đạo hàm giải tích (`DERIVATIVE_TABLE_NAMES`):** Toàn bộ 9 công thức (gồm $a^T x$, $Ax$, $x^T A x$, $\|Ax-b\|^2$, $\operatorname{tr}(AX)$, $\operatorname{tr}(X^T AX)$, $a^T X b$, $\|X\|_F^2$, $\det X$) đều pass kiểm chứng với `numerical_gradient` ở ngưỡng `rtol < 1e-5`.
- **Taylor bậc 1 vs bậc 2:** Đồ thị tại [docs/ch3_taylor_error.png](../../docs/ch3_taylor_error.png) xác nhận tốc độ hội tụ $O(\|\Delta x\|^2)$ vs $O(\|\Delta x\|^3)$ khi $x \to x_0$.

---

## 2. Trả lời các câu hỏi phản biện Chương 3

1. **Vì sao quy tắc tích cho hàm ma trận không giao hoán được các thừa số?**
   Phép nhân ma trận không có tính giao hoán ($AB \ne BA$, thậm chí đổi thứ tự có thể không khớp kích thước). Khi lấy vi phân $d(F(X)G(X)) = (dF(X))G(X) + F(X)(dG(X))$, thứ tự trái–phải của từng ma trận phải được giữ nguyên để khớp chiều và ánh xạ đúng về gradient.

2. **AI có nhầm giữa gradient dạng cột (numerator vs denominator layout) và dạng hàng không?**
   Có rất nhiều nguy cơ nhầm, đặc biệt với $\nabla_X \operatorname{tr}(AX) = A^T$ (theo denominator layout giữ nguyên kích thước `X.shape`) rất hay bị viết nhầm thành `A`, hoặc $\nabla (f^T g) = J_f^T g + J_g^T f$ nếu nhầm Jacobian chuyển vị. Nhóm khóa quy ước **gradient theo biến có cùng shape với biến đó** (`grad.shape == X.shape`), và test tự động bằng `numerical_gradient` ngay tại Bước 6 để bắt mọi lỗi chuyển vị.

3. **Vì sao $\delta$ quá nhỏ (như $10^{-11}$, $10^{-14}$) lại làm sai số số học tăng trở lại?**
   Tổng sai số gồm hai thành phần trái ngược: *sai số cắt cụt* $O(\delta^2)$ (giảm khi $\delta \to 0$) và *sai số làm tròn* $O(\epsilon_{\text{mach}} / \delta)$ (tăng mạnh khi $\delta \to 0$ do phép trừ $f(x+\delta) - f(x-\delta)$ giữa hai số gần bằng nhau bị triệt tiêu chữ số có nghĩa, rồi lại chia cho $2\delta$). Do đó tồn tại điểm cân bằng tối ưu $\delta^* \approx \epsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$ (thực nghiệm đạt `1.23e-10` tại $\delta = 10^{-5}$).
