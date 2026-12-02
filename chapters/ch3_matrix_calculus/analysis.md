# Phân tích & Phản biện — Chương 3 (Giải tích ma trận)

## 1. Kết quả thực nghiệm & Đồ thị
- **Bảng sai số đạo hàm số theo bước $\delta$** (hàm thử $f(x_1, x_2) = e^{x_1}\sin(x_2) + x_1^3$ tại $x_0 = (0.8, 0.6)$, đồ thị log-log lưu tại [docs/ch3_numerical_diff_error.png](../../docs/ch3_numerical_diff_error.png)):

| Bước $\delta$ | Sai phân tiến, cắt cụt $O(\delta)$ | Sai phân trung tâm, cắt cụt $O(\delta^2)$ | Nhận xét |
|---:|---:|---:|---|
| `1e-1` | `3.22e-01` | `1.25e-02` | Sai số cắt cụt lớn |
| `1e-3` | `3.09e-03` | `1.25e-06` | Trung tâm giảm bậc 2 rõ rệt |
| `1e-5` | `3.09e-05` | **`1.23e-10`** | Điểm tối ưu cho sai phân trung tâm |
| `1e-8` | `3.35e-08` | `2.10e-08` | Sai số làm tròn bắt đầu vượt sai số cắt cụt |
| `1e-11` | `2.91e-05` | `1.30e-05` | Mất chữ số có nghĩa (cancellation) |
| `1e-14` | `2.85e-02` | `6.31e-03` | Triệt tiêu số học nghiêm trọng |

Trong số học chính xác, xét hàm một biến dọc theo trục tọa độ đang lấy đạo hàm. Khai triển Taylor cho sai số cắt cụt $O(\delta)$ của sai phân tiến khi đạo hàm bậc hai liên tục. Với sai phân trung tâm, các hạng bậc hai triệt tiêu khi lấy hiệu, cho sai số cắt cụt $O(\delta^2)$ khi đạo hàm bậc ba liên tục.

Với $f(x)=x^3$, ta có $f'(1)=3$ và $f(1\pm\delta)=1\pm3\delta+3\delta^2\pm\delta^3$. Hai thương sai phân tại $x=1$ là

$$
\frac{f(1+\delta)-f(1)}{\delta}=3+3\delta+\delta^2,
\qquad
\frac{f(1+\delta)-f(1-\delta)}{2\delta}=3+\delta^2.
$$

Sau khi trừ $3$, các sai số lần lượt là $3\delta+\delta^2$ và $\delta^2$. Chia cho $\delta$ và $\delta^2$ tương ứng thì thu được $3+\delta\to3$ và $1\to1$ khi $\delta\to0^+$. Điều kiện little-$o$ đòi hỏi các giới hạn bằng $0$, nên ví dụ này bác bỏ cả hai khẳng định little-$o$ trong trường hợp tổng quát. Test đối chiếu sai số có dấu ở hai bước $0.125$ và $0.0625$.

- **Bảng đạo hàm giải tích (`DERIVATIVE_TABLE_NAMES`):** Toàn bộ 9 công thức (gồm $a^T x$, $Ax$, $x^T A x$, $\|Ax-b\|^2$, $\operatorname{tr}(AX)$, $\operatorname{tr}(X^T AX)$, $a^T X b$, $\|X\|_F^2$, $\det X$) đều pass kiểm chứng với `numerical_gradient` ở ngưỡng `rtol < 1e-5`.
- **Taylor bậc 1 vs bậc 2:** Đồ thị tại [docs/ch3_taylor_error.png](../../docs/ch3_taylor_error.png) xác nhận tốc độ hội tụ $O(\|\Delta x\|^2)$ vs $O(\|\Delta x\|^3)$ khi $x \to x_0$.

---

## 2. Trả lời các câu hỏi phản biện Chương 3

1. **Vì sao quy tắc tích cho hàm ma trận không giao hoán được các thừa số?**
   Phép nhân ma trận không có tính giao hoán ($AB \ne BA$, thậm chí đổi thứ tự có thể không khớp kích thước). Khi lấy vi phân $d(F(X)G(X)) = (dF(X))G(X) + F(X)(dG(X))$, thứ tự trái–phải của từng ma trận phải được giữ nguyên để khớp chiều và ánh xạ đúng về gradient.

2. **AI có nhầm giữa gradient dạng cột (numerator vs denominator layout) và dạng hàng không?**
   Có rất nhiều nguy cơ nhầm, đặc biệt với $\nabla_X \operatorname{tr}(AX) = A^T$ (theo denominator layout giữ nguyên kích thước `X.shape`) rất hay bị viết nhầm thành `A`, hoặc $\nabla (f^T g) = J_f^T g + J_g^T f$ nếu nhầm Jacobian chuyển vị. Nhóm khóa quy ước **gradient theo biến có cùng shape với biến đó** (`grad.shape == X.shape`), và test tự động bằng `numerical_gradient` ngay tại Bước 6 để bắt mọi lỗi chuyển vị.

3. **Vì sao $\delta$ quá nhỏ (như $10^{-11}$, $10^{-14}$) lại làm sai số số học tăng trở lại?**
   Sai số cắt cụt là hiệu giữa thương sai phân trong số học chính xác và đạo hàm đúng. Sai số làm tròn là phần chênh lệch do tính thương đó bằng số dấu phẩy động. Trong cả hai công thức, tử số là hiệu của hai giá trị hàm gần nhau. Sai số tuyệt đối cỡ $\epsilon_{\text{mach}}$ ở các giá trị hàm có độ lớn cỡ $1$ có thể bị khuếch đại đến cỡ $\epsilon_{\text{mach}}/\delta$ sau khi chia. Với sai phân trung tâm, cân bằng hạng này với sai số cắt cụt $O(\delta^2)$ cho bước có cỡ $\epsilon_{\text{mach}}^{1/3}$ (khoảng $6\times10^{-6}$ trong số học `float64`).
