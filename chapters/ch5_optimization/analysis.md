# Phân tích & Phản biện — Chương 5 (Các bài toán tối ưu)

## 1. Kết quả thực nghiệm hội tụ & Đường đồng mức

Thí nghiệm tối ưu hàm toàn phương $f(x) = \frac{1}{2}x^T A x - b^T x$ với $A = \begin{pmatrix}6 & 2 \\ 2 & 1.5\end{pmatrix}$ ($\lambda_{\min} \approx 0.740$, $\lambda_{\max} \approx 6.760$), $b = (4, 1)^T$, xuất phát tại $x_0 = (-1.5, 2.0)^T$, nghiệm chính xác $x^* = (0.8, -0.4)^T$, $f(x^*) = -1.4$ (đồ thị lưu tại `docs/ch5_gd_contours.png`):

| Thuật toán | Cấu hình bước | Số vòng lặp | Trạng thái (`tol=1e-6` / `1e-8`) | Giá trị $f$ cuối | Nhận xét quỹ đạo |
|---|---|---:|---|---|---|
| GD constant | `lr=0.12` | 158 | Hội tụ | `-1.400000` | Dao động zig-zag nhẹ dọc thung lũng hẹp do điều kiện số $\kappa(A) \approx 9.14$ |
| GD decay | `lr=0.25, schedule='decay'` | 200 (chạm `max_iter`) | Chưa đạt `tol` | `-1.399864` | Bước giảm theo $1/\sqrt{k+1}$ nhanh ở đầu nhưng chậm hẳn về đuôi |
| GD backtracking | Armijo (`alpha=1e-4, beta=0.5`) | 68 | Hội tụ | `-1.400000` | Tự điều chỉnh bước thích nghi, giảm hơn 2 lần số bước so với `lr` cố định |
| GD momentum | `lr=0.12, momentum=0.7` | 85 | Hội tụ | `-1.400000` | Triệt tiêu bớt dao động phương ngang, vọt nhẹ rồi ôm nhanh về $x^*$ |
| Newton method | Giải HVP bằng `solve_linear_gj` | **1** | Hội tụ | **`-1.400000`** | Với hàm toàn phương, $H(x)=A$ hằng nên đi thẳng tới nghiệm sau đúng 1 bước |

### Chẩn đoán phân kỳ khi bước học quá lớn
- Ngưỡng ổn định lý thuyết cho GD bước cố định trên hàm toàn phương là $\eta < \frac{2}{\lambda_{\max}} \approx \frac{2}{6.760} \approx 0.2958$.
- Khi thử `lr=0.35` ($> 0.2958$), sau 30 bước (`max_iter=30`), giá trị $f(x_k)$ bùng nổ theo cấp số nhân: `7.75` $\to$ `11.114` $\to$ `19.450` $\to$ `36.136` $\to$ **`7.6646e+08`** tại $x_{30} \approx [-14074.45, -5351.80]^T$.

### Thực nghiệm Logistic Regression có chính quy hóa L2 (n=120, d=3, $\lambda=0.05$)
- `gradient_descent(backtracking=True, tol=1e-7)`: hội tụ sau **99 vòng**, loss = `0.536578333894`.
- `newton_method(tol=1e-8)`: hội tụ sau **4 vòng**, loss = `0.536578333894`, `x_opt = [0.34096891, 1.09016976, -0.74941277]`.
- Đối chiếu oracle `scipy.optimize.minimize(..., method="BFGS", options={"gtol": 1e-10})`: sai khác tham số tối đa chỉ **`1.46e-08`**.

### Kết quả 4 đề mẫu bài giảng & Đưa bài LP về dạng chuẩn ($Ax = b, x \ge 0$)
1. **Nhà xuất bản (LP chuẩn bằng biến bù slack):**
   - Biến quyết định $x = (x_1, x_2, x_3, x_4)^T \ge 0$ lần lượt là lượng chuyển $C\to A, C\to B, D\to A, D\to B$, hàm mục tiêu $\min c^T x = 50x_1 + 80x_2 + 100x_3 + 40x_4$.
   - Thêm 2 biến bù tồn kho $s_1, s_2 \ge 0$ (cước `0`) để đưa bất đẳng thức tồn kho về đúng **dạng chuẩn** $A \tilde{x} = b, \tilde{x} = (x_1, x_2, x_3, x_4, s_1, s_2)^T \ge 0$:
     $$x_1 + x_2 + s_1 = 1000,\quad x_3 + x_4 + s_2 = 800,\quad x_1 + x_3 = 800,\quad x_2 + x_4 = 600.$$
   - Nghiệm tối ưu: `x = [800, 0, 0, 600]` ($s_1 = 200, s_2 = 200$), tổng chi phí nhỏ nhất **`64,000`** nghìn đồng (khớp tính tay).
2. **Cắt thanh 100cm (LP chuẩn bằng biến dư surplus):**
   - Ba kiểu cắt $P_1(2\times 45\text{ dư }10)$, $P_2(1\times 45 + 1\times 30\text{ dư }25)$, $P_3(3\times 30\text{ dư }10)$; tối thiểu hóa tổng phần dư $10x_1 + 25x_2 + 10x_3$.
   - Thêm 2 biến dư $e_1, e_2 \ge 0$ để đưa ràng buộc $2x_1 + x_2 \ge 30, x_2 + 3x_3 \ge 40$ về dạng chuẩn $2x_1 + x_2 - e_1 = 30$, $x_2 + 3x_3 - e_2 = 40$, $x, e \ge 0$.
   - Phương án LP liên tục tối ưu gồm `15` thanh kiểu $P_1$ và `13.333` thanh kiểu $P_3$ ($e_1 = e_2 = 0$), tổng phần dư nhỏ nhất **`283.333`** cm (`feasible=True`).
3. **Vận tải cân bằng và vận tải mở:** Dùng chung cầu `[800, 600]` và cước của bài nhà xuất bản. Sau khi cân bằng, mỗi hàng của kế hoạch ứng với một điểm phát và mỗi cột ứng với một điểm thu. Mã giải LP ở dạng $A_{eq} x=b_{eq}, x\ge0$ và test đối chiếu từng tuyến, tổng các hàng/cột và chi phí với nghiệm tính tay.

   | Trường hợp | Cung ban đầu | Điểm giả | Kế hoạch tối ưu theo hàng | Chi phí (nghìn đồng) |
   |---|---|---|---|---:|
   | $S=R$ | `[800, 600]` | — | `[[800, 0], [0, 600]]` | 64000 |
   | $S>R$ | `[1000, 800]` | Thu 400, cước 0 | `[[800, 0, 200], [0, 600, 200]]` | 64000 |
   | $S<R$ | `[800, 400]` | Phát 200, cước 0 | `[[800, 0], [0, 400], [0, 200]]` | 56000 |

   Trong ca thiếu cung, 200 cuốn từ điểm phát giả biểu diễn phần nhu cầu của B chưa được đáp ứng bằng hàng thật.

4. **Thuyền đến đảo:** Với $a=(6,5)$ và đảo $[0,4]\times[0,3]$, mỗi tọa độ của điểm gần nhất là tọa độ tương ứng của thuyền được giới hạn vào khoảng của đảo. Đáp án là $(4,3)$ và khoảng cách $2\sqrt2$. Khi viết $\tfrac12\|x-a\|^2$ theo dạng QP, lấy $P=I$, $q=-a$ và bỏ hằng số $\tfrac12a^Ta$. Chạy trên cùng $G,h$ cho kết quả sau.

   | Phương pháp | Nghiệm (làm tròn 6 chữ số) | Khoảng cách | Vòng lặp |
   |---|---|---:|---:|
   | CVXOPT 1.3.3 | $(4,3)$ | 2.828427 | 5 |
   | Gradient chiếu (Dykstra) | $(4,3)$ | 2.828427 | 2 |
   | Frank–Wolfe | $(4,3)$ | 2.828427 | 1 |

   Cả ba nghiệm thỏa $Gx\le h$. Với biến thể thuyền $(5,4)$ và đảo có cạnh xiên $x_1+x_2\le 4$, $x_1\le3$, $x\ge0$, cả ba phương pháp cho nghiệm $(2.5,1.5)$, khoảng cách $5/\sqrt2$ và lần lượt dùng 6, 2, 2 vòng lặp. Số vòng lặp phản ánh tiêu chuẩn dừng của từng bộ giải trên hai ví dụ này.

---

## 2. Trả lời các câu hỏi phản biện Chương 5

1. **Vì sao với hàm lồi mọi cực tiểu địa phương đều là cực tiểu toàn cục?**
   Giả sử $x^*$ là cực tiểu địa phương của hàm lồi $f$ trên tập lồi $D$, nhưng tồn tại $y \in D$ sao cho $f(y) < f(x^*)$. Xét đoạn thẳng nối $x^*$ và $y$: $z(\theta) = (1-\theta)x^* + \theta y$ với $\theta \in (0, 1)$. Do $D$ lồi nên $z(\theta) \in D$, và với $\theta$ đủ nhỏ thì $z(\theta)$ nằm trong lân cận của $x^*$. Theo định nghĩa hàm lồi:
   $$f(z(\theta)) \le (1-\theta)f(x^*) + \theta f(y) = f(x^*) - \theta\bigl(f(x^*) - f(y)\bigr) < f(x^*).$$
   Điều này mâu thuẫn với giả thiết $x^*$ là cực tiểu địa phương. Vậy không thể tồn tại điểm nào tốt hơn $x^*$ trên toàn miền.

2. **Phương pháp Newton hội tụ bậc hai nhanh hơn Gradient Descent, nhưng đắt đỏ ở đâu khi số chiều $d$ lớn?**
   - **Chi phí tính toán & lưu trữ Hessian:** mỗi bước cần lưu ma trận $H(x_k) \in \mathbb{R}^{d \times d}$ tốn $O(d^2)$ bộ nhớ và tính đủ $d(d+1)/2$ đạo hàm riêng bậc hai. Khi $d = 10^5$–$10^9$ (mạng neural), chỉ riêng ma trận $H$ đã không chứa nổi trong RAM.
   - **Chi phí giải hệ tuyến tính $H(x_k) d_k = -\nabla f(x_k)$:** dùng khử Gauss / Cholesky tốn $O(d^3)$ phép tính ở *mỗi* vòng lặp, so với $O(d)$ của mỗi bước Gradient Descent (hoặc L-BFGS / Newton–CG xấp xỉ Hessian–vector product). Ngoài ra, với hàm không lồi, $H(x_k)$ có thể không xác định dương làm bước Newton đi về điểm yên ngựa hoặc cực đại.

3. **Bài vận tải mở khác bài vận tải cân bằng ở điểm nào, và AI có xử lý đúng việc thêm trạm phát/trạm thu giả không?**
   - Trong bài toán vận tải cân bằng, $\sum_i a_i = \sum_j b_j$ nên mọi ràng buộc phát và thu đều là đẳng thức. Ở bài vận tải mở ($\sum_i a_i \ne \sum_j b_j$): nếu dư cung ($\sum a_i > \sum b_j$) ta thêm **1 trạm thu giả** có nhu cầu $\sum a_i - \sum b_j$ với cước vận chuyển bằng `0`; nếu thiếu cung ($\sum a_i < \sum b_j$) ta thêm **1 trạm phát giả** có lượng cung $\sum b_j - \sum a_i$ với cước `0` (hoặc cước phạt nếu tính thiệt hại thiếu hàng).
   - Khi cài đặt bằng `solve_lp`, việc thêm biến dòng chảy giả từ các kho tới trạm $E$ với trọng số `c = 0` đưa bài toán về đúng dạng ma trận đẳng thức $A_{eq} x = b_{eq}$, và nghiệm `[800, 0, 200, 0, 600, 200]` khớp hoàn toàn chi phí `64,000` của Đề mẫu 1.
