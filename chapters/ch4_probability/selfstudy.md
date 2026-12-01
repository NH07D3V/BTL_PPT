# Tự học Chương 4: Tổ hợp và Xác suất

- **Sinh viên thực hiện:** Nguyễn Lê Gia Huy — MSSV: `038207000704`
- **Nguồn tài liệu tham khảo & đối chiếu:** Bài giảng học phần *Cơ sở toán cho Machine Learning* (Chương 4); *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong — Chương 6); *Pattern Recognition and Machine Learning* (Bishop — Chương 1–2).

---

## Phần 1. Tóm lược lý thuyết cốt lõi

### 1.1. Quy tắc đếm và Nền tảng Xác suất
- **Hoán vị, Chỉnh hợp, Tổ hợp:** Hoán vị $P_n = n!$ đếm số cách sắp thứ tự $n$ phần tử phân biệt; chỉnh hợp $A_n^k = \frac{n!}{(n-k)!}$ đếm số cách chọn $k$ phần tử *có quan tâm thứ tự*; tổ hợp $C_n^k = \frac{n!}{k!(n-k)!}$ đếm số cách chọn *không quan tâm thứ tự*. Khi cài đặt bằng máy tính cho $n$ lớn (như $C_{50}^{25}$), việc tính trực tiếp $n!$ rồi chia dễ vượt giới hạn dấu phẩy động hoặc gây tràn số; vì vậy cần tính theo nhân rút gọn nguyên $\prod_{i=1}^{\min(k, n-k)} \frac{n - i + 1}{i}$ hoặc chuyển sang không gian log bằng `lgamma`.
- **Xác suất có điều kiện, Xác suất đầy đủ và Định lý Bayes:** Với hệ đầy đủ các biến cố xung khắc $\{A_1, \dots, A_m\}$, xác suất xảy ra biến cố $B$ được phân tách qua công thức xác suất đầy đủ $P(B) = \sum_{i=1}^m P(A_i) P(B \mid A_i)$, từ đó suy ra định lý Bayes:
  $$P(A_i \mid B) = \frac{P(A_i) P(B \mid A_i)}{P(B)}$$
  Trong bài toán học máy xác suất, $P(A_i)$ là **tiên nghiệm (prior)** phản ánh hiểu biết ban đầu trước khi quan sát dữ liệu, $P(B \mid A_i)$ là **hàm hợp lý (likelihood)**, còn $P(A_i \mid B)$ là **hậu nghiệm (posterior)** sau khi cập nhật dữ liệu $B$. Một sai lầm phổ biến là đánh đồng $P(A \mid B)$ với $P(B \mid A)$, đặc biệt gây sai lệch rất mạnh khi tỷ lệ nền $P(A)$ của lớp hiếm nhỏ (như xét nghiệm bệnh hiếm 1%).

### 1.2. Đại lượng ngẫu nhiên và Các phân phối quan trọng
- **Các đặc trưng số:** Kỳ vọng $E[X]$ thể hiện giá trị trung bình dài hạn (tâm phân phối); phương sai $D[X] = \operatorname{Var}(X) = E[(X - E[X])^2]$ và độ lệch chuẩn $\sigma = \sqrt{D[X]}$ đo mức độ phân tán hay rủi ro; mốt ($\operatorname{Mod} X$) là giá trị có xác suất/mật độ cực đại; trung vị ($\operatorname{Med} X$) là mốc chia xác suất thành hai nửa $0.5$.
- **Họ phân phối rời rạc:**
  - *Nhị thức $B(n, p)$:* đếm số lần thành công trong $n$ phép thử Bernoulli độc lập, $P(X=k) = C_n^k p^k (1-p)^{n-k}$.
  - *Siêu bội $H(N, K, n)$:* rút $n$ phần tử **không hoàn lại** từ tổng thể $N$ phần tử chứa $K$ phần tử đạt chuẩn.
  - *Categorical:* mở rộng của Bernoulli cho $K$ trạng thái loại trừ nhau (nền tảng cho phân loại đa lớp và `CategoricalNaiveBayes`).
  - *Poisson($\lambda$):* đếm số sự kiện hiếm xuất hiện độc lập trên một khoảng thời gian/không gian với cường độ trung bình $\lambda$, có $E[X] = D[X] = \lambda$.
- **Họ phân phối liên tục:**
  - *Đều $U(a, b)$:* mật độ hằng $1/(b-a)$ trên $[a, b]$.
  - *Mũ $\operatorname{Exp}(\lambda)$:* mô hình thời gian chờ giữa các sự kiện Poisson (tính không nhớ), chú ý $\lambda > 0$ là tham số tốc độ (*rate*) nên $E[X] = 1/\lambda$ và $D[X] = 1/\lambda^2$.
  - *Chuẩn $\mathcal{N}(\mu, \sigma^2)$:* phân phối trung tâm của thống kê học nhờ Định lý giới hạn trung tâm.
  - *Các phân phối liên kết sang Chương 6 (Ước lượng):* $\chi^2_k$ (tổng bình phương $k$ biến chuẩn tắc, dùng cho khoảng tin cậy phương sai), Student-$t_k$ (dùng cho khoảng tin cậy trung bình khi chưa biết $\sigma^2$), và cặp phân phối tiên nghiệm liên hợp $\text{Beta}(\alpha, \beta)$ / $\text{Dirichlet}(\boldsymbol{\alpha})$ cho Bernoulli/Categorical trong ước lượng MAP.
- **Kỹ thuật sinh mẫu bằng biến đổi ngược:** Nếu $F$ là hàm phân phối tích lũy liên tục, đơn điệu tăng và $U \sim U(0, 1)$, thì $X = F^{-1}(U)$ tuân theo đúng phân phối $F$. Với phân phối mũ $F(x) = 1 - e^{-\lambda x}$, công thức sinh mẫu là $X = -\frac{1}{\lambda}\ln(1 - U)$.

### 1.3. Luật số lớn, Xấp xỉ chuẩn và Các bất đẳng thức xác suất
- **Luật số lớn (LLN):** Khi các quan sát $X_1, \dots, X_n$ độc lập cùng phân phối với kỳ vọng hữu hạn $\mu$, trung bình mẫu $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$ hội tụ theo xác suất về $\mu$. Đây là nền tảng bảo chứng cho mọi phép mô phỏng Monte Carlo.
- **Định lý giới hạn trung tâm (CLT):** Bất kể phân phối gốc $X_i$ có lệch mạnh (như phân phối mũ), khi $n$ đủ lớn (thường $n \ge 30$), trung bình mẫu $\bar{X}_n$ xấp xỉ $\mathcal{N}(\mu, \sigma^2/n)$, kéo theo sai số ước lượng giảm theo tốc độ $O(1/\sqrt{n})$.
- **Các bất đẳng thức cơ bản:**
  - *Markov* ($X \ge 0, a > 0$): $P(X \ge a) \le \frac{E[X]}{a}$.
  - *Chebyshev* ($\varepsilon > 0$): $P(|X - \mu| \ge \varepsilon) \le \frac{D[X]}{\varepsilon^2}$ — đúng tổng quát cho mọi phân phối có phương sai hữu hạn nhưng khá lỏng với phân phối chuẩn.
  - *Chernoff* (chặt theo hàm mũ nhờ hàm sinh mô-men) và *Jensen* ($f(E[X]) \le E[f(X)]$ với $f$ lồi — dùng chứng minh tính không âm của phân kỳ KL và suy ra cận dưới ELBO trong học máy).

### 1.4. Vector ngẫu nhiên và Phân phối chuẩn nhiều chiều
- Hiệp phương sai $\operatorname{Cov}(X, Y) = E[(X - \mu_X)(Y - \mu_Y)]$ và hệ số tương quan $\rho_{XY} = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$ đo mức độ liên hệ **tuyến tính** giữa hai biến; với danh mục kết hợp $sX + (1-s)Y$, phương sai là $\operatorname{Var}(sX+(1-s)Y) = s^2 \sigma_X^2 + (1-s)^2 \sigma_Y^2 + 2s(1-s)\operatorname{Cov}(X, Y)$, đạt cực tiểu khi lấy đạo hàm theo $s$ bằng 0.
- Để sinh mẫu vector ngẫu nhiên chuẩn nhiều chiều $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, ta áp dụng phân tích Cholesky $\boldsymbol{\Sigma} = L L^T$ (Chương 2), sinh vector chuẩn tắc độc lập $Z \sim \mathcal{N}(0, I_d)$ bằng phép biến đổi Box–Muller rồi tính $X = \boldsymbol{\mu} + L Z$.

---

## Phần 2. Năm câu hỏi tự đặt & Đáp án đối chiếu

### Câu hỏi 1: Vì sao trong xét nghiệm bệnh hiếm (tỷ lệ mắc 1%, độ nhạy 95%, dương tính giả 4%), người nhận kết quả dương tính vẫn chỉ có ~19.35% khả năng thực sự mắc bệnh?
- **Đáp án:** Tỷ lệ nền $P(\text{bệnh}) = 0.01$ rất nhỏ so với $99\%$ người khỏe mạnh. Do đó phần dương tính giả $0.99 \times 0.04 = 0.0396$ lớn gấp hơn 4 lần phần dương tính thật $0.01 \times 0.95 = 0.0095$. Theo định lý Bayes:
  $$P(\text{bệnh} \mid +) = \frac{0.0095}{0.0095 + 0.0396} \approx 0.19348 \text{ (19.35\%)}.$$
- **Đối chiếu:** Bài giảng Chương 4 (Bayes) và kiểm chứng Monte Carlo tại `self_posed_basic_monte_carlo`.

### Câu hỏi 2: Hiệp phương sai $\operatorname{Cov}(X, Y) = 0$ có suy ra $X$ và $Y$ độc lập không?
- **Đáp án:** **Không.** $\operatorname{Cov}(X, Y) = 0$ chỉ khẳng định không có tương quan *tuyến tính*. Lấy phản ví dụ $X \sim U(-1, 1)$ và $Y = X^2$: $Y$ phụ thuộc hoàn toàn vào $X$, nhưng do đối xứng quanh $0$ nên $E[X] = 0$ và $E[XY] = E[X^3] = 0 \implies \operatorname{Cov}(X, Y) = 0$ (kiểm tra $100\,000$ mẫu đo được `-0.00035`).
- **Đối chiếu:** MML Chương 6 và thực nghiệm trong `chapters/ch4_probability/analysis.md`.

### Câu hỏi 3: Vì sao khi mô phỏng Monte Carlo xác suất điều kiện $P(A \mid B)$ của biến cố hiếm, tổng cỡ mẫu $N = 100\,000$ vẫn có thể lệch tới ~1%?
- **Đáp án:** Khi ước lượng tần suất có điều kiện, chỉ các mẫu thỏa điều kiện $B$ mới được dùng ở mẫu số. Với $P(+) \approx 0.0491$, trong $100\,000$ mẫu ban đầu chỉ còn $n_+ \approx 4\,910$ mẫu hiệu dụng, nên độ lệch chuẩn ước lượng $\approx \sqrt{p(1-p)/n_+} \approx 0.0056$ (dao động $2\sigma$ dễ vượt `0.01`). Tăng lên $N = 500\,000$ giúp sai số hạ xuống `9.38e-04`.
- **Đối chiếu:** Quá trình gỡ lỗi test `test_self_posed_basic_bayes_monte_carlo` (Chương 4).

### Câu hỏi 4: Tham số làm trơn Laplace $\alpha > 0$ trong `CategoricalNaiveBayes` giải quyết vấn đề gì?
- **Đáp án:** Nếu một giá trị đặc trưng $x_j = v$ không xuất hiện trong lớp $c$ của tập huấn luyện, ước lượng tần suất thô $\hat{P}(x_j = v \mid y = c) = 0$ sẽ kéo tích hợp lý về `0` (gây `log(0) = -inf`), xóa sạch bằng chứng của mọi đặc trưng khác. Cộng $\alpha$ ở tử số và $\alpha K_j$ ở mẫu số bảo đảm mọi xác suất có điều kiện luôn dương và tổng bằng `1`.
- **Đối chiếu:** PRML (Bishop) và đối chiếu `sklearn.naive_bayes.CategoricalNB` trong `tests/test_ch4.py`.

### Câu hỏi 5: Mối liên hệ giữa các phân phối $\chi^2$, Student-$t$, Beta ở Chương 4 với các bài toán ước lượng ở Chương 6 là gì?
- **Đáp án:** Nếu mẫu $X_1, \dots, X_n \sim \mathcal{N}(\mu, \sigma^2)$ thì đại lượng trục $(n-1)S'^2 / \sigma^2$ tuân theo $\chi^2_{n-1}$ (dùng lập khoảng tin cậy phương sai `ci_variance`), còn $\frac{\bar{X} - \mu}{S'/\sqrt{n}}$ tuân theo Student-$t_{n-1}$ (dùng lập khoảng tin cậy trung bình chưa biết phương sai `ci_mean_unknown_var`). Riêng phân phối $\text{Beta}(\alpha, \beta)$ là tiên nghiệm liên hợp của Bernoulli/Nhị thức, giúp hậu nghiệm vẫn là $\text{Beta}(\alpha + m, \beta + n - m)$ với công thức MAP đóng ở Chương 6.
- **Đối chiếu:** Liên kết trực tiếp `mlmath.ch4` $\leftrightarrow$ `mlmath.ch6`.
