# Tự học Chương 4: Tổ hợp và Xác suất

> **[NHẮC NHỞ BẮT BUỘC TRƯỚC KHI NỘP PDF]:** Đề bài quy định Chương 4 là **chương tự học**, bản tóm lược 1–2 trang phải được **viết lại bằng lời văn của chính bạn** (không nộp nguyên văn AI soạn). Hãy đọc khung ghi chú đối chiếu dưới đây, chỉnh sửa/diễn đạt lại theo đúng cách hiểu của bạn trước khi đưa vào báo cáo nộp!
> **Nguồn tham khảo đối chiếu:** Bài giảng học phần Chương 4; *Mathematics for Machine Learning* (Deisenroth et al., Chương 6); *Pattern Recognition and Machine Learning* (Bishop, Chương 1–2).

---

## Phần 1. Bản tóm lược lý thuyết cốt lõi

### 1.1. Tổ hợp và Nền tảng Xác suất
- **Hoán vị, Chỉnh hợp, Tổ hợp:** Hoán vị $P_n = n!$ đếm cách sắp thứ tự $n$ phần tử phân biệt; chỉnh hợp $A_n^k = \frac{n!}{(n-k)!}$ chọn $k$ phần tử *có xét thứ tự*; tổ hợp $C_n^k = \frac{n!}{k!(n-k)!}$ chọn $k$ phần tử *không xét thứ tự*. Khi lập trình với $n$ vừa/lớn (ví dụ $C_{50}^{25}$), tính $n!$ rồi mới chia dễ tràn số thực dấu phẩy động; thay vào đó dùng công thức nhân rút gọn đối xứng $\prod_{i=1}^{\min(k, n-k)} \frac{n-i+1}{i}$ hoặc tính trong không gian log (`lgamma`).
- **Xác suất có điều kiện, Xác suất đầy đủ và Định lý Bayes:** Với phân hoạch $\{A_i\}$ của không gian mẫu, $P(B) = \sum_i P(A_i) P(B \mid A_i)$ và
  $$P(A_i \mid B) = \frac{P(A_i) P(B \mid A_i)}{P(B)}$$
  Trong Machine Learning, $P(A_i)$ là **tiên nghiệm (prior)**, $P(B \mid A_i)$ là **hợp lý (likelihood)** và $P(A_i \mid B)$ là **hậu nghiệm (posterior)**. Sai lầm kinh điển là đánh đồng $P(A \mid B)$ với $P(B \mid A)$ (nhất là khi tỷ lệ nền của lớp hiếm rất nhỏ như xét nghiệm bệnh 1%).

### 1.2. Đại lượng ngẫu nhiên và Các phân phối quan trọng
- **Đặc trưng số:** Kỳ vọng $E[X]$ đo tâm phân phối; phương sai $D[X] = E[(X - E[X])^2]$ và độ lệch chuẩn đo độ phân tán (rủi ro); mốt ($\operatorname{Mod} X$) là giá trị có xác suất/mật độ lớn nhất; trung vị ($\operatorname{Med} X$) chia phân phối làm hai nửa xác suất $0.5$.
- **Phân phối rời rạc:** Nhị thức $B(n, p)$ (số lần thành công trong $n$ phép thử Bernoulli độc lập); Siêu bội $H(N, K, n)$ (rút *không hoàn lại*); Categorical (tổng quát Bernoulli cho $K$ nhãn); Poisson($\lambda$) (đếm số sự kiện hiếm trên khoảng thời gian/không gian).
- **Phân phối liên tục:** Đều $U(a, b)$; Mũ $\operatorname{Exp}(\lambda)$ (thời gian chờ không nhớ, chú ý $\lambda$ là *rate* nên $E[X] = 1/\lambda$); Chuẩn $\mathcal{N}(\mu, \sigma^2)$; cùng các phân phối phục vụ suy diễn thống kê ($\chi^2$, Student-$t$) và tiên nghiệm liên hợp ($\text{Beta}$, $\text{Dirichlet}$).
- **Phương pháp biến đổi ngược:** Nếu $F$ là CDF khả nghịch và $U \sim U(0, 1)$, thì $X = F^{-1}(U)$ tuân theo phân phối $F$ (ví dụ với phân phối mũ $F(x) = 1 - e^{-\lambda x} \implies X = -\frac{1}{\lambda}\ln(1 - U)$).

### 1.3. Luật số lớn, Định lý giới hạn trung tâm & Các bất đẳng thức
- **Luật số lớn (LLN):** Trung bình mẫu $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$ hội tụ theo xác suất về kỳ vọng lý thuyết $\mu$ khi $n \to \infty$ (cơ sở cho mô phỏng Monte Carlo).
- **Xấp xỉ chuẩn (CLT):** Khi $n$ đủ lớn, $\bar{X}_n$ xấp xỉ phân phối $\mathcal{N}(\mu, \sigma^2 / n)$, giải thích vì sao sai số chuẩn giảm theo tốc độ $O(1/\sqrt{n})$.
- **Các bất đẳng thức nồng độ:**
  - Markov ($X \ge 0$): $P(X \ge a) \le \frac{E[X]}{a}$.
  - Chebyshev: $P(|X - \mu| \ge \varepsilon) \le \frac{\operatorname{Var}(X)}{\varepsilon^2}$.
  - Chernoff (chặt hơn nhiều nhờ hàm sinh mô-men suy giảm theo hàm mũ) và Jensen ($f(E[X]) \le E[f(X)]$ với $f$ lồi — nền tảng chứng minh bất đẳng thức hội tụ và cực tiểu hóa KL/ELBO).

### 1.4. Vector ngẫu nhiên & Phân phối chuẩn nhiều chiều
- Hiệp phương sai $\operatorname{Cov}(X, Y) = E[(X - \mu_X)(Y - \mu_Y)]$ và tương quan $\rho \in [-1, 1]$ đo mức độ phụ thuộc **tuyến tính**.
- Để sinh vector ngẫu nhiên $\mathcal{N}(\mu, \Sigma)$, ta khai triển Cholesky $\Sigma = L L^T$ (Chương 2), sinh $Z \sim \mathcal{N}(0, I_d)$ độc lập rồi biến đổi tuyến tính $X = \mu + L Z$.

---

## Phần 2. 4 Câu hỏi tự đặt & Câu trả lời

### Câu hỏi 1: Tại sao trong bài toán xét nghiệm bệnh hiếm (tỷ lệ mắc 1%, độ nhạy 95%, dương tính giả 4%), người có kết quả dương tính vẫn chỉ có ~19.3% khả năng thực sự mắc bệnh?
- **Trả lời:** Vì tỷ lệ nền $P(\text{bệnh}) = 0.01$ rất nhỏ so với $0.99$ người khỏe mạnh. Dù tỷ lệ dương tính giả chỉ là $4\%$, $0.99 \times 0.04 = 0.0396$ người dương tính giả nhiều gấp hơn 4 lần số dương tính thật ($0.01 \times 0.95 = 0.0095$). Do đó $P(\text{bệnh} \mid +) = \frac{0.0095}{0.0095 + 0.0396} \approx 19.35\%$.
- **Nguồn đối chiếu:** Bài giảng Chương 4 (Bayes), kiểm chứng thực nghiệm tại `self_posed_basic_monte_carlo`.

### Câu hỏi 2: Hiệp phương sai $\operatorname{Cov}(X, Y) = 0$ có đồng nghĩa $X$ và $Y$ độc lập không?
- **Trả lời:** Không. $\operatorname{Cov}(X, Y) = 0$ chỉ nói không có tương quan *tuyến tính*. Ví dụ chọn $X \sim U(-1, 1)$ và $Y = X^2$: rõ ràng $Y$ phụ thuộc hoàn toàn vào $X$ (không độc lập), nhưng $E[X] = 0$ và $E[XY] = E[X^3] = 0$ nên $\operatorname{Cov}(X, Y) = 0$ (thử $10^5$ mẫu đo được `-0.00035`).
- **Nguồn đối chiếu:** MML Chương 6 & kiểm chứng Python trong `analysis.md`.

### Câu hỏi 3: Vì sao khi ước lượng xác suất điều kiện của biến cố hiếm bằng Monte Carlo, $N = 100\,000$ vẫn có thể sai lệch tới ~1%?
- **Trả lời:** Vì khi ước lượng $P(A \mid B)$, ta chỉ giữ lại các mẫu rơi vào tập $B$. Nếu $P(B) \approx 0.049$ thì trong $100\,000$ mẫu ban đầu chỉ có khoảng $4\,910$ mẫu nằm trong $B$, khiến sai số chuẩn $1/\sqrt{n_B}$ lớn hơn $\sqrt{20}$ lần so với $1/\sqrt{N}$.
- **Nguồn đối chiếu:** Kết quả debug thực tế test `test_self_posed_basic_bayes_monte_carlo` (Chương 4).

### Câu hỏi 4: Vai trò của tham số làm trơn Laplace $\alpha > 0$ trong `CategoricalNaiveBayes` là gì?
- **Trả lời:** Nếu một giá trị đặc trưng chưa từng xuất hiện cùng lớp $c$ trong tập train, xác suất ước lượng thô $\hat{P}(x_j = v \mid y = c) = 0$ sẽ kéo toàn bộ tích xác suất hậu nghiệm về `0` (zero-probability problem). Cộng thêm $\alpha$ ở tử số và $\alpha K_j$ ở mẫu số bảo đảm mọi xác suất có điều kiện luôn dương.
- **Nguồn đối chiếu:** PRML (Bishop), cài đặt tại `mlmath.ch4.CategoricalNaiveBayes`.
