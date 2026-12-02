# Spec Chương 4: Tổ hợp và Xác suất (Tự học + Lập trình)

> **Lưu ý:** Hoàn thành phần tự học tại [selfstudy.md](selfstudy.md) song song hoặc trước khi lập trình. Mọi hàm trong `src/mlmath/ch4.py` không được gọi `scipy.stats.*.pmf/pdf/cdf/rvs`.

---

## 1. Đặc tả các hàm bắt buộc (`mlmath.ch4`)

### Spec 4.1: Tổ hợp an toàn số học (`permutations_count`, `arrangements_count`, `combinations_count`)
- **Mục tiêu:** Tính $P_n$, $A_n^k$, $C_n^k$ không bị tràn số khi $n$ vừa/lớn (dùng nhân rút gọn tối ưu $C_n^k = \prod_{i=1}^{\min(k,n-k)} \frac{n - i + 1}{i}$ hoặc `math.lgamma`).
- **Trường hợp biên:** $k = 0$, $k = n$, $k < 0$ hoặc $k > n$ (`raise ValueError` hoặc trả `0` theo spec rõ ràng).
- **Oracle:** `math.comb`, `math.perm`, `math.factorial`.

### Spec 4.2: Xác suất đầy đủ & Bayes (`total_probability`, `bayes_posterior`)
- **Công thức:** $P(B) = \sum_i P(A_i)P(B \mid A_i)$; $P(A_i \mid B) = \frac{P(A_i)P(B \mid A_i)}{P(B)}$.
- **Trường hợp biên:** `sum(priors) != 1`, xác suất âm (`ValueError`), mẫu số $P(B) = 0$ (`ValueError`).
- **Oracle:** Tính tay + mô phỏng Monte Carlo $N = 10^5$ mẫu (sai số giảm theo $1/\sqrt{N}$).

### Spec 4.3: Các phân phối & Sinh mẫu biến đổi ngược
- **Hàm:** `binomial_pmf/cdf`, `hypergeometric_pmf`, `poisson_pmf/cdf`, `uniform_pdf/cdf`, `sample_uniform`, `exponential_pdf/cdf`, `sample_exponential`, `normal_pdf/cdf`.
- **Chú ý quy ước tham số:** `lam > 0` ở phân phối mũ là **rate** ($\mathbb{E}[X] = 1/\lambda$), tương ứng `scale = 1/lam` trong `scipy.stats.expon`.
- **Oracle:** `scipy.stats` (`binom`, `hypergeom`, `poisson`, `uniform`, `expon`, `norm`) + histogram so sánh với đường mật độ lý thuyết.

### Spec 4.4: Bảng phân phối 1D/2D, Bất đẳng thức & Chuẩn nhiều chiều
- **Hàm:** `discrete_summary` ($EX, DX, \operatorname{Mod} X, \operatorname{Med} X$), `joint_discrete_analysis` (biên, hiệp phương sai, tương quan, $E[Y|X=x]$, $s^*$ tối ưu rủi ro), `markov_bound`, `chebyshev_bound`, `sample_multivariate_normal` (dùng `mlmath.ch2.cholesky_decomp`).
- **Oracle:** Kiểm chứng Luật số lớn và Xấp xỉ chuẩn $\mathcal{N}(\mu, \sigma^2/n)$ bằng mô phỏng; ước lượng lại $\hat{\mu}, \hat{\Lambda}$ từ mẫu chuẩn nhiều chiều.

---

## 2. Đề mẫu từ bài giảng (`chapters/ch4_probability/src/exercises.py`)
1. Chọn sản phẩm ngẫu nhiên từ 3 phân xưởng có tỷ lệ sản lượng và phế phẩm cho trước (xác suất đầy đủ, Bayes).
2. Bài trắc nghiệm nhiều câu chọn ngẫu nhiên: tìm số câu đúng có khả năng nhất (Bernoulli).
3. Bảng phân phối lãi suất dự án đầu tư: tính lãi suất bình quân, độ lệch chuẩn, xác suất lỗ, chọn dự án theo rủi ro.
4. Bảng phân phối đồng thời $(X, Y)$ cổ phiếu – trái phiếu: tìm tỷ lệ $s$ cho kỳ vọng lớn nhất và rủi ro nhỏ nhất.

---

## 3. Hai bài tập tự đặt

### Bài 4.1 (Cơ bản): Xét nghiệm bệnh hiếm bằng Bayes & kiểm chứng Monte Carlo (`self_posed_basic_monte_carlo`)
- **Đầu vào cụ thể:** Tỷ lệ mắc `0.01`, độ nhạy `P(+|bệnh) = 0.95`, dương tính giả `P(+|khỏe) = 0.04`.
- **Đáp án & Oracle đối chiếu:** $P(\text{bệnh} \mid +) = \frac{0.0095}{0.0095 + 0.0396} \approx 0.19348$, đối chiếu Monte Carlo tới $N = 500\,000$ (sai số `9.38e-4`).

### Bài 4.2 (Ứng dụng ML): Phân loại dữ liệu rời rạc bằng `CategoricalNaiveBayes`
- **Dữ liệu đầu vào cụ thể:** `160` mẫu train / `40` mẫu test (`default_rng(42)`), 4 đặc trưng rời rạc $\in \{0,1,2,3\}$, làm trơn Laplace $\alpha = 1.0$.
- **Đáp án & Oracle đối chiếu:** `sklearn.naive_bayes.CategoricalNB(alpha=1.0)` (khớp xác suất tuyệt đối, accuracy `97.5%`).

---

## 4. Minh họa năm phân phối bằng mô phỏng

Sinh $N = 20\,000$ mẫu cho mỗi phân phối bằng một bộ sinh `numpy.random.default_rng(42)`, theo thứ tự trong bảng. Tính trung bình và phương sai mẫu hiệu chỉnh ($ddof=1$), rồi đối chiếu với kỳ vọng và phương sai lý thuyết.

| Phân phối | Tham số | Kỳ vọng | Phương sai | Nguồn sinh mẫu |
|---|---|---:|---:|---|
| Nhị thức | $n=12$, $p=0.35$ | $np=4.2$ | $np(1-p)=2.73$ | NumPy `Generator.binomial` |
| Poisson | $\lambda=4$ | $\lambda=4$ | $\lambda=4$ | NumPy `Generator.poisson` |
| Chuẩn | $\mu=1$, $\sigma=1.5$ | $\mu=1$ | $\sigma^2=2.25$ | NumPy `Generator.normal` |
| Đều | $[a,b]=[-1,3]$ | $(a+b)/2=1$ | $(b-a)^2/12=4/3$ | `mlmath.ch4.sample_uniform`, $X=a+(b-a)U$ |
| Mũ | Tham số tốc độ $\lambda=1.5$ | $1/\lambda=2/3$ | $1/\lambda^2=4/9$ | `mlmath.ch4.sample_exponential`, $X=-\ln(1-U)/\lambda$ |

`simulate_distribution_samples(size=20_000, seed=42)` trả về một từ điển có năm mảng kích thước `(size,)` với các khóa `binomial`, `poisson`, `normal`, `uniform`, `exponential`. `size` là số nguyên dương. Với `size=1`, hàm vẫn sinh mẫu để dùng lại trong ví dụ khác. Bài đối chiếu dùng phương sai hiệu chỉnh nên cần ít nhất hai mẫu.

`plot_ch4_distribution_comparison` vẽ một hình gồm năm biểu đồ và xuất [PNG](../../docs/ch4_distribution_comparison.png) khi truyền đường dẫn. Nhị thức và Poisson dùng tần suất $\#\{X_i=k\}/N$ và PMF từ `binomial_pmf`, `poisson_pmf`. Mẫu số $N$ gồm cả các quan sát ngoài miền hiển thị nếu giới hạn trục Poisson. Chuẩn, đều và mũ dùng histogram có tổng diện tích bằng 1 và PDF từ `normal_pdf`, `uniform_pdf`, `exponential_pdf`. Nhãn trục tung phân biệt xác suất với mật độ xác suất.

Kiểm chứng tính tái lập với seed cố định, số lượng và miền giá trị của từng mảng, cùng sai số $|\bar X-\mathbb{E}[X]|\leq 5\sqrt{\operatorname{Var}(X)/N}$ và $|s^2-\operatorname{Var}(X)|\leq 0.08\operatorname{Var}(X)$. Kiểm tra riêng hàm vẽ xuất tệp PNG.
