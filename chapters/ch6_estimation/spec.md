# Spec Chương 6: Các đặc trưng mẫu và Phương pháp ước lượng

> Đặc tả chi tiết cho `src/mlmath/ch6.py`. Tái sử dụng Ch1 (OLS), Ch3 (gradient), Ch4 (phân phối/Bayes), Ch5 (tối ưu số cho MLE).

---

## 1. Đặc tả các hàm bắt buộc (`mlmath.ch6`)

### Spec 6.1: Đặc trưng mẫu (`sample_mean`, `sample_variance`, `grouped_sample_stats`, `sample_vector_mean_cov`)
- **Công thức:** $S^2 = \frac{1}{n}\sum (x_i - \bar{x})^2$ (chệch) vs $S'^2 = \frac{1}{n-1}\sum (x_i - \bar{x})^2$ (không chệch); dữ liệu bảng khoảng dùng giá trị đại diện $x_j^*$ và tần số $n_j$.
- **Thực nghiệm:** Mô phỏng chứng minh $\mathbb{E}[S^2] = \frac{n-1}{n}\sigma^2$ còn $\mathbb{E}[S'^2] = \sigma^2$.
- **Oracle:** `np.mean`, `np.var(..., ddof=0/1)`, `np.cov`.

### Spec 6.2: Khoảng tin cậy (`ci_mean_known_var`, `ci_mean_unknown_var`, `ci_proportion`, `ci_variance`)
- **Yêu cầu:** Hỗ trợ đủ cả **hai phía** (`two-sided`) và **một phía** (`less`, `greater`) cho trung bình ($\sigma^2$ biết dùng chuẩn, chưa biết dùng Student), tỷ lệ và phương sai ($\chi^2$).
- **Thực nghiệm độ phủ:** Lặp **ít nhất 10 000 mẫu** để kiểm chứng tỷ lệ chứa tham số thật xấp xỉ mức tin cậy $\gamma$.
- **Oracle:** `scipy.stats.t.interval`, `scipy.stats.norm.interval`, `scipy.stats.chi2.ppf`.

### Spec 6.3: Hồi quy OLS (`ols_simple`, `ols_multivariate`, `ols_polynomial`)
- **Mục tiêu:** Cài OLS đơn $f(x) = a + bx$ bằng công thức đóng; OLS đa biến/đa thức bằng phương trình chuẩn $(X^T X)w = X^T y$ tái sử dụng `mlmath.ch1` và kiểm chứng bằng gradient của `mlmath.ch3`.
- **Oracle:** `np.polyfit`, `np.linalg.lstsq`.

### Spec 6.4: Ước lượng MLE & MAP (`mle_normal_1d`, `mle_multivariate_normal`, `mle_categorical`, `mle_binomial`, `mle_poisson`, `mle_exponential`, `map_beta_bernoulli`)
- **Mục tiêu:** Suy ra công thức đóng cho các phân phối và **kiểm chứng bằng cực đại hóa log-likelihood bằng số** (dùng `mlmath.ch5.gradient_descent` trên $-\log L$). Với MAP Beta–Bernoulli: $\hat{\theta} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2}$, minh họa ảnh hưởng của tiên nghiệm khi $n$ nhỏ vs $n$ lớn.
- **Oracle:** `scipy.stats.norm.fit`, sai số MLE giảm theo $1/\sqrt{n}$, MAP hội tụ về MLE khi $n \to \infty$.

---

## 2. Đề mẫu từ bài giảng (`chapters/ch6_estimation/src/exercises.py`)
1. Thu nhập hộ gia đình cho theo bảng khoảng (365 hộ): tính $\bar{x}$, $S^2$, $S'^2$, độ lệch chuẩn và khoảng tin cậy cho thu nhập trung bình.
2. Xấp xỉ $f(x) = a + bx$ từ bảng số liệu $(x_i, y_i)$ bằng OLS.
3. MLE cho chuẩn một chiều, nhị thức, Poisson, mũ, chuẩn hai chiều và categorical. Hai ví dụ bổ sung:
   - **Chuẩn hai chiều.** Bốn quan sát $(3,-1), (-1,-3), (1,-1), (1,-3)$ tạo thành ma trận $X$ kích thước $(4,2)$. Ước lượng đồng thời $\mu$ và $\Sigma=LL^T$ bằng cách cực tiểu hóa $-\log L$ theo $(\mu_1,\mu_2,a,b,c)$ với $L=\begin{pmatrix}e^a&0\\b&e^c\end{pmatrix}$. Tính hạng toàn phương bằng thế tiến cho $Lz_i=x_i-\mu$. Khởi tạo ở $\mu=0$, $L=I$. Đáp án tính tay là $\hat\mu=(1,-2)$ và $\hat\Sigma=\begin{pmatrix}2&1\\1&1\end{pmatrix}$ khi chia cho $n=4$.
   - **Categorical.** Ba hạng mục có số đếm $(2,3,5)$. Cực tiểu hóa $-\sum_j c_j\log p_j$ theo hai logit tự do với logit cuối bằng $0$. Tính log-softmax sau khi trừ logit lớn nhất và khởi tạo ở các logit bằng $0$. Đáp án tính tay là $\hat p=(0.2,0.3,0.5)$.
   - **Đầu ra và kiểm chứng.** Dùng `mlmath.ch5.gradient_descent` cho cả hai bài. Sau tối ưu, tính nghiệm đóng để đối chiếu. `lecture_sample_3_mle_suite` bổ sung hai mục `multivariate_normal` và `categorical`, mỗi mục có `closed`, `gd`, `converged`, `nll_initial`, `nll_final`. Nghiệm chuẩn hai chiều là cặp $(\mu,\Sigma)$, nghiệm categorical là vector $p$. Kiểm tra hội tụ, NLL giảm, sai số tuyệt đối từng phần tử của cả hai nghiệm dưới $10^{-5}$ so với đáp án tính tay, $\Sigma$ xác định dương, và các $p_j$ dương với tổng bằng $1$.
4. MAP cho xác suất thành công Bernoulli với tiên nghiệm $\text{Beta}(\alpha, \beta)$.

---

## 3. Hai bài tập tự đặt

### Bài 6.1 (Cơ bản): Độ chệch $S^2$ vs $S'^2$ & Mô phỏng độ phủ khoảng tin cậy 10,000 mẫu
- **Đầu vào cụ thể:**
  - Thí nghiệm 1 (độ chệch): $5\,000$ mẫu $\mathcal{N}(5, \sigma^2=4)$ kích thước $n=10$ (`seed=42`).
  - Thí nghiệm 2 (độ phủ 95%): $10\,000$ mẫu $\mathcal{N}(\mu=3, \sigma=2)$ kích thước $n=20$ (`seed=2026`), kiểm tra 4 khoảng tin cậy (`ci_mean_known_var`, `ci_mean_unknown_var` hai phía và một phía `greater`, `ci_variance`).
  - Thí nghiệm 3 (độ phủ Wald 95%): Sinh một mảng $10\,000$ số lần thành công $K\sim\mathrm{Bin}(100,0.6)$ với `np.random.default_rng(2027).binomial`. Dùng chung mảng cho `ci_proportion(K, 100, confidence=0.95)` với `two-sided`, `less` (cận trên) và `greater` (cận dưới). Một khoảng $[L,U]$ phủ $p$ khi $L\le 0.6\le U$. Có thể gom tần số theo $K$ để tính mỗi khoảng một lần cho từng kiểu.
- **Đáp án & Oracle đối chiếu:** Kỳ vọng lý thuyết $\mathbb{E}[S^2] = 3.6$ (thực nghiệm `3.6177`), $\mathbb{E}[S'^2] = 4.0$ (thực nghiệm `4.0197`); tỷ lệ phủ thực nghiệm cả 4 khoảng nằm trong `[0.94, 0.96]` (`0.9518`, `0.9514`, `0.9519`, `0.9509`) và khớp `scipy.stats`.
- **Đối chiếu độ phủ Wald:** Dùng `scipy.stats.norm` để tính các cận Wald trên toàn bộ miền $K=0,\ldots,100$ và cộng `scipy.stats.binom.pmf` trên miền phủ. Với $\hat p=K/100$ và $s=\sqrt{\hat p(1-\hat p)/100}$, hai phía có hai cận $\hat p\pm z_{0.975}s$, còn một phía dùng cận trên $\hat p+z_{0.95}s$ hoặc cận dưới $\hat p-z_{0.95}s$. Các cận giới hạn trong $[0,1]$. Miền phủ lần lượt là $51\ldots69$, $52\ldots100$ và $0\ldots67$. Độ phủ chính xác xấp xỉ `0.948117979`, `0.957698580` và `0.938496090`. Với seed đã nêu, số lần phủ lần lượt là `9482`, `9558` và `9379`.
- **Đầu ra:** `self_posed_basic_ci_coverage` bổ sung `proportion_coverage_10k` với `n`, `true_p`, `n_trials` và một mục cho mỗi kiểu khoảng (`two-sided`, `less`, `greater`), gồm `hits` và `coverage`. Giữ nguyên hai mục `bias` và `coverage_10k`.

### Bài 6.2 (Ứng dụng ML): GaussianGenerativeClassifier (MLE theo lớp + quy tắc Bayes Ch4)
- **Dữ liệu đầu vào cụ thể:** Bộ dữ liệu 2D gồm 3 phân cụm Gaussian (`n=240`, 80 mẫu/lớp, chia `180 train / 60 test`, `seed=42`) tại các tâm `(-2.2, -1.5)`, `(2.0, -1.0)`, `(0.0, 2.3)`. Huấn luyện `GaussianGenerativeClassifier(reg_param=1e-6)` ước lượng $(\pi_k, \mu_k, \Sigma_k)$ theo MLE và tính `log_det`, `inv_cov` bằng `mlmath.ch1` (`det_triangular`, `inverse_gj`).
- **Đáp án & Oracle đối chiếu:** Độ chính xác `train = 99.44%`, `test = 98.33%`, đối chiếu ngang bằng `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis` (sai khác $\le 3\%$).
