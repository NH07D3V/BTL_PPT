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
3. MLE cho $(\mu, \sigma^2)$ phân phối chuẩn; MLE cho $p$ nhị thức $B(n,p)$, $\lambda$ Poisson, $\lambda$ mũ.
4. MAP cho xác suất thành công Bernoulli với tiên nghiệm $\text{Beta}(\alpha, \beta)$.

---

## 3. Hai bài tập tự đặt

### Bài 6.1 (Cơ bản): `[Khoảng tin cậy 1 phía & 2 phía + mô phỏng độ phủ 10,000 mẫu]`
- **Đầu vào cụ thể:** `[...]`
- **Đáp án & Oracle đối chiếu:** `scipy.stats`

### Bài 6.2 (Ứng dụng ML): `[GaussianGenerativeClassifier: ước lượng mu_k, Lambda_k bằng MLE theo lớp rồi phân loại Bayes (nối Ch4 & Ch6); hoặc MLE vs MAP liên hệ Ridge]`
- **Dữ liệu đầu vào cụ thể:** `[...]`
- **Đáp án & Oracle đối chiếu:** `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis` / `sklearn.linear_model.Ridge`
