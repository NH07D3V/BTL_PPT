# Spec Chương 6: Các đặc trưng mẫu và Phương pháp ước lượng

## 1. Các hàm cài đặt bắt buộc (trong `src/mlmath/ch6.py`)
- **Đặc trưng mẫu:** `sample_mean`, `sample_variance` ($S^2$ vs $S'^2$ — kèm mô phỏng chứng minh $E[S^2] = \frac{n-1}{n}\sigma^2$), `grouped_sample_stats`, `sample_vector_mean_cov`.
- **Khoảng tin cậy:** `ci_mean_known_var`, `ci_mean_unknown_var` (Student), `ci_proportion`, `ci_variance` ($\chi^2$), hỗ trợ hai phía & một phía + mô phỏng độ phủ $\ge 10\,000$ mẫu.
- **OLS:** `ols_simple` ($a + bx$), `ols_multivariate` (dùng nghịch đảo/giải hệ Chương 1, đối chiếu `np.linalg.lstsq` / `np.polyfit`).
- **MLE:** `mle_normal_1d`, `mle_multivariate_normal`, `mle_categorical`, `mle_poisson`, `mle_exponential` + kiểm chứng bằng cực đại hóa log-likelihood số (dùng `gradient_descent` Chương 5 trên `-loglik`).
- **MAP:** `map_beta_bernoulli` $\hat{\theta} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2}$, minh họa ảnh hưởng tiên nghiệm khi $n$ nhỏ vs $n$ lớn.

## 2. Oracle kiểm chứng
- `np.var(..., ddof=0)` và `ddof=1`; `np.cov`.
- `scipy.stats` (phân vị Student/$\chi^2$, `norm.fit`).
- `np.polyfit` / `np.linalg.lstsq`.
- Sai số MLE giảm theo $1/\sqrt{n}$; MAP hội tụ về MLE khi $n \to \infty$.

## 3. Đề mẫu từ bài giảng
1. Thu nhập hộ gia đình cho theo bảng khoảng (365 hộ): tính trung bình, phương sai, độ lệch chuẩn và khoảng tin cậy cho thu nhập trung bình.
2. Xấp xỉ $f(x) = a + bx$ từ bảng số liệu $(x_i, y_i)$ bằng OLS.
3. MLE cho $(\mu, \sigma^2)$ chuẩn; MLE cho $p$ nhị thức, $\lambda$ Poisson, $\lambda$ mũ.
4. MAP cho xác suất thành công Bernoulli với tiên nghiệm $\text{Beta}(\alpha, \beta)$.

## 4. Hai bài tập tự đặt
### Bài 6.1 (Cơ bản): `[Khoảng tin cậy & mô phỏng độ phủ 10,000 lần trên dữ liệu tự sinh]`
- **Đầu vào & Oracle:** `[...]`

### Bài 6.2 (Ứng dụng ML): `[GaussianGenerativeClassifier: ước lượng mu_k, Lambda_k bằng MLE theo lớp rồi phân loại Bayes (nối Ch4 & Ch6), hoặc MLE vs MAP liên hệ Ridge]`
- **Dữ liệu & Oracle:** `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis` / `GaussianNB`
