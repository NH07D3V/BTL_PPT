# Spec Chương 4: Tổ hợp và Xác suất (Tự học + Lập trình)

## 1. Phần tự học bắt buộc (nộp tại `selfstudy.md`)
- Bản tóm lược 1–2 trang **viết bằng lời của chính mình** (không chép nguyên văn từ AI), đối chiếu từ ít nhất 2 nguồn (bài giảng học phần, MML / Bishop).
- 3–5 câu hỏi tự đặt kèm câu trả lời chi tiết.

## 2. Các hàm cài đặt bắt buộc (trong `src/mlmath/ch4.py`)
- **Tổ hợp an toàn số học:** `permutations_count`, `arrangements_count`, `combinations_count`.
- **Xác suất đầy đủ & Bayes:** `total_probability`, `bayes_posterior` (đối chiếu Monte Carlo).
- **Phân phối tự cài (PMF/PDF/CDF & sinh mẫu biến đổi ngược):** Nhị thức (`binomial_*`), Siêu bội (`hypergeometric_pmf`), Poisson (`poisson_*`), Đều (`uniform_*`, `sample_uniform`), Mũ (`exponential_*`, `sample_exponential`), Chuẩn (`normal_*`).
- **Bảng phân phối rời rạc 1D & 2D:** `discrete_summary` ($EX, DX, \operatorname{Mod} X, \operatorname{Med} X$), `joint_discrete_analysis` (biên, hiệp phương sai, tương quan, $E[Y|X=x]$, $s^*$ tối thiểu hóa $\operatorname{Var}(sX + (1-s)Y)$).
- **Bất đẳng thức & Hội tụ:** `markov_bound`, `chebyshev_bound` + thực nghiệm mô phỏng Luật số lớn & Xấp xỉ chuẩn $\mathcal{N}(\mu, \sigma^2/n)$.
- **Chuẩn nhiều chiều:** `sample_multivariate_normal` dùng `cholesky_decomp` từ Chương 2, ước lượng lại $\mu, \Lambda$ từ mẫu.

## 3. Oracle kiểm chứng
- Đối chiếu `scipy.stats` (`binom`, `poisson`, `norm`, `expon`, `hypergeom`).
- Sai số tần suất Monte Carlo giảm theo $1/\sqrt{N}$; tổng xác suất $= 1$.

## 4. Đề mẫu từ bài giảng
1. Ba phân xưởng với tỷ lệ sản lượng và tỷ lệ phế phẩm: tìm phân xưởng khả năng cao nhất tạo ra sản phẩm phế phẩm (Bayes).
2. Trắc nghiệm nhiều câu chọn ngẫu nhiên: tìm số câu đúng có khả năng nhất (lược đồ Bernoulli).
3. Bảng phân phối lãi suất dự án đầu tư: tính kỳ vọng, độ lệch chuẩn, xác suất lỗ, chọn dự án theo rủi ro.
4. Bảng phân phối đồng thời cổ phiếu – trái phiếu $(X, Y)$: tìm tỷ lệ đầu tư kỳ vọng lớn nhất và rủi ro nhỏ nhất.

## 5. Hai bài tập tự đặt
### Bài 4.1 (Cơ bản): `[Bài Bayes / Phân phối kèm mô phỏng Monte Carlo]`
- **Đầu vào & Oracle:** `[...]`

### Bài 4.2 (Ứng dụng ML): `[CategoricalNaiveBayes tự cài (có Laplace smoothing) hoặc bộ phân loại sinh Gaussian]`
- **Dữ liệu & Oracle:** `sklearn.naive_bayes.CategoricalNB`
