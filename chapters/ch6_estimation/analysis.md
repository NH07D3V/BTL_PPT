# Phân tích & Phản biện — Chương 6 (Đặc trưng mẫu & Phương pháp ước lượng)

## 1. Kết quả thực nghiệm

### A. Kiểm chứng độ chệch $S^2$ vs không chệch $S'^2$ (5,000 mẫu, $n=10$, $\sigma^2 = 4.0$)
- **Lý thuyết:** $\mathbb{E}[S^2] = \frac{n-1}{n}\sigma^2 = \frac{9}{10}\times 4.0 = 3.6000$, còn $\mathbb{E}[S'^2] = 4.0000$.
- **Thực nghiệm (`self_posed_basic_ci_coverage`):**
  - Trung bình $\overline{S^2}$ (chia $n$): **`3.6177`** (lệch $+0.0177$ so với `3.6000`).
  - Trung bình $\overline{S'^2}$ (chia $n-1$): **`4.0197`** (lệch $+0.0197$ so với `4.0000`).

### B. Tỷ lệ phủ khoảng tin cậy mức 95% qua 10,000 lần lặp ($n=20$, $\mu=3.0, \sigma^2=4.0$)
Đồ thị tích lũy lưu tại `docs/ch6_map_mle_ci.png` (bên phải):
- `ci_mean_known_var` (Z chuẩn, 2 phía): **`95.18%`** (`0.9518`)
- `ci_mean_unknown_var` (Student-t, 2 phía): **`95.14%`** (`0.9514`)
- `ci_variance` ($\chi^2_{19}$, 2 phía): **`95.19%`** (`0.9519`)
- `ci_mean_unknown_var` (Student-t, 1 phía `greater`): **`95.09%`** (`0.9509`)
Tất cả đều hội tụ sát mức tin cậy lý thuyết `0.95`.

#### Độ phủ khoảng Wald 95% cho tỷ lệ qua 10.000 lần lặp

Thí nghiệm dùng chung 10.000 số đếm từ $K\sim\mathrm{Bin}(100,0.6)$, với seed `2027`, cho cả ba kiểu khoảng. Với mỗi số đếm $k$, `ci_proportion` cho khoảng $[L(k),U(k)]$. Tỷ lệ phủ mô phỏng là tổng tần số của các số đếm thỏa $L(k)\le p\le U(k)$, chia cho 10.000. Độ phủ chính xác lấy tổng xác suất nhị thức trên cùng miền số đếm:

$$\Pr\{L(K)\le p\le U(K)\}=\sum_{k:\,L(k)\le p\le U(k)}\binom{100}{k}(0.6)^k(0.4)^{100-k}.$$

| Kiểu khoảng Wald | Miền số đếm phủ $p$ | Số lần phủ | Tỷ lệ mô phỏng | Độ phủ chính xác |
|---|---:|---:|---:|---:|
| Hai phía (`two-sided`) | 51–69 | 9.482 | 94,82% | 94,8117979% |
| Cận trên (`less`) | 52–100 | 9.558 | 95,58% | 95,7698580% |
| Cận dưới (`greater`) | 0–67 | 9.379 | 93,79% | 93,8496090% |

Wald dùng phân vị chuẩn và thay $p$ bằng $\hat p=K/n$ trong sai số chuẩn. Với $n$ hữu hạn, sai số chuẩn thay đổi theo số đếm và $K$ chỉ nhận giá trị nguyên. Khi một số đếm nằm qua ngưỡng phủ, độ phủ thay đổi theo cả khối xác suất tại số đếm đó. Hai phía của phân phối nhị thức tại $p=0.6$ có xác suất đuôi khác nhau, nên hai khoảng một phía có thể lệch theo hai hướng quanh mức danh nghĩa 95%. Chênh lệch giữa cột mô phỏng và độ phủ chính xác đến từ biến động của 10.000 lần lặp.

Kiểm thử tính miền phủ bằng `scipy.stats.norm.ppf`, cộng xác suất bằng `scipy.stats.binom.pmf` và đếm số lần phủ trên mẫu tái lập. Hai trường hợp $K=0$ và $K=100$ kiểm tra các khoảng khi sai số chuẩn bằng 0. Chạy `python -m pytest chapters/ch6_estimation/tests/test_ch6_exercises.py tests/test_ch6.py` với Python 3.12.10 cho **22 kiểm thử đạt**.

### C. Hội tụ MAP về MLE khi $n$ tăng (`lecture_sample_4_map_beta_bernoulli`, $p=0.75$)
Đồ thị lưu tại `docs/ch6_map_mle_ci.png` (bên trái):

| Cỡ mẫu $n$ | $m$ | MLE ($m/n$) | MAP Beta$(5, 5)$ | MAP Beta$(2, 8)$ | MAP Uniform$(1, 1)$ |
|---:|---:|---:|---:|---:|---:|
| 10 | 8 | `0.8000` | `0.6667` | `0.5000` | `0.8000` |
| 50 | 38 | `0.7600` | `0.7241` | `0.6724` | `0.7600` |
| 200 | 150 | `0.7500` | `0.7404` | `0.7260` | `0.7500` |
| 1,000 | 750 | `0.7500` | `0.7480` | `0.7450` | `0.7500` |
| 5,000 | 3,750 | `0.7500` | `0.7496` | `0.7490` | `0.7500` |

### D. Tốc độ hội tụ $O(1/\sqrt{n})$ của ước lượng MLE (`mle_convergence_rate_experiment`, $\sigma=2$, 400 lần lặp)

| Cỡ mẫu $n$ | RMSE thực nghiệm $\hat{\mu}_{\text{MLE}}$ | Lý thuyết $\sigma / \sqrt{n}$ | Tỷ lệ Thực nghiệm / Lý thuyết |
|---:|---:|---:|---:|
| 50 | `0.2779` | `0.2828` | `0.983` |
| 200 | `0.1418` | `0.1414` | `1.003` |
| 800 | `0.0699` | `0.0707` | `0.988` |
| 3,200 | `0.0372` | `0.0354` | `1.053` |

Mỗi lần tăng cỡ mẫu $n$ gấp $4\times$, sai số RMSE giảm gần đúng $2\times$, xác nhận quy luật hội tụ $O(1/\sqrt{n})$.

### E. Đề mẫu & Ứng dụng ML
- **365 hộ gia đình:** $\bar{x} = 21.4795$, $S^2 = 25.6468$ ($\sigma = 5.0643$), $S'^2 = 25.7173$ ($s = 5.0712$), KTC 95% cho $\mu$: `(20.9575, 22.0014)`, KTC 95% cho $\sigma^2$: `(22.3548, 29.9042)`.
- **OLS đơn (6 điểm):** $\hat{y} = 0.0800 + 1.9771 x$.
- **MLE Suite (công thức đóng vs Ch5 GD cực tiểu hóa NLL):** Chuẩn `(4.546298, 1.918641)`, Nhị thức `0.700000`, Poisson `3.250000`, Mũ `1.835686` (khớp nhau tới `1e-5`–`1e-9`).
- **GaussianGenerativeClassifier (3 lớp 2D, 180 train / 60 test):** `Train Acc = 99.44%`, `Test Acc = 98.33%`, tương đương `QuadraticDiscriminantAnalysis` của `scikit-learn`.

### F. Kiểm chứng số cho chuẩn hai chiều và categorical trong Đề mẫu 3

**Chuẩn hai chiều.** Với bốn điểm $(3,-1), (-1,-3), (1,-1), (1,-3)$, lấy trung bình mẫu và chia tổng tích ngoài của các sai lệch cho $n=4$ cho $\hat\mu=(1,-2)$ và $\hat\Sigma=\begin{pmatrix}2&1\\1&1\end{pmatrix}$. Đặt $\Sigma=LL^T$ với $L=\begin{pmatrix}e^a&0\\b&e^c\end{pmatrix}$. Thế tiến trong hệ $Lz_i=x_i-\mu$ cho hai tọa độ $z_{i1}=(x_{i1}-\mu_1)e^{-a}$ và $z_{i2}=(x_{i2}-\mu_2-bz_{i1})e^{-c}$. Khi đó $\tfrac12\log\det\Sigma=a+c$, và âm log-likelihood (NLL) là

$$-\log L_X=n\bigl(\log(2\pi)+a+c\bigr)+\frac12\sum_{i=1}^n\|z_i\|_2^2.$$

**Categorical.** Với các số đếm $c=(2,3,5)$, công thức đóng $\hat p_j=c_j/\sum_l c_l$ cho $(0.2,0.3,0.5)$. Đặt $\ell=(u,v,0)$ và $s=\ell-\max_j\ell_j$ để tính ổn định $\log p_j=s_j-\log\sum_l e^{s_l}$. NLL của các quan sát categorical là

$$-\log L_C=-\sum_j c_j\log p_j.$$

Cả hai phép tối ưu dùng `gradient_descent` của Chương 5 với backtracking và ngưỡng chuẩn gradient $10^{-7}$. Gradient sai phân trung tâm lấy từ Chương 3. Tham số khởi tạo bằng $0$, tương ứng với $(\mu,\Sigma)=(0,I)$ và $p=(1/3,1/3,1/3)$. Hàm tính nghiệm đóng được gọi sau tối ưu để đối chiếu.

| Phân phối | Hội tụ | NLL lúc đầu | NLL lúc cuối | Sai số tuyệt đối lớn nhất so với đáp án tính tay |
|---|---|---:|---:|---:|
| Chuẩn hai chiều | Có | 23.351508265637 | 11.351508265637 | $3.95\times10^{-8}$ cho $\mu$, $1.18\times10^{-8}$ cho $\Sigma$ |
| Categorical | Có | 10.986122886681 | 10.296530140646 | $5.77\times10^{-9}$ cho $p$ |

Hai trị riêng của $\Sigma$ xấp xỉ $0.38196601$ và $2.61803398$. Ba xác suất số đều dương và có tổng `1.0`. Lệnh `python -m pytest chapters/ch6_estimation/tests/test_ch6_exercises.py tests/test_ch6.py` chạy bằng Python 3.13 cho **17 kiểm thử đạt**, gồm 6 trường hợp mới đối chiếu đáp án, tính khả thi và NLL ở điểm khởi tạo và nghiệm đích.

Kết quả hội tụ được đo trên hai bộ dữ liệu cố định. Với mẫu chuẩn mà các điểm cùng nằm trên một đường thẳng, hiệp phương sai mẫu suy biến và likelihood có thể tăng vô hạn khi một phương sai tiến về $0$. Với categorical có hạng mục mang số đếm bằng $0$, nghiệm đóng nằm trên biên tại $p_j=0$ và chỉ đạt được ở giới hạn của logit. Hai phép thử dùng dữ liệu có hiệp phương sai xác định dương và tất cả số đếm dương.

---

## 2. Trả lời các câu hỏi phản biện Chương 6

1. **Vì sao ước lượng MLE của phương sai phân phối chuẩn $\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum (x_i - \bar{x})^2$ lại bị chệch?**
   Khi chưa biết kỳ vọng thật $\mu$, ta buộc phải thay bằng trung bình mẫu $\bar{X}$ — đại lượng chính nó làm cực tiểu tổng bình phương sai lệch $\sum_{i=1}^n (X_i - c)^2$. Do đó $\sum (X_i - \bar{X})^2 = \sum (X_i - \mu)^2 - n(\bar{X} - \mu)^2$. Lấy kỳ vọng hai vế (với $\operatorname{Var}(\bar{X}) = \sigma^2 / n$):
   $$\mathbb{E}\left[\sum_{i=1}^n (X_i - \bar{X})^2\right] = n\sigma^2 - n \cdot \frac{\sigma^2}{n} = (n - 1)\sigma^2.$$
   Vì vậy khi chia cho $n$, $\mathbb{E}[S^2] = \frac{n-1}{n}\sigma^2 < \sigma^2$ (độ chệch âm $-\sigma^2/n$ vì mất 1 bậc tự do cho ước lượng $\bar{X}$). Thí nghiệm `5,000` lần lặp với $n=10$ xác nhận điều này (`3.6177` vs `3.6000`).

2. **MAP khác MLE ở điểm nào, và khi nào hai ước lượng trùng nhau (ví dụ $\alpha = \beta = 1$ với Beta–Bernoulli)?**
   - **MLE** cực đại hóa hàm hợp lý $P(D \mid \theta)$ hoàn toàn dựa trên dữ liệu quan sát.
   - **MAP** cực đại hóa phân phối hậu nghiệm $P(\theta \mid D) \propto P(D \mid \theta) P(\theta)$, tức kết hợp thêm tiên nghiệm $P(\theta)$ đóng vai trò như một hạng tử chính quy hóa (chẳng hạn tiên nghiệm Gaussian cho $w$ dẫn thẳng tới Ridge Regression).
   - Khi đặt tiên nghiệm đều (không thông tin) $\text{Beta}(1, 1)$ với $P(\theta) \equiv 1$ trên $[0, 1]$, công thức $\hat{\theta}_{\text{MAP}} = \frac{m + 1 - 1}{n + 1 + 1 - 2} = \frac{m}{n}$ trùng khít hoàn toàn với MLE. Ngoài ra, khi $n \to \infty$, đóng góp của dữ liệu ($O(n)$) áp đảo tiên nghiệm ($O(1)$) nên $\hat{\theta}_{\text{MAP}} \to \hat{\theta}_{\text{MLE}}$.

3. **Tiên nghiệm liên hợp (conjugate prior) là gì và vì sao lại thuận tiện trong tính toán Bayes?**
   Tiên nghiệm $P(\theta)$ được gọi là **liên hợp** với hàm hợp lý $P(D \mid \theta)$ nếu phân phối hậu nghiệm $P(\theta \mid D)$ vẫn thuộc **cùng một họ phân phối** với $P(\theta)$, chỉ thay đổi tham số siêu cấp (hyperparameters). Ví dụ: $\text{Beta}(\alpha, \beta)$ kết hợp với Bernoulli/Binomial$(m, n)$ cho ra ngay hậu nghiệm $\text{Beta}(\alpha + m, \beta + n - m)$. Nhờ đó ta không phải tính tích phân chuẩn hóa $P(D) = \int P(D\mid\theta)P(\theta)\,d\theta$ nhiều chiều phức tạp mà có công thức cập nhật đóng $O(1)$ (rất phù hợp học trực tuyến từng mini-batch).
