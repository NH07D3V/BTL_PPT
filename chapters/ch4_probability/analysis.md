# Phân tích & Phản biện — Chương 4 (Xác suất)

## 1. Kết quả mô phỏng & Hội tụ Monte Carlo
- **Đồ thị trực quan tại [docs/ch4_lln_clt_histograms.png](../../docs/ch4_lln_clt_histograms.png):**
  - Histogram mẫu `sample_exponential(1.5)` sinh bằng biến đổi ngược $X = -\ln(1-U)/\lambda$ khớp sát đường mật độ $\lambda e^{-\lambda x}$.
  - Trung bình tích lũy hội tụ về $1/\lambda = 0.667$ (Luật số lớn), và phân phối của trung bình mẫu cỡ $n=40$ khớp đường chuẩn $\mathcal{N}(\mu, \sigma^2/n)$.
- **Hội tụ Monte Carlo theo $N$ (bài Bayes bệnh hiếm, $P(+)\approx 4.91\%$):**
  - $N = 1\,000$: sai số `1.70e-02`; $N = 10\,000$: `2.63e-03`; $N = 100\,000$: `1.10e-02` (do biến cố điều kiện hiếm chỉ có $\sim 4\,910$ mẫu); $N = 500\,000$: **`9.38e-04`**.
- **Bài ML `CategoricalNaiveBayes`:** Độ chính xác `97.5%` trên tập test độc lập (`40` mẫu), xác suất dự đoán khớp tuyệt đối với `sklearn.naive_bayes.CategoricalNB`.
- **So sánh 2 dự án (Đề mẫu 3) & Danh mục (Đề mẫu 4):** Dự án A và B cùng kỳ vọng `8.0%`, nhưng A an toàn hơn (`p_loss = 0.0` vs `0.25`); danh mục cổ phiếu–trái phiếu đạt phương sai cực tiểu tại $s^* \approx 0.0529$.

---

## 2. Trả lời các câu hỏi phản biện Chương 4

1. **AI có nhầm $P(A \mid B)$ với $P(B \mid A)$ (ngụy biện đảo ngược điều kiện) không?**
   Khi cài hàm tổng quát `bayes_posterior(priors, likelihoods)`, dễ xảy ra nhầm lẫn truyền ngược tham số hoặc đọc ngược câu hỏi đề mẫu (cho $P(\text{phế phẩm} \mid \text{xưởng } i)$ nhưng lại hỏi $P(\text{xưởng } i \mid \text{phế phẩm})$). Nhóm kiểm chứng chéo bằng mô phỏng Monte Carlo độc lập (lấy các mẫu rơi vào biến cố phế phẩm và đếm tần suất từng phân xưởng) để xác nhận không bị ngược.

2. **Hiệp phương sai bằng 0 ($\operatorname{Cov}(X, Y) = 0$) có suy ra độc lập không? Ví dụ ngược lại?**
   **Không.** Hiệp phương sai chỉ đo tương quan *tuyến tính*. Với $X \sim U(-1, 1)$ và $Y = X^2$ ($100\,000$ mẫu đo bằng Python): $Y$ phụ thuộc hoàn toàn vào $X$, nhưng $\operatorname{Cov}(X, Y) = \mathbf{-0.00035} \approx 0$.

3. **Cận Chebyshev chặt đến mức nào so với xác suất thực?**
   Đo thực tế trên $100\,000$ mẫu chuẩn hóa $\mathcal{N}(0, 1)$:

| Ngưỡng $k$ ($\varepsilon = k\sigma$) | Xác suất thực nghiệm $P(\|Z\| \ge k)$ | Cận Chebyshev $1/k^2$ | Độ lỏng (Cận / Thực tế) |
|---:|---:|---:|---:|
| `1.5` | `0.13254` | `0.44444` | `3.4×` |
| `2.0` | `0.04540` | `0.25000` | `5.5×` |
| `3.0` | `0.00292` | `0.11111` | **`38.1×`** |

Cận Chebyshev lỏng vì chỉ dùng trung bình và phương sai (đúng cho *mọi* phân phối có phương sai hữu hạn), không khai thác đuôi hàm mũ của phân phối chuẩn.

## 3. So sánh năm phân phối với mô phỏng

Mỗi phân phối có $N=20\,000$ mẫu từ cùng một bộ sinh `numpy.random.default_rng(42)` trên NumPy 2.5.5. Bảng ghi trung bình mẫu $\bar X$, phương sai mẫu hiệu chỉnh $s^2$ (`ddof=1`), sai lệch trung bình theo đơn vị sai số chuẩn $\sqrt{\operatorname{Var}(X)/N}$ và sai lệch tương đối của phương sai.

| Phân phối | Nguồn sinh mẫu | Kỳ vọng | Phương sai lý thuyết | $\bar X$ | $s^2$ | Sai lệch trung bình (số SE) | Sai lệch phương sai |
|---|---|---:|---:|---:|---:|---:|---:|
| Nhị thức $(12,0.35)$ | NumPy `Generator.binomial` | 4.2 | 2.73 | 4.20075 | 2.74599 | 0.064 | 0.586% |
| Poisson $(4)$ | NumPy `Generator.poisson` | 4 | 4 | 4.01060 | 4.04029 | 0.750 | 1.007% |
| Chuẩn $(\mu=1,\sigma=1.5)$ | NumPy `Generator.normal` | 1 | 2.25 | 1.00068 | 2.26657 | 0.064 | 0.736% |
| Đều trên $[-1,3]$ | `mlmath.ch4.sample_uniform`, biến đổi ngược | 1 | $4/3$ | 1.01111 | 1.34351 | 1.361 | 0.763% |
| Mũ $(\lambda=1.5)$ | `mlmath.ch4.sample_exponential`, biến đổi ngược | $2/3$ | $4/9$ | 0.66624 | 0.45865 | 0.091 | 3.197% |

Cả năm phân phối đều đạt ngưỡng 5 sai số chuẩn cho trung bình và 8% cho phương sai. Sai lệch lớn nhất lần lượt là 1.361 sai số chuẩn ở phân phối đều và 3.197% ở phân phối mũ.

[Hình so sánh năm phân phối](../../docs/ch4_distribution_comparison.png) dùng PMF/PDF tự cài trong `mlmath.ch4`. Phân phối Poisson được vẽ từ 0 đến 13, là giá trị mẫu lớn nhất, với mọi tần suất tính trên 20.000 mẫu. Ba histogram liên tục có tổng diện tích bằng 1.
