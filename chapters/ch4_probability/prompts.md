# Trích Prompt tiêu biểu — Chương 4 (Tổ hợp & Xác suất)

> Trích 2 prompt tiêu biểu từ [PROMPT_LOG.md](../../PROMPT_LOG.md), gồm 1 lỗi thực tế gặp khi kiểm thử Monte Carlo ở Bước 6–7.

## Prompt 1 (Đạt chuẩn): `[Ch4-01]` Hàm đếm, Phân phối, Bayes & Naive Bayes (`src/mlmath/ch4.py`)
- **Mục tiêu:** Tự cài toàn bộ `src/mlmath/ch4.py` không dùng `scipy.stats.*.pmf/pdf/cdf/rvs`, dùng log-gamma chống tràn số ở `binomial_pmf`/`poisson_pmf` và dùng `mlmath.ch2.cholesky_decomp` cho chuẩn nhiều chiều.
- **Tự giải thích (Gate 2):** Tính `combinations_count` bằng nhân rút gọn nguyên giúp $C_{50}^{25}$ không bị sai số dấu phẩy động; tham số `lam` của phân phối mũ tương ứng với `scale = 1 / lam` trong `scipy.stats.expon`.
- **Kiểm chứng (Gate 3):** `pytest tests/test_ch4.py -v` pass **5/5** (đối chiếu `scipy.stats` và `sklearn.naive_bayes.CategoricalNB`).

## Prompt 2 (Gặp FAIL ở Bước 6 & Gỡ lỗi Bước 7): `[Ch4-02]` Bài Bayes xét nghiệm bệnh hiếm (`test_self_posed_basic_bayes_monte_carlo`)
- **Lỗi thực tế gặp phải:** Khi chạy `pytest` ở lần đầu, `test_self_posed_basic_bayes_monte_carlo` bị **FAIL** (`AssertionError: assert 0.011007 < 0.01`) dù công thức Bayes đúng tuyệt đối.
- **Nguyên nhân gốc (Bước 7):** Trong bài bệnh hiếm (`prior = 0.01`), xác suất xuất hiện ca dương tính chỉ là $P(+) \approx 4.91\%$. Vì vậy trong $N = 100\,000$ mẫu chỉ lọc được khoảng $4\,910$ ca dương tính để ước lượng $P(\text{bệnh} \mid +) \approx 0.1935$, khiến sai số chuẩn của mô phỏng vẫn vào cỡ `0.0056` (dao động $2\sigma$ đạt `0.011`).
- **Cách sửa & Kết quả:** Mở rộng mô phỏng lên $N = 500\,000$ (khoảng $24\,550$ ca dương tính) làm sai số giảm xuống **`9.38e-04`**, test pass **4/4**.

## Prompt bổ sung (`[Ch4-03]` — Đối chiếu 20,000 mẫu với 5 phân phối lý thuyết)
- Bổ sung `simulate_distribution_samples(size=20_000, seed=42)` và biểu đồ 5 phân phối `docs/ch4_distribution_comparison.png` đối chiếu tần suất/histogram với PMF/PDF tự cài (đạt **18/18 test Chương 4**; xem nguyên văn tại [prompts/supplemental_log.md](../../prompts/supplemental_log.md)).
