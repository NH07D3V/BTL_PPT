# Trích Prompt tiêu biểu — Chương 6 (Đặc trưng mẫu & Ước lượng)

> Yêu cầu nộp tối thiểu **2 prompt** trích từ `PROMPT_LOG.md`, trong đó **bắt buộc có ít nhất 1 prompt AI trả lời sai / chưa tốt**.

## Prompt 1 (AI nhầm kiểu trả về hàm Ch1 & Quá trình gỡ lỗi): `[Ch6-01] Lõi Chương 6 — Đặc trưng mẫu, KTC, OLS, MLE/MAP & GaussianClassifier`
- **Mục tiêu:** Sinh module `src/mlmath/ch6.py` tái sử dụng Ch1 (`solve_linear_gj`, `mat_mul`, `mat_transpose`, `det_triangular`, `inverse_gj`) và kiểm chứng với `tests/test_ch6.py`.
- **Prompt ban đầu:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch6_estimation/spec.md`. Cài đặt đầy đủ `src/mlmath/ch6.py` (cấm `np.var`, `np.cov`, `np.polyfit`, `np.linalg.*`, `scipy.stats.*.fit`, `sklearn`, `@`), gồm đặc trưng mẫu, KTC Z/Student-t/tỷ lệ/Chi-square hai phía & một phía, `ols_simple`/`ols_multivariate`/`ols_polynomial`, MLE, `map_beta_bernoulli` và `GaussianGenerativeClassifier`."
- **Lỗi AI mắc phải:** Ở thân `ols_multivariate`, AI viết `return solve_linear_gj(xtx, xty)` với kỳ vọng `solve_linear_gj` trả về trực tiếp vector nghiệm `NDArray[np.float64]`.
- **Cách phát hiện & Nguyên nhân gốc (Bước 6–7):** Chạy `pytest tests/test_ch6.py -v` → **FAIL** tại `test_ols_matches_lstsq_polyfit_and_ch3_gradient` với `TypeError: unsupported operand type(s) for -: 'dict' and 'float'`. Nguyên nhân: hàm `mlmath.ch1.solve_linear_gj` được thiết kế trả về `dict` `{'status': 'unique', 'solution': ndarray, 'rank_A': ..., 'rank_Ab': ...}` để phân biệt nghiệm duy nhất / vô số nghiệm / vô nghiệm, chứ không trả về mảng trực tiếp.
- **Prompt sửa lỗi:**
  > "Kiểm tra lại kiểu trả về của `mlmath.ch1.solve_linear_gj` trong `ols_multivariate`: đọc `res['status']`, báo `ValueError` nếu không duy nhất và trả về `np.asarray(res['solution'], dtype=np.float64)`."
- **Kết quả cuối & Bài học:** Sau khi sửa, toàn bộ **6/6 test trong `tests/test_ch6.py` PASSED** (đối chiếu `np.cov`, `scipy.stats`, 10,000 mẫu phủ Student-t, `np.linalg.lstsq`, `ch5.gradient_descent`, `sklearn.QDA`). Bài học: khi ghép nối các module đa chương, luôn kiểm tra đúng chữ ký và kiểu trả về của hàm cũ trước khi gọi trực tiếp.

## Prompt 2 (AI thiếu import cục bộ & Quá trình hoàn thiện): `[Ch6-02] Đề mẫu 365 hộ, Độ phủ 10,000 lần lặp, Phân loại Bayes & Đồ thị MAP/CI`
- **Mục tiêu:** Hoàn thiện `chapters/ch6_estimation/src/exercises.py`, `tests/test_ch6_exercises.py`, vẽ `plot_ch6_map_vs_mle_and_ci_coverage` và hoàn thiện hồ sơ Chương 6.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch6_estimation/spec.md`. Hoàn thiện 4 đề mẫu (bảng khoảng 365 hộ, OLS đơn, đối chiếu MLE bằng `ch5.gradient_descent`, MAP Beta–Bernoulli), 2 bài tự đặt (độ chệch $S^2$, mô phỏng độ phủ 10,000 mẫu, `GaussianGenerativeClassifier`), và hàm vẽ `plot_ch6_map_vs_mle_and_ci_coverage` trong `notebooks/visualizations.py`."
- **Kết quả AI & Lỗi mắc phải:** Các hàm giải bài tập và kiểm chứng toán học (`lecture_sample_*`, `self_posed_*`) pass ngay 3/3 test đầu; tuy nhiên `test_plot_ch6_generates_png` gặp `NameError` do quên `import matplotlib` và `import numpy as np` bên trong phạm vi cục bộ của `plot_ch6_map_vs_mle_and_ci_coverage`.
- **Tự giải thích (Gate 2) & Kiểm chứng (Gate 3):** Sau khi bổ sung đúng import cục bộ (đồng thời dọn trùng `import matplotlib` trong các hàm vẽ trước), chạy lại `pytest chapters/ch6_estimation/tests/test_ch6_exercises.py -v` → **4/4 test PASSED**. Thực nghiệm chứng minh $E[S^2]=3.6177 \approx 0.9 \cdot 4.0$, tỷ lệ phủ 10,000 lần lặp đạt `95.14%`–`95.19%`, và `GaussianGenerativeClassifier` đạt `98.33%` trên tập test 3 lớp.

## Các lượt bổ sung (`[Ch6-03]` & `[Ch6-04]`)
- **`[Ch6-03]`:** Cực tiểu hóa âm log-likelihood bằng `mlmath.ch5.gradient_descent` cho phân phối chuẩn hai chiều (tham số hóa $\Sigma = LL^T$) và phân phối categorical (softmax ổn định), khớp nghiệm đóng sai số $< 10^{-7}$.
- **`[Ch6-04]`:** Mô phỏng độ phủ khoảng Wald 95% trên 10,000 mẫu $\mathrm{Bin}(100, 0.6)$ (`seed=2027`) cho cả 3 hướng (`two-sided`, `less`, `greater`), khớp độ phủ chính xác theo tổng PMF nhị thức (**22/22 test Chương 6**; xem chi tiết tại [prompts/supplemental_log.md](../../prompts/supplemental_log.md)).
