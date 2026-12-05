# Trích Prompt tiêu biểu — Chương 5 (Các bài toán tối ưu)

> Yêu cầu nộp tối thiểu **2 prompt** trích từ `PROMPT_LOG.md`, trong đó **bắt buộc có ít nhất 1 prompt AI trả lời sai / chưa tốt**.

## Prompt 1 (Đạt chuẩn): `[Ch5-01] Lõi Chương 5 — Lồi, LP, GD/Newton, Lagrange KKT & Chiếu đa diện QP`
- **Mục tiêu:** Sinh module `src/mlmath/ch5.py` tái sử dụng Ch1–Ch3 và kiểm chứng bằng `tests/test_ch5.py`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch5_optimization/spec.md`. Cài đặt `check_convexity_sampling`, `check_convexity_hessian` (tái sử dụng `mlmath.ch3` & `mlmath.ch2`), `solve_lp`, `verify_lp_constraints`, `gradient_descent` (constant/decay/backtracking/momentum + bắt phân kỳ), `newton_method` (`solve_linear_gj`), `lagrange_quadratic_equality` (KKT) và `nearest_point_polytope` (Projected GD Dykstra & Frank–Wolfe)."
- **Kết quả AI (tóm tắt):** Sinh đủ 8 hàm trong `src/mlmath/ch5.py`; `check_convexity_hessian` dùng `numerical_hessian` kết hợp `orthogonal_diagonalize` (kiểm tra $\lambda_{\min} \ge -\text{tol}$) / `is_positive_definite_sylvester`; `gradient_descent` có chặn overflow `1e12`; `nearest_point_polytope` giải cả Dykstra half-space projection lẫn Frank–Wolfe bằng `solve_lp`.
- **Tự giải thích (Gate 2):** Với QP có ràng buộc đẳng thức $A x = b$, hệ KKT tuyến tính $\begin{pmatrix} Q & A^T \\ A & 0 \end{pmatrix} \begin{pmatrix} x \\ \nu \end{pmatrix} = \begin{pmatrix} -c \\ b \end{pmatrix}$ được giải trực tiếp bằng `mlmath.ch1.solve_linear_gj`; còn với đa diện lồi $Gx \le h$, thuật toán chiếu xen kẽ Dykstra giữ vector hiệu chỉnh $p_i$ để hội tụ về đúng phép chiếu Euclid duy nhất.
- **Kiểm chứng (Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch5.py -v` → **9/9 test PASSED** (đối chiếu `scipy.optimize.minimize` SLSQP & BFGS, 6 hàm lồi/không lồi, LP và phân kỳ khi `lr` lớn) → **ĐẠT**.

## Prompt 2 (AI sai / chưa tốt & Quá trình gỡ lỗi): `[Ch5-02] Đề mẫu, Logistic Regression L2 & Đồ thị đường đồng mức Chương 5`
- **Mục tiêu:** Hoàn thiện `chapters/ch5_optimization/src/exercises.py`, `tests/test_ch5_exercises.py`, vẽ `plot_ch5_gd_contours` và hoàn thiện hồ sơ Chương 5.
- **Prompt ban đầu:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch5_optimization/spec.md`. Hoàn thiện 4 đề mẫu bài giảng (nhà xuất bản, cắt thanh, vận tải mở, thuyền tới đảo), 2 bài tự đặt (LP + Logistic Regression L2 nối Ch3–Ch5), vẽ `plot_ch5_gd_contours` trong `notebooks/visualizations.py` và viết test đối chiếu `scipy.optimize.minimize`."
- **Lỗi AI mắc phải:** Khi viết oracle test `test_self_posed_ml_logistic_matches_scipy_minimize`, AI gọi `minimize(res["loss_fn"], np.zeros(3), method="BFGS")` với tham số mặc định không truyền `gtol` và ép khẳng định `atol=1e-6` so với `newton_method(..., tol=1e-8)`.
- **Cách phát hiện & Nguyên nhân gốc (Bước 6–7):** Chạy `pytest chapters/ch5_optimization/tests/test_ch5_exercises.py -v` → **FAIL** ở assertion `newton` (`0.34096891, 1.09016976, -0.74941277`) vs `BFGS` (`0.34096939, 1.09015839, -0.74938332`), lệch tối đa `2.94e-5`. Nguyên nhân: BFGS mặc định của SciPy ước lượng gradient bằng sai phân hữu hạn và dừng sớm tại `gtol=1e-5` (còn dư gradient `5.17e-6`), nên chưa chính xác bằng phương pháp Newton giải tích (`tol=1e-8`). Đồng thời hàm vẽ `plot_ch5_gd_contours` ban đầu thiếu đường `GD decay` so với bảng đối chiếu.
- **Prompt sửa lỗi:**
  > "Siết điều kiện hội tụ oracle `BFGS` trong `test_ch5_exercises.py` xuống `options={'gtol': 1e-10}` để khớp chuẩn hội tụ của Newton, đồng thời bổ sung đường `GD decay` vào `plot_ch5_gd_contours` để khớp bảng thực nghiệm trong `analysis.md`."
- **Kết quả cuối & Bài học:** Sau khi chỉnh, sai khác giữa `newton_method` và `BFGS` giảm xuống còn **`1.46e-08`**, **4/4 test PASSED**. Bài học: khi dùng thư viện ngoài làm oracle, phải kiểm tra cả tiêu chuẩn dừng mặc định (`gtol`/`ftol`) của thư viện để tránh đánh giá oan thuật toán hội tụ chặt hơn.

## Prompt bổ sung (`[Ch5-03]` — Vận tải 3 ca & QP CVXOPT Thuyền–Đảo)
- Mở rộng `solve_transportation` (cân bằng, dư cung, thiếu cung) và bổ sung bộ giải QP `cvxopt` trong `nearest_point_polytope`, đối chiếu song song 3 phương pháp (`cvxopt`, Dykstra, Frank–Wolfe) trên đảo `[0, 4] × [0, 3]` đạt **22/22 test Chương 5** (xem chi tiết tại [prompts/supplemental_log.md](../../prompts/supplemental_log.md)).
