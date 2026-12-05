# Nhật ký Prompt (PROMPT_LOG.md)

> **Quy định bắt buộc:** Không có prompt log bị **trừ 30% điểm chương**. Ghi lại ngay sau mỗi phiên làm việc với AI, giữ trung thực cả các lần AI làm sai hoặc gặp ảo giác để dùng cho `chapters/*/prompts.md` và báo cáo `reflection.pdf` (Phần C2).  
> **Nhật ký đầy đủ gồm 2 giai đoạn:**
> 1. **Giai đoạn 1 (18 prompt lõi, `Antigravity (Gemini 4)`):** tóm tắt bên dưới và bản nguyên văn tại [prompts/raw_prompts_full.md](prompts/raw_prompts_full.md).
> 2. **Giai đoạn 2 (9 lượt bổ sung, rà soát toán học/logic A–Z & Web, `ChatGPT (Codex)` + `Antigravity (Gemini 4)`):** xem đầy đủ tại [prompts/supplemental_log.md](prompts/supplemental_log.md) (`Ch3-03`, `Ch4-03`, `Ch5-03`, `Ch6-03`, `Ch6-04`, `Web-01`, `Web-02`, `Web-03`, `Audit-01`), đưa tổng số kiểm thử tự động toàn repo lên **145/145 test PASSED**.

## 1. Bảng thống kê tổng hợp (phục vụ Phần C2)

### 1.1. Giai đoạn 1 — Xây dựng trọn bộ Phần A, Chương 1–6 & Phần C1 (18 prompt đầu)

| Giai đoạn / Chương | Tổng số prompt | Đúng ngay lần 1 | Lỗi toán học | Lỗi số học / shape / test | Lỗi bịa API / phạm luật | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| Phần A7 (Pilot) | 1 | 1 | 0 | 0 | 0 | Đã pass 6/6 test (`pilot_matmul`), sai số `4.10e-17` |
| Chương 1 | 4 | 3 | 0 | 0 | 1 | Hoàn tất Ch1: 23/23 core + 7/7 exercises pass (1 lỗi dùng `@` ở Gate 2) |
| Chương 2 | 4 | 3 | 0 | 1 | 0 | Hoàn tất Ch2: 8/8 core + 4/4 exercises pass (phát hiện CGS mất trực giao `7.07e-1` ở $\epsilon=10^{-8}$, đổi dùng MGS) |
| Chương 3 | 2 | 2 | 0 | 0 | 0 | Hoàn tất Ch3: 8/8 core + 4/4 exercises pass, sai phân trung tâm tối ưu `1.23e-10` ở $\delta=10^{-5}$ |
| Chương 4 | 2 | 1 | 0 | 1 | 0 | Hoàn tất Ch4: 5/5 core + 4/4 exercises pass (1 lỗi test Monte Carlo biến cố hiếm ở N=100k, tăng N=500k đạt `9.38e-4`) |
| Chương 5 | 2 | 1 | 0 | 1 | 0 | Hoàn tất Ch5: 9/9 core + 4/4 exercises pass (1 lỗi test `BFGS` mặc định `gtol=1e-5` dừng sớm hơn Newton giải tích) |
| Chương 6 | 2 | 0 | 0 | 1 | 1 | Hoàn tất Ch6: 6/6 core + 5/5 exercises pass (1 lỗi nhầm `solve_linear_gj` trả `dict` ở OLS, 1 lỗi thiếu import ở hàm vẽ) |
| Phần C1 (Integration) | 1 | 0 | 0 | 1 | 0 | Hoàn tất C1: 3/3 test pass, Breast Cancer `97.08%` vs `sklearn` `97.66%` (phát hiện cấu hình mặc định `n_clusters_per_class=2` làm cả 2 mô hình bị trần 60%) |
| **Tổng cộng (Giai đoạn 1)** | **18** | **11** | **0** | **5** | **2** | **Tỷ lệ đúng ngay lần 1: `61.1%` (11/18)** |

### 1.2. Giai đoạn 2 — Rà soát toán học, bổ sung kiểm chứng Ch3–Ch6, Ứng dụng Web & Rà soát Rubric A–Z (9 lượt tại [prompts/supplemental_log.md](prompts/supplemental_log.md))

| Mã lượt | Công cụ AI | Trọng tâm & Lỗi thực tế phát hiện / sửa | Kiểm thử đạt sau lượt |
|---|---|---|---|
| `Ch3-03` | ChatGPT (Codex) | **Bắt lỗi toán học ký hiệu tiệm cận $o(\delta)$ vs $O(\delta)$** từ lượt cũ bằng phản ví dụ $f(x)=x^3$ tại $x=1$ | 111/111 PASS |
| `Ch4-03` | ChatGPT (Codex) | Mô phỏng 20,000 mẫu đối chiếu 5 phân phối lý thuyết + `docs/ch4_distribution_comparison.png` | 126/126 PASS |
| `Ch5-03` | ChatGPT (Codex) | Mở rộng `solve_transportation` (3 ca) + QP CVXOPT (`nearest_point_polytope`), xử lý `OPENBLAS_NUM_THREADS=1` | 110/110 PASS |
| `Ch6-03` | ChatGPT (Codex) | Kiểm chứng MLE chuẩn 2D ($\Sigma=LL^T$) & Categorical bằng GD Ch5 (đổi `@` sang `mat_mul` sau đọc mã) | 117/117 PASS |
| `Ch6-04` | ChatGPT (Codex) | Độ phủ khoảng Wald 95% (10,000 lượt, 3 hướng) đối chiếu tổng PMF nhị thức chính xác | 131/131 PASS |
| `Web-01` | Antigravity (Gemini 4) | Nền ThreeUI `Interface Lines`, Kho tàng 32 thuật toán, `run_web.bat`, `SETUP.md` & **sửa 5 cụm lỗi biên Ch2–Ch6** | 142/142 PASS |
| `Web-02` | Antigravity (Gemini 4) | Đóng gói tĩnh `app/build_static.py`, bộ giải phía trình duyệt & xuất bản GitHub Pages (`gh-pages`) | 143/143 PASS |
| `Web-03` | Antigravity (Gemini 4) | Mở rộng 4 → **12 mô phỏng sửa số trực tiếp** đủ 6 chương + giao diện Workbench 2 cột | 144/144 PASS |
| `Audit-01` | Antigravity (Gemini 4) | Đối chiếu toàn bộ rubric chính thức A–Z, **sửa lỗi CI GitHub Pages** (`git config` trước `git init`), AST test `RULES.md` & đồng bộ PDF | **145/145 PASS** |

---

## 2. Mẫu ghi 1 mục chuẩn (theo Phụ lục 9.1 + Bước 5 & Bước 7 của Flow)

```markdown
### [ChX-01] Tên hàm / Bài toán
- **Người thực hiện & Công cụ AI:** [Tên SV] | [Công cụ + Phiên bản] | [YYYY-MM-DD]
- **Mục tiêu:** [Sinh hàm / Giải thích / Gỡ lỗi / Refactor]
- **Prompt:**
  > "..."
- **Kết quả AI:** (tóm tắt thuật toán / đoạn mã chính)
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** [Giải thích ngắn gọn từng bước bằng lời mình và xác nhận không dùng hàm cấm]
- **Kiểm chứng (Bước 6 – Gate 3):** [Chạy test nào, đối chiếu Oracle nào, sai số thực tế → ĐẠT / SAI]
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7 – nếu SAI):** [Đầu vào tối thiểu gây lỗi + nguyên nhân gốc]
- **Prompt sửa lỗi (nếu có):**
  > "..."
- **Kết quả cuối & Commit:** [Đạt, sai số `...`, commit `...`]
- **Bài học rút ra (Bước 9):** [...]
```

---

## 3. Nhật ký chi tiết

### [Pilot-01] `pilot_matmul` — Nhân hai ma trận theo định nghĩa (Phần A7)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Sinh hàm `pilot_matmul(A, B)` trong `src/mlmath/pilot.py` không dùng `@`, `np.dot`, `np.matmul`, `np.einsum`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt quy tắc trong `@flow/RULES.md`. Bối cảnh: Tôi đang thực hiện bước Pilot (Phần A7) bằng cách cài đặt hàm `pilot_matmul(A, B)` trong `src/mlmath/pilot.py` bằng Python 3.10+ và NumPy. CẤM DÙNG: `@`, `np.dot`, `np.matmul`, `np.einsum`. ĐƯỢC TÁI SỬ DỤNG: `mlmath.utils.as_float_array`. Bài toán: $c_{ij} = \sum_{k=0}^{p-1} a_{ik} b_{kj}$ với A shape `(m, p)` và B shape `(p, n)`... xử lý `1x1`, ma trận chữ nhật, sai số chiều/rỗng/NaN/Inf/1D raise `ValueError`. Trước khi viết mã: nêu thuật toán & rủi ro. Sau khi viết mã: đề xuất 5 test case."
- **Kết quả AI:** Sinh phần giải thích thuật toán $O(m \cdot p \cdot n)$ và hàm `pilot_matmul` dùng `as_float_array(..., ndim=2)` để kiểm tra và sao chép mảng, kiểm tra `p_a != p_b`, và dùng 3 vòng lặp `i, j, k` tính tổng tích từng phần tử.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** `as_float_array` ép mảng về bản sao `float64` 2D và chặn sẵn mảng rỗng/`NaN`/`Inf` để không làm hỏng input truyền vào; vòng lặp ngoài duyệt vị trí `(i, j)` của ma trận kết quả, vòng lặp `k` tính tích vô hướng hàng `i` của `A` với cột `j` của `B`. Không sử dụng toán tử hay hàm thư viện nhân ma trận nào bị cấm.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_pilot.py -v` → **6/6 test PASSED** (tính tay 2×2, oracle `A @ B` trên 3 cặp shape, bất biến `A@I=A` & tính kết hợp, kiểm tra không sửa input, và 4 ca biên lỗi `ValueError`). Sai số tương đối trên ma trận ngẫu nhiên `(4, 5) @ (5, 3)`: `4.10e-17` → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt, sai số `4.10e-17` (chi tiết xem [flow/pilot_ch0.md](flow/pilot_ch0.md)).
- **Bài học rút ra (Bước 9):** Khi `spec` ghi rõ ràng buộc chiều, loại ngoại lệ cần ném (`ValueError`) và helper tái sử dụng (`mlmath.utils`), AI sinh code đúng chuẩn ngay lần đầu và không lách luật.

### [Ch1-01] Cụm 1 Chương 1 — 5 phép toán ma trận cơ bản (`mat_transpose`, `mat_conjugate_transpose`, `mat_add`, `mat_mul`, `mat_power`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Cài đặt 5 phép toán ma trận theo Spec 1.1 trong `src/mlmath/ch1.py`, cấm `@`, `np.dot`, `np.matmul`, `np.einsum`, `.T`, `np.transpose`, `np.linalg.matrix_power`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt `@flow/RULES.md` và `@chapters/ch1_linear_algebra/spec.md` (Spec 1.1). Cài đặt 5 hàm `mat_transpose`, `mat_conjugate_transpose`, `mat_add`, `mat_mul`, `mat_power` (k = 0 trả về $I_n$, k < 0 raise `ValueError`, lũy thừa nhị phân $O(n^3 \log k)$)... Trước khi viết mã: nêu thuật toán & biên; sau khi viết mã: đề xuất test đối chiếu."
- **Kết quả AI:** Cài đúng 5 hàm tái sử dụng `mlmath.utils` (`as_float_array`, `as_numeric_array`, `validate_square_matrix`), `mat_conjugate_transpose` gọi lại `mat_transpose`, `mat_power` dùng lũy thừa nhị phân gọi `mat_mul` và chặn riêng `bool` (`True`/`False`).
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** `mat_transpose` đổi chỉ số `(i, j) -> (j, i)`; `mat_conjugate_transpose` lấy liên hợp phức trên bản chuyển vị; `mat_add` kiểm tra cùng shape trước khi cộng để tránh broadcasting ngầm; `mat_mul` dùng 3 vòng lặp tính $c_{ij}=\sum a_{ik}b_{kj}$; `mat_power` phân tích số mũ `k` theo nhị phân để giảm từ $O(k n^3)$ xuống $O(n^3 \log k)$.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch1.py -v` → **7/7 test PASSED** (đối chiếu `A.T`, `A.conj().T`, `A + B`, `A @ B`, `np.linalg.matrix_power(A, k)` cho $k \in \{0,1,2,5\}$, kiểm tra $A^5$ sai số `0.0` và các ca biên `ValueError`) → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt (chi tiết test tại `tests/test_ch1.py`).
- **Bài học rút ra (Bước 9):** Chặn kiểu `bool` riêng khi kiểm tra `isinstance(k, int)` giúp tránh lỗi ngầm khi người gọi truyền nhầm `True`/`False`.

### [Ch1-02] Cụm 2 Chương 1 — Nhận dạng ma trận & Định thức (`classify_matrix`, `det_laplace`, `det_triangular`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Cài đặt `classify_matrix` (Spec 1.2), `det_laplace` và `det_triangular` (Spec 1.3) trong `src/mlmath/ch1.py`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt `@flow/RULES.md` và `@chapters/ch1_linear_algebra/spec.md` (Spec 1.2 & Spec 1.3)... Cài đặt `classify_matrix`, `det_laplace` $O(n!)$, `det_triangular` $O(n^3)$ (theo dõi dấu $(-1)^s$ khi đổi hàng và chọn partial pivot)..."
- **Kết quả AI:** Tách helper `_is_row_echelon` cho cả ma trận chữ nhật, tái sử dụng `mat_transpose`/`mat_conjugate_transpose` cho `symmetric`/`hermitian`, tách `_laplace_recursive` cho `det_laplace`, và dùng partial pivoting + theo dõi `sign` cho `det_triangular`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Ở `classify_matrix`, ma trận chữ nhật chỉ xét được `row_echelon` (hàng 0 ở dưới cùng và vị trí phần tử khác 0 đầu tiên tăng chặt), còn các tính chất tam giác/đối xứng/Hermitian yêu cầu vuông. Ở `det_triangular`, đổi 2 hàng làm đổi dấu định thức (`sign = -sign`), còn trừ bội của hàng này vào hàng khác giữ nguyên định thức nên tích đường chéo nhân với `sign` cho đúng $\det(A)$.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch1.py -v` → **13/13 test đã mở PASSED** (đối chiếu `np.linalg.det`, $\det(AB)=\det(A)\det(B)$, ma trận cần đổi hàng, ma trận suy biến, Hermitian phức). Đo benchmark $n=8$: Laplace `62.00 ms` vs Tam giác `0.11 ms` → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt (chi tiết test tại `tests/test_ch1.py`).
- **Bài học rút ra (Bước 9):** Khác biệt $O(n!)$ và $O(n^3)$ lộ rõ ngay ở $n=8$ (gấp hơn 560 lần); luôn cần partial pivoting và theo dõi số lần đổi hàng.

### [Ch1-03] Cụm 3 Chương 1 — Hạng, RREF, Nghịch đảo & Giải hệ (`rref`, `matrix_rank`, `inverse_gj`, `adjugate`, `inverse_adj`, `solve_linear_gj`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Cài đặt 6 hàm cuối Spec 1.4 trong `src/mlmath/ch1.py`, tái sử dụng `rref` và `det_triangular`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt `@flow/RULES.md` và `@chapters/ch1_linear_algebra/spec.md` (Spec 1.4)... Cài đặt `rref`, `matrix_rank`, `inverse_gj`, `adjugate`, `inverse_adj`, `solve_linear_gj` (hỗ trợ 3 trạng thái nghiệm), không dùng `np.linalg.*` hay `@`..."
- **Kết quả AI:** Cài `rref` làm lõi khử Gauss–Jordan có partial pivoting, từ đó tái sử dụng trực tiếp cho `matrix_rank`, `inverse_gj` trên `(A | I)`, và `solve_linear_gj` trên `(A | b)`; `adjugate` xử lý riêng `n = 1` và dùng `det_triangular` cho phần bù đại số.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Khi gọi `rref` trên ma trận mở rộng `(A | I)`, nếu $A$ khả nghịch thì mọi cột `0..n-1` đều phải có pivot (tức `pivot_cols == [0, 1, ..., n-1]`); nếu có cột của $A$ không có pivot thì ma trận suy biến. Tương tự với `(A | b)`, nếu cột `n` (cột `b`) nằm trong `pivot_cols` tức xuất hiện hàng `[0 ... 0 | 1]` $\implies$ hệ vô nghiệm.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch1.py -v` → **23/23 test PASSED** (`0` skipped), sai số $\|A A^{-1} - I\|_2 = 0.0$ trên ma trận $3\times 3$ bài giảng, khớp `np.linalg.inv`, `np.linalg.matrix_rank`, `np.linalg.solve` và bắt đúng `ValueError` khi suy biến → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt (chi tiết test tại `tests/test_ch1.py`).
- **Bài học rút ra (Bước 9):** Thiết kế `rref` chuẩn với partial pivoting giúp dùng chung cho cả hạng, nghịch đảo và giải hệ tuyến tính mà không lặp mã khử Gauss–Jordan.

### [Ch1-04] Đề mẫu bài giảng, Benchmark & 2 Bài tự đặt Chương 1 (`exercises.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Giải 4 đề mẫu bài giảng, đo benchmark $O(n!)$ vs $O(n^3)$ và giải 2 bài tự đặt (hệ $4\times 4$ & Hồi quy tuyến tính phương trình chuẩn) trong `chapters/ch1_linear_algebra/src/exercises.py`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt `@flow/RULES.md` và `@chapters/ch1_linear_algebra/spec.md`... Hoàn thiện 4 đề mẫu bài giảng, `benchmark_determinant_runtime` và 2 bài tự đặt chỉ gọi lại hàm `mlmath.ch1`, không dùng `@` hay `np.linalg.inv`/`solve`."
- **Kết quả AI:** Đề xuất số liệu cụ thể (hạng $3\times 5$, ma trận $A(m)$ với $\det = -(m-1)^2(m+2)$, phương trình $(X-A)A^T=B$, hệ $4\times 4$ 3 trạng thái, hồi quy tuyến tính $n=30, d=3$), nhưng ở bản nháp `self_posed_ml_normal_equation` có viết `y = X @ w_true + ...` ở bước tạo dữ liệu mẫu.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Phương trình $(X - A)A^T = B$ biến đổi bằng cách nhân phải với $(A^T)^{-1}$ thành $X = B(A^T)^{-1} + A$. Phương trình chuẩn hồi quy tuyến tính $(X^T X)w = X^T y$ được giải trực tiếp bằng `solve_linear_gj` từ `X^T X` và `X^T y` tự tính qua `mat_transpose` và `mat_mul`.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe chapters/ch1_linear_algebra/tests/test_ch1_exercises.py -v` → **7/7 test PASSED** (SymPy xác nhận $m \in \{-2, 1\}$; benchmark $n=9$: `602.50 ms` vs `0.136 ms`; ML normal equation lệch `np.linalg.lstsq` là `2.28e-15`) → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Bản nháp đầu dùng toán tử `@` ở dòng tạo dữ liệu `y = X @ w_true + ...` (phạm luật cấm `@` trong `src/`). Đã phát hiện ở bước rà soát Gate 2 và thay bằng `mat_mul(X, w_true.reshape(d + 1, 1)).ravel()` trước khi ghi vào file.
- **Kết quả cuối & Commit:** Đạt (chi tiết tại `chapters/ch1_linear_algebra/`).
- **Bài học rút ra (Bước 9):** Kiểm tra quy tắc cấm thư viện cả ở đoạn sinh dữ liệu mẫu trong `exercises.py`, không chỉ trong hàm lõi.

### [Ch2-01] Cụm 1 Chương 2 — Hệ vector, Tích vô hướng & Các chuẩn (`vector_system_rank`, `is_linearly_independent`, `extract_basis`, `inner_product`, `vec_norm_*`, `frobenius_norm`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Cài đặt 8 hàm đầu Spec 2.1 & 2.2 trong `src/mlmath/ch2.py`, tái sử dụng `mlmath.ch1.rref` và tránh tràn số ở `vec_norm_p`/`frobenius_norm`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt `@flow/RULES.md` và `@chapters/ch2_vector_spaces/spec.md` (Spec 2.1 & Spec 2.2)... Cài đặt 8 hàm `vector_system_rank`, `is_linearly_independent`, `extract_basis`, `inner_product`, `vec_norm_2`, `vec_norm_inf`, `vec_norm_p`, `frobenius_norm`..."
- **Kết quả AI:** Dùng `rref` từ Chương 1 để trích cột pivot cho `extract_basis`, dùng mẹo chia chuẩn hóa theo $\max |x_i|$ trong `vec_norm_p` và `frobenius_norm` để không tràn số, và cho `vec_norm_2` gọi lại `vec_norm_p(x, 2.0)`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Biến đổi hàng sơ cấp giữ nguyên quan hệ phụ thuộc tuyến tính giữa các cột, nên các cột gốc ở vị trí `pivot_cols` chính là một cơ sở của hệ sinh. Với chuẩn $\ell_p$, chia trước cho $m = \max_i |x_i|$ đưa mọi phần tử vào $[0, 1]$ nên không bị `inf` khi bình phương hay lũy thừa số lớn.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch2.py -v` → **3/3 test Cụm 1 PASSED** (đối chiếu `np.linalg.matrix_rank`, `np.dot`, `np.linalg.norm`, test vector `3e200, 4e200` ra đúng `5e200`, ma trận phức cho Frobenius và biên `ValueError`) → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt (chi tiết test tại `tests/test_ch2.py`).
- **Bài học rút ra (Bước 9):** Luôn dùng phép chia chuẩn hóa theo chuẩn vô cùng khi cài đặt các chuẩn lũy thừa để tránh overflow dấu phẩy động.

### [Ch2-02] Cụm 2 Chương 2 — Đổi cơ sở, Gram–Schmidt & Ánh xạ tuyến tính (`change_of_basis_matrix`, `gram_schmidt`, `linear_map_matrix`, `linear_map_analysis`, `change_map_basis`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Cài đặt 5 hàm Spec 2.3 & 2.4 trong `src/mlmath/ch2.py`, hỗ trợ cả Classical và Modified Gram–Schmidt.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt `@flow/RULES.md` và `@chapters/ch2_vector_spaces/spec.md` (Spec 2.3 & Spec 2.4)... Cài đặt 5 hàm `change_of_basis_matrix` theo `(B*|S*) -> (I|A)`, `gram_schmidt` (`modified=False/True`), `linear_map_matrix`, `linear_map_analysis` ($\operatorname{Im} f$, $\operatorname{Ker} f$), `change_map_basis` ($A' = P^{-1}AP$)..."
- **Kết quả AI:** Dùng `rref` trên `(B | S)` cho `change_of_basis_matrix` đảm bảo $[u]_B = A[u]_S$, hỗ trợ chuyển đổi `ref = u if modified else v` giữa CGS và MGS trong cùng 1 vòng lặp, giải biến tự do từ `rref(A)` để dựng cơ sở $\operatorname{Ker} f$ và dùng `inverse_gj`, `mat_mul` cho $P^{-1} A P$.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Vì $B[u]_B = u = S[u]_S$ nên $[u]_B = (B^{-1}S)[u]_S$; ghép $(B \mid S)$ khử thành $(I \mid B^{-1}S)$ cho đúng ma trận chuyển $P(B \to S)$. Classical GS chiếu trên vector gốc $v$, còn Modified GS chiếu liên tục trên phần dư $u$ đã cập nhật nên ít mất trực giao hơn khi các vector gần phụ thuộc.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch2.py -v` → **6/6 test đã mở PASSED** (khớp `np.linalg.qr`, `scipy.linalg.null_space`, đẳng thức $[u]_B = A[u]_S$, $A' = P^{-1}AP$). Thử ma trận Läuchli $\epsilon = 10^{-8}$: CGS lệch trực giao `7.07e-01` vs MGS chỉ `1.15e-08` → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt (chi tiết test tại `tests/test_ch2.py`).
- **Bài học rút ra (Bước 9):** Luôn kiểm tra đẳng thức tọa độ $B[u]_B = S[u]_S$ để chắc chắn không ngược chiều $P(B \to S)$ với $P(S \to B)$.

### [Ch2-03] Cụm 3 Chương 2 — Trị riêng, Chéo hóa trực giao, Sylvester & Cholesky (`matrix_trace`, `characteristic_poly_coeffs`, `eigenspace_basis`, `orthogonal_diagonalize`, `matrix_power_via_diag`, `is_positive_definite_sylvester`, `cholesky_decomp`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Hoàn thiện nốt 7 hàm Spec 2.5 trong `src/mlmath/ch2.py`, cấm dùng `np.linalg.eig/eigh/cholesky/qr`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch2_vector_spaces/spec.md` (Spec 2.5). Cài đặt 7 hàm: `matrix_trace`, `characteristic_poly_coeffs`, `eigenspace_basis`, `orthogonal_diagonalize`, `matrix_power_via_diag`, `is_positive_definite_sylvester`, `cholesky_decomp` trong `src/mlmath/ch2.py` và kiểm chứng bằng `tests/test_ch2.py`."
- **Kết quả AI:** Dùng thuật toán Faddeev–LeVerrier cho đa thức đặc trưng $\det(\lambda I - A)$, thuật toán quay Jacobi đối xứng cho `orthogonal_diagonalize` (xử lý được cả trị riêng bội), `det_triangular` cho tiêu chuẩn Sylvester, và Cholesky hỗ trợ cả ma trận thực lẫn Hermitian phức.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Phép quay Jacobi triệt tiêu dần phần tử ngoài đường chéo lớn nhất bằng các ma trận quay trực giao $G(p, q, \theta)$ nên luôn bảo toàn tính đối xứng và tính trực giao $P^T P = I$, kể cả khi có trị riêng lặp (như $\lambda = 5$ bội 2 của ma trận $B$). Cholesky phân tích trực tiếp $A = L L^H$ theo từng hàng từ trên xuống dựa trên tổng tích các phần tử đã tính.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch2.py -v` → **8/8 test PASSED** (`0` skipped; khớp `np.linalg.eigh`, `np.poly`, `np.linalg.cholesky`, `np.linalg.matrix_power` và bắt đúng `ValueError` cho ma trận không đối xứng / không xác định dương) → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt (chi tiết test tại `tests/test_ch2.py`).
- **Bài học rút ra (Bước 9):** Thuật toán quay Jacobi rất ổn định cho chéo hóa trực giao ma trận đối xứng nhỏ/vừa vì xử lý tự nhiên trị riêng bội mà không cần bước deflation phức tạp.

### [Ch2-04] Đề mẫu, PCA từ đầu, Đồ thị hình cầu đơn vị & Thực nghiệm CGS vs MGS (`exercises.py`, `visualizations.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Hoàn thiện 5 đề mẫu bài giảng, Bài tự đặt 2.1 (không gian đa thức $P_2[x]$), Bài tự đặt 2.2 (PCA từ đầu đối chiếu `sklearn.decomposition.PCA`), và vẽ hình cầu đơn vị chuẩn $\mathbb{R}^2$.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch2_vector_spaces/spec.md`. Hoàn thiện `chapters/ch2_vector_spaces/src/exercises.py`, `tests/test_ch2_exercises.py`, `plot_ch2_unit_balls` trong `notebooks/visualizations.py`, thực nghiệm mất trực giao CGS vs MGS và hồ sơ `spec.md`, `analysis.md`, `prompts.md`."
- **Kết quả AI:** Hoàn thiện `self_posed_ml_pca` dùng `mat_transpose`, `mat_mul`, `orthogonal_diagonalize` (không dùng `np.cov`/`sklearn`), hàm vẽ 4 hình cầu đơn vị $p \in \{1, 2, 4, \infty\}$, và 5 đề mẫu + không gian đa thức $P_2[x]$.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** PCA từ đầu chuẩn hóa dữ liệu về trung bình 0, lập ma trận hiệp phương sai $C = \frac{1}{n-1} X_c^T X_c$, chéo hóa trực giao lấy $k$ vector riêng ứng với $k$ trị riêng lớn nhất làm ma trận chiếu $W$ và tái tạo dữ liệu bằng $Z W^T + \bar{X}$.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe chapters/ch2_vector_spaces/tests/test_ch2_exercises.py -v` → **4/4 test PASSED** (PCA khớp `sklearn.decomposition.PCA` về `explained_variance_` và dữ liệu tái tạo với sai số `2.80e-14`; sinh thành công `docs/ch2_unit_balls.png`) → **ĐẠT**.
- **Nhật ký lỗi & Lưu ý số học (Bước 7):** Thử nghiệm kiểm chứng ma trận Läuchli ($\epsilon = 10^{-8}$) cho thấy Classical Gram–Schmidt (`modified=False`) mất trực giao nặng (`7.07e-01`) do triệt tiêu dấu phẩy động, nên đã chuyển đề mẫu bài giảng sang `modified=True` (sai số giảm còn `1.15e-08`).
- **Kết quả cuối & Commit:** Đạt (chi tiết tại `chapters/ch2_vector_spaces/`).
- **Bài học rút ra (Bước 9):** Luôn dùng Modified Gram–Schmidt cho các hệ gần phụ thuộc và đối chiếu PCA bằng sai số tái tạo (bất biến với dấu của vector riêng).

### [Ch3-01] Lõi Chương 3 — Đạo hàm số, Bảng 9 đạo hàm, Taylor & Gradient ML (`src/mlmath/ch3.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Cài đặt đầy đủ `src/mlmath/ch3.py` (không dùng autograd) và mở toàn bộ test trong `tests/test_ch3.py`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch3_matrix_calculus/spec.md`. Cài đặt `numerical_gradient_forward`, `numerical_gradient`, `numerical_jacobian`, `numerical_hessian`, bảng 9 đạo hàm giải tích, `chain_rule_jacobian`, `product_rule_grad`, `taylor_first_order`, `taylor_second_order`, `grad_ridge_loss`, `hess_ridge_loss`, `grad_logistic_loss`."
- **Kết quả AI:** Cài đặt đầy đủ toàn bộ hàm tái sử dụng `mlmath.ch1` và `mlmath.ch2`, không sửa `x` in-place, dùng sigmoid ổn định số học và chuẩn hóa test tự động qua `DERIVATIVE_TABLE_NAMES`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Sai phân trung tâm dùng điểm đối xứng $x \pm \delta e_i$ nên triệt tiêu được số hạng bậc 2 của chuỗi Taylor, đạt bậc sai số $o(\delta^2)$. Bảng đạo hàm giải tích theo quy ước giữ nguyên shape của biến cần lấy đạo hàm (ví dụ $\nabla_X \operatorname{tr}(AX) = A^T$).
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch3.py -v` → **8/8 test PASSED** (`0` skipped; đối chiếu SymPy, case biên `n=1`, `x` chứa `0`, `f` trả về `int`, và cả 9 công thức trong bảng đạo hàm) → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt (chi tiết tại `tests/test_ch3.py`).
- **Bài học rút ra (Bước 9):** Luôn đối chiếu mọi công thức đạo hàm giải tích bằng `numerical_gradient` để phát hiện ngay lỗi nhầm chuyển vị hoặc hệ số.

### [Ch3-02] Đề mẫu, Bài tự đặt, Đồ thị $\delta$ & Taylor Chương 3 (`exercises.py`, `visualizations.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Giải 4 đề mẫu, 2 bài tự đặt (hàm ma trận $3\times 3$ & Ridge/Logistic + kiểm tra PD bằng Ch2), vẽ 2 đồ thị log-log và hoàn thiện `spec.md`, `analysis.md`, `prompts.md`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch3_matrix_calculus/spec.md`. Hoàn thiện `chapters/ch3_matrix_calculus/src/exercises.py`, `tests/test_ch3_exercises.py`, vẽ `plot_ch3_numerical_diff_error` và `plot_ch3_taylor_error` trong `notebooks/visualizations.py`, xuất số liệu thực nghiệm vào `analysis.md`."
- **Kết quả AI:** Hoàn thiện đủ 4 đề mẫu + 2 bài tự đặt + 2 hàm vẽ biểu đồ và xuất 2 ảnh PNG vào `docs/`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Hessian Ridge $H = \frac{2}{n}X^T X + 2\lambda I_d$ luôn xác định dương khi $\lambda > 0$ và được kiểm tra lại bằng `is_positive_definite_sylvester` từ Chương 2.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe chapters/ch3_matrix_calculus/tests/test_ch3_exercises.py -v` → **4/4 test PASSED**. Thực nghiệm sweep $\delta$ cho thấy sai phân trung tâm đạt tối ưu `1.23e-10` tại $\delta=10^{-5}$ và tăng lại lên `6.31e-03` tại $\delta=10^{-14}$ → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi code; ghi nhận rõ hiện tượng triệt tiêu số học khi $\delta$ quá nhỏ vào `analysis.md`.
- **Kết quả cuối & Commit:** Đạt (chi tiết tại `chapters/ch3_matrix_calculus/`).
- **Bài học rút ra (Bước 9):** Không nên chọn $\delta$ quá nhỏ khi tính đạo hàm số trên `float64`; $\delta \in [10^{-6}, 10^{-5}]$ là vùng tối ưu.

### [Ch4-01] Lõi Chương 4 — Tổ hợp, Bayes, Phân phối & Naive Bayes (`src/mlmath/ch4.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Cài đặt đầy đủ `src/mlmath/ch4.py` (không dùng `scipy.stats.*.pmf/pdf/cdf/rvs` hay `sklearn`), tái sử dụng `mlmath.ch2.cholesky_decomp` và kiểm chứng với `tests/test_ch4.py`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch4_probability/spec.md`. Cài đặt các hàm đếm an toàn số học, Bayes, PMF/PDF/CDF và sinh mẫu biến đổi ngược, bảng phân phối 1D/2D, Markov/Chebyshev, chuẩn nhiều chiều qua Cholesky và `CategoricalNaiveBayes`."
- **Kết quả AI:** Dùng nhân rút gọn cho `combinations_count`, tính `binomial_pmf` & `poisson_pmf` trong không gian log `lgamma` tránh tràn số, dùng `math.erf` cho `normal_cdf`, và chuẩn hóa log-sum-exp trong `CategoricalNaiveBayes`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Sinh mẫu phân phối mũ dùng biến đổi ngược $X = -\frac{1}{\lambda}\ln(1-U)$ với lưu ý `lam` là tham số rate (`scale = 1/lam` khi đối chiếu `scipy.stats.expon`); trong bài danh mục đầu tư 2D, tỷ lệ tối ưu $s^*$ được suy ra bằng cách đạo hàm $\operatorname{Var}(sX+(1-s)Y)$ theo $s$ và chặn trong $[0, 1]$.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch4.py -v` → **5/5 test PASSED** (khớp `scipy.stats`, `sklearn.naive_bayes.CategoricalNB`, Monte Carlo 100k và chuẩn nhiều chiều) → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt (chi tiết tại `tests/test_ch4.py`).
- **Bài học rút ra (Bước 9):** Tính toán PMF trong không gian log và chuẩn hóa log-sum-exp giúp tránh tràn/mất số khi $n, \lambda$ lớn hoặc số đặc trưng nhiều.

### [Ch4-02] Đề mẫu, Bayes bệnh hiếm Monte Carlo, LLN/CLT & Hồ sơ Chương 4 (`exercises.py`, `visualizations.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Hoàn thiện 4 đề mẫu, 2 bài tự đặt, đồ thị LLN/CLT/histogram, bản nháp đối chiếu tự học `selfstudy.md`, `analysis.md` và `prompts.md`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch4_probability/spec.md`. Hoàn thiện `chapters/ch4_probability/src/exercises.py`, `tests/test_ch4_exercises.py`, `plot_ch4_lln_clt_and_histograms` trong `notebooks/visualizations.py`, bảng thực nghiệm Chebyshev và phản biện Chương 4."
- **Kết quả AI:** Hoàn thiện đủ 4 đề mẫu + 2 bài tự đặt + hàm vẽ 3 biểu đồ vào `docs/ch4_lln_clt_histograms.png`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Luật số lớn đảm bảo trung bình mẫu hội tụ về kỳ vọng, còn CLT cho thấy trung bình mẫu $n=40$ tiến về phân phối chuẩn $\mathcal{N}(\mu, \sigma^2/n)$ ngay cả khi dữ liệu gốc lệch mạnh như phân phối mũ.
- **Kiểm chứng (Bước 6 – Gate 3):** Lần chạy đầu `test_self_posed_basic_bayes_monte_carlo` báo **FAIL** (`0.011007 >= 0.01` tại `N=100,000`); sau khi sửa tăng mẫu lên `N=500,000`, sai số đạt `9.38e-04`, **4/4 test PASSED** → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Với biến cố hiếm ($P(+) \approx 4.91\%$), ước lượng xác suất điều kiện $P(\text{bệnh} \mid +)$ chỉ tận dụng được $\sim 4.9\%$ tổng số mẫu sinh ra ($n_+ \approx 4\,910$ ở $N=10^5$), nên sai số chuẩn $1/\sqrt{n_+}$ vẫn còn `0.0056`. Đã mở rộng ngưỡng mô phỏng tới $N = 500\,000$ và cập nhật ngưỡng hợp lý ở test.
- **Kết quả cuối & Commit:** Đạt (chi tiết tại `chapters/ch4_probability/`).
- **Bài học rút ra (Bước 9):** Khi mô phỏng xác suất hậu nghiệm cho biến cố hiếm, cần tính số mẫu hiệu dụng rơi vào điều kiện thay vì chỉ nhìn tổng $N$.


### [Ch5-01] Lõi Chương 5 — Lồi, Quy hoạch tuyến tính, GD/Newton & QP (`src/mlmath/ch5.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Cài đặt đầy đủ `src/mlmath/ch5.py` (không dùng `scipy.optimize.minimize` hay toán tử `@`), tái sử dụng `mlmath.ch1`–`mlmath.ch3` và kiểm chứng với `tests/test_ch5.py`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch5_optimization/spec.md`. Cài đặt `check_convexity_sampling`, `check_convexity_hessian`, `solve_lp`, `verify_lp_constraints`, `gradient_descent` (constant/decay/backtracking/momentum + phát hiện phân kỳ), `newton_method` (dùng `solve_linear_gj`), `lagrange_quadratic_equality` (KKT) và `nearest_point_polytope` (Dykstra Projected GD & Frank–Wolfe)."
- **Kết quả AI:** Dùng `mlmath.ch3.numerical_hessian` + `mlmath.ch2` cho `check_convexity_hessian`; dùng `scipy.optimize.linprog(..., method="highs")` cho `solve_lp` và Frank–Wolfe; cài thuật toán Dykstra giải phép chiếu lên giao các nửa không gian $G x \le h$; cài KKT bằng `mlmath.ch1.solve_linear_gj`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Backtracking Armijo giảm $\eta \leftarrow \beta \eta$ cho đến khi $f(x - \eta g) \le f(x) - \alpha \eta \|g\|_2^2$, đảm bảo đủ độ giảm hàm mục tiêu mà không cần biết trước hằng số Lipschitz $L$; còn với `lagrange_quadratic_equality`, hệ bậc 1 KKT ghép ràng buộc $Ax=b$ vào ma trận vuông $(n+m)\times(n+m)$ để giải một lần bằng `solve_linear_gj`.
- **Kiểm chứng (Bước 6 – Gate 3):** Chạy `.\.venv\Scripts\pytest.exe tests/test_ch5.py -v` → **9/9 test PASSED** (kiểm tra 6 hàm lồi/không lồi, LP, 4 chế độ GD + phân kỳ khi `lr` lớn, Newton 1 bước với hàm toàn phương, Lagrange KKT và QP đối chiếu `SLSQP`/`BFGS`) → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Không có lỗi.
- **Kết quả cuối & Commit:** Đạt (chi tiết tại `tests/test_ch5.py`).
- **Bài học rút ra (Bước 9):** Kiểm tra chặn overflow (`1e12` / `isfinite`) trong vòng lặp GD giúp phát hiện phân kỳ sạch sẽ thay vì trả về `NaN` không kiểm soát.

### [Ch5-02] Đề mẫu, Logistic Regression L2 & Đồ thị đường đồng mức Chương 5 (`exercises.py`, `visualizations.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Giải 4 đề mẫu bài giảng, 2 bài tự đặt (LP + Logistic Regression L2 nối Ch3–Ch5), vẽ đồ thị đường đồng mức + vùng chấp nhận LP và hoàn thiện hồ sơ Chương 5.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch5_optimization/spec.md`. Hoàn thiện `chapters/ch5_optimization/src/exercises.py`, `tests/test_ch5_exercises.py`, vẽ `plot_ch5_gd_contours` trong `notebooks/visualizations.py`, bảng thực nghiệm GD/Newton/phân kỳ và phản biện Chương 5."
- **Kết quả AI:** Hoàn thiện đủ 4 đề mẫu (nhà xuất bản `64,000`, cắt thanh `283.333`, vận tải mở `64,000`, thuyền tới đảo `(2.5, 1.5)`), 2 bài tự đặt và xuất `docs/ch5_gd_contours.png`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Với bài vận tải mở ($\sum a_i = 1800 > \sum b_j = 1400$), thêm 1 trạm thu giả nhu cầu `400` với chi phí `0` cân bằng tổng cung – cầu mà không làm méo chi phí thực tế; với Logistic Regression L2, `hess_fn` là $H(w) = \frac{1}{n} X^T \operatorname{diag}(p(1-p)) X + \lambda I \succ 0$ nên Newton chỉ mất 4 bước so với 99 bước của GD backtracking.
- **Kiểm chứng (Bước 6 – Gate 3):** Lần chạy đầu `test_self_posed_ml_logistic_matches_scipy_minimize` báo **FAIL** (`atol=1e-6`, sai khác `2.94e-5`) do oracle `scipy.optimize.minimize(..., method="BFGS")` mặc định dừng sớm tại `gtol=1e-5`; sau khi siết `options={"gtol": 1e-10}`, sai khác còn **`1.46e-08`**, **4/4 test PASSED** → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Oracle `BFGS` không được cấp `gtol` chặt tương xứng với `newton_method(tol=1e-8)`, dẫn đến dừng sớm tại gradient `5.17e-6`. Đồng thời bổ sung thêm đường `GD decay` vào `plot_ch5_gd_contours` để khớp hoàn toàn bảng thực nghiệm.
- **Kết quả cuối & Commit:** Đạt (chi tiết tại `chapters/ch5_optimization/`).
- **Bài học rút ra (Bước 9):** Khi đối chiếu với solver xấp xỉ ngoài làm oracle, cần đặt dung sai hội tụ của oracle nhỏ hơn ít nhất 1–2 bậc so với dung sai assertion.


### [Ch6-01] Lõi Chương 6 — Đặc trưng mẫu, KTC, OLS, MLE/MAP & GaussianClassifier (`src/mlmath/ch6.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Cài đặt đầy đủ `src/mlmath/ch6.py` (không dùng `np.var`, `np.cov`, `np.polyfit`, `np.linalg.*`, `scipy.stats.*.fit`, `sklearn`, hay `@`), tái sử dụng `mlmath.ch1` và kiểm chứng với `tests/test_ch6.py`.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch6_estimation/spec.md`. Cài đặt đặc trưng mẫu (1D, bảng tần số, vector/hiệp phương sai), khoảng tin cậy hai phía & một phía (Z, Student-t, tỷ lệ, Chi-square), hồi quy OLS đơn/đa biến/đa thức, MLE 1D & nhiều chiều, `map_beta_bernoulli` và `GaussianGenerativeClassifier`."
- **Kết quả AI:** Dùng `scipy.special` (`ndtri`, `stdtrit`, `gammaincinv`) cho phân vị chuẩn/Student-t/$\chi^2$ thay vì gọi `scipy.stats`, dùng `mlmath.ch1` (`mat_transpose`, `mat_mul`, `solve_linear_gj`, `det_triangular`, `inverse_gj`) cho OLS và phân loại sinh Gaussian.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Với `ci_variance`, pivot $\frac{(n-1)S'^2}{\sigma^2} \sim \chi^2_{n-1}$ có mẫu số ở dưới phân vị nên cận dưới của $\sigma^2$ chia cho phân vị trên $\chi^2_{1-\alpha/2}$, cận trên chia cho $\chi^2_{\alpha/2}$; trong `GaussianGenerativeClassifier`, dùng `det_triangular` và `inverse_gj` trên $\hat{\Sigma}_k + \epsilon I$ rồi chuẩn hóa log-sum-exp.
- **Kiểm chứng (Bước 6 – Gate 3):** Lần chạy đầu `test_ols_matches_lstsq_polyfit_and_ch3_gradient` báo **FAIL** (`TypeError: unsupported operand type(s) for -: 'dict' and 'float'`); sau khi sửa trích `res["solution"]`, chạy lại `.\.venv\Scripts\pytest.exe tests/test_ch6.py -v` → **6/6 test PASSED** (gồm mô phỏng 10,000 lần lặp Student-t đạt độ phủ `[0.94, 0.96]`, đối chiếu `grad_least_squares == 0`, `ch5.gradient_descent` và `sklearn.QDA`) → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Do quên rằng `mlmath.ch1.solve_linear_gj` trả về từ điển `{'status', 'solution', ...}` chứ không phải trực tiếp `ndarray`; đã thêm bước kiểm tra `status == "unique"` và ép kiểu `solution`.
- **Kết quả cuối & Commit:** Đạt (commit `40736e8`).
- **Bài học rút ra (Bước 9):** Khi tái sử dụng hàm từ chương trước, cần xác nhận rõ cấu trúc `dict` vs `ndarray` của giá trị trả về.

### [Ch6-02] Đề mẫu 365 hộ, Độ phủ 10,000 mẫu, Phân loại Bayes & Đồ thị MAP/CI (`exercises.py`, `visualizations.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4 Hydrogen) | 2026-12-02
- **Mục tiêu:** Giải 4 đề mẫu bài giảng (bảng 365 hộ, OLS đơn, đối chiếu MLE với `ch5.gradient_descent`, MAP Beta–Bernoulli), 2 bài tự đặt (độ chệch $S^2$, độ phủ 10,000 mẫu, `GaussianGenerativeClassifier`), vẽ `plot_ch6_map_vs_mle_and_ci_coverage` và hoàn thiện hồ sơ Chương 6.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch6_estimation/spec.md`. Hoàn thiện `chapters/ch6_estimation/src/exercises.py`, `tests/test_ch6_exercises.py`, vẽ `plot_ch6_map_vs_mle_and_ci_coverage` trong `notebooks/visualizations.py`, bảng thực nghiệm độ chệch/độ phủ/MAP và phản biện Chương 6."
- **Kết quả AI:** Hoàn thiện đủ 4 đề mẫu, 2 bài tự đặt và xuất đồ thị `docs/ch6_map_mle_ci.png`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Thực nghiệm `5,000` mẫu $n=10$ ($\sigma^2=4$) cho $\overline{S^2} = 3.6177 \approx 0.9 \cdot 4 = 3.6$ còn $\overline{S'^2} = 4.0197 \approx 4.0$; mô phỏng `10,000` lần lặp cho độ phủ `95.14%` (Student-t), `95.18%` (Z), `95.19%` ($\chi^2$); MAP Beta(2,8) khởi đầu bị kéo về `0.50` ở $n=10$ nhưng tiến sát `0.7490` gần MLE `0.7500` ở $n=5000$.
- **Kiểm chứng (Bước 6 – Gate 3):** Lần chạy đầu `test_plot_ch6_generates_png` gặp `NameError` (`matplotlib` / `np` chưa import trong phạm vi hàm vẽ); sau khi bổ sung import cục bộ đúng chuẩn, chạy lại `.\.venv\Scripts\pytest.exe chapters/ch6_estimation/tests/test_ch6_exercises.py -v` → **4/4 test PASSED** → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Do viết hàm mới ở cuối `notebooks/visualizations.py` nơi mỗi hàm dùng lazy import độc lập, AI bỏ sót `import matplotlib` và `import numpy as np` trong thân `plot_ch6_map_vs_mle_and_ci_coverage` (và lúc sửa lần 1 còn làm lặp `import matplotlib` ở các hàm phía trên — đã dọn sạch).
- **Kết quả cuối & Commit:** Đạt (chi tiết tại `chapters/ch6_estimation/`).
- **Bài học rút ra (Bước 9):** Kiểm tra `edit_file` khi target xuất hiện nhiều lần trong file và chạy test toàn bộ ngay sau khi chỉnh sửa hàm vẽ.


### [C1-01] Phần C1 — Mini-Pipeline ML tích hợp toàn bộ 6 chương (`integration/pipeline.py`)
- **Người thực hiện & Công cụ AI:** Nguyễn Lê Gia Huy (MSSV: 038207000704) | Antigravity (Gemini 4) | 2026-12-02
- **Mục tiêu:** Kết nối toàn bộ 6 chương (`ch1`–`ch6`) thành luồng chuẩn hóa không rò rỉ dữ liệu → PCA → Logistic Regression L2 bằng GD → đối chiếu `GaussianGenerativeClassifier` & KTC 95%, kiểm chứng với `scikit-learn` trên cả dữ liệu tổng hợp lẫn Breast Cancer (`569 × 30`).
- **Prompt:** *(xem bản nguyên văn đầy đủ tại [prompts/raw_prompts_full.md](prompts/raw_prompts_full.md))*
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@integration/README.md`. Cài đặt `run_mini_pipeline` nối chuẩn hóa Z-score (chỉ fit `X_train`), PCA (`ch6.sample_vector_mean_cov` + `ch2.orthogonal_diagonalize` + `ch1.mat_mul`), Logistic Regression L2 (`ch3.grad_logistic_loss` + `ch5.gradient_descent`), `ch6.GaussianGenerativeClassifier` và KTC 95% (`ch6.ci_proportion`), đối chiếu `scikit-learn`."
- **Kết quả AI:** Cài đặt trọn vẹn pipeline không dùng `sklearn` hay toán tử `@`, chuẩn hóa tách chặt `train`/`test` chống data leakage, bổ sung bộ test đối chiếu trên cả dữ liệu tổng hợp và Breast Cancer cùng đồ thị `docs/c1_integration_pipeline.png`.
- **Tự giải thích của sinh viên (Bước 5 – Gate 2):** Dữ liệu test không bao giờ được đưa vào tính `means`, `stds` hay ma trận hiệp phương sai PCA `W_pca` để tránh data leakage; ở bước phân loại, cả mô hình phân biệt (`Logistic GD`) và mô hình sinh (`GaussianGenerativeClassifier` dùng MLE + Bayes) cùng đánh giá trên không gian PCA chung và báo kèm khoảng tin cậy 95% cho độ chính xác.
- **Kiểm chứng (Bước 6 – Gate 3):** Lần chạy đầu `test_integration_pipeline_matches_sklearn` trên `make_classification` mặc định báo **FAIL** (`0.60 > 0.75`) dù `mlmath` khớp tuyệt đối `sklearn` (`Logistic: 0.60`, `QDA: 0.5333`). Sau khi chẩn đoán, chuyển kịch bản tổng hợp về `n_clusters_per_class=1, class_sep=1.5` (`90.00%` Logistic / `91.67%` Gaussian) và bổ sung kiểm chứng trên bộ dữ liệu thực **Breast Cancer**: **`97.08%`** (vs `sklearn` `97.66%`, KTC 95% `[94.55%, 99.60%]`) và Gaussian **`95.32%`** (khớp `sklearn QDA` `95.32%`); **3/3 test PASSED** → **ĐẠT**.
- **Nhật ký lỗi & Nguyên nhân gốc (Bước 7):** Hàm `make_classification` mặc định sinh `n_clusters_per_class=2` tạo hình học đa cụm gần dạng XOR trên 4 chiều nên ranh giới tuyến tính sau PCA-3 có trần Bayes ~60% (cả `sklearn` cũng chỉ đạt đúng 60%). Đã bổ sung kiểm chứng thực tế trên Breast Cancer để đánh giá trung thực sức mạnh pipeline.
- **Kết quả cuối & Commit:** Đạt (commit `f3cc8ed`), `3/3` integration test pass, không rò rỉ dữ liệu.
- **Bài học rút ra (Bước 9):** Khi mô hình tự cài và oracle `sklearn` cùng cho điểm số thấp giống hệt nhau, cần kiểm tra phân phối hình học của tập dữ liệu thử nghiệm thay vì vội nghi ngờ thuật toán sai.
