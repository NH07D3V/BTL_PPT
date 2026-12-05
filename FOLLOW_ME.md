# FOLLOW_ME — Lộ trình từng bước làm BTL Phương pháp toán cho Máy học (Vibe Coding)

> Tài liệu này hướng dẫn cả nhóm **làm tuần tự từ đầu đến lúc nộp bài** trên chính source base `BTL_PPT` này, bám sát toàn bộ thang điểm (Phần A 20% – Phần B 60% – Phần C 20%) và tránh 100% các lỗi bị trừ điểm.

---

## Mục lục nhanh
1. [Giai đoạn 0: Thiết lập môi trường, Git & Phân công nhóm](#giai-doan-0)
2. [Giai đoạn 1 (Tuần 1): Hoàn thiện Phần A & Chạy Pilot (20% điểm)](#giai-doan-1)
3. [Vòng lặp chuẩn cho MỖI HÀM ở Phần B (9 bước)](#vong-lap-chuan)
4. [Giai đoạn 2–7 (Tuần 2–6): Làm 6 Chương Phần B (60% điểm)](#giai-doan-phan-b)
   - [Sơ đồ tái sử dụng hàm giữa các chương](#so-do-tai-su-dung)
   - [Chương 1: Ma trận – Định thức](#chuong-1)
   - [Chương 2: Không gian vector, Ánh xạ tuyến tính](#chuong-2)
   - [Chương 3: Giải tích ma trận](#chuong-3)
   - [Chương 4: Tổ hợp và Xác suất (Tự học + Code)](#chuong-4)
   - [Chương 5: Các bài toán tối ưu](#chuong-5)
   - [Chương 6: Đặc trưng mẫu & Ước lượng](#chuong-6)
5. [Giai đoạn 8 (Tuần 7–8): Phần C — Tích hợp, Phản tư & Vấn đáp (20% điểm)](#giai-doan-phan-c)
6. [Checklist kiểm tra lần cuối trước khi nộp](#checklist-nop-bai)

---

<a id="giai-doan-0"></a>
## 1. Giai đoạn 0: Thiết lập môi trường, Git & Phân công nhóm (Làm ngay hôm nay)

### Bước 0.1. Cài môi trường Python & Kiểm tra source base chạy được
Mở PowerShell tại thư mục `BTL_PPT` và chạy lần lượt:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-build-isolation
pytest
```

> **Kỳ vọng ban đầu:** `tests/test_smoke.py` **PASS**, các bài test trong `test_pilot.py`, `test_ch1.py`... đang ở trạng thái `SKIPPED` (vì chưa cài hàm). Khi bạn làm xong hàm nào thì xóa dòng `@pytest.mark.skip(...)` ở test tương ứng để kiểm chứng!

### Bước 0.2. Chia nhóm & Ghi số nhóm lên Sheet
1. Cả nhóm ghi **cùng một số nhóm** vào cột nhóm trên [Google Sheet nộp bài](https://docs.google.com/spreadsheets/d/1lk_APxi2-h88AetlYpoQojVQ1r4waiswv8MVFDhA32w/edit?usp=sharing).
2. Điền tên thành viên, MSSV, phân công chương và công cụ AI sử dụng vào [docs/team_contributions.md](docs/team_contributions.md) và [README.md](README.md).

### Bước 0.3. Commit bộ khung ban đầu & Quy tắc Git
Đề bài chấm **lịch sử commit là bằng chứng quá trình làm việc**, vì vậy **KHÔNG** dồn code làm 1 commit cuối kỳ. Hãy commit theo quy ước:

```powershell
git add .
git commit -m "chore: setup initial source base and Part A structure"
git push -u origin main
```

Sau đó, mỗi khi xong 1 hàm hoặc 1 bài, commit nhỏ:
- `feat(pilot): implement pilot_matmul and pass oracle tests`
- `docs(ch1): complete spec and oracle for Ch1`
- `feat(ch1): implement det_triangular with row-swap tracking`
- `fix(ch1): handle zero pivot in inverse_gj with partial pivoting`

---

<a id="giai-doan-1"></a>
## 2. Giai đoạn 1 (Tuần 1): Hoàn thiện Phần A & Chạy Pilot (20% điểm)

> **Quy tắc sắt:** Phải làm xong toàn bộ Phần A và chạy Pilot **trước khi** bắt tay code Chương 1.

Các file Phần A đã có khung sẵn trong thư mục `flow/`. Nhóm lần lượt hoàn thiện & kiểm tra từng mục:

| Hạng mục | File cần làm | Việc nhóm cần tự làm / rà soát |
|---|---|---|
| **A1. Sơ đồ flow & giải thích** | [flow/flow.mmd](flow/flow.mmd), [flow/README.md](flow/README.md) | Xem sơ đồ Mermaid, có thể xuất thêm `flow/flow.png` (dùng Mermaid Live / draw.io). Đọc kỹ phần giải thích thứ tự 9 bước và 3 **Quality Gates**; bổ sung nếu nhóm thêm bước review chéo. |
| **A2. Bộ quy tắc cho AI** | [flow/RULES.md](flow/RULES.md) | Rà soát danh sách thư viện cấm cho từng chương. Nếu nhóm dùng Cursor/Claude Code/Windsurf, copy nội dung hoặc trỏ thêm file `.cursorrules` / `CLAUDE.md` ở gốc về `flow/RULES.md`. |
| **A3. Mẫu Prompt** | [flow/prompt_templates.md](flow/prompt_templates.md) | Dùng 5 mẫu có sẵn (Sinh hàm, Giải thích mã, Gỡ lỗi, Tối ưu/Refactor, Thiết kế Test). Chỉnh sửa từ ngữ nếu cần cho khớp thói quen nhóm. |
| **A4. Checklist DoD** | [flow/checklist.md](flow/checklist.md) | Dùng để kiểm duyệt trước mỗi lần merge/commit hàm mới. |
| **A5. Cấu trúc kho mã** | Đã dựng sẵn | Kiểm tra `pytest` chạy được bằng 1 lệnh. |
| **A6. Danh mục rủi ro** | [flow/risks.md](flow/risks.md) | Đã có 8 rủi ro Toán/ML. Đọc kỹ để tránh vấp khi làm Phần B. |
| **A7. Chạy thử Pilot (BẮT BUỘC)** | [flow/pilot_ch0.md](flow/pilot_ch0.md), [src/mlmath/pilot.py](src/mlmath/pilot.py), [tests/test_pilot.py](tests/test_pilot.py) | **Thực hành thật 9 bước trên `pilot_matmul`:**<br>1. Đọc spec trong `flow/pilot_ch0.md`.<br>2. Gửi Mẫu Prompt 1 + `@flow/RULES.md` cho AI sinh hàm `pilot_matmul`.<br>3. Đọc từng dòng AI viết, tự giải thích lại (Gate 2).<br>4. Dán code vào `src/mlmath/pilot.py`.<br>5. Bỏ `@pytest.mark.skip` trong `tests/test_pilot.py`, chạy `pytest tests/test_pilot.py`.<br>6. Ghi toàn bộ quá trình (kể cả lỗi nếu có) vào `flow/pilot_ch0.md` và `PROMPT_LOG.md`.<br>7. `git commit -m "feat(pilot): complete A7 pilot workflow"`. |

---

<a id="vong-lap-chuan"></a>
## 3. Vòng lặp chuẩn cho MỖI HÀM ở Phần B (Lặp đi lặp lại)

Với **từng hàm** trong `src/mlmath/chX.py`, người phụ trách làm đúng 7 bước thực chiến sau:

1. **Đọc `spec.md` của chương** (`chapters/chX_.../spec.md`): kiểm tra tên hàm, shape vào/ra, công thức toán, hàm cấm dùng, oracle.
2. **Mở file test (`tests/test_chX.py`) trước**: đọc các test có sẵn và **bỏ `@pytest.mark.skip`** cho đúng hàm sắp làm (hoặc viết thêm test từ tính tay trước khi code).
3. **Gửi Prompt cho AI** dùng **Mẫu 1** ([flow/prompt_templates.md](flow/prompt_templates.md)) + đính kèm/dán [flow/RULES.md](flow/RULES.md). Yêu cầu AI chỉ sinh **1 hàm đó thôi**.
4. **Đọc – Hiểu – Tự giải thích (Quality Gate 2)**:
   - Kiểm tra xem AI có lén dùng hàm cấm (`np.linalg.inv`, `@`, `scipy.stats`, `autograd`...) không?
   - Kiểm tra AI có sửa input in-place không? Dùng `mlmath.utils.as_float_array` / `validate_square_matrix` chưa?
   - Nếu có chỗ khó hiểu, gửi **Mẫu 2** (Giải thích mã) cho AI, rồi tự tóm tắt lại bằng lời của bạn.
5. **Chạy kiểm chứng (Quality Gate 3)**:
   ```powershell
   pytest tests/test_chX.py -k "ten_ham"
   ```
   - Nếu **FAIL / sai số lớn**: đừng bảo "sửa lại đi"! Tìm đầu vào nhỏ nhất gây lỗi, dùng **Mẫu 3** (Gỡ lỗi có kiểm soát), ghi lại lỗi đó — đây là **tư liệu vàng** để trích vào `chapters/chX_.../prompts.md` và Phần C2!
6. **Ghi Log & Commit nhỏ**:
   - Ghi mục `[ChX-XX]` vào [PROMPT_LOG.md](PROMPT_LOG.md) và cập nhật bảng thống kê ở đầu file.
   - Chạy `git add ... && git commit -m "feat(chX): implement ten_ham and pass oracle tests"`.
7. **Sau khi xong tất cả hàm trong chương**:
   - Làm các bài đề mẫu + **2 bài tự đặt (1 cơ bản + 1 ứng dụng ML)** trong `chapters/chX_.../src/exercises.py` và test trong `chapters/chX_.../tests/`.
   - Viết trực quan hóa đồ thị (nếu chương yêu cầu) trong `notebooks/`.
   - Hoàn thiện `prompts.md` (trích $\ge 2$ prompt, có $\ge 1$ prompt AI sai) và `analysis.md` (1 trang + trả lời hết câu hỏi phản biện).

---

<a id="giai-doan-phan-b"></a>
## 4. Giai đoạn 2–7 (Tuần 2–6): Lộ trình 6 Chương Phần B (60% điểm)

<a id="so-do-tai-su-dung"></a>
### Sơ đồ tái sử dụng hàm giữa các chương (Rất quan trọng!)
Không viết lại những gì chương trước đã làm — import trực tiếp từ `mlmath`:
- **Chương 1 (`ch1`)** (`mat_mul`, `rref`, `matrix_rank`, `inverse_gj`, `det_triangular`, `solve_linear_gj`) ──► dùng lại ở **Chương 2**, **Chương 5** (Newton giải hệ $H d = -g$), **Chương 6** (OLS phương trình chuẩn).
- **Chương 2 (`ch2`)** (`gram_schmidt`, `orthogonal_diagonalize`, `is_positive_definite_sylvester`, `cholesky_decomp`) ──► dùng lại ở **Chương 4** (`sample_multivariate_normal`), **Chương 5** (kiểm tra tính lồi bằng Hessian), **Chương 6**, **Phần C1** (PCA).
- **Chương 3 (`ch3`)** (`numerical_gradient`, `numerical_hessian`, `grad_ridge_loss`, `grad_logistic_loss`) ──► dùng lại ở **Chương 5** (check tính lồi + GD/Newton), **Chương 6** (MLE bằng tối ưu số), **Phần C1**.
- **Chương 4 (`ch4`)** (`bayes_posterior`, `normal_pdf`) ──► dùng lại ở **Chương 6** (`GaussianGenerativeClassifier`).
- **Chương 5 (`ch5`)** (`gradient_descent`, `newton_method`) ──► dùng lại ở **Chương 6** (cực đại hóa log-likelihood) và **Phần C1**.

---

<a id="chuong-1"></a>
### Chương 1: Ma trận – Định thức (Tuần 2)
- **Thư mục:** `chapters/ch1_linear_algebra/` | **Code lõi:** `src/mlmath/ch1.py` | **Test:** `tests/test_ch1.py`
- **Hàm cần cài theo thứ tự (dễ → khó):**
  1. `mat_transpose`, `mat_conjugate_transpose`, `mat_add`, `mat_mul`, `mat_power` *(cấm `@`, `np.dot`, `np.matmul`)*
  2. `classify_matrix` *(nhận dạng bậc thang, tam giác, chéo, đơn vị, đối xứng, Hermitian)*
  3. `det_laplace` ($O(n!)$) và `det_triangular` ($O(n^3)$, nhớ đổi dấu khi hoán vị hàng!)
  4. `rref` và `matrix_rank`
  5. `inverse_gj` (có partial pivoting trên $(A \mid I)$), `adjugate`, `inverse_adj`, `solve_linear_gj`
- **Thực nghiệm bắt buộc:**
  - Đo thời gian chạy `det_laplace` vs `det_triangular` với $n$ tăng dần ($n=3..9$).
  - Giải các đề mẫu bài giảng + **2 bài tự đặt** (1 bài cơ bản: hệ $4\times 4$ có tham số / 3 trường hợp nghiệm; 1 bài ML: giải phương trình chuẩn $(X^T X)w = X^T y$ của Hồi quy tuyến tính bằng `solve_linear_gj`/`inverse_gj` đối chiếu `np.linalg.lstsq`).
- **Hoàn thiện hồ sơ:** `spec.md`, `prompts.md` (nhớ lấy 1 lỗi AI thường gặp như quên đổi dấu định thức hoặc không xử lý `pivot == 0`), `analysis.md` (trả lời 3 câu hỏi phản biện).

---

<a id="chuong-2"></a>
### Chương 2: Không gian vector, Ánh xạ tuyến tính (Tuần 2)
- **Thư mục:** `chapters/ch2_vector_spaces/` | **Code lõi:** `src/mlmath/ch2.py` | **Test:** `tests/test_ch2.py`
- **Hàm cần cài theo thứ tự:**
  1. `is_linearly_independent`, `vector_system_rank`, `extract_basis` *(tái sử dụng `ch1.rref` / `ch1.matrix_rank`)*
  2. `inner_product`, `vec_norm_2`, `vec_norm_inf`, `vec_norm_p`, `frobenius_norm` + vẽ hình cầu đơn vị $\mathbb{R}^2$ trong `notebooks/visualizations.py` (`plot_ch2_unit_balls`)
  3. `change_of_basis_matrix(B, S)` *(kiểm tra kỹ chiều $[u]_B = A [u]_S$, tránh nhầm $P_{B\to S}$ vs $P_{S\to B}$)*
  4. `gram_schmidt` *(cài cả `modified=False` CGS và `modified=True` MGS để thí nghiệm mất trực giao)*
  5. `linear_map_matrix`, `linear_map_analysis` ($\operatorname{Im} f$, $\operatorname{Ker} f$, kiểm tra $\dim \operatorname{Im} + \dim \operatorname{Ker} = n$), `change_map_basis`
  6. `matrix_trace`, `characteristic_poly_coeffs`, `eigenspace_basis`, `orthogonal_diagonalize` *(cho ma trận đối xứng thực, dùng thuật toán Jacobi hoặc QR tự cài từ Gram-Schmidt)*, `matrix_power_via_diag`
  7. `is_positive_definite_sylvester` *(dùng `ch1.det_triangular`)* và `cholesky_decomp`
- **Bài tự đặt (tối thiểu 2):** 1 bài cơ bản ($\mathbb{R}^4$ hoặc $P_n[x]$) + **1 bài ML: PCA từ đầu** (ma trận hiệp phương sai → `orthogonal_diagonalize` → chiếu dữ liệu lên $k$ thành phần chính, đối chiếu `sklearn.decomposition.PCA`).
- **Hoàn thiện hồ sơ:** `spec.md`, `prompts.md`, `analysis.md` (trả lời 3 câu hỏi phản biện).

---

<a id="chuong-3"></a>
### Chương 3: Giải tích ma trận (Tuần 3)
- **Thư mục:** `chapters/ch3_matrix_calculus/` | **Code lõi:** `src/mlmath/ch3.py` | **Test:** `tests/test_ch3.py`
- **Hàm cần cài theo thứ tự:**
  1. `numerical_gradient_forward`, `numerical_gradient` (trung tâm), `numerical_jacobian`, `numerical_hessian`
  2. Vẽ đồ thị sai số theo $\delta \in [10^{-12}, 10^{-1}]$ trên thang log-log trong `notebooks/visualizations.py` (`plot_ch3_numerical_diff_error`) để thấy rõ bậc cắt cụt $O(\delta)$ vs $O(\delta^2)$ và vùng $\delta$ quá nhỏ bị sai số làm tròn kéo ngược lên.
  3. Cài **bảng đạo hàm giải tích ($\ge 8$ hàm)**: `grad_linear`, `jacobian_linear_map`, `grad_quadratic`, `grad_least_squares`, `grad_trace_AX`, `grad_trace_XTAX`, `grad_bilinear_matrix`, `grad_frobenius_sq`, `grad_det` — kiểm tra tất cả bằng `numerical_gradient` (sai số tương đối $< 10^{-6}$) và SymPy.
  4. Cài `chain_rule_jacobian` và `product_rule_grad`, kiểm chứng quy tắc tích & quy tắc chuỗi trên đề mẫu.
  5. `taylor_first_order`, `taylor_second_order` + vẽ đồ thị sai số khi $x \to x_0$.
  6. `grad_ridge_loss`, `hess_ridge_loss`, `grad_logistic_loss`.
- **Bài tự đặt (tối thiểu 2):** 1 bài cơ bản (hàm ma trận $3\times 3$ hoặc hàm hợp) + **1 bài ML**: tính gradient/Hessian của Ridge Regression $L(w)$ và dùng `ch2.is_positive_definite_sylvester` xác nhận Hessian xác định dương (hoặc gradient Logistic/Softmax).
- **Hoàn thiện hồ sơ:** `spec.md`, `prompts.md`, `analysis.md`.

---

<a id="chuong-4"></a>
### Chương 4: Tổ hợp và Xác suất — Tự học + Lập trình (Tuần 4)
- **Thư mục:** `chapters/ch4_probability/` | **Code lõi:** `src/mlmath/ch4.py` | **Test:** `tests/test_ch4.py`
- **BẮT BUỘC LÀM TRƯỚC KHI CODE:** Hoàn thiện [chapters/ch4_probability/selfstudy.md](chapters/ch4_probability/selfstudy.md) (1–2 trang tự tóm tắt bằng lời mình từ ít nhất 2 nguồn + 3–5 câu hỏi tự đặt kèm đáp án). AI chỉ làm gia sư, không chép nguyên văn!
- **Hàm cần cài theo thứ tự:**
  1. `permutations_count`, `arrangements_count`, `combinations_count` *(tính bằng nhân rút gọn / log-gamma để không tràn số với $n$ lớn)*
  2. `total_probability`, `bayes_posterior` *(đối chiếu Monte Carlo)*
  3. PMF/PDF/CDF & biến đổi ngược: `binomial_*`, `hypergeometric_pmf`, `poisson_*`, `uniform_*`, `sample_uniform`, `exponential_*`, `sample_exponential`, `normal_*` *(đối chiếu `scipy.stats`, nhớ kiểm tra `scale = 1/lam` ở phân phối mũ!)*
  4. `discrete_summary`, `joint_discrete_analysis` *(tìm $s^*$ tối thiểu hóa rủi ro danh mục đầu tư)*
  5. `markov_bound`, `chebyshev_bound` + mô phỏng Luật số lớn & Xấp xỉ chuẩn trong `notebooks/visualizations.py` (`plot_ch4_lln_clt_and_histograms`)
  6. `sample_multivariate_normal` *(dùng `ch2.cholesky_decomp`)* và ước lượng lại $\mu, \Lambda$ từ mẫu
  7. `CategoricalNaiveBayes` (có làm trơn Laplace) cho bài ứng dụng ML.
- **Hoàn thiện hồ sơ:** `selfstudy.md`, `spec.md`, `prompts.md`, `analysis.md`.

---

<a id="chuong-5"></a>
### Chương 5: Các bài toán tối ưu (Tuần 5)
- **Thư mục:** `chapters/ch5_optimization/` | **Code lõi:** `src/mlmath/ch5.py` | **Test:** `tests/test_ch5.py`
- **Hàm cần cài theo thứ tự:**
  1. `check_convexity_sampling` (Jensen) và `check_convexity_hessian` *(dùng `ch3.numerical_hessian` + `ch2`)* — test trên ít nhất 6 hàm (lồi, lồi chặt, không lồi).
  2. `solve_lp`, `verify_lp_constraints` (dùng `scipy.optimize.linprog` / `cvxopt`) — giải ít nhất 2 bài LP thực tế (bài nhà xuất bản, cắt thanh vật liệu, vận tải cân bằng & vận tải mở).
  3. `gradient_descent` (bước cố định, giảm dần, backtracking line search, momentum) và `newton_method` *(dùng `ch1.solve_linear_gj` hoặc `inverse_gj`)* — vẽ đường đồng mức & quỹ đạo hội tụ trong `notebooks/visualizations.py` (`plot_ch5_gd_contours`).
  4. `lagrange_quadratic_equality` (KKT) và `nearest_point_polytope` (QP bằng Projected GD / Frank-Wolfe / CVXOPT cho bài thuyền-đảo).
- **Bài tự đặt (tối thiểu 2):** 1 bài LP 2 biến kèm vẽ vùng chấp nhận + hàm lồi/không lồi; **1 bài ML:** huấn luyện Logistic Regression L2 bằng `gradient_descent` & `newton_method` (dùng `ch3.grad_logistic_loss`), đối chiếu `scipy.optimize.minimize`.
- **Hoàn thiện hồ sơ:** `spec.md`, `prompts.md`, `analysis.md`.

---

<a id="chuong-6"></a>
### Chương 6: Đặc trưng mẫu & Phương pháp ước lượng (Tuần 6)
- **Thư mục:** `chapters/ch6_estimation/` | **Code lõi:** `src/mlmath/ch6.py` | **Test:** `tests/test_ch6.py`
- **Hàm cần cài theo thứ tự:**
  1. `sample_mean`, `sample_variance` ($S^2$ vs $S'^2$), `grouped_sample_stats` (bài bảng 365 hộ), `sample_vector_mean_cov` + mô phỏng kiểm chứng $S^2$ chệch.
  2. `ci_mean_known_var`, `ci_mean_unknown_var` (Student), `ci_proportion`, `ci_variance` ($\chi^2$) + mô phỏng độ phủ $\ge 10\,000$ mẫu.
  3. `ols_simple`, `ols_multivariate`, `ols_polynomial` *(dùng `ch1.solve_linear_gj` / `inverse_gj`, đối chiếu `np.linalg.lstsq` / `np.polyfit`)*.
  4. `mle_normal_1d`, `mle_multivariate_normal`, `mle_categorical`, `mle_binomial`, `mle_poisson`, `mle_exponential` + đối chiếu cực đại hóa log-likelihood số bằng `ch5.gradient_descent`.
  5. `map_beta_bernoulli` + minh họa ảnh hưởng của tiên nghiệm khi $n$ nhỏ vs $n$ lớn.
  6. `GaussianGenerativeClassifier` *(ước lượng $\mu_k, \Lambda_k$ bằng MLE theo lớp rồi phân loại Bayes, nối Ch4 & Ch6)*.
- **Hoàn thiện hồ sơ:** `spec.md`, `prompts.md`, `analysis.md`.

---

<a id="giai-doan-phan-c"></a>
## 5. Giai đoạn 8 (Tuần 7–8): Phần C — Tích hợp, Phản tư & Vấn đáp (20% điểm)

### C1. Mini-pipeline tích hợp (`integration/`)
1. Cài đặt `run_mini_pipeline` trong [integration/pipeline.py](integration/pipeline.py) nối liền:
   **Chuẩn hóa (Ch6) $\to$ PCA (Ch2 + Ch1) $\to$ Logistic GD (Ch3 + Ch5) $\to$ Đánh giá & CI (Ch6)**.
2. Bỏ `@pytest.mark.skip` trong [integration/test_integration.py](integration/test_integration.py) và đối chiếu kết quả với `scikit-learn`.

### C2. Báo cáo Phản tư (`reflection.pdf`, 3–4 trang)
1. Kiểm tra lại bảng thống kê ở đầu [PROMPT_LOG.md](PROMPT_LOG.md) xem số prompt, tỷ lệ pass lần 1, số lỗi toán/số học/API đã cộng đúng chưa.
2. Dùng dàn ý tại [docs/reflection_outline.md](docs/reflection_outline.md) để viết báo cáo 3–4 trang:
   - Thống kê định lượng quá trình Vibe Coding.
   - 5 lỗi đáng nhớ nhất của AI (mô tả, nguyên nhân, cách phát hiện, cách sửa).
   - Prompt hiệu quả nhất & các điều chỉnh Flow Phần A.
   - Ranh giới: việc gì nên giao cho AI, việc gì con người bắt buộc phải tự làm.
3. Xuất thành file `reflection.pdf` đặt ở thư mục gốc (`BTL_PPT/reflection.pdf`).

### C3. Chuẩn bị Vấn đáp Cá nhân
Mỗi thành viên tự chọn ngẫu nhiên 3 hàm mình phụ trách trong `src/mlmath/` và luyện giải thích miệng trong 2 phút:
- Công thức toán phía sau là gì?
- Tại sao lại xử lý pivot / sai phân / dấu / broadcasting theo cách đó?
- Nếu thay đổi yêu cầu (ví dụ thêm chính quy hóa L2 hay đổi sang ma trận gần suy biến), cần sửa dòng nào?

---

<a id="checklist-nop-bai"></a>
## 6. Checklist kiểm tra lần cuối trước khi nộp

Đảm bảo không vướng bất kỳ lỗi trừ điểm nào trong đề bài:

- [ ] **Chạy 1 lệnh `pytest` ở root:** Tất cả test đều **PASS**, không còn test bị `@pytest.mark.skip` hay fail.
- [ ] **Kiểm tra quy định thư viện:** Toàn bộ `src/mlmath/` không dùng hàm thư viện bị cấm trong `flow/RULES.md`.
- [ ] **Đủ hồ sơ Phần A:** `flow/` có sơ đồ (`flow.mmd` / `flow.png`), `README.md`, `RULES.md`, `prompt_templates.md`, `checklist.md`, `risks.md`, `pilot_ch0.md`.
- [ ] **Đủ hồ sơ 6 chương Phần B:** Mỗi chương đều có `spec.md`, `src/`, `tests/`, `prompts.md` ($\ge 2$ prompt, có $\ge 1$ lỗi AI), `analysis.md` (trả lời hết câu hỏi phản biện), tối thiểu **2 bài tự đặt** có dữ liệu & oracle; Chương 4 có thêm `selfstudy.md`.
- [ ] **Không thiếu Prompt Log (tránh mất 30% điểm chương):** `PROMPT_LOG.md` đầy đủ, khớp với lịch sử commit Git.
- [ ] **Đủ sản phẩm Phần C:** `integration/` chạy được + `reflection.pdf` (3–4 trang) + báo cáo PDF tổng hợp ($\le 30$ trang không tính phụ lục).
- [ ] **Tỷ lệ đóng góp & Sheet:** Đã điền tỷ lệ % trong `docs/team_contributions.md` và điền đúng số nhóm lên Google Sheet.
- [ ] **Push lên GitHub:** Toàn bộ code, tài liệu, commit history đã đẩy đầy đủ lên `https://github.com/NH07D3V/BTL_PPT`.
