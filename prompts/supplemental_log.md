# Nhật ký prompt bổ sung

## Ch5-03 — Vận tải và thuyền đến đảo

**Đề bài**

- **Vận tải:** Tìm phương án có tổng chi phí nhỏ nhất cho hai điểm phát và hai điểm thu. Nhu cầu là `[800, 600]`, ma trận cước là `[[50, 80], [100, 40]]` nghìn đồng. Lần lượt dùng cung `[800, 600]`, `[1000, 800]` và `[800, 400]` để khảo sát cân bằng, dư cung và thiếu cung.
- **Thuyền đến đảo:** Tìm điểm thuộc hình chữ nhật `[0,4] × [0,3]` gần vị trí thuyền `(6,5)` nhất. Dùng thêm một đa giác cạnh xiên làm ca đối chiếu. [Đặc tả Chương 5](../chapters/ch5_optimization/spec.md).

**AI thực hiện và kiểm chứng**

- ChatGPT (Codex) cập nhật đặc tả, triển khai LP dạng chuẩn và QP bằng CVXOPT, rồi bổ sung kiểm thử.
- Đối chiếu ba ca vận tải với chi phí tính tay lần lượt là 64000, 64000 và 56000 nghìn đồng. Đối chiếu ba bộ giải QP với nghiệm `(4,3)`, khoảng cách $2\sqrt2$ và ràng buộc của đảo. [Kết quả từng ca](../chapters/ch5_optimization/analysis.md).
- Chương 5 đạt 22/22 test. CVXOPT 1.3.3 gặp lỗi nạp DLL khi chạy toàn bộ test trong sandbox Windows. Giới hạn `OPENBLAS_NUM_THREADS=1` trong sandbox hoặc dùng cấu hình mặc định ngoài sandbox đều cho kết quả 110/110.

## Ch3-03 — Bậc sai số của hai công thức sai phân

**Prompt triển khai đã gửi cho agent Codex trong phiên riêng**

```text
Vai trò: trợ giảng lập trình Toán cho Máy học bằng Python. Làm việc trong C:\BTL_Math_ML\BTL_PPT. Đọc và áp dụng flow/RULES.md, đối chiếu chapters/ch3_matrix_calculus/spec.md.

Bài toán: rà lại một khẳng định trong tài liệu Chương 3 rằng sai số cắt cụt của sai phân tiến là o(delta) và của sai phân trung tâm là o(delta^2). Tại x = 1, lấy f(x) = x^3 với f'(1) = 3 và bước delta dương. Oracle chốt trước: sai phân tiến trừ đạo hàm đúng bằng 3*delta + delta^2, sai phân trung tâm trừ đạo hàm đúng bằng delta^2 trong số học chính xác. Hai bước dùng để kiểm tra là 0.125 và 0.0625.

Yêu cầu: trước khi sửa, tự khai triển hai thương sai phân, giải thích vì sao oracle bác bỏ khẳng định little-o trong trường hợp tổng quát, và tách sai số cắt cụt khỏi sai số làm tròn. Cập nhật spec.md, analysis.md, docstring hai hàm sai phân và chú thích đồ thị Chương 3 thành O(delta), O(delta^2) với giả thiết đủ trơn. Thêm đúng một test đối chiếu hai công thức sai số trên hàm bậc ba ở hai bước đã nêu. Giữ nguyên cách tính trong hai hàm, dùng NumPy và pytest trong test. Nếu đổi nhãn đồ thị, xuất lại docs/ch3_numerical_diff_error.png bằng hàm vẽ hiện có hoặc báo nếu môi trường thiếu thư viện.

Chỉ sửa các file cần cho bài này, giữ nguyên các nhật ký lịch sử và file prompt bổ sung. Chạy test Chương 3 nếu môi trường hỗ trợ. Trả lời bằng tiếng Việt, nêu phép chứng minh, file đã sửa, lệnh test và kết quả thực tế.
```

**Ca chưa đạt được phát hiện khi rà soát**

- Prompt cũ Ch3-02 đã ghi giả thiết $o(\delta)$ và $o(\delta^2)$. Mã vẽ do AI triển khai trong lượt đó đưa hai ký hiệu này vào nhãn đồ thị. Phản ví dụ bên dưới chỉ ra điểm thiếu trong việc kiểm chứng giả thiết. [Prompt gốc](raw_prompts_full.md#ch3-02-chương-3--đề-mẫu-bài-tự-đặt-sweep-sai-số-theo-delta--đồ-thị-taylor) · [Nhật ký triển khai cũ](../PROMPT_LOG.md).
- Tính chính xác với $f(x)=x^3$ tại $x=1$ cho sai số tiến $3\delta+\delta^2$ và sai số trung tâm $\delta^2$. Chia cho $\delta$ và $\delta^2$ tương ứng cho hai giới hạn $3$ và $1$. Điều này bác bỏ việc dùng little-o cho hai bậc sai số tổng quát.

**Kết quả triển khai và kiểm chứng**

- Agent sửa bậc sai số trong đặc tả, phân tích, docstring và nhãn đồ thị. Công thức trong hai hàm giữ nguyên. Agent thêm một test dùng đáp án tính tay và xuất lại đồ thị.
- Kiểm tra độc lập bằng số hữu tỉ. Với $\delta=1/8$, hai sai số là $25/64$ và $1/64$. Với $\delta=1/16$, hai sai số là $49/256$ và $1/256$. Kết quả hai hàm Python tại hai bước này đều khớp.
- 13/13 test Chương 3 và 111/111 test toàn repo pass. Lượt triển khai này đạt kiểm chứng. Ca chưa đạt ở trên thuộc đầu ra cũ của Ch3-02.

## Ch6-03 — Kiểm chứng MLE chuẩn hai chiều và categorical

**Prompt triển khai đã gửi cho agent Codex trong phiên riêng**

```text
Vai trò: trợ giảng lập trình Toán cho Máy học bằng Python. Làm việc trong C:\BTL_Math_ML\BTL_PPT. Đọc flow/RULES.md, chapters/ch6_estimation/spec.md và phần MLE trong chapters/ch6_estimation/src/exercises.py. Phạm vi này đã được duyệt để triển khai.

Bài toán: bổ sung kiểm chứng số cho hai ước lượng MLE ở Đề mẫu 3. Dữ liệu chuẩn hai chiều là (3,-1), (-1,-3), (1,-1), (1,-3). Đáp án tính tay chốt trước: mu = [1,-2] và Sigma = [[2,1],[1,1]] khi chia hiệp phương sai cho n. Dữ liệu categorical có số đếm [2,3,5]. Đáp án tính tay là p = [0.2,0.3,0.5].

Yêu cầu: cập nhật đặc tả trước khi cài. Tái sử dụng gradient_descent của Chương 5 để cực tiểu hóa âm log-likelihood, với điểm khởi tạo độc lập với nghiệm đóng. Với chuẩn hai chiều, tối ưu đồng thời mu và Sigma thông qua Sigma = L L^T với đường chéo L lấy mũ để bảo đảm xác định dương, rồi giải tam giác để tính phần bậc hai. Với categorical, dùng logits ổn định số học và cố định logit cuối bằng 0. Có thể dùng numerical_gradient từ Chương 3 hoặc gradient giải tích. Công thức đóng hiện có chỉ dùng đối chiếu sau tối ưu.

Mở rộng lecture_sample_3_mle_suite để trả thêm nghiệm đóng, nghiệm số, trạng thái hội tụ và âm log-likelihood lúc đầu/cuối cho hai phân phối. Giữ kết quả hiện có của bốn phân phối cũ. Viết test kiểm tra hội tụ, giá trị mục tiêu giảm và hai nghiệm khớp đáp án tính tay với sai số tuyệt đối nhỏ hơn 1e-5. Kiểm tra thêm Sigma xác định dương và các xác suất dương có tổng bằng 1. Ghi công thức, kết quả chạy và giới hạn của hai bộ dữ liệu cố định trong analysis.md. Chỉ sửa tối thiểu các file Chương 6 cần thiết. Giữ nguyên các nhật ký prompt và mã lõi. Báo lệnh, số test và kết quả đo thực tế bằng tiếng Việt.
```

**Chỉ dẫn kỹ thuật bổ sung sau khi đọc mã**

> Đề nghị dùng mat_mul/mat_transpose sẵn từ Chương 1 thay cho `lower @ lower.T` để giữ phong cách của bài tập repo. Oracle độc lập cho NLL ở nghiệm là 4*(log(2*pi)+1) cho chuẩn hai chiều và -sum(counts*log(p)) cho categorical.

**Kiểm chứng độc lập**

- Chuẩn hai chiều: NLL giảm từ 23.35150827 xuống 11.35150827, khớp giá trị giải tích ở nghiệm. Sai lệch tuyệt đối lớn nhất của trung bình là khoảng 3.95e-8, của hiệp phương sai là 1.18e-8. Ma trận nghiệm đối xứng xác định dương.
- Categorical: NLL giảm từ 10.98612289 xuống 10.29653014, khớp giá trị giải tích ở nghiệm. Sai lệch xác suất lớn nhất là khoảng 5.77e-9. Các xác suất đều dương và có tổng bằng 1.
- 17/17 test Chương 6 pass, gồm 6 ca mới. Lượt xác nhận toàn repo đạt 117/117 test ngoài sandbox Windows. [Công thức và kết quả](../chapters/ch6_estimation/analysis.md).

## Ch4-03 — Đối chiếu mẫu với năm phân phối lý thuyết

**Prompt triển khai đã gửi cho agent Codex trong phiên riêng**

```text
Vai trò: trợ giảng lập trình Toán cho Máy học bằng Python. Làm việc trong C:\BTL_Math_ML\BTL_PPT. Đọc flow/RULES.md, chapters/ch4_probability/spec.md, src/mlmath/ch4.py và hàm vẽ Chương 4 trong notebooks/visualizations.py. Phạm vi này đã được duyệt để triển khai.

Bài toán: minh họa năm phân phối bằng 20000 mẫu mỗi phân phối, seed 42. Chốt trước các cặp kỳ vọng và phương sai: nhị thức n=12, p=0.35 có (4.2, 2.73); Poisson lambda=4 có (4, 4); chuẩn mu=1, sigma=1.5 có (1, 2.25); đều trên [-1,3] có (1, 4/3); mũ rate=1.5 có (2/3, 4/9). Giữ hai hàm sinh mẫu biến đổi ngược sẵn có cho đều và mũ. Ba phân phối còn lại dùng bộ sinh NumPy cho thí nghiệm, ghi rõ nguồn sinh mẫu. Phần PMF/PDF lý thuyết gọi các hàm tự cài của mlmath.ch4.

Yêu cầu: cập nhật đặc tả trước khi cài. Tạo một hàm ví dụ sinh dữ liệu có thể tái sử dụng trong chapters/ch4_probability/src/exercises.py, tách khỏi render. Thêm hàm vẽ một hình gồm 5 biểu đồ trong notebooks/visualizations.py. Hai phân phối rời rạc dùng tần suất tương đối và PMF, ba phân phối liên tục dùng histogram chuẩn hóa và PDF. Nếu giới hạn miền vẽ Poisson, mẫu số tần suất vẫn là tổng số mẫu. Giữ đồ thị LLN/CLT hiện có. Xuất PNG mới docs/ch4_distribution_comparison.png. Đồ thị dùng tiếng Việt và có nhãn trục phân biệt xác suất với mật độ.

Kiểm thử: seed cố định, các mẫu có đúng kích thước và miền giá trị; sai lệch trung bình không quá 5 sai số chuẩn lý thuyết và sai lệch phương sai không quá 8% giá trị lý thuyết. Thêm kiểm tra hàm vẽ xuất PNG. Ghi kết quả đo và nguồn sinh mẫu trong analysis.md. Không sửa mã lõi, nhật ký prompt hoặc chương khác. Báo file, lệnh, số test và số liệu thực tế bằng tiếng Việt.
```

**Kết quả triển khai và kiểm chứng**

- Agent bổ sung hàm sinh dữ liệu ví dụ, hình năm biểu đồ, đặc tả, bảng thống kê và các test. Đều và mũ tiếp tục dùng biến đổi ngược. Nhị thức, Poisson và chuẩn dùng bộ sinh NumPy. Hình gọi PMF/PDF tự cài cho cả năm phân phối.
- Kiểm tra độc lập xác nhận trung bình và phương sai mẫu đều trong ngưỡng. Sai lệch phương sai tương đối lớn nhất khoảng 3.2% ở phân phối mũ. Các PMF/PDF khớp kết quả `scipy.stats` trên các điểm đối chiếu. [Bảng kết quả](../chapters/ch4_probability/analysis.md) · [Hình đã xuất](../docs/ch4_distribution_comparison.png).
- 18/18 test Chương 4 pass, gồm 9 ca mới. Toàn repo đạt 126/126 test ngoài sandbox Windows.

## Ch6-04 — Mô phỏng độ phủ của khoảng tin cậy tỷ lệ

**Tóm tắt kỹ thuật**

- ChatGPT (Codex) bổ sung 10.000 mẫu nhị thức với $n=100$, $p=0.6$ và seed 2027. Dùng cùng số đếm cho khoảng hai phía, một phía cận trên và một phía cận dưới từ `ci_proportion`.
- Đối chiếu với độ phủ chính xác tính bằng cách lập khoảng Wald độc lập từ phân vị chuẩn và cộng xác suất nhị thức trên các số đếm cho khoảng chứa $p$. Ba tỷ lệ mô phỏng là 94,82%, 95,58% và 93,79%, gần các giá trị chính xác 94,81%, 95,77% và 93,85%.
- 17/17 test Chương 6 pass. Toàn repo đạt 126/126 test ngoài sandbox Windows. [Đặc tả và bảng kết quả](../chapters/ch6_estimation/analysis.md).

**Lượt triển khai lại qua agent riêng**

Prompt kỹ thuật đã gửi nguyên văn:

```text
Vai trò: trợ giảng lập trình Toán cho Máy học. Chỉ chỉnh sửa bản sao tại C:\BTL_Math_ML\ch6-04-reimplementation\baseline. Đọc flow/RULES.md và chapters/ch6_estimation/spec.md. Cập nhật đặc tả trước khi sửa mã.

Bài toán: mở rộng bài mô phỏng Chương 6 để kiểm tra độ phủ khoảng Wald 95% cho tỷ lệ bằng cùng 10.000 mẫu nhị thức n=100, p=0.6, seed 2027. Kiểm tra hai phía và hai hướng một phía bằng ci_proportion sẵn có. Giữ các kết quả mô phỏng cũ và không sửa mã lõi. Có thể nhóm các mẫu theo số lần thành công để chỉ tính mỗi khoảng một lần.

Oracle chốt trước: cộng xác suất Bin(100,0.6) trên các số đếm cho khoảng chứa p. Miền số đếm tương ứng với hai phía, cận trên và cận dưới lần lượt là 51..69, 52..100 và 0..67. Độ phủ chính xác lần lượt xấp xỉ 0.948117979, 0.957698580, 0.938496090. Với seed trên, số lần chứa p là 9482, 9558, 9379. Thêm kiểm chứng độc lập bằng scipy.stats trong file test, ghi kết quả và giải thích vì sao mức phủ Wald có thể lệch 95% trong analysis.md.

Chỉ sửa chapters/ch6_estimation/spec.md, chapters/ch6_estimation/src/exercises.py, chapters/ch6_estimation/tests/test_ch6_exercises.py và chapters/ch6_estimation/analysis.md. Chạy test Chương 6 nếu có môi trường phù hợp. Báo thay đổi và kết quả thực tế bằng tiếng Việt.
```

- Agent triển khai trên bản sao của commit `b141375` và sửa đúng bốn tệp đã giao. Trợ lý điều phối kiểm chứng độc lập bằng tổng các xác suất nhị thức và đối chiếu số lần phủ ở cả ba hướng. Kết quả khớp 9482, 9558 và 9379 trên 10.000 lần.
- Bản do agent triển khai được đưa vào checkout BTL sau khi đối chiếu. 22/22 test Chương 6 đạt, gồm 5 ca bổ sung. Toàn repo đạt 131/131 test ngoài sandbox Windows.

## Web-01 — Giao diện ThreeUI Interface Lines, Kho tàng thuật toán, Setup 1-click & Rà soát logic toàn repo A–Z

**Prompt kỹ thuật tổng hợp (lưu nhật ký phiên làm việc)**

```text
Vai trò: kỹ sư phần mềm & trợ giảng lập trình Toán cho Máy học (Python/NumPy/Web). Làm việc trong kho mã BTL_PPT, tuân thủ nghiêm ngặt flow/RULES.md và bảo toàn toàn bộ 40 bài học, 4 mô phỏng và 131 kiểm thử hiện có.

Mục tiêu 1 — Tích hợp nền ThreeUI ConstellationField (variant="interface-lines", mode="dark") từ đúng mã nguồn đăng ký (SHA-256 1920ad4fe34f) và đồng bộ toàn bộ thẩm mỹ giao diện web:
- Lưu nguyên bản 3 tệp đăng ký trong app/static/threeui/ (NeuformBatchEffects.tsx, sources/interface-lines.html, threeui.css) và cổng runtime vanilla-JS constellation-field.js giữ đúng props cấu hình (speed/size/length/density/opacity/saturation/brightness=1.00, hue=0, mode="dark"), cập nhật CSP và tuyến tĩnh trong app/server.py.
- Chỉnh library.css và library.js sang ngôn ngữ carbon đơn sắc trung tính (#050505 + kính tối mờ + viền hairline góc sắc 2–3px), bỏ sắc xanh navy/cyan lệch tông, mở thoáng phần tiêu đề không đóng hộp đè nền, gom metadata card mô phỏng về 1 dòng trên (01 · Chương V + ↗), neo chân trang sát đáy viewport và đảm bảo bảng 5 cột Chương V không bị cắt cột TRẠNG THÁI.

Mục tiêu 2 — Bổ sung Kho tàng thuật toán & công thức (#vault) trên ứng dụng web:
- Tạo app/vault.py tổng hợp toàn bộ 32 thuật toán, công thức toán học và định lý nền tảng đã cài trong mlmath (Chương I–VI) và integration/pipeline.py (C1), kèm độ phức tạp, ghi chú ổn định số học, danh sách hàm Python thực tế và liên kết trực tiếp tới bài học/mô phỏng tương ứng.
- Mở API GET /api/vault và GET /api/source?file=...&symbol=... (tái sử dụng read_source có whitelist thư mục chống path traversal) để nhấn tên hàm mở ngay mã nguồn Python trực tiếp trong thẻ.
- Thêm tab "Kho tàng" trên thanh điều hướng với tìm kiếm không phân biệt dấu tiếng Việt, lọc theo chương (I–VI, C1) và theo loại (Thuật toán / Công thức / Định lý).

Mục tiêu 3 — Bổ sung bộ khởi chạy 1-click và tài liệu cài đặt:
- Viết run_web.bat cho Windows tự tạo .venv nếu chưa có, tự kiểm tra/cài thư viện còn thiếu (gồm cvxopt và -e .), thiết lập OPENBLAS_NUM_THREADS=1, tránh lỗi trùng cổng nếu máy chủ đã chạy và mở trình duyệt tự động qua cờ --open trong app/server.py.
- Viết SETUP.md chi tiết cho Windows/macOS/Linux kèm bảng xử lý sự cố và cập nhật README.md, app/chapters.json.

Mục tiêu 4 — Rà soát toàn bộ mã nguồn A–Z về logic và bổ sung kiểm thử hồi quy:
- Rà soát src/mlmath/ (ch1–ch6, pilot, utils), chapters/*/src/exercises.py, integration/pipeline.py, notebooks/visualizations.py, app/server.py, app/runners.py và app/static/library.js.
- Sửa dứt điểm các lỗi logic / ca biên phát hiện được mà không vi phạm đặc tả hay luật cấm API, thêm tests/test_app.py và tests/test_audit_logic.py, chạy toàn bộ pytest và kiểm chứng trực tiếp trên trình duyệt trước khi ghi log và push lên main.
```

**Các lỗi logic & thiếu sót thực tế phát hiện trong đợt rà soát A–Z**

1. **`src/mlmath/ch4.py` — Lỗ hổng kiểm tra đầu vào & tính trung vị:**
   - `binomial_cdf(k, n, p)` và `poisson_cdf(k, lam)` trả sớm `0.0` hoặc `1.0` trước khi kiểm tra `p ∈ [0, 1]` và `lam >= 0` (ví dụ `binomial_cdf(-1, 10, -0.5)` trước đây không báo lỗi).
   - Các tham số vô hướng (`p`, `lam`, `a`, `b`, `mu`, `sigma`, `alpha`, `mean_nonneg`, `var`, `eps`) không kiểm tra `math.isfinite`, khiến `NaN`/`Inf` lọt qua phép so sánh `< 0` hoặc `<= 0`.
   - `hypergeometric_pmf` ép `int(k)` âm thầm cắt cụt số thực/boolean thay vì yêu cầu số nguyên như `binomial_pmf`.
   - `discrete_summary` khi `cdf[idx] == 0.5` lấy trung bình với `vals_s[idx + 1]` kể cả khi phần tử đó có xác suất bằng `0.0`; đã lọc các điểm có `p > 0` trước khi tính trung vị.
2. **`src/mlmath/ch5.py` — Nguy cơ lặp vô hạn & bất đối xứng KKT:**
   - `gradient_descent` chưa kiểm tra `0 < alpha < 1` và `0 < beta < 1` khi bật `backtracking=True` (truyền `beta >= 1` sẽ gây vòng lặp vô hạn), đồng thời `newton_method` và `nearest_point_polytope` (nhánh Dykstra/Frank–Wolfe) chưa chặn `max_iter < 1` hoặc `tol` là `NaN`/không dương.
   - `verify_lp_constraints` âm thầm bỏ qua ràng buộc nếu người gọi truyền `A_ub` mà thiếu `b_ub` (hoặc `A_eq` thiếu `b_eq`); đã bổ sung kiểm tra đối xứng bắt buộc.
   - `lagrange_quadratic_equality` dùng trực tiếp `Q` thay vì đối xứng hóa `0.5 * (Q + Q^T)` khi lập ma trận KKT cho mục tiêu `0.5 x^T Q x + c^T x`.
3. **`src/mlmath/ch6.py` — Sai lệch hợp đồng docstring & chặn kiểu:**
   - `ci_variance` ghi trong docstring sẽ ném `ValueError` khi phương sai mẫu bằng 0 nhưng mã thực tế lại trả `(0.0, 0.0)`; đã bổ sung kiểm tra `s2_unbiased <= 0.0`.
   - Bổ sung kiểm tra `isfinite` và kiểu số nguyên chặt cho `ci_mean_known_var`, `ci_proportion`, `mle_binomial`, `map_beta_bernoulli`, `GaussianGenerativeClassifier`.
4. **`src/mlmath/ch2.py`, `src/mlmath/ch3.py` & `chapters/ch2_vector_spaces/src/exercises.py`:**
   - `product_rule_grad` bổ sung kiểm tra `f_val.shape == g_val.shape` và kích thước khớp với `jac_f`, `jac_g`; `grad_ridge_loss`/`hess_ridge_loss`/`grad_logistic_loss` chặn `lam < 0` hoặc `NaN`/`Inf`.
   - `eigenspace_basis`, `orthogonal_diagonalize`, `cholesky_decomp` đồng nhất kiểm tra `tol >= 0` hữu hạn; `self_posed_ml_pca` chặn `n < 2` và tránh chia 0 khi `total_var == 0`.
5. **Ứng dụng web (`app/`) & Kho tàng (`#vault`):**
   - Trước đợt này chưa có bộ kiểm thử tự động nào cho `app/` và mô tả 6 chương trong `app/chapters.json` vẫn giữ bản rút gọn thời MVP; đồng thời kiểm thử toàn vẹn mới (`tests/test_app.py`) đã bắt ngay 6 đường dẫn bài học lệch slug trong bản nháp đầu của `app/vault.py` trước khi phát hành.

**Kết quả triển khai và kiểm chứng độc lập**

- **Kiểm tra cú pháp & luật cấm API:** `node --check app/static/library.js` và `app/static/threeui/constellation-field.js` đạt; quét AST toàn bộ `src/mlmath/`, `chapters/*/src/` và `integration/pipeline.py` xác nhận **0** vi phạm (`@`, `.dot`, `.matmul`, `.einsum`, `.polyfit`, `.cov`, `.var`, `.linalg.*`).
- **Kiểm tra toàn vẹn nội dung web:** 40/40 bài học và 4/4 mô phỏng chạy thành công và xuất JSON chặt (`allow_nan=False`), 32/32 mục Kho tàng xác thực tồn tại đủ hàm Python qua AST và liên kết bài học/mô phỏng hợp lệ.
- **Kiểm thử tự động:** `OPENBLAS_NUM_THREADS=1 .\.venv\Scripts\pytest.exe -q` đạt **142/142 test PASSED** (`0 failed, 0 skipped`, gồm 6 test mới trong `tests/test_app.py` và 5 test hồi quy mới trong `tests/test_audit_logic.py`).
- **Kiểm chứng trực tiếp trên trình duyệt (`http://127.0.0.1:8765`):** Đã kiểm tra `#chapter/ch5_optimization`, `#lesson/ch5_optimization/04-boat`, `#simulations` và `#vault` (lọc chương `V`, tìm kiếm `cholesky`, mở mã nguồn inline `ch1.det_triangular` trả `HTTP 200` từ `/api/source`, đối chiếu giao diện carbon hòa nền ThreeUI `Interface Lines`), **0 lỗi console và 0 lỗi mạng**.

## Web-02 — Đóng gói tĩnh & Host ứng dụng web lên GitHub Pages (`gh-pages`)

**Mục tiêu & thiết kế kỹ thuật**

- Chuyển toàn bộ tài nguyên frontend (`index.html`, `constellation-field.js`, `library.js`) sang đường dẫn tương đối (`./...`) để chạy đồng nhất cả tại `http://127.0.0.1:8765/` lẫn đường dẫn con GitHub Pages `https://nh07d3v.github.io/BTL_PPT/`.
- Xây dựng trình xuất tĩnh `app/build_static.py` (`python -m app.build_static --out _site`) xuất đầy đủ `index.html` (chèn `<meta name="mlmath-mode" content="static">`), `.nojekyll`, ThreeUI `Interface Lines`, 40 bài học + 40 kết quả chạy mẫu Python/NumPy/CVXOPT, 4 mô phỏng, 32 mục Kho tàng + toàn bộ đoạn mã nguồn AST (`api/sources.json`), cùng dữ liệu precomputed cho sai phân số (16 bước), vận tải (3 ca), độ phủ Wald (10.000 lượt `seed=2027` + bảng cận 3 kiểu khoảng) và năm phân phối (20.000 mẫu).
- Bổ sung bộ giải phía trình duyệt trong `library.js` cho chế độ tĩnh (`STATIC_MODE`): chiếu Dykstra + Frank–Wolfe thời gian thực khi kéo thuyền ở `#simulation/boat`, lát cắt chính xác 10.000 lượt cho `#simulation/wald-coverage`, và bộ sinh mẫu + PMF/PDF cho cỡ mẫu tùy chỉnh ở `#simulation/sample-size`.
- Thêm workflow tự động `.github/workflows/deploy-pages.yml` để mỗi lần push lên `main` tự động build và xuất bản nhánh `gh-pages`, đồng thời bổ sung test đóng gói tĩnh trong `tests/test_app.py`.

## Web-03 — Mở rộng Phòng thí nghiệm Mô phỏng từ 4 lên 12 demo sửa số trực tiếp (đủ 6 chương)

- **Bổ sung 8 mô phỏng tương tác mới** (2 mô phỏng/chương cho toàn bộ Chương I–VI) trong `app/simulations/`, `app/runners.py` và bộ giải phía trình duyệt `app/static/static-solvers.js` (chạy tức thì không cần server trên GitHub Pages):
  1. `matrix-param` (Ch1): sửa tham số $m$ và hệ số nhân $s$, tự chuyển giữa nghịch đảo $A^{-1}(m)$ và RREF khi suy biến ($m=1, -2$).
  2. `linear-system-2x2` (Ch1): sửa 6 hệ số $a_{ij}, b_i$, vẽ trực tiếp hai đường thẳng, giao điểm và RREF.
  3. `norm-balls` (Ch2): sửa bậc $p \in [1, 20]$ và tọa độ $(x_1, x_2)$, xem hình cầu đơn vị biến dạng từ hình thoi sang hình tròn và hình vuông.
  4. `eigen-2x2` (Ch2): sửa ma trận đối xứng $2\times 2$ và số mũ $k$, vẽ elip biến dạng + 2 trục vector riêng trực giao, tiêu chuẩn Sylvester, Cholesky $L$ và $A^k$.
  5. `taylor-approx` (Ch3): chọn 4 hàm ($e^x, \sin x, x^3-2x, \ln(1+x^2)$), sửa $x_0, \Delta x$, so đồ thị $f$ với tiếp tuyến $T_1$ và parabol $T_2$.
  6. `bayes-diagnostic` (Ch4): sửa tỷ lệ mắc bệnh, độ nhạy, độ đặc hiệu để khảo sát nghịch lý dương tính giả Bayes và bảng phân rã 10.000 người.
  7. `gd-contour` (Ch5): sửa bước học $\eta$, momentum $\gamma$, độ lệch trục $A_{11}$ và điểm xuất phát $x_0$, so quỹ đạo GD cố định / Momentum / Armijo / Newton trên đường đồng mức elip (bắt phân kỳ an toàn không tràn JSON).
  8. `map-vs-mle` (Ch6): sửa $n, m, \alpha, \beta$, vẽ mật độ tiên nghiệm & hậu nghiệm Beta cùng vạch MLE/MAP và bảng hội tụ theo cỡ mẫu.
- Bổ sung bộ lọc theo chương trên trang `#simulations`, 2 bộ dựng đồ thị SVG dùng chung (`renderPlanePlot`, `renderCurvePlot`) trong `library.js`, liên kết thẳng từ thẻ **Kho tàng** sang cả 12 mô phỏng và kiểm thử toàn bộ 12 mô phỏng + ca biên trong `tests/test_app.py` (đạt **144/144 test PASSED**).

## Audit-01 — Rà soát toàn bộ BTL đối chiếu Rubric chính thức A–Z, sửa lỗi CI GitHub Pages & đồng bộ báo cáo PDF

**Prompt kỹ thuật tự sinh cho phiên kiểm định tổng thể**

```text
Vai trò: trợ giảng & kỹ sư kiểm định chất lượng (QA) học phần Phương pháp toán cho Máy học bằng Python với Vibe Coding. Làm việc trong kho mã BTL_PPT (Nhóm 14), tuân thủ nghiêm ngặt flow/RULES.md và đối chiếu từng mục với đề bài & rubric chấm điểm chính thức (Quy định chung mục 2, Phần A 20% A1–A7, Phần B 60% Chương 1–6 + Ch4 Tự học, Phần C 20% C1–C3, Danh mục sản phẩm nộp & Quy định trừ điểm).

Mục tiêu 1 — Chẩn đoán & sửa dứt điểm lỗi workflow GitHub Actions "Deploy Static Web to GitHub Pages":
- Kiểm tra lịch sử chạy thực tế trên GitHub Actions, xác định bước lỗi và nguyên nhân gốc.
- Sửa .github/workflows/deploy-pages.yml sao cho vừa chạy kiểm thử tự động toàn repo (OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg pytest -q), vừa build bản tĩnh _site và đẩy sạch lên nhánh gh-pages, đồng thời xác nhận workflow chuyển trạng thái completed / success trên GitHub sau khi push.

Mục tiêu 2 — Rà soát đối chiếu toàn bộ kho mã A–Z với rubric chính thức:
- Quét AST toàn bộ src/mlmath/*.py, chapters/*/src/*.py và integration/pipeline.py để xác nhận 0 toán tử '@' và 0 thư viện/hàm bị cấm theo flow/RULES.md; khóa vĩnh viễn kiểm tra này thành 1 unit test tự động trong tests/test_audit_logic.py.
- Rà soát đồng bộ toàn bộ 6 chapters/*/spec.md, prompts.md, analysis.md, flow/README.md, FOLLOW_ME.md, PROMPT_LOG.md, README.md, docs/team_contributions.md, reflection.pdf và docs/report_summary.pdf:
  + Khắc phục triệt để các vết ký hiệu cũ o(delta) / o(delta^2) còn sót lại sau lượt Ch3-03 (chuyển thành O(delta) / O(delta^2) kèm phản ví dụ f(x)=x^3 vào ch3_matrix_calculus/prompts.md).
  + Sửa tên hàm lệch trong ch5_optimization/prompts.md và bổ sung liên kết chéo sang các lượt bổ sung Ch3-03, Ch4-03, Ch5-03, Ch6-03, Ch6-04.
  + Làm rõ trong docs/team_contributions.md hai cột tách bạch "Phân chia khối lượng (50%/50%)" và "Tỷ lệ tham gia theo công thức điểm cá nhân = Điểm nhóm × Tỷ lệ % (100%/100%)" tránh rủi ro bị hiểu nhầm chia đôi điểm.
  + Xuất lại reflection.pdf (đúng 4 trang A4) và docs/report_summary.pdf (8 trang A4) để khớp 100% với Nhóm 14 (2 thành viên), khai báo đủ 2 công cụ AI (Antigravity Gemini 4 + ChatGPT Codex), hình đồ thị O(delta)/O(delta^2) mới, 5 phân phối, CVXOPT QP, MLE 2D/Wald 10k, Web 12 mô phỏng và 145/145 test PASS.
- Bổ sung .gitattributes chuẩn hóa dòng LF/CRLF và sửa lỗi đè nhãn vạch đứng (MAP/MLE) lên nhãn trục tung yLabel trong renderCurvePlot của app/static/library.js.

Mục tiêu 3 — Kiểm chứng toàn phần, ghi nhật ký & push xác nhận CI xanh:
- Chạy node --check trên JS, python -m app.build_static --out _site, OPENBLAS_NUM_THREADS=1 pytest -q đạt 100% PASS, push lên main và kiểm tra GitHub Actions API xác nhận deploy xanh.
```

**Các vấn đề thực tế phát hiện & cách khắc phục**

1. **Nguyên nhân gốc lỗi deploy GitHub Actions (`.github/workflows/deploy-pages.yml`):**
   - Các lượt chạy `47513277402` và `47514105905` đều vượt qua `Checkout main`, `Set up Python 3.12`, `Install dependencies`, `Build static site`, nhưng thất bại ngay tại bước `Publish _site to gh-pages branch`.
   - **Nguyên nhân:** Hai lệnh `git config user.name` và `git config user.email` (không có `--global`) chạy trong kho gốc *trước* `cd _site && git init -b gh-pages`. Do `_site/.git/config` là kho Git mới hoàn toàn nên không có `user.name`/`user.email`, khiến `git commit` thoát lỗi `Author identity unknown`.
   - **Khắc phục:** Chuyển `git config user.name/email` vào *sau* `git init -b gh-pages` bên trong `_site`, đồng thời chèn thêm bước CI `Run full pytest suite` (`OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg pytest -q`) trước bước build tĩnh.
2. **Đồng bộ toán học, tài liệu & 2 báo cáo PDF (`reflection.pdf`, `docs/report_summary.pdf`):**
   - Phát hiện `reflection.pdf` và `docs/report_summary.pdf` cũ (xuất từ 02/12) vẫn ghi "1 thành viên (100%)", thiếu tên Nguyễn Văn Nghĩa Huy (`2251150013`), thiếu khai báo `ChatGPT (Codex)`, vẫn chứa ký hiệu sai `o(δ)`/`o(δ²)` và số liệu cũ `101/101 tests`. Đã xuất lại bản mới khớp 100% toàn kho mã (`reflection.pdf` đúng **4 trang A4**, `docs/report_summary.pdf` **8 trang A4** có kèm đồ thị `O(delta)` mới và biểu đồ 5 phân phối).
   - Cập nhật `chapters/ch3_matrix_calculus/prompts.md` (sửa `o(δ)` → `O(δ)` và bổ sung lỗi toán học `[Ch3-03]` đáp ứng bắt buộc ≥ 1 lỗi AI/chương), `chapters/ch5_optimization/prompts.md` (sửa tên hàm `is_positive_semidefinite_eig` → `orthogonal_diagonalize`), `chapters/ch4` & `ch6` `prompts.md`, `flow/README.md` (trỏ thẳng `flow.png`), `FOLLOW_ME.md`, `PROMPT_LOG.md`, `README.md` và `docs/reflection_outline.md`.
   - Làm rõ `docs/team_contributions.md` tách bạch cột phân chia khối lượng (`50% / 50%`) và tỷ lệ tham gia theo công thức chấm điểm (`100% / 100%`).
3. **Khóa tự động `RULES.md` bằng AST, chuẩn hóa Git & chỉnh đồ thị Web:**
   - Thêm bài test `test_rules_md_ast_compliance_across_core_and_chapters` trong `tests/test_audit_logic.py` (quét toàn bộ 16 file lõi & bài giải, xác nhận 0 vi phạm).
   - Thêm `.gitattributes` chuẩn hóa LF/CRLF và chỉnh `renderCurvePlot` trong `app/static/library.js` để tăng khoảng đệm trên (`top=36`), kẹp tọa độ ngang nhãn vạch đứng `vlines` và tự giãn tầng khi 2 vạch (MAP/MLE) tiến sát nhau.

**Kết quả kiểm chứng**

- `node --check app/static/library.js` & `static-solvers.js` & `constellation-field.js`: **PASS**.
- `OPENBLAS_NUM_THREADS=1 .\.venv\Scripts\pytest.exe -q`: **145/145 test PASSED** (`0 failed, 0 skipped`).
- `python -m app.build_static --out _site`: đóng gói thành công 40 bài học, 12 mô phỏng, 32 mục Kho tàng.
- Xác nhận sau push lên `main`: workflow GitHub Actions `Deploy Static Web to GitHub Pages` chạy tự động từ đầu đến cuối (cài đặt → `pytest` → build `_site` → push `gh-pages`) và trang `https://nh07d3v.github.io/BTL_PPT/` cập nhật xanh.



