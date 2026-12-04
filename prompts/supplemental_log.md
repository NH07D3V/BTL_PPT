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
