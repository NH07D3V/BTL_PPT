# Trích Prompt tiêu biểu — Chương 3 (Giải tích ma trận)

> Trích các prompt tiêu biểu từ [PROMPT_LOG.md](../../PROMPT_LOG.md) và [prompts/supplemental_log.md](../../prompts/supplemental_log.md), gồm 1 prompt đạt chuẩn, 1 thực nghiệm sweep $\delta$ và **1 lỗi toán học thực tế ($o(\delta)$ vs $O(\delta)$) được phát hiện & bác bỏ bằng phản ví dụ**.

## Prompt 1 (Đạt chuẩn): `[Ch3-01]` Đạo hàm số, Bảng 9 đạo hàm & ML losses (`src/mlmath/ch3.py`)
- **Mục tiêu:** Cài đặt `numerical_gradient*`, `numerical_jacobian`, `numerical_hessian`, bảng 9 công thức giải tích, Taylor bậc 1–2, quy tắc tích/chuỗi và gradient Ridge/Logistic.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch3_matrix_calculus/spec.md`. Cài đặt toàn bộ hàm trong `src/mlmath/ch3.py` (không dùng `torch.autograd`, `jax.grad`, `sympy.diff`; bảo toàn mảng `x` đầu vào, hỗ trợ `f` trả về `int`, ổn định sigmoid) và mở kiểm chứng `tests/test_ch3.py`."
- **Tự giải thích (Gate 2):** Sai phân trung tâm khử được số hạng bậc 2 trong khai triển Taylor nên đạt sai số cắt cụt $O(\delta^2)$ (với hàm khả vi liên tục bậc ba) thay vì $O(\delta)$; `grad_logistic_loss` tách hai nhánh dấu trong sigmoid (`z >= 0` và `z < 0`) + `np.clip` để không overflow `exp`.
- **Kiểm chứng (Gate 3):** `pytest tests/test_ch3.py -v` pass **8/8** (đối chiếu SymPy và `numerical_gradient` trên toàn bộ bảng 9 đạo hàm với `rtol < 1e-5`).

## Prompt 2 (AI sai ký hiệu tiệm cận $o(\delta)$ vs $O(\delta)$ & Quá trình phản biện — `[Ch3-02]` → `[Ch3-03]`):
- **Lỗi toán học phát hiện khi rà soát:** Trong lượt `[Ch3-02]`, prompt và tài liệu/nhãn đồ thị ban đầu ghi sai số cắt cụt của sai phân tiến và trung tâm lần lượt là **$o(\delta)$** và **$o(\delta^2)$** (ký hiệu little-$o$, hàm ý thương sai số chia cho $\delta$ hay $\delta^2$ tiến về $0$).
- **Phản ví dụ & Oracle chốt trước (`[Ch3-03]`):** Xét $f(x) = x^3$ tại $x = 1$ ($f'(1) = 3$). Tính chính xác cho sai phân tiến trừ $f'(1)$ bằng $3\delta + \delta^2$, và sai phân trung tâm trừ $f'(1)$ bằng $\delta^2$. Chia cho $\delta$ và $\delta^2$ tương ứng cho hai giới hạn khác $0$ là $3$ và $1$, bác bỏ hoàn toàn khẳng định little-$o$ trong trường hợp tổng quát.
- **Cách sửa & Kiểm chứng (Gate 3):** Cập nhật `spec.md`, `analysis.md`, docstring hai hàm sai phân và nhãn đồ thị `docs/ch3_numerical_diff_error.png` thành **$O(\delta)$** và **$O(\delta^2)$** kèm điều kiện khả vi liên tục, bổ sung `test_numerical_gradient_cubic_truncation_errors` kiểm chứng chính xác tại $\delta \in \{1/8, 1/16\}$ ($25/64, 1/64$ và $49/256, 1/256$). Toàn bộ **13/13 test Chương 3** pass (xem chi tiết tại [prompts/supplemental_log.md](../../prompts/supplemental_log.md#ch3-03--bậc-sai-số-của-hai-công-thức-sai-phân)).

## Ghi nhận thực nghiệm bổ sung (`[Ch3-02]`): Biến động sai số theo $\delta$ & Quy ước hằng số $\lambda$
- Nếu chọn $\delta \le 10^{-11}$, sai số tăng vọt từ `1.23e-10` (tại $10^{-5}$) lên **`1.30e-05`** và **`6.31e-03`** (tại $10^{-14}$) do triệt tiêu chữ số có nghĩa trên `float64`.
- Hàm mất mát Ridge có nơi viết $\frac{1}{n}\|Xw-y\|^2 + \lambda\|w\|^2$ (hệ số `2`), còn Logistic viết $+\frac{\lambda}{2}\|w\|^2$ (hệ số `1`) — cần khóa rõ quy ước vào `spec.md` & docstring để tránh lệch hệ số khi ghép Chương 5.
