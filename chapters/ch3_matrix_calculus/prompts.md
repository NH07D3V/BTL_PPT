# Trích Prompt tiêu biểu — Chương 3 (Giải tích ma trận)

> Trích 2 prompt tiêu biểu từ [PROMPT_LOG.md](../../PROMPT_LOG.md), kèm kiểm chứng sai số thực nghiệm theo $\delta$.

## Prompt 1 (Đạt chuẩn): `[Ch3-01]` Đạo hàm số, Bảng 9 đạo hàm & ML losses (`src/mlmath/ch3.py`)
- **Mục tiêu:** Cài đặt `numerical_gradient*`, `numerical_jacobian`, `numerical_hessian`, bảng 9 công thức giải tích, Taylor bậc 1–2, quy tắc tích/chuỗi và gradient Ridge/Logistic.
- **Prompt:**
  > "Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ `@flow/RULES.md` và `@chapters/ch3_matrix_calculus/spec.md`. Cài đặt toàn bộ hàm trong `src/mlmath/ch3.py` (không dùng `torch.autograd`, `jax.grad`, `sympy.diff`; bảo toàn mảng `x` đầu vào, hỗ trợ `f` trả về `int`, ổn định sigmoid) và mở kiểm chứng `tests/test_ch3.py`."
- **Tự giải thích (Gate 2):** Sai phân trung tâm khử được số hạng bậc 2 trong khai triển Taylor nên đạt sai số $o(\delta^2)$ thay vì $o(\delta)$; `grad_logistic_loss` tách hai nhánh dấu trong sigmoid (`z >= 0` và `z < 0`) + `np.clip` để không overflow `exp`.
- **Kiểm chứng (Gate 3):** `pytest tests/test_ch3.py -v` pass **8/8** (đối chiếu SymPy và `numerical_gradient` trên toàn bộ bảng 9 đạo hàm với `rtol < 1e-5`).

## Prompt 2 (Phát hiện biến động sai số theo $\delta$ & Quy ước hằng số $\lambda$): `[Ch3-02]` Thực nghiệm & Đồ thị Ch3
- **Vấn đề thực nghiệm phát hiện ở Bước 6:**
  1. Nếu chọn $\delta \le 10^{-11}$ (ví dụ khi thử tham số nhỏ để "tăng độ chính xác"), sai số tăng vọt từ `1.23e-10` (tại $10^{-5}$) lên **`1.30e-05`** và **`6.31e-03`** (tại $10^{-14}$) do triệt tiêu dấu phẩy động.
  2. Hàm mất mát Ridge có nơi viết $\frac{1}{n}\|Xw-y\|^2 + \lambda\|w\|^2$ (hệ số `2`), còn Logistic thường viết $+\frac{\lambda}{2}\|w\|^2$ (hệ số `1`) — nếu không khóa quy ước vào `spec.md` & docstring, rất dễ lệch hệ số `2` khi ghép với Chương 5.
- **Bài học:** Luôn chốt hệ số quy ước ngay trong docstring và chạy sweep $\delta$ trên thang log-log để chọn $\delta \approx 10^{-5}$.
