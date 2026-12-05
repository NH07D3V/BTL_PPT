# Báo cáo Phản tư Vibe Coding — Bản Markdown đối chiếu (`reflection.pdf`, 4 trang)

> Phiên bản PDF chính thức dài **4 trang A4** đã được xuất tại thư mục gốc: [reflection.pdf](../reflection.pdf).  
> Báo cáo tổng hợp toàn bộ dự án (8 trang) lưu tại [docs/report_summary.pdf](report_summary.pdf).  
> **Nhóm thực hiện:** Nhóm 14 — 2 thành viên (`Nguyễn Lê Gia Huy` · `038207000704`, `Nguyễn Văn Nghĩa Huy` · `2251150013`).  
> **Công cụ AI đã dùng:** `Antigravity (Gemini 4)` và `ChatGPT (Codex)`.

## 1. Thống kê định lượng quá trình Vibe Coding
- **Giai đoạn 1 — Khung cốt lõi A–B–C1 ([PROMPT_LOG.md](../PROMPT_LOG.md)):** `18` prompt có cấu trúc (`Pilot: 1`, `Ch1: 4`, `Ch2: 4`, `Ch3: 2`, `Ch4: 2`, `Ch5: 2`, `Ch6: 2`, `C1: 1`), tỷ lệ đúng ngay lần đầu **`61.1%`** (`11 / 18`), `7` lỗi phát hiện & xử lý triệt để (`Gate 2` bắt `1/7 = 14.3%`; `Gate 3` bắt `6/7 = 85.7%`).
- **Giai đoạn 2 — Rà soát toán học, bổ sung kiểm chứng Ch3–Ch6, Web & Audit A–Z ([prompts/supplemental_log.md](../prompts/supplemental_log.md)):** `9` lượt bổ sung (`Ch3-03`, `Ch4-03`, `Ch5-03`, `Ch6-03`, `Ch6-04`, `Web-01..03`, `Audit-01`), phát hiện thêm **1 lỗi toán học về ký hiệu tiệm cận (`Ch3-03` $o(\delta)$ vs $O(\delta)$)**, **5 cụm lỗ hổng kiểm tra đầu vào/ca biên Ch2–Ch6 (`Web-01`)**, và **1 lỗi cấu hình CI GitHub Pages (`Audit-01`)**.
- **Trạng thái kiểm chứng cuối:** **`145 / 145` unit, integration, AST compliance & web tests PASS** (`0 failed, 0 skipped`).

## 2. Các lỗi đáng nhớ nhất của AI & Quá trình gỡ lỗi
1. **`[Ch1-04]` Phạm luật dùng `@` trong đoạn tạo dữ liệu bài hồi quy** — phát hiện tại Gate 2, sửa sang `mat_mul` và khóa vĩnh viễn bằng kiểm thử AST `test_rules_md_ast_compliance_across_core_and_chapters`.
2. **`[Ch2-04]` Mất trực giao Classical Gram–Schmidt (`7.07e-01`) trên ma trận Läuchli $\epsilon = 10^{-8}$** — phát hiện tại Gate 3, bổ sung Modified GS (`modified=True`) hạ sai số còn `1.15e-08`.
3. **`[Ch3-03]` Sai ký hiệu toán học tiệm cận $o(\delta)$ vs $O(\delta)$ & $o(\delta^2)$ vs $O(\delta^2)$** — phản biện bằng phản ví dụ $f(x)=x^3$ tại $x=1$ ($3\delta+\delta^2$ và $\delta^2$), cập nhật toàn bộ `spec.md`, `analysis.md`, docstring, đồ thị và thêm test số hữu tỉ tại $\delta \in \{1/8, 1/16\}$.
4. **`[Ch4-02]` Monte Carlo bài Bayes bệnh hiếm FAIL ở `N = 100,000`** — do chỉ có `~4,910` mẫu dương tính hiệu dụng (`P(+) ≈ 4.91%`), nâng lên `N = 500,000` sai số giảm còn `9.38e-04`.
5. **`[Ch5-02]` Oracle `BFGS` mặc định dừng sớm hơn phương pháp Newton tự cài** — `gtol=1e-5` gây lệch `2.94e-5`; siết `options={"gtol": 1e-10}` giảm sai khác còn `1.46e-08`.
6. **`[Ch6-01]` Nhầm kiểu trả về `dict` của `mlmath.ch1.solve_linear_gj` trong `ols_multivariate`** — gây `TypeError`, sửa kiểm tra `res["status"] == "unique"` và trích `res["solution"]`.
7. **`[Web-01 / Audit-01]` Lỗ hổng ca biên (`NaN`/`beta >= 1`/`early-return` CDF) & lỗi `git config` trước `git init` trong CI GitHub Pages** — bổ sung bộ test hồi quy `tests/test_audit_logic.py` và sửa thứ tự cấu hình Git + chạy `pytest` trong `.github/workflows/deploy-pages.yml`.

## 3. Cải tiến Flow & Ranh giới Con người – AI
- **4 cải tiến thực tế cho Flow Phần A:** (1) tự động hóa kiểm tra "không lách luật `RULES.md`" bằng AST ngay trong `pytest`; (2) kiểm tra lại giả thuyết toán học bằng phản ví dụ cụ thể (như `Ch3-03`); (3) đọc xác nhận chữ ký & kiểu trả về hàm liên chương trước Bước 3; (4) kiểm định ngược cả cấu hình dung sai & dữ liệu của Oracle khi test fail ở Bước 6.
- **Ranh giới rõ ràng:** Con người nắm giữ bản chất toán học, `spec.md`, phản biện ký hiệu/phản ví dụ, chọn Oracle độc lập, kiểm tra ổn định số học và khả năng giải thích vấn đáp; AI tăng tốc chuyển hóa thuật toán đã chốt thành mã sạch, viết bộ test biên đa dạng và dựng công cụ trực quan hóa tương tác.

---

## 4. Chuẩn bị Vấn đáp Cá nhân (Phần C3)
Mọi hàm lõi trong `src/mlmath/ch1.py`–`ch6.py` và `integration/pipeline.py` đều đã có ghi chú giải thích tại Gate 2 trong [PROMPT_LOG.md](../PROMPT_LOG.md), chi tiết rà soát tại [prompts/supplemental_log.md](../prompts/supplemental_log.md), lời giải cho đủ 18 câu hỏi phản biện trong 6 file `chapters/*/analysis.md`, và giao diện web mô phỏng trực quan 12 thí nghiệm tại https://nh07d3v.github.io/BTL_PPT/.
