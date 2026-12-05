# BTL: Lập trình Phương pháp toán cho Máy học bằng Python với Vibe Coding

> Kho mã có sản phẩm cho **Phần A (Flow + Pilot)**, **Phần B (Chương 1–6 + Ch4 Tự học)**, **Phần C (Mini-Pipeline C1 + Báo cáo phản tư C2)** và **Ứng dụng web tương tác (40 bài, 12 Mô phỏng sửa số trực tiếp, Kho tàng 32 thuật toán)**. Bản hiện tại đạt **145/145 test PASS** (gồm kiểm thử tự động AST tuân thủ `flow/RULES.md`) với `pytest` và CI tự động trên GitHub Actions.
>
> **Web Demo trực tuyến (GitHub Pages):** https://nh07d3v.github.io/BTL_PPT/

## 1. Thông tin thực hiện & Công cụ AI
- **Nhóm thực hiện:** Nhóm 14, hai thành viên. Xem [hồ sơ nhóm và phần việc](docs/team_contributions.md).
- **Công cụ AI & phiên bản sử dụng:** `Antigravity (Gemini 4)` ở giai đoạn đầu và ChatGPT (Codex) trong [các lượt bổ sung](prompts/supplemental_log.md).
- **Kho mã GitHub:** `https://github.com/NH07D3V/BTL_PPT` (nhánh `main`)

## 2. Cấu trúc kho mã
```text
BTL_PPT/
├── README.md                  # Tài liệu tổng quan & danh mục sản phẩm
├── SETUP.md                   # Hướng dẫn cài đặt chi tiết & xử lý sự cố
├── run_web.bat                # Khởi chạy web 1 cú nhấp chuột trên Windows (tự setup .venv)
├── FOLLOW_ME.md               # Lộ trình step-by-step thực hiện BTL
├── requirements.txt           # Thư viện Python cần cài
├── pyproject.toml             # Cấu hình package `mlmath` và `pytest`
├── PROMPT_LOG.md              # Nhật ký và thống kê giai đoạn đầu
├── reflection.pdf             # Phần C2: Báo cáo phản tư Vibe Coding (4 trang A4)
├── prompts/                   # Prompt giai đoạn đầu và nhật ký bổ sung (supplemental_log.md)
├── flow/                      # Phần A: flow.mmd, flow.png, RULES.md, templates, checklist, risks, pilot
├── src/mlmath/                # Thư viện toán ML tự cài đặt dùng chung (pilot, utils, ch1..ch6)
├── app/                       # Ứng dụng web: Thư viện 40 bài, 12 Mô phỏng, Kho tàng 32 thuật toán & nền ThreeUI
├── tests/                     # Unit tests kiểm chứng độc lập cho `mlmath`, AST `RULES.md` và `app`
├── chapters/                  # Hồ sơ 6 chương: spec.md, src/, tests/, lessons/, prompts.md, analysis.md
├── integration/               # Phần C1: Mini-pipeline ML End-to-End nối đủ 6 chương (Breast Cancer 97.08%)
├── notebooks/                 # Script vẽ toàn bộ đồ thị Chương 2–6 (`visualizations.py`)
└── docs/                      # Báo cáo tổng hợp (report_summary.pdf), 9 đồ thị PNG & bảng đóng góp
```

## 3. Cài đặt môi trường & chạy kiểm thử (1 lệnh)

> **Chạy nhanh 1 cú nhấp chuột (Windows):** Nhấp đúp [`run_web.bat`](run_web.bat) để tự tạo `.venv`, cài thư viện và mở ngay ứng dụng web tại `http://127.0.0.1:8765`. Xem hướng dẫn đầy đủ và xử lý sự cố tại [**SETUP.md**](SETUP.md).

```powershell
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài thư viện và cài editable package `mlmath`
pip install -r requirements.txt
pip install -e . --no-build-isolation

# 3. Chạy toàn bộ test bằng 1 lệnh
pytest
```

> Nếu chỉ muốn chạy smoke test không cần `pytest`: `python -m unittest discover -s tests -p "test_smoke.py"`

> Nếu CVXOPT báo lỗi nạp DLL khi chạy trong sandbox Windows, đặt `$env:OPENBLAS_NUM_THREADS = "1"` trước khi chạy lại `pytest`.

## 4. Quy ước làm việc cốt lõi
1. **Không code trước khi có `spec.md` và Oracle** (xem [flow/README.md](flow/README.md) & [flow/flow.png](flow/flow.png)).
2. **Mỗi hàm/cụm nhỏ = 1 vòng Vibe Coding = 1 commit rõ ràng** (lịch sử commit minh bạch từng chương).
3. **Ghi prompt và kết quả kiểm chứng thực tế.** Xem [nhật ký giai đoạn đầu](PROMPT_LOG.md), [prompt nguyên văn](prompts/raw_prompts_full.md) và [nhật ký bổ sung](prompts/supplemental_log.md).
4. **Tuân thủ [flow/RULES.md](flow/RULES.md).** Mã thuật toán tự cài dùng Python và NumPy. Các ví dụ Chương 5 dùng `scipy.optimize.linprog` cho LP và `cvxopt.solvers.qp` cho QP theo đề bài.

## 5. Danh mục sản phẩm nộp
- **Phần A (20%) — Thiết lập Flow Vibe Coding:** [flow/README.md](flow/README.md) · [flow/flow.mmd](flow/flow.mmd) · [flow/flow.png](flow/flow.png) · [flow/RULES.md](flow/RULES.md) · [flow/prompt_templates.md](flow/prompt_templates.md) · [flow/checklist.md](flow/checklist.md) · [flow/risks.md](flow/risks.md) · [flow/pilot_ch0.md](flow/pilot_ch0.md)
- **Phần B (60%) — 6 Chương Toán cho ML:** [chapters/](chapters) + lõi [src/mlmath/](src/mlmath) (`ch1`–`ch6`, gồm [chapters/ch4_probability/selfstudy.md](chapters/ch4_probability/selfstudy.md) và đầy đủ 6 bộ đồ thị PNG trong `docs/`)
- **Phần C (20%) — Tích hợp & Phản tư:** [integration/](integration) (`97.08%` trên Breast Cancer) · [reflection.pdf](reflection.pdf) (4 trang) · [docs/report_summary.pdf](docs/report_summary.pdf) (8 trang) · [PROMPT_LOG.md](PROMPT_LOG.md) · [prompts/supplemental_log.md](prompts/supplemental_log.md) · [docs/team_contributions.md](docs/team_contributions.md)

## 6. Thư viện bài toán, Mô phỏng & Kho tàng thuật toán

Cách nhanh nhất trên Windows là nhấp đúp [`run_web.bat`](run_web.bat) (xem chi tiết ở [SETUP.md](SETUP.md)). Hoặc chạy thủ công từ thư mục gốc trong PowerShell sau khi cài các phụ thuộc:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONPATH = "src;."
python -m app.server
```

Nếu đã cài package bằng `python -m pip install -e .`, chỉ cần lệnh chạy máy chủ. Có thể chọn cổng khác bằng `--port 8766`. Bấm Ctrl+C để dừng máy chủ.

Mở [Thư viện bài toán](http://127.0.0.1:8765). Ứng dụng gồm 3 khu vực chính trên nền động ThreeUI `Interface Lines`:
- **Mục lục**: 40 bài toán trên 6 chương (đề mẫu, bài tự đặt, thực nghiệm), có đề, lời giải, mã nguồn AST và chạy trực tiếp. Ba bài Thuyền đến đảo, Vận tải và Mô phỏng năm phân phối cho đổi đầu vào hoặc nạp lại mẫu. Chế độ trình chiếu giữ tham số và kết quả đang xem.
- **Mô phỏng (`#simulations`)**: **12 màn thí nghiệm sửa số trực tiếp** phủ đều cả 6 chương (2 mô phỏng/chương): Ma trận theo tham số $m$, Hệ tuyến tính $2\times 2$ & giao điểm, Chuẩn $\ell_p$ & hình cầu đơn vị, Chéo hóa trực giao & Cholesky $2\times 2$, Bước sai phân log–log, Xấp xỉ Taylor $T_1/T_2$, Năm phân phối theo cỡ mẫu, Nghịch lý xét nghiệm y tế Bayes, Kéo thả thuyền đến đảo, Quỹ đạo GD/Momentum/Armijo & Newton, Độ phủ khoảng Wald 10.000 lượt, và Hội tụ MAP Beta–Bernoulli về MLE.
- **Kho tàng (`#vault`)**: tra cứu 32 thuật toán, công thức toán học và định lý nền tảng của toàn bộ thư viện `mlmath` (Ch1–Ch6 + Pipeline C1) với tìm kiếm tức thì, lọc theo chương/loại và xem mã nguồn Python trực tiếp từng hàm.

### Sửa hoặc thêm bài

Mỗi bài nằm trong một thư mục con của `chapters/<chương>/lessons/`. Sửa `problem.md` để đổi đề và `solution.md` để đổi phần giải thích. Hai file hỗ trợ đoạn văn, tiêu đề, danh sách, công thức nội dòng `$…$` và khối công thức giữa hai dòng `$$`. Tải lại trang để đọc bản mới.

Trong `lesson.json`, `title` và `summary` điều khiển danh sách bài. `kind` nhận `lecture` (đề mẫu), `self` (bài tự đặt) hoặc `experiment` (thực nghiệm). `runner` là tên đã đăng ký trong `app/runners.py`. Mỗi nguồn trong `sources` có ID, nhãn, đường dẫn Python tương đối với repo và tên hàm hoặc lớp. Trong lời giải, dùng `[Xem mã](source:ID)` để mở đoạn tương ứng. App tìm mã theo tên ký hiệu, nên có thể thêm dòng trước hàm mà tham chiếu vẫn đúng.

Các bài đổi đầu vào khai báo `inputs` trong manifest gồm giá trị mẫu và miền hợp lệ. Các bài còn lại dùng dữ liệu của hàm đã đăng ký. Khi đổi số liệu, kiểm tra đề, lời giải và runner cùng khớp. Runner có thể trả số liệu, bảng, đồ thị phân phối hoặc sơ đồ hình học.
