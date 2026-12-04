# BTL: Lập trình Phương pháp toán cho Máy học bằng Python với Vibe Coding

> Kho mã có sản phẩm cho **Phần A (Flow + Pilot)**, **Phần B (Chương 1–6 + Ch4 Tự học)** và **Phần C (Mini-Pipeline C1 + Báo cáo phản tư C2)**. Sau đợt bổ sung LP và QP của Chương 5, toàn bộ **110 test pass** với `pytest`.

## 1. Thông tin thực hiện & Công cụ AI
- **Sinh viên thực hiện:** `Nguyễn Lê Gia Huy` — MSSV: `038207000704` (**Tỷ lệ đóng góp: `100%`**, hiện thực hiện cá nhân 1 thành viên — xem chi tiết tại [docs/team_contributions.md](docs/team_contributions.md))
- **Công cụ AI & phiên bản sử dụng:** `Antigravity (Gemini 4)` ở giai đoạn đầu và ChatGPT (Codex) ở [đợt bổ sung Chương 5](prompts/supplemental_log.md).
- **Kho mã GitHub:** `https://github.com/NH07D3V/BTL_PPT` (nhánh `main`)

## 2. Cấu trúc kho mã
```text
BTL_PPT/
├── README.md                  # Tài liệu tổng quan & hướng dẫn chạy 1 lệnh
├── FOLLOW_ME.md               # Lộ trình step-by-step thực hiện BTL
├── requirements.txt           # Thư viện Python cần cài
├── pyproject.toml             # Cấu hình package `mlmath` và `pytest`
├── PROMPT_LOG.md              # Nhật ký và thống kê giai đoạn đầu
├── reflection.pdf             # Phần C2: Báo cáo phản tư Vibe Coding (4 trang A4)
├── prompts/                   # Prompt giai đoạn đầu và nhật ký bổ sung (supplemental_log.md)
├── flow/                      # Phần A: flow.mmd, flow.png, RULES.md, templates, checklist, risks, pilot
├── src/mlmath/                # Thư viện toán ML tự cài đặt dùng chung (pilot, utils, ch1..ch6)
├── tests/                     # Unit tests kiểm chứng độc lập cho `mlmath`
├── chapters/                  # Hồ sơ 6 chương: spec.md, src/, tests/, prompts.md, analysis.md (+ Ch4 selfstudy.md)
├── integration/               # Phần C1: Mini-pipeline ML End-to-End nối đủ 6 chương (Breast Cancer 97.08%)
├── notebooks/                 # Script vẽ toàn bộ đồ thị Chương 2–6 (`visualizations.py`)
└── docs/                      # Báo cáo tổng hợp (report_summary.pdf), 8 đồ thị PNG & bảng đóng góp
```

## 3. Cài đặt môi trường & chạy kiểm thử (1 lệnh)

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
- **Phần C (20%) — Tích hợp & Phản tư:** [integration/](integration) (`97.08%` trên Breast Cancer) · [reflection.pdf](reflection.pdf) (4 trang) · [docs/report_summary.pdf](docs/report_summary.pdf) (7 trang) · [PROMPT_LOG.md](PROMPT_LOG.md) · [docs/team_contributions.md](docs/team_contributions.md)

## 6. Thư viện bài toán

Sau khi cài các phụ thuộc và kích hoạt môi trường ảo như ở mục 3, chạy từ thư mục gốc trong PowerShell.

```powershell
$env:PYTHONPATH = "src"
python -m app.server
```

Nếu đã cài package bằng `python -m pip install -e .`, chỉ cần lệnh chạy máy chủ. Có thể chọn cổng khác bằng `--port 8766`. Bấm Ctrl+C để dừng máy chủ.

Mở [Thư viện bài toán](http://127.0.0.1:8765). Thư viện có 40 mục trên sáu chương, gồm đề mẫu, bài tự đặt và thực nghiệm. Mỗi mục có đề, lời giải và mã nguồn. Ba bài Thuyền đến đảo, Vận tải và Mô phỏng năm phân phối cho đổi đầu vào hoặc nạp lại mẫu. Ô **Mô phỏng** có bốn màn riêng cho thuyền, sai phân, độ phủ Wald và cỡ mẫu. Chế độ trình chiếu giữ tham số và kết quả đang xem.

### Sửa hoặc thêm bài

Mỗi bài nằm trong một thư mục con của `chapters/<chương>/lessons/`. Sửa `problem.md` để đổi đề và `solution.md` để đổi phần giải thích. Hai file hỗ trợ đoạn văn, tiêu đề, danh sách, công thức nội dòng `$…$` và khối công thức giữa hai dòng `$$`. Tải lại trang để đọc bản mới.

Trong `lesson.json`, `title` và `summary` điều khiển danh sách bài. `kind` nhận `lecture` (đề mẫu), `self` (bài tự đặt) hoặc `experiment` (thực nghiệm). `runner` là tên đã đăng ký trong `app/runners.py`. Mỗi nguồn trong `sources` có ID, nhãn, đường dẫn Python tương đối với repo và tên hàm hoặc lớp. Trong lời giải, dùng `[Xem mã](source:ID)` để mở đoạn tương ứng. App tìm mã theo tên ký hiệu, nên có thể thêm dòng trước hàm mà tham chiếu vẫn đúng.

Các bài đổi đầu vào khai báo `inputs` trong manifest gồm giá trị mẫu và miền hợp lệ. Các bài còn lại dùng dữ liệu của hàm đã đăng ký. Khi đổi số liệu, kiểm tra đề, lời giải và runner cùng khớp. Runner có thể trả số liệu, bảng, đồ thị phân phối hoặc sơ đồ hình học.
