# BTL: Lập trình Phương pháp toán cho Máy học bằng Python với Vibe Coding

> **Trạng thái hoàn thành:** Đã hoàn thiện trọn vẹn **Phần A (Flow + Pilot)**, **Phần B (Chương 1–6 + Ch4 Tự học)** và **Phần C (Mini-Pipeline C1 + Báo cáo phản tư `reflection.pdf` C2)**. Toàn bộ **`101 / 101` tests PASS (`0 skipped, 0 failed`)** chỉ với 1 lệnh `pytest`.

## 1. Thông tin thực hiện & Công cụ AI
- **Sinh viên thực hiện:** `Nguyễn Lê Gia Huy` — MSSV: `038207000704` (**Tỷ lệ đóng góp: `100%`**, hiện thực hiện cá nhân 1 thành viên — xem chi tiết tại [docs/team_contributions.md](docs/team_contributions.md))
- **Công cụ AI & phiên bản sử dụng:** `Antigravity (Gemini 4)`
- **Kho mã GitHub:** `https://github.com/NH07D3V/BTL_PPT` (nhánh `main`)

## 2. Cấu trúc kho mã
```text
BTL_PPT/
├── README.md                  # Tài liệu tổng quan & hướng dẫn chạy 1 lệnh
├── FOLLOW_ME.md               # Lộ trình step-by-step thực hiện BTL
├── requirements.txt           # Thư viện Python cần cài
├── pyproject.toml             # Cấu hình package `mlmath` và `pytest`
├── PROMPT_LOG.md              # Nhật ký 18 prompt có cấu trúc & bảng thống kê
├── reflection.pdf             # Phần C2: Báo cáo phản tư Vibe Coding (4 trang A4)
├── prompts/                   # Lưu trữ nguyên văn 18 prompt đầy đủ (raw_prompts_full.md)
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

# 3. Chạy toàn bộ 101 test bằng 1 lệnh
pytest
```

> Nếu chỉ muốn chạy smoke test không cần `pytest`: `python -m unittest discover -s tests -p "test_smoke.py"`

## 4. Quy ước làm việc cốt lõi
1. **Không code trước khi có `spec.md` và Oracle** (xem [flow/README.md](flow/README.md) & [flow/flow.png](flow/flow.png)).
2. **Mỗi hàm/cụm nhỏ = 1 vòng Vibe Coding = 1 commit rõ ràng** (lịch sử commit minh bạch từng chương).
3. **Mọi prompt đều ghi trung thực vào [PROMPT_LOG.md](PROMPT_LOG.md)** và lưu bản nguyên văn tại [prompts/raw_prompts_full.md](prompts/raw_prompts_full.md), giữ đầy đủ 7 lỗi thực tế và quá trình gỡ lỗi.
4. **Tuân thủ tuyệt đối [flow/RULES.md](flow/RULES.md):** tự cài đặt bằng Python/NumPy trong `src/mlmath/`, `chapters/*/src/` và `integration/pipeline.py` (không dùng `@`, `np.dot`, `np.linalg.*`, `np.var`, `np.cov`, `scipy.stats`, `scipy.optimize.minimize`, `sklearn`); thư viện chuẩn chỉ dùng làm **Oracle độc lập** trong `tests/` (trừ `scipy.optimize.linprog` cho LP ở Chương 5 theo đề bài).

## 5. Danh mục sản phẩm nộp (100% hoàn thiện)
- **Phần A (20%) — Thiết lập Flow Vibe Coding:** [flow/README.md](flow/README.md) · [flow/flow.mmd](flow/flow.mmd) · [flow/flow.png](flow/flow.png) · [flow/RULES.md](flow/RULES.md) · [flow/prompt_templates.md](flow/prompt_templates.md) · [flow/checklist.md](flow/checklist.md) · [flow/risks.md](flow/risks.md) · [flow/pilot_ch0.md](flow/pilot_ch0.md)
- **Phần B (60%) — 6 Chương Toán cho ML:** [chapters/](chapters) + lõi [src/mlmath/](src/mlmath) (`ch1`–`ch6`, gồm [chapters/ch4_probability/selfstudy.md](chapters/ch4_probability/selfstudy.md) và đầy đủ 6 bộ đồ thị PNG trong `docs/`)
- **Phần C (20%) — Tích hợp & Phản tư:** [integration/](integration) (`97.08%` trên Breast Cancer) · [reflection.pdf](reflection.pdf) (4 trang) · [docs/report_summary.pdf](docs/report_summary.pdf) (7 trang) · [PROMPT_LOG.md](PROMPT_LOG.md) · [docs/team_contributions.md](docs/team_contributions.md)
