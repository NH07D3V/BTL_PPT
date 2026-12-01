# BTL: Lập trình Phương pháp toán cho Máy học bằng Python với Vibe Coding

> **Hướng dẫn từng bước cho cả nhóm:** xem file [FOLLOW_ME.md](FOLLOW_ME.md) để làm tuần tự từ Phần A → Phần B (Chương 1–6) → Phần C.

## 1. Thông tin nhóm & công cụ AI
- **Nhóm số:** `[Điền số nhóm khớp với Google Sheet]`
- **Thành viên & tỷ lệ đóng góp:** xem chi tiết tại [docs/team_contributions.md](docs/team_contributions.md)
- **Công cụ AI & phiên bản sử dụng:** `Antigravity (Gemini 4 Hydrogen)` *(bổ sung nếu nhóm dùng thêm công cụ khác)*

## 2. Cấu trúc kho mã
```text
BTL_PPT/
├── README.md                  # Tài liệu tổng quan & hướng dẫn chạy
├── FOLLOW_ME.md               # Lộ trình step-by-step để nhóm follow theo làm
├── requirements.txt           # Thư viện Python cần cài
├── pyproject.toml             # Cấu hình package `mlmath` và `pytest`
├── PROMPT_LOG.md              # Nhật ký prompt đầy đủ toàn dự án
├── flow/                      # Phần A: Sơ đồ flow, RULES, templates, checklist, risks, pilot
├── src/mlmath/                # Thư viện toán ML tự cài đặt dùng chung cho 6 chương
├── tests/                     # Unit tests cho từng module trong `mlmath`
├── chapters/                  # Hồ sơ 6 chương: spec.md, src/, tests/, prompts.md, analysis.md (+ selfstudy.md ở Ch4)
├── integration/               # Phần C1: Mini-pipeline ML tích hợp từ đầu đến cuối
├── notebooks/                 # Notebook thực nghiệm & vẽ đồ thị
├── docs/                      # Bảng đóng góp nhóm, dàn ý báo cáo phản tư (C2), ôn tập vấn đáp (C3)
└── prompts/                   # Lưu trữ prompt/hội thoại dài nếu cần tham chiếu thêm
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

> Nếu chưa cài `pytest`, có thể chạy kiểm tra smoke test cơ bản bằng: `python -m unittest discover -s tests -p "test_smoke.py"`

## 4. Quy ước làm việc cốt lõi
1. **Không code trước khi có `spec.md` và Oracle** (xem [flow/README.md](flow/README.md)).
2. **Mỗi hàm nhỏ = 1 vòng Vibe Coding = 1 commit rõ ràng** (không sinh cả project một lần).
3. **Mọi prompt đều ghi vào [PROMPT_LOG.md](PROMPT_LOG.md)**, đặc biệt giữ lại các lần AI làm sai để phân tích.
4. **Chỉ dùng NumPy/thuật toán tự cài trong `src/mlmath/`**; `scipy`, `sympy`, `scikit-learn`, `PyTorch`/`JAX` chỉ dùng trong `tests/` làm oracle đối chiếu (trừ LP/QP bằng `CVXOPT`/`scipy.optimize.linprog` ở Chương 5 theo quy định).

## 5. Tiến độ các phần nộp (7. Thang điểm tổng)
- **Phần A (20%) — Thiết lập Flow Vibe Coding:** [flow/README.md](flow/README.md) · [flow/flow.mmd](flow/flow.mmd) · [flow/RULES.md](flow/RULES.md) · [flow/prompt_templates.md](flow/prompt_templates.md) · [flow/checklist.md](flow/checklist.md) · [flow/risks.md](flow/risks.md) · [flow/pilot_ch0.md](flow/pilot_ch0.md)
- **Phần B (60%) — 6 Chương Toán cho ML:** [chapters/](chapters) + lõi dùng chung [src/mlmath/](src/mlmath)
- **Phần C (20%) — Tích hợp, Phản tư & Vấn đáp:** [integration/](integration) · [docs/reflection_outline.md](docs/reflection_outline.md) → `reflection.pdf` · [docs/team_contributions.md](docs/team_contributions.md)
