# Hướng dẫn Cài đặt & Khởi chạy (SETUP.md)

Tài liệu này hướng dẫn cài đặt môi trường, chạy nhanh ứng dụng web **Thư viện bài toán · Mô phỏng · Kho tàng thuật toán (`mlmath`)** bằng một cú nhấp chuột trên Windows hoặc qua dòng lệnh trên mọi hệ điều hành.

---

## 1. Xem trực tuyến trên GitHub Pages (Không cần cài đặt)

Ứng dụng web đầy đủ (40 bài toán, 12 mô phỏng tương tác sửa số trực tiếp trên đủ 6 chương, Kho tàng 32 thuật toán + xem mã nguồn, nền ThreeUI `Interface Lines`) được xuất bản tự động lên nhánh `gh-pages` qua workflow [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml):

- **Địa chỉ web:** https://nh07d3v.github.io/BTL_PPT/
- **Cách kích hoạt 1 lần trên GitHub** (nếu repo chưa bật Pages): vào **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `gh-pages` / `(root)` → Save**.
- Muốn tự build bản tĩnh cục bộ vào thư mục `_site/`:
  ```powershell
  $env:OPENBLAS_NUM_THREADS = "1"
  $env:PYTHONPATH = "src;."
  .\.venv\Scripts\python.exe -m app.build_static --out _site
  ```

---

## 2. Yêu cầu hệ thống (khi chạy máy chủ Python cục bộ)

- **Python:** phiên bản **3.10 trở lên** (khuyến nghị Python 3.11 hoặc 3.12).
  - Tải tại: https://www.python.org/downloads/
  - Khi cài trên Windows, nhớ tích chọn **"Add python.exe to PATH"**.
- **Trình duyệt web hiện đại:** Chrome, Edge, Firefox hoặc Brave.
- **Kết nối Internet (lần cài đầu tiên):** để `pip` tải các gói trong `requirements.txt` (`numpy`, `scipy`, `matplotlib`, `sympy`, `scikit-learn`, `cvxopt`, `pytest`).

---

## 3. Chạy nhanh 1 cú nhấp chuột trên Windows (Khuyến nghị)

1. Mở thư mục gốc `BTL_PPT` trong File Explorer.
2. **Nhấp đúp vào file [`run_web.bat`](run_web.bat)**.

File `run_web.bat` tự động thực hiện toàn bộ quy trình:
- Kiểm tra và tạo môi trường ảo `.venv` nếu chưa có.
- Kiểm tra và tự động cài các thư viện còn thiếu (`requirements.txt` + gói `mlmath` ở chế độ editable).
- Thiết lập biến `OPENBLAS_NUM_THREADS=1` (tránh lỗi nạp DLL OpenBLAS với `cvxopt` trên Windows) và `PYTHONPATH=src`.
- Nếu máy chủ đã chạy sẵn trên cổng `8765`, tự động mở thẳng trình duyệt mà không báo trùng cổng.
- Tự mở trình duyệt tới **`http://127.0.0.1:8765`** sau ~2 giây.
- Muốn đổi cổng khác (ví dụ `8766`), mở CMD/PowerShell tại thư mục gốc và chạy:
  ```bat
  run_web.bat 8766
  ```
- Muốn dừng máy chủ, bấm **`Ctrl + C`** trong cửa sổ terminal đang mở (hoặc đóng cửa sổ).

---

## 4. Cài đặt & chạy thủ công bằng dòng lệnh

### Windows (PowerShell)

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài phụ thuộc và package mlmath
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-build-isolation

# 3. Khởi động máy chủ web
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONPATH = "src;."
python -m app.server --port 8765
```

Mở trình duyệt tại **`http://127.0.0.1:8765`**.

### macOS / Linux (Bash / Zsh)

```bash
# 1. Tạo và kích hoạt môi trường ảo
python3 -m venv .venv
source .venv/bin/activate

# 2. Cài phụ thuộc và package mlmath
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-build-isolation

# 3. Khởi động máy chủ web
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. python -m app.server --port 8765
```

---

## 5. Chạy bộ kiểm thử tự động (`pytest`)

Chạy toàn bộ kiểm thử từ thư mục gốc:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\pytest.exe -v
```

Hoặc chạy từng nhóm kiểm thử riêng:

```powershell
# Kiểm thử thư viện lõi Chương 1–6
.\.venv\Scripts\pytest.exe tests/ -v

# Kiểm thử các bài giải & thực nghiệm 6 chương
.\.venv\Scripts\pytest.exe chapters/ -v

# Kiểm thử mini-pipeline tích hợp C1
.\.venv\Scripts\pytest.exe integration/ -v

# Kiểm thử ứng dụng web, API và Kho tàng thuật toán
.\.venv\Scripts\pytest.exe tests/test_app.py -v
```

---

## 6. Các khu vực chính trên giao diện Web

Sau khi mở **`http://127.0.0.1:8765`**, thanh điều hướng trên cùng gồm 3 khu vực:

1. **Mục lục (`#chapter/...`)**: 40 bài toán trên 6 chương (đề mẫu bài giảng, bài tự đặt, thực nghiệm). Mỗi bài có tab **Đề bài**, **Lời giải** (chạy trực tiếp thuật toán với dữ liệu mẫu hoặc nhập số mới), **Mã nguồn** (trích đúng hàm Python theo AST) và nút **Trình chiếu**.
2. **Mô phỏng (`#simulations`)**: **12 màn thí nghiệm sửa số trực tiếp** phủ đều cả 6 chương (2 mô phỏng/chương), kèm bộ lọc theo chương và đồ thị SVG cập nhật tức thì:
   - Chương I: `Ma trận theo tham số m` (tự chuyển $A^{-1}$ / RREF), `Hệ tuyến tính 2×2 & giao điểm`.
   - Chương II: `Chuẩn ℓ_p & hình cầu đơn vị`, `Chéo hóa trực giao & Cholesky 2×2`.
   - Chương III: `Bước sai phân nhỏ đến đâu?`, `Xấp xỉ Taylor bậc 1 & bậc 2`.
   - Chương IV: `Cỡ mẫu ảnh hưởng thế nào?`, `Nghịch lý xét nghiệm y tế Bayes`.
   - Chương V: `Điểm gần nhất trên đảo` (kéo thả trực tiếp), `Quỹ đạo Gradient Descent & Newton`.
   - Chương VI: `95% có nghĩa là gì?` (Wald 10.000 lượt), `Hội tụ MAP Beta–Bernoulli về MLE`.
3. **Kho tàng (`#vault`)**: tra cứu tập trung **32 mục** gồm thuật toán, công thức toán học và định lý nền tảng từ Chương I–VI và Pipeline C1. Hỗ trợ:
   - Tìm kiếm tức thì không phân biệt dấu tiếng Việt (theo tên, công thức, từ khóa, tên hàm).
   - Lọc theo chương (`I`–`VI`, `C1`) và theo loại (`Thuật toán`, `Công thức`, `Định lý`).
   - Nhấn trực tiếp vào tên hàm Python (vd. `ch5.gradient_descent`) để mở mã nguồn ngay trong thẻ, kèm liên kết sang bài học/mô phỏng tương ứng.

---

## 7. Xử lý sự cố thường gặp

| Triệu chứng | Nguyên nhân | Cách khắc phục |
|---|---|---|
| PowerShell báo lỗi `running scripts is disabled` khi chạy `Activate.ps1` | Chính sách ExecutionPolicy của Windows | Chạy `run_web.bat` trực tiếp, hoặc gọi `.\.venv\Scripts\python.exe ...` mà không cần `Activate.ps1`. |
| `cvxopt` báo lỗi nạp DLL hoặc treo khi chạy `pytest` trên Windows | Xung đột đa luồng OpenBLAS | Đặt `$env:OPENBLAS_NUM_THREADS = "1"` trước khi chạy (đã tích hợp sẵn trong `run_web.bat`). |
| `ModuleNotFoundError: No module named 'cvxopt'` sau khi `git pull` | `.venv` cũ chưa cài gói mới thêm vào `requirements.txt` | Chạy lại `run_web.bat` (sẽ tự cài bổ sung) hoặc chạy `.\.venv\Scripts\pip.exe install -r requirements.txt`. |
| Giao diện vẫn hiện bản CSS/JS cũ | Trình duyệt giữ cache cũ | Nhấn **`Ctrl + F5`** (Hard Reload) tại trang web. |
| Cổng `8765` bị ứng dụng khác chiếm | Xung đột cổng cục bộ | Chạy `run_web.bat 8766` hoặc `python -m app.server --port 8766`. |
