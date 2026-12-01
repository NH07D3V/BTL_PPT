# Phần A4: Checklist "Definition of Done" (DoD)

## 1. Checklist cho MỖI hàm trong `src/mlmath/`

Trước khi đánh dấu hoàn thành một hàm và gộp vào nhánh chính:

- [ ] **Spec (Bước 1):** Đã mô tả hàm trong `chapters/chX_.../spec.md` (input, output, shape, công thức, biên).
- [ ] **Oracle (Bước 2):** Đã xác định trước cách kiểm chứng độc lập (tính tay / thư viện chuẩn / bất biến toán học).
- [ ] **Không lách luật (`RULES.md`):** Đã kiểm tra thủ công thân hàm không dùng hàm thư viện bị cấm.
- [ ] **Chất lượng mã:** Có type hints đầy đủ, docstring ghi rõ công thức toán, không biến đổi input đầu vào (`copy=True`).
- [ ] **Hiểu mã (Gate 2):** Thành viên viết/sinh hàm đã đọc từng dòng và **tự giải thích được bằng lời mình** (sẵn sàng cho vấn đáp).
- [ ] **Kiểm chứng (Gate 3):**
  - [ ] Có unit test trong `tests/test_chX.py`.
  - [ ] Đã test với dữ liệu giải tay và dữ liệu ngẫu nhiên đối chiếu với Oracle (`numpy.linalg` / `scipy` / `sympy` / `sklearn`).
  - [ ] Đã test trường hợp biên (ma trận $1 \times 1$, `n = 0` hoặc suy biến, `pivot = 0`, giá trị cực lớn/nhỏ).
  - [ ] `pytest` pass 100% không bỏ qua (`skip`) test của hàm đó.
- [ ] **Tài liệu & Log:** Đã ghi prompt (cả lỗi nếu có) vào `PROMPT_LOG.md` và tạo commit rõ ràng.

---

## 2. Checklist hoàn thành MỖI CHƯƠNG (Phần B)

- [ ] Toàn bộ hàm cài đặt bắt buộc của chương đã cài trong `src/mlmath/chX.py` và pass test.
- [ ] Đã giải các bài đề mẫu từ bài giảng trong `chapters/chX_.../src/` làm điểm xuất phát.
- [ ] Đã tự đặt và giải **tối thiểu 2 bài** (1 bài cơ bản + 1 bài ứng dụng ML) có dữ liệu đầu vào cụ thể và đáp án đối chiếu.
- [ ] `chapters/chX_.../spec.md` đầy đủ cho cả phần bắt buộc và bài tự đặt.
- [ ] `chapters/chX_.../prompts.md` đã trích ít nhất **2 prompt tiêu biểu**, trong đó có **ít nhất 1 prompt AI trả lời sai / chưa tốt** và cách sửa.
- [ ] `chapters/chX_.../analysis.md` dài khoảng 1 trang, phân tích kết quả/sai số và trả lời đầy đủ **các câu hỏi phản biện** của chương.
- [ ] *(Riêng Chương 4)* Đã có `chapters/ch4_probability/selfstudy.md` (1–2 trang tự viết bằng lời mình + 3–5 câu hỏi tự đặt kèm đáp án).
- [ ] Đã cập nhật bảng thống kê ở đầu `PROMPT_LOG.md`.
