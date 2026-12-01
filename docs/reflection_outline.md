# Dàn ý Báo cáo Phản tư Vibe Coding (Phần C2 → `reflection.pdf`, 3–4 trang)

> Khi hoàn thành Chương 1–6 và C1, nhóm dựa vào số liệu thật trong [PROMPT_LOG.md](../PROMPT_LOG.md) để viết báo cáo này và xuất ra `reflection.pdf` ở thư mục gốc.

## 1. Thống kê định lượng quá trình Vibe Coding
*(Lấy số liệu từ bảng tổng hợp đầu file `PROMPT_LOG.md`)*
- Tổng số prompt đã dùng trong toàn dự án: `...`
- Tỷ lệ mã AI sinh đúng ngay lần đầu (pass Gate 2 & Gate 3 không cần sửa): `... %`
- Phân loại các lỗi phát hiện được:
  - Lỗi toán học (sai công thức, sai dấu, nhầm điều kiện): `...`
  - Lỗi số học / kích thước (pivot = 0, tràn số, nhầm shape/broadcasting): `...`
  - Lỗi API / lách luật (`RULES.md`): `...`
- Bước nào của flow phát hiện nhiều lỗi nhất? (Bước 5 Đọc hiểu vs Bước 6 Oracle test)

## 2. Top 5 lỗi đáng nhớ nhất của AI
Với mỗi lỗi, trình bày theo cấu trúc 4 ý:
1. **Mô tả lỗi & Chương gặp phải**
2. **Nguyên nhân gốc**
3. **Cách nhóm phát hiện** (Oracle nào / Test nào / Bước nào trong flow)
4. **Cách sửa & Regression test đã thêm**

## 3. Đánh giá Prompt & Cải tiến Flow
- **Những mẫu prompt hiệu quả nhất và vì sao?** (ví dụ: ép AI nêu công thức + giả định trước khi viết mã; đưa đầu vào tối thiểu khi debug).
- **Những điểm trong Flow Phần A đã được điều chỉnh sau thực hành** và lý do.

## 4. Ranh giới: Việc gì nên tự làm, việc gì nên giao cho AI khi học Toán cho ML?
- **Con người PHẢI tự làm:** hiểu bản chất toán, thiết kế `spec.md`, chọn Oracle độc lập, kiểm tra điều kiện biên, giải thích & tự viết bản tóm lược lý thuyết (như Ch4 `selfstudy.md`).
- **AI hỗ trợ hiệu quả:** viết boilerplate, chuyển công thức đã kiểm chứng thành code sạch có type hints/docstrings, gợi ý edge case, sinh kịch bản vẽ đồ thị trực quan.

---

## Chuẩn bị Vấn đáp Cá nhân (Phần C3)
Mỗi thành viên phải trả lời được 4 câu cho mọi hàm mình đứng tên:
1. Công thức toán phía sau hàm này là gì?
2. Dòng code X (ví dụ vòng lặp đổi hàng / sai phân trung tâm / cập nhật momentum) làm gì và tại sao viết như vậy?
3. Nếu đầu vào suy biến / đổi kích thước / đổi tham số (ví dụ thêm chính quy hóa L2), cần sửa ở dòng nào?
4. Hàm này được kiểm chứng đúng bằng Oracle nào?
