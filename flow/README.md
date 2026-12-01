# Phần A1: Quy trình Vibe Coding có kiểm soát

## 1. Sơ đồ quy trình
Xem sơ đồ chi tiết tại [flow.mmd](flow.mmd) (có thể mở bằng Mermaid Preview trong VS Code hoặc xuất ra `flow.png` để chèn vào báo cáo PDF).

## 2. Vì sao thứ tự các bước được thiết kế như vậy?

1. **Bước 1 (Đặc tả `spec.md`) → Bước 2 (Oracle) đi trước Bước 3–4 (Prompt & Sinh mã):**
   - Trong lập trình toán cho ML, nếu prompt ngay khi chưa chốt shape ma trận, quy ước vector hàng/cột hay điều kiện suy biến, AI sẽ tự đoán ngầm (nhiều khi sai).
   - Xác lập **Oracle trước khi sinh mã** giúp tránh "confirmation bias" (chỉ viết test chạy theo kết quả AI đã in ra thay vì kết quả đúng về mặt toán học).
2. **Bước 5 (Đọc – Hiểu – Tự giải thích) đặt trước hoặc song hành chặt với Bước 6 (Kiểm chứng):**
   - Đọc mã trước khi tin kết quả giúp phát hiện sớm việc AI "lách luật" (dùng `np.linalg.inv`, `np.linalg.det` trái quy định) hoặc gài công thức gần đúng sai.
   - Đáp ứng nguyên tắc cốt lõi: *mã chạy được nhưng không giải thích được = 0 điểm phần liên quan*.
3. **Vòng lặp Bước 6 → Bước 7 (Gỡ lỗi) → quay lại Bước 3 (Prompt):**
   - Không sửa mù bằng cách bảo AI "sửa lại đi". Phải thu gọn đầu vào tối thiểu gây lỗi, chỉ rõ kết quả kỳ vọng từ Oracle và nguyên nhân gốc (sai công thức, sai dấu, chia cho 0, hay tràn số) rồi mới cập nhật prompt.
4. **Bước 8 (Tái cấu trúc & Commit nhỏ) → Bước 9 (Phản tư):**
   - Mỗi hàm sau khi qua Quality Gate 3 được dọn sạch, thêm docstring và commit riêng để lịch sử Git minh chứng quá trình làm việc tăng dần.

## 3. Các Cổng chất lượng (Quality Gates) bắt buộc không được bỏ qua

| Cổng | Vị trí | Tiêu chí vượt cổng | Hậu quả nếu bỏ qua |
|---|---|---|---|
| **Quality Gate 1** | Sau Bước 2 | Có đủ `spec.md` (input/output/shape/biên) và ít nhất 2 oracle độc lập (tính tay + thư viện/tính chất toán). | Prompt mơ hồ, AI sinh code đoán mò, test yếu hoặc test tự sinh sai theo code. |
| **Quality Gate 2** | Sau Bước 5 | Thành viên phụ trách tự giải thích lại thuật toán và từng bước biến đổi bằng lời mình, khớp công thức toán; xác nhận không dùng hàm cấm. | Vi phạm quy chế vấn đáp, bỏ lọt lỗi lách thư viện hoặc lỗi logic ẩn. |
| **Quality Gate 3** | Sau Bước 6 | `pytest` pass 100%, sai số so với Oracle đạt ngưỡng (vd `< 1e-8` cho đại số, `< 1e-6` cho sai phân trung tâm), đã thử case suy biến/biên. | Sai số tích lũy phá hỏng các chương sau dùng lại hàm này (Ch1 → Ch2/Ch6, Ch3 → Ch5). |

> **[Nhóm tùy chỉnh thêm]:** Nếu nhóm cải tiến thêm bước nào (ví dụ: bước *Peer Review* chéo giữa 2 thành viên trước Gate 3), hãy cập nhật sơ đồ `flow.mmd` và bổ sung lý do biện luận ngay tại mục này.
