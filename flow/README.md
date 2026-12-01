# Phần A1: Quy trình Vibe Coding có kiểm soát

## 1. Sơ đồ Flow
Xem sơ đồ trực quan tại [flow.mmd](flow.mmd) (nhóm có thể mở Mermaid Preview để xuất thêm ảnh `flow.png` chèn vào báo cáo PDF).

> **Vòng lặp rút gọn:** `Đặc tả → Oracle → Prompt → Sinh mã → Hiểu mã → Kiểm chứng → (lỗi ⇒ Gỡ lỗi ⇒ quay lại Prompt) → Hoàn thiện → Phản tư`.

## 2. Bảng 9 bước chuẩn & Sản phẩm đầu ra

| Bước | Tên bước | Nội dung thực hiện | Sản phẩm |
|---:|---|---|---|
| **1** | Đặc tả bài toán | Chốt đầu vào, đầu ra, ký hiệu toán, shape, ràng buộc, điều kiện biên. | `chapters/*/spec.md` |
| **2** | Xác lập Oracle trước | Chốt cách biết kết quả đúng (tính tay, công thức đóng, bất biến toán, thư viện chuẩn). | Danh sách test case & oracle |
| **3** | Thiết kế Prompt | Nêu vai trò, ngữ cảnh, ràng buộc (`RULES.md`), yêu cầu giải thích trước khi code. | Prompt trong `PROMPT_LOG.md` |
| **4** | Sinh mã theo bước nhỏ | Chỉ sinh từng hàm nhỏ, không sinh cả dự án một lần. | Commit nhỏ |
| **5** | Đọc – Hiểu – Giải thích | Đọc từng dòng, kiểm tra không lách thư viện, tự giải thích lại theo công thức toán. | Ghi chú giải thích (Gate 2) |
| **6** | Kiểm chứng | Chạy `pytest`, đối chiếu Oracle, property-based test, case biên & sai số số học. | Kết quả test pass |
| **7** | Gỡ lỗi và lặp | Thu gọn input tối thiểu tái hiện lỗi + kỳ vọng đúng → tìm nguyên nhân gốc → sửa prompt. | Nhật ký lỗi trong log |
| **8** | Tái cấu trúc & Tài liệu | Làm sạch code, hoàn thiện docstring, `README.md`, ví dụ chạy & commit chuẩn. | Mã sạch + Docs |
| **9** | Phản tư | Tổng kết AI sai ở đâu, prompt nào hiệu quả, bài học rút ra. | `prompts.md`, `analysis.md`, `reflection.pdf` |

## 3. Lý do thứ tự các bước & Các Cổng chất lượng (Quality Gates)

1. **Bước 1 & 2 đi trước Bước 3–4:** Nếu chưa khóa quy ước vector hàng/cột, kiểu trả về và đáp án Oracle mà đã prompt, AI sẽ tự suy diễn ngầm và sinh test "khớp ngược theo code sai".
2. **Bước 5 đi trước khi công nhận kết quả ở Bước 6:** Phát hiện sớm lỗi AI lén dùng `np.linalg.inv`/`@` hoặc sai quy ước toán học, đồng thời bảo đảm mọi thành viên đều giải thích được mã khi vấn đáp.
3. **Vòng lặp Bước 6 → 7 → 3:** Bắt buộc tìm đầu vào tối thiểu và nguyên nhân gốc trước khi sửa prompt, tránh sửa mò làm phát sinh lỗi mới.

| Quality Gate | Vị trí | Tiêu chí vượt cổng bắt buộc |
|---|---|---|
| **Gate 1 (Đặc tả & Oracle)** | Sau Bước 2 | `spec.md` đủ shape, biên; có $\ge 2$ oracle độc lập chốt trước khi gọi AI sinh mã. |
| **Gate 2 (Hiểu mã & Tuân luật)** | Sau Bước 5 | Không vi phạm `RULES.md`; thành viên phụ trách tự giải thích lại được logic từng dòng. |
| **Gate 3 (Kiểm chứng độc lập)** | Sau Bước 6 | `pytest` pass 100%, sai số đạt ngưỡng đề ra, đã test case biên & ma trận suy biến/gần suy biến. |
