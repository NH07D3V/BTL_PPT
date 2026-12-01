# Phần A3: Bộ mẫu Prompt (Prompt Templates)

> Nhóm sử dụng 5 mẫu dưới đây cho toàn bộ quá trình Vibe Coding. Mọi prompt thực tế và kết quả đều lưu vào [PROMPT_LOG.md](../PROMPT_LOG.md).

---

## Mẫu 1: Sinh hàm mới (theo đặc tả `spec.md`)

```text
[Vai trò]
Bạn là trợ giảng lập trình Toán cho Machine Learning. Hãy tuân thủ nghiêm ngặt bộ quy tắc trong @flow/RULES.md.

[Bối cảnh]
Tôi đang cài đặt module `mlmath.ch[X]` từ đầu bằng Python 3.10+ và NumPy.
KHÔNG ĐƯỢC DÙNG các hàm thư viện bị cấm: [liệt kê cụ thể, ví dụ: np.linalg.inv, np.linalg.solve, @].
Có thể tái sử dụng các hàm đã cài trong `mlmath`: [liệt kê nếu có].

[Đặc tả bài toán - trích từ spec.md]
- Tên hàm & chữ ký: `def ten_ham(...) -> ...:`
- Công thức toán & ký hiệu: [...]
- Đầu vào (type, shape, ràng buộc): [...]
- Đầu ra (type, shape): [...]
- Trường hợp biên cần xử lý: [...]

[Yêu cầu quy trình trả lời]
1. TRƯỚC KHI VIẾT MÃ: Nêu công thức toán, các bước thuật toán, độ phức tạp, và các giả định/nguy cơ lỗi số học (ví dụ pivot ≈ 0, overflow).
2. VIẾT MÃ: Có đầy đủ type hints, docstring nêu công thức, không sửa input in-place.
3. SAU KHI VIẾT MÃ: Đề xuất ít nhất 5 test case (gồm tính tay, đối chiếu oracle thư viện chuẩn, tính chất toán, và 2 trường hợp biên).
```

---

## Mẫu 2: Giải thích mã từng dòng & Đối chiếu công thức (Bước 5)

```text
[Bối cảnh]
Dưới đây là đoạn mã Python cho hàm `[ten_ham]` thuộc Chương [X] dựa trên công thức:
[Dán công thức toán học].

[Mã cần giải thích]
```python
[Dán code]
```

[Yêu cầu]
1. Giải thích từng dòng hoặc từng khối lệnh theo ngôn ngữ toán học (biến này tương ứng với ký hiệu nào trong công thức?).
2. Chỉ rõ: tại sao viết điều kiện/chỉ số đó (ví dụ: tại sao đổi hàng khi pivot nhỏ, tại sao chia `2*delta`, tại sao trừ `max` trước khi `exp`)?
3. Liệt kê 2–3 giả định ngầm của đoạn mã mà nếu vi phạm thì code sẽ sai ngầm (silent bug).
4. Đặt cho tôi 2 câu hỏi kiểm tra hiểu bài (kiểu vấn đáp) để tôi tự trả lời kiểm chứng.
```

---

## Mẫu 3: Gỡ lỗi có kiểm soát (Bước 7 – Debug Loop)

```text
[Bối cảnh]
Hàm `[ten_ham]` ở Chương [X] đang chạy sai so với Oracle kiểm chứng.

[Mã hiện tại]
```python
[Dán code]
```

[Đầu vào tối thiểu tái hiện lỗi]
```python
[Dán input nhỏ nhất làm lỗi lộ ra]
```

[Thông báo lỗi / Kết quả sai thực tế vs Kỳ vọng từ Oracle]
- Thực tế hàm trả về / lỗi: [...]
- Kỳ vọng đúng (từ tính tay / NumPy / SciPy): [...]

[Yêu cầu]
1. Không sửa mò ngay. Hãy truy vết từng bước với đầu vào tối thiểu ở trên để tìm NGUYÊN NHÂN GỐC (lỗi công thức, lỗi chỉ số, lỗi broadcasting, hay lỗi ổn định số học).
2. Giải thích rõ vì sao nguyên nhân đó gây ra kết quả sai ở trên.
3. Đề xuất bản sửa tối giản kèm giải thích phần thay đổi, và đề xuất 1 regression test mới để lỗi này không lặp lại.
```

---

## Mẫu 4: Tái cấu trúc / Tối ưu & Kiểm tra ổn định số học (Bước 8)

```text
[Bối cảnh]
Hàm `[ten_ham]` đã chạy đúng các test cơ bản, nhưng cần làm sạch hoặc kiểm tra lại độ ổn định số học / hiệu năng trước khi commit cuối.

[Mã hiện tại]
```python
[Dán code]
```

[Yêu cầu]
1. Kiểm tra các vấn đề sau (chỉ giữ nguyên hành vi đúng hiện tại, không thay đổi signature nếu không cần):
   - Có sửa nhầm input in-place không?
   - Có chỗ nào lặp logic cần tách helper dùng chung (`mlmath.utils`) không?
   - Có nguy cơ mất ổn định số học khi ma trận gần suy biến, số rất lớn/nhỏ, hoặc `n` lớn không?
   - Vector hóa vòng lặp nội (nếu được phép theo `RULES.md`) hoặc giữ rõ ràng nhưng tránh thừa bộ nhớ.
2. Đưa ra phiên bản đã làm sạch kèm tóm tắt những điểm đã cải thiện và chạy lại toàn bộ oracle test cũ.
```

---

## Mẫu 5: Thiết kế bộ Test & Oracle độc lập (Bước 2 & Bước 6)

```text
[Bối cảnh]
Tôi cần viết file unit test (`pytest`) để kiểm chứng hàm `[ten_ham]` của Chương [X].
Lưu ý: Bạn KHÔNG ĐƯỢC dựa vào code cài đặt của tôi để đoán kết quả; mọi đáp án kỳ vọng phải đến từ công thức giải tay, tính chất toán học, hoặc thư viện chuẩn (`numpy.linalg`, `scipy`, `sympy`, `sklearn`).

[Đặc tả hàm]
[Dán spec.md của hàm]

[Yêu cầu]
Viết các hàm test pytest phủ đủ 4 nhóm:
1. Ví dụ tính tay cụ thể (tính bằng tay/SymPy).
2. So sánh ngẫu nhiên có seed cố định (`np.random.default_rng(42)`) với oracle thư viện chuẩn.
3. Kiểm thử tính chất toán học bất biến (property-based tests).
4. Trường hợp biên & ngoại lệ (`1x1`, toàn 0, suy biến, điều kiện xấu, sai kích thước).
```
