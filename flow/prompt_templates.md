# Phần A3: Mẫu Prompt chuẩn cho 5 tình huống

> Mọi lần dùng prompt đều ghi lại vào [PROMPT_LOG.md](../PROMPT_LOG.md). Mẫu 1 bám sát Phụ lục 9.2 của đề bài.

---

## Mẫu 1: Sinh hàm mới (theo đặc tả `spec.md`)

```text
Vai trò: trợ giảng lập trình toán cho ML. Hãy tuân thủ nghiêm ngặt quy tắc trong @flow/RULES.md.
Bối cảnh: tôi đang cài đặt [tên phương pháp / hàm `ten_ham`] từ đầu trong `mlmath.ch[X]` bằng Python 3.10+ và NumPy, KHÔNG dùng [liệt kê hàm thư viện bị cấm]. Có thể tái sử dụng các hàm đã cài trong `mlmath`: [liệt kê hoặc ghi "Không"].

Bài toán:
- Công thức toán & ký hiệu: [ghi rõ công thức]
- Đầu vào & kích thước ma trận/vector: [type, shape, ràng buộc]
- Đầu ra: [type, shape]
- Trường hợp biên cần xử lý: [1x1, pivot=0, suy biến, rỗng, ...]

Yêu cầu:
- Type hint đầy đủ, docstring nêu rõ công thức toán, xử lý [trường hợp biên], nêu độ phức tạp thời gian.
- Không sửa mảng đầu vào in-place.
- Định dạng đầu ra mong muốn: trình bày theo 3 phần bên dưới, chỉ viết đúng 1 hàm này.

Trước khi viết mã: nêu các bước thuật toán và các giả định (kèm rủi ro sai số số học nếu có).
Sau khi viết mã: đề xuất 5 test case độc lập, trong đó có ít nhất 2 trường hợp biên.
```

---

## Mẫu 2: Giải thích mã từng dòng & Đối chiếu công thức (Bước 5 – Gate 2)

```text
Bối cảnh: Tôi cần tự kiểm tra và hiểu hoàn toàn hàm `[ten_ham]` (Chương [X]) dựa trên công thức:
[Dán công thức toán học]

Mã cần giải thích:
```python
[Dán code]
```

Yêu cầu:
1. Giải thích từng khối/dòng lệnh gắn với ký hiệu toán học trong công thức.
2. Chỉ rõ lý do của từng điều kiện kiểm tra biên / chọn pivot / hệ số chia (ví dụ vì sao chọn `2*delta`, vì sao chia `n` hay `n-1`).
3. Nêu 2–3 giả định ngầm mà nếu vi phạm, hàm sẽ trả kết quả sai ngầm (silent bug).
4. Đặt 2 câu hỏi vấn đáp ngắn để tôi tự trả lời kiểm chứng hiểu bài.
```

---

## Mẫu 3: Gỡ lỗi có kiểm soát (Bước 7 – Debug Loop)

```text
Bối cảnh: Hàm `[ten_ham]` (Chương [X]) bị lỗi hoặc sai số vượt ngưỡng so với Oracle.

Mã hiện tại:
```python
[Dán code]
```

Đầu vào tối thiểu tái hiện lỗi:
```python
[Input nhỏ nhất làm lỗi xảy ra]
```

Kết quả thực tế vs Kỳ vọng đúng (Oracle):
- Thực tế: [Thông báo lỗi hoặc giá trị trả về sai]
- Kỳ vọng đúng (tính tay / NumPy / SciPy / SymPy): [Giá trị đúng]

Yêu cầu:
1. Truy vết từng bước trên đầu vào tối thiểu để tìm NGUYÊN NHÂN GỐC (sai công thức, nhầm chiều, sai dấu, thiếu pivoting, hay mất ổn định số học).
2. Giải thích vì sao nguyên nhân đó tạo ra kết quả sai ở trên.
3. Đề xuất bản sửa tối giản kèm 1 regression test mới để khóa lỗi này vĩnh viễn.
```

---

## Mẫu 4: Tái cấu trúc / Tối ưu & Kiểm tra ổn định số học (Bước 8)

```text
Bối cảnh: Hàm `[ten_ham]` đã qua các Oracle test, cần rà soát lại độ sạch và ổn định số học trước khi commit.

Mã hiện tại:
```python
[Dán code]
```

Yêu cầu:
1. Kiểm tra: (a) Có sửa input in-place không? (b) Có lặp logic với `mlmath.utils` không? (c) Có nguy cơ overflow/underflow/triệt tiêu số học khi `n` lớn hoặc ma trận gần suy biến không? (d) Độ phức tạp và đọc hiểu có tối ưu chưa mà vẫn không phạm luật cấm thư viện ở `flow/RULES.md`?
2. Trả về phiên bản đã làm sạch kèm tóm tắt những thay đổi chính.
```

---

## Mẫu 5: Tạo bộ Test & Oracle độc lập (Bước 2 & Bước 6)

```text
Bối cảnh: Hãy viết unit test (`pytest`) cho hàm `[ten_ham]` dựa trên `spec.md` bên dưới.
Ràng buộc: Không đọc hay dựa vào thân hàm cài đặt để suy ra kết quả; mọi đáp án kỳ vọng phải lấy từ tính tay, tính chất toán học bất biến, hoặc oracle độc lập (`numpy.linalg`, `scipy`, `sympy`, `sklearn`).

Đặc tả:
[Dán mục spec của hàm]

Yêu cầu phủ đủ 4 loại test:
1. Ví dụ tính tay cụ thể.
2. Đối chiếu ngẫu nhiên (dùng `np.random.default_rng(seed)`) với oracle thư viện chuẩn.
3. Kiểm thử tính chất toán học (vd: $A A^{-1} \approx I$, $Q^T Q \approx I$, $\det(AB)=\det(A)\det(B)$).
4. Trường hợp biên & ngoại lệ (`1x1`, suy biến `ValueError`, pivot = 0, sai shape).
```
