## 1. Cân bằng tổng cung và cầu
Ca cân bằng dùng trực tiếp dữ liệu. Ca dư cung thêm điểm thu giả nhận 400 cuốn. Ca thiếu cung thêm điểm phát giả cho 200 cuốn. Cước gắn với điểm giả bằng 0.

[Xem mã: Thuật toán](source:algorithm)

## 2. Lập mô hình LP
Mỗi ô của ma trận là lượng sách đi từ một điểm phát đến một điểm thu. Tổng theo hàng bằng cung, tổng theo cột bằng cầu và mọi lượng giao đều không âm.

$$
Tổng theo hàng i = cung tại i
Tổng theo cột j = cầu tại j
$$

[Xem mã: Thuật toán](source:algorithm)

## 3. Đọc kết quả
Ở ca dư cung, C giao 800 cuốn đến A, D giao 600 cuốn đến B và mỗi kho còn 200 cuốn được ghi vào cột thu giả. Chi phí thực là 64 triệu đồng. Ở ca thiếu cung, hàng từ điểm phát giả biểu diễn nhu cầu chưa được đáp ứng bằng hàng thật.

Ca cân bằng dùng hai tuyến C→A và D→B, chi phí 64.000 nghìn đồng. Khi thiếu cung, C giao 800 cho A và D giao 400 cho B. Điểm phát giả bù 200 cuốn cho B, chi phí thực là 56.000 nghìn đồng.

[Xem mã: Kiểm thử](source:test)
