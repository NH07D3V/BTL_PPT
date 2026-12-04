## 1. Tính phần dư
Ba mẫu để lại lần lượt 10, 25 và 10 cm. Với x₁, x₂, x₃ là số thanh theo từng mẫu, mục tiêu là tối thiểu hóa 10x₁ + 25x₂ + 10x₃.

[Xem mã: Bài tập](source:exercise)

## 2. Lập ràng buộc
Số đoạn 45 cm là 2x₁ + x₂, số đoạn 30 cm là x₂ + 3x₃. Thêm hai biến dư không âm để chuyển các ngưỡng ít nhất thành đẳng thức.

$$
2x₁ + x₂ ≥ 30
x₂ + 3x₃ ≥ 40
$$

[Xem mã: Thuật toán](source:algorithm)

## 3. Kiểm tra cận dưới
Phân bổ cận phần dư 5 cm cho mỗi đoạn 45 cm và 10/3 cm cho mỗi đoạn 30 cm. Cận này hợp lệ với cả ba mẫu. Phương án (15; 0; 40/3) đạt cận 850/3 cm. Đây là nghiệm của mô hình liên tục.

$$
Phần dư = 10 · 15 + 10 · (40/3) = 850/3 cm
$$

[Xem mã: Kiểm thử](source:test)
