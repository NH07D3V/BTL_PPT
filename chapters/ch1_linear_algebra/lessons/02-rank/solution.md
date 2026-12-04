## 1. Khử hàng phụ thuộc
Hàng thứ hai bằng hai lần hàng thứ nhất. Trừ hai lần hàng 1 khỏi hàng 2 để thu hàng 0.

$$
R₂ ← R₂ − 2R₁
$$

[Xem mã: Thuật toán](source:algorithm)

## 2. Tìm trụ thứ hai
Cộng hàng 1 vào hàng 3, được (0; 0; 1; 4; 3). Hàng này có trụ ở cột thứ ba, khác với trụ ở cột thứ nhất của hàng 1.

$$
R₃ ← R₃ + R₁
$$

[Xem mã: Thuật toán](source:algorithm)

## 3. Kết luận
Có hai hàng độc lập tuyến tính nên hạng của ma trận bằng 2.

[Xem mã: Kiểm thử](source:test)
