## 1. Lấy đạo hàm riêng lần một
Gradient có hai thành phần 2x₁ − 2x₂ và −2x₁ + 4x₂. Thay (1; 2) cho kết quả (−2; 6).

$$
∇f(1; 2) = (−2; 6)
$$

[Xem mã: Thuật toán](source:algorithm)

## 2. Lấy đạo hàm riêng lần hai
Hessian có các hàng (2; −2) và (−2; 4). Hàm là toàn phương nên Hessian không đổi theo x.

$$
∇²f = [  2   −2 ]
      [ −2    4 ]
$$

[Xem mã: Sai phân Hessian](source:hessian)

## 3. Đối chiếu số
Dùng các giá trị f ở hai phía của điểm lấy đạo hàm. Kết quả số có thể lệch nhẹ vì làm tròn dấu phẩy động.

[Xem mã: Kiểm thử](source:test)
