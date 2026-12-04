## 1. Tính Jacobian từng hàm
Jf chuyển thứ tự ba tọa độ. Hai hàng của Jg lần lượt là (1; 0; 1) và (0; 1; −1).

[Xem mã: Sai phân Jacobian](source:jacobian)

## 2. Áp dụng quy tắc chuỗi
Nhân Jg tại f(x) với Jf tại x, theo thứ tự Jg Jf.

$$
J(g ∘ f)(x) = Jg(f(x)) · Jf(x)
$$

[Xem mã: Thuật toán](source:algorithm)

## 3. Kiểm tra bằng biểu thức hợp
g(f(x,y,z)) = (x+y,z−x). Jacobian có các hàng (1; 1; 0) và (−1; 0; 1). So kết quả này với cả hai phép tính số.

$$
J(g ∘ f) = [  1   1   0 ]
           [ −1   0   1 ]
$$

[Xem mã: Kiểm thử](source:test)
