## 1. Tìm nghiệm LP
Các đỉnh khả thi là (0; 0), (8; 0), (4; 8) và (0; 12). Thế vào mục tiêu được 0, 320, 400 và 360, nên nghiệm tốt nhất là (4; 8).

$$
40 · 4 + 30 · 8 = 400
$$

[Xem mã: Giải bài toán LP](source:linear-solve)

## 2. Kiểm tra tính lồi
Hessian của hàm thứ nhất có đường chéo dương và các phần tử ngoài đường chéo bằng 0. Hàm thứ hai có định thức Hessian bằng −9, nên Hessian không xác định dương hay bán xác định dương.

$$
∇²f₂ = [ 6x₁    −3 ]
       [ −3      0 ]
$$

[Xem mã: Kiểm tra Hessian](source:convexity)
