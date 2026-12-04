## 1. Tìm trị riêng
Khối 2 × 2 có vector riêng theo hai hướng (1; 1) và (1; −1), với trị riêng lần lượt là 1 và 5. Hướng trục thứ ba có trị riêng 5.

$$
D = diag(5, 5, 1)
$$

[Xem mã: Thuật toán](source:algorithm)

## 2. Chuẩn hóa các vector riêng
Ghép các vector riêng đã chuẩn hóa thành P và các trị riêng tương ứng thành đường chéo D. Khi đó B = P D Pᵀ.

$$
B = P D Pᵀ,   PᵀP = I
$$

[Xem mã: Thuật toán](source:algorithm)

## 3. Tính lũy thừa
Nâng mỗi phần tử trên đường chéo của D lên lũy thừa 4 rồi tính B⁴ = P D⁴ Pᵀ. Thứ tự hoặc dấu của các cột P có thể thay đổi, miễn cột và trị riêng vẫn đi cùng nhau.

$$
B⁴ = [  313   −312     0 ]
     [ −312    313     0 ]
     [    0      0   625 ]
$$

[Xem mã: Lũy thừa qua chéo hóa](source:power)
