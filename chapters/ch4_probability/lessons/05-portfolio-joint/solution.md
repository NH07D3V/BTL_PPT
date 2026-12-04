## 1. Phương pháp

Cộng theo hàng và cột để lấy phân phối biên. Tính $Cov(X,Y) = E[XY] − E[X]E[Y]$. Lập hàm bậc hai $Var(R) = s²Var(X) + (1 − s)²Var(Y) + 2s(1 − s)Cov(X,Y)$ rồi tìm cực tiểu trên [0; 1]. Kỳ vọng của R là hàm bậc nhất theo s.

[Bộ dữ liệu và hàm bài tập](source:exercise) · [Phân tích phân phối đồng thời](source:algorithm-1)

## 2. Kết quả đối chiếu

Kỳ vọng của X và Y là 8% và 6%, phương sai là 88,5 và 4. Hiệp phương sai bằng −1, tương quan khoảng −0,05315. Phương sai nhỏ nhất tại $s = 5/94,5 ≈ 5,29%$. Kỳ vọng lớn nhất tại $s = 1$.

[Xem kiểm thử](source:test)
