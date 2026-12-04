## 1. Phương pháp

MLE bằng $m/n$. Hậu nghiệm là Beta(α + m; β + n − m). Với tham số hậu nghiệm lớn hơn 1 như trong các ca này, mốt MAP bằng $(m + α − 1)/(n + α + β − 2)$.

[Bộ dữ liệu và hàm bài tập](source:exercise) · [Ước lượng MAP Beta–Bernoulli](source:algorithm-1) · [Ước lượng MLE nhị thức](source:algorithm-2)

## 2. Kết quả đối chiếu

Ở n = 10, MLE là 0,8, còn MAP của Beta(5; 5) và Beta(2; 8) lần lượt là 2/3 và 0,5. Beta(1; 1) cho MAP bằng MLE tại mọi cỡ mẫu. Khi n lớn, đóng góp cố định của tiên nghiệm giảm tương đối và các ước lượng tiến gần 0,75.

[Xem kiểm thử](source:test)
