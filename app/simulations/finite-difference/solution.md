## 1. Khai triển tại x = 1

Thế $(1 ± δ)³ = 1 ± 3δ + 3δ² ± δ³$ vào hai thương sai phân. Công thức tiến cho $3 + 3δ + δ²$ và công thức trung tâm cho $3 + δ²$. Trừ đi đạo hàm đúng bằng 3 để có sai số cắt cụt.

$$
Sai phân tiến:        3δ + δ² = O(δ)
Sai phân trung tâm:   δ² = O(δ²)
$$

[Mã sai phân tiến](source:forward) · [Mã sai phân trung tâm](source:centered)

## 2. Đối chiếu lý thuyết và phép đo

Tại $δ = 0,1$, sai số lý thuyết lần lượt là 0,31 và 0,01. Tại $δ = 0,01$, chúng còn 0,0301 và 0,0001. Số đọc đo được dùng cùng giá trị với điểm đánh dấu trên đồ thị.

## 3. Giải thích vùng bước rất nhỏ

Khi δ nhỏ, các giá trị hàm ở hai đầu gần nhau. Phép trừ mất chữ số có nghĩa và phép chia cho δ làm sai số làm tròn có thể lớn lên. Các bậc $O(δ)$ và $O(δ²)$ mô tả sai số cắt cụt khi tính chính xác.
