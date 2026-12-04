## 1. Chuẩn hóa vector đầu
Chia v₁ cho chuẩn Euclid √3 để được q₁.

$$
q₁ = (1; 1; 1) / √3
$$

[Xem mã: Thuật toán](source:algorithm)

## 2. Loại thành phần đã có
Với từng vector tiếp theo, trừ các hình chiếu lên từng q đã tìm. Chẳng hạn v₂ − (q₁ᵀv₂)q₁ tỉ lệ với (1; 1; −2).

$$
q₂ = (1; 1; −2) / √6
q₃ = (−1; 1; 0) / √2
$$

[Xem mã: Thuật toán](source:algorithm)

## 3. Kiểm chứng
Chuẩn hóa phần dư ở mỗi bước rồi ghép thành Q. Kiểm tra QᵀQ = I để xác nhận các cột có chuẩn 1 và vuông góc.

[Xem mã: Kiểm thử](source:test)
