## 1. Phương pháp

Cho gradient của bình phương phần dư bằng 0, thu được $(XᵀX)w = Xᵀy$. Dùng Gauss–Jordan để giải, rồi kiểm tra $Xᵀ(Xw − y)$ và so với NumPy lstsq.

[Bộ dữ liệu và hàm bài tập](source:exercise) · [Giải hệ phương trình chuẩn](source:algorithm-1)

## 2. Kết quả đối chiếu

Ước lượng xấp xỉ $(1,46845; −2,03926; 0,47715; 3,03729)$. Sai số phương trình chuẩn gần 0. Nhiễu có thể làm hệ số ước lượng lệch khỏi $w₀$.

[Xem kiểm thử](source:test)
