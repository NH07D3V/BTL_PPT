## 1. Phương pháp

Tính Bayes bằng cách chia xác suất đồng thời mắc bệnh và dương tính cho xác suất dương tính. Trong mỗi lượt mô phỏng, sinh tình trạng bệnh và kết quả xét nghiệm theo nhóm rồi lấy tỷ lệ người mắc trong số người dương tính.

[Bộ dữ liệu và hàm bài tập](source:exercise) · [Hậu nghiệm Bayes](source:algorithm-1)

## 2. Kết quả đối chiếu

Kết quả chính xác là $0,0095/(0,0095 + 0,0396) ≈ 19,34827%$. Sai số ở N lớn thường nhỏ hơn theo thang $1/√N$, nhưng từng lần mô phỏng không nhất thiết giảm đơn điệu.

[Xem kiểm thử](source:test)
