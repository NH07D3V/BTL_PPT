## 1. Sinh mẫu
Dùng bộ sinh NumPy cho nhị thức, Poisson và chuẩn. Hai phân phối đều và mũ dùng biến đổi ngược từ biến ngẫu nhiên đều.

[Xem mã: Bài tập](source:exercise)

## 2. So hình dạng phân phối
Với dữ liệu rời rạc, chia số lần xuất hiện của mỗi giá trị cho tổng số mẫu rồi đối chiếu với PMF. Với dữ liệu liên tục, chuẩn hóa diện tích histogram về 1 rồi đối chiếu với PDF.

$$
Tần suất tại k = số mẫu bằng k / n
Mật độ tại khoảng j = số mẫu trong khoảng j / (n · độ rộng khoảng j)
$$

[Xem mã: Chuẩn hóa dữ liệu đồ thị](source:chart)

## 3. Kiểm tra thống kê
Các cặp kỳ vọng và phương sai lần lượt là (4,2; 2,73), (4; 4), (1; 2,25), (1; 4/3) và (2/3; 4/9).

Bảng dùng phương sai mẫu với mẫu số n − 1. Năm đồ thị dùng đúng lượt sinh mẫu tạo ra bảng.

[Xem mã: Kiểm thử](source:test)
