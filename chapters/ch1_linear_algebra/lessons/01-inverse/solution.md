## 1. Kiểm tra khả nghịch
Khai triển định thức được det(A) = 2. Vì định thức khác 0, hệ A x = b có nghiệm duy nhất.

$$
det(A) = −3 + 4 + 1 = 2
$$

[Xem mã: Bài tập](source:exercise)

## 2. Khử trên ma trận mở rộng
Ghép A với ma trận đơn vị thành [A | I]. Chọn phần tử trụ có trị tuyệt đối lớn trong cột, chuẩn hóa hàng trụ rồi khử các phần tử còn lại. Khi khối trái thành I, khối phải là A⁻¹.

$$
A⁻¹ = [ −3/2   −3/2    2 ]
      [    1      1   −1 ]
      [ −1/2    1/2    0 ]
$$

[Xem mã: Thuật toán](source:algorithm)

## 3. Kiểm chứng
Nhân A với kết quả để kiểm tra A A⁻¹ ≈ I. Test cũng đối chiếu với nghiệm của NumPy.

[Xem mã: Kiểm thử](source:test)
