## 1. Viết hàm mục tiêu
Tối thiểu hóa ½‖x − a‖². Khai triển theo dạng QP cho P = I và q = −a. Hạng ½aᵀa là hằng số nên có thể bỏ khi tìm nghiệm.

$$
½‖x − a‖² = ½xᵀx − aᵀx + ½aᵀa
$$

[Xem mã: Thuật toán](source:algorithm)

## 2. Viết các ràng buộc
Bốn bất đẳng thức là x₁ ≤ 4, x₂ ≤ 3, −x₁ ≤ 0 và −x₂ ≤ 0. Xếp hệ số theo thứ tự này thành G, với h = (4; 3; 0; 0).

[Xem mã: Dữ liệu và bộ giải đang chạy](source:runner)

## 3. Tính tay để đối chiếu
Mỗi tọa độ của thuyền đều vượt cạnh trên tương ứng. Giới hạn chúng vào miền cho x = (4; 3) và khoảng cách √[(6 − 4)² + (5 − 3)²] = 2√2. Chiếu Dykstra cho nghiệm dùng trong sơ đồ. Bảng so nghiệm xấp xỉ và trạng thái dừng của các bộ giải.

Với (2; 5), hình chiếu là (2; 3) và khoảng cách bằng 2. Với (2; 1), thuyền đã nằm trong miền nên khoảng cách bằng 0.

$$
d = √[(6 − 4)² + (5 − 3)²] = 2√2
$$

[Xem mã: Kiểm thử](source:test)
