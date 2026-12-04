## 1. Chốt hàm mất mát
Dùng log-loss nhị phân trung bình và cộng ½λ‖w‖².

[Xem mã: Bài tập](source:exercise)

## 2. Tối ưu hai cách
Gradient Descent dùng đạo hàm bậc một và backtracking. Newton giải một hệ với Hessian để tính bước đi.

$$
w mới = w − α∇L(w)
$$

[Xem mã: Bước lặp Gradient Descent](source:gradient-descent) · [Xem mã: Bước lặp Newton](source:newton)

## 3. So kết quả
Đọc loss và số vòng trong lần chạy mẫu. Cùng một loss cuối cho phép so sánh hai đường đi trên cùng dữ liệu.

Trên dữ liệu mẫu, cả hai phương pháp cho loss xấp xỉ 0,53658. Gradient Descent dùng 99 vòng, Newton dùng 4 vòng. Kiểm thử đối chiếu hệ số với nghiệm BFGS của SciPy.

[Xem mã: Kiểm thử](source:test)
