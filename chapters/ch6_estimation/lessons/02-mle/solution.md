## 1. Tính nghiệm đóng
Với chuẩn hai chiều, lấy trung bình mẫu (1; −2), rồi tính ma trận hiệp phương sai chia cho n = 4. Hai hàng của ma trận là (2; 1) và (1; 1). Với categorical, chia số đếm cho 10 để được (0,2; 0,3; 0,5).

$$
μ̂ = (1; −2),    p̂ = (0,2; 0,3; 0,5)
$$

[Xem mã: Thuật toán](source:algorithm)

## 2. Tối ưu âm log-likelihood
Tham số hóa Σ = LLᵀ với đường chéo L dương cho phân phối chuẩn. Dùng softmax trên ba logit, cố định logit cuối bằng 0, cho categorical. Cả hai bài tối ưu bằng Gradient Descent từ điểm khởi tạo riêng.

$$
Σ = LLᵀ
$$

[Xem mã: Tối ưu NLL chuẩn hai chiều](source:normal-fit) · [Xem mã: Tối ưu NLL categorical](source:categorical-fit)

## 3. Kiểm chứng
Xem âm log-likelihood giảm, sau đó đối chiếu tham số số với hai nghiệm đóng. Test còn kiểm tra Σ xác định dương và tổng xác suất bằng 1.

Âm log-likelihood giảm từ 23,35151 xuống 11,35151 ở bài chuẩn hai chiều và từ 10,98612 xuống 10,29653 ở bài categorical.

[Xem mã: Kiểm thử](source:test)
