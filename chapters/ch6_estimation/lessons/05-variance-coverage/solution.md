## 1. Phương pháp

Tính trung bình của hai ước lượng phương sai trên 5.000 mẫu và đối chiếu với $E[S²] = (n − 1)σ²/n$ và $E[S′²] = σ²$. Với mỗi kiểu khoảng, đếm các lần khoảng chứa tham số thật rồi chia cho 10.000. Với Wald, dùng $p̂ = K/100$ và sai số chuẩn $√[p̂(1 − p̂)/100]$. Dùng cùng số đếm K cho ba kiểu.

[Bộ dữ liệu và hàm bài tập](source:exercise) · [Phương sai mẫu](source:algorithm-1) · [Khoảng t cho trung bình](source:algorithm-2) · [Khoảng Wald cho tỷ lệ](source:algorithm-3)

## 2. Kết quả đối chiếu

Hai trung bình thực nghiệm khoảng 3,61769 và 4,01965, gần mốc 3,6 và 4. Độ phủ mẫu chuẩn theo thứ tự z, t hai phía, χ² và t cận dưới là 95,18%, 95,14%, 95,19% và 95,09%. Ba kiểu Wald cho 9.482, 9.558 và 9.379 lượt phủ tương ứng 94,82%, 95,58% và 93,79%. Có thể đối chiếu xác suất phủ Wald chính xác bằng cách cộng PMF nhị thức trên các đếm hợp lệ.

[Xem kiểm thử](source:test)
