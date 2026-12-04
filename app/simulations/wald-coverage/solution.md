## 1. Lập khoảng Wald từ từng mẫu

Từ số lần thành công K, tính $p̂ = K/n$ và sai số chuẩn ước lượng $SE = √[p̂(1 − p̂)/n]$. Khoảng hai phía dùng phân vị chuẩn $z₀,₉₇₅$ trong $p̂ ± z₀,₉₇₅ SE$. Khoảng cận trên dùng $U = p̂ + z₀,₉₅ SE$ với đầu còn lại bằng 0. Khoảng cận dưới dùng $L = p̂ − z₀,₉₅ SE$ với đầu còn lại bằng 1. Các cận được chặn trong [0; 1].

[Xem hàm tính khoảng Wald](source:wald)

## 2. Kiểm tra độ phủ

Một khoảng phủ khi $L ≤ p ≤ U$. Chia tổng số khoảng phủ cho số lượt đã sinh để tính độ phủ thực nghiệm. Khi chạy đủ 10.000 lượt, ba kiểu cho lần lượt 9.482, 9.558 và 9.379 lượt phủ trên cùng dãy số đếm.

## 3. So với mức danh nghĩa

Ở mốc 10.000 lượt, độ phủ quan sát được lần lượt là 94,82%, 95,58% và 93,79%. Khoảng Wald dùng xấp xỉ chuẩn và tỷ lệ mẫu để tính sai số chuẩn. Mức 95% là mức danh nghĩa của phương pháp. Hình minh họa 25 lượt mới nhất; số đọc sử dụng tất cả các lượt đã sinh.
