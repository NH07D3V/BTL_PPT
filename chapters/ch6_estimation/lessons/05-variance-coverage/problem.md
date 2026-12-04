Dùng ba bộ phát NumPy default_rng độc lập.

- Seed 42 sinh 5.000 mẫu, mỗi mẫu có 10 giá trị chuẩn với trung bình 5 và phương sai 4.
- Seed 2026 sinh 10.000 mẫu, mỗi mẫu có 20 giá trị chuẩn với trung bình 3 và độ lệch chuẩn 2.
- Seed 2027 sinh 10.000 số đếm thành công từ phân phối Binomial(100; 0,6).

## Yêu cầu

So độ chệch của phương sai chia n và chia n − 1. Trên mẫu chuẩn, đo độ phủ 95% của khoảng z cho trung bình khi biết phương sai, khoảng t hai phía và cận dưới cho trung bình, cùng khoảng χ² cho phương sai. Đo độ phủ 95% của khoảng Wald hai phía, cận trên và cận dưới trên cùng dãy số đếm nhị thức.
