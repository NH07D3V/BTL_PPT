## 1. Phương pháp

Ước lượng tiên nghiệm lớp từ tần suất, trung bình và hiệp phương sai bằng MLE trong từng lớp. Cộng hằng số ổn định vào đường chéo hiệp phương sai. Dùng mật độ Gaussian và tiên nghiệm trong quy tắc Bayes để chọn lớp cho mỗi điểm.

[Bộ dữ liệu và hàm bài tập](source:exercise) · [Lớp GaussianGenerativeClassifier](source:algorithm-1)

## 2. Kết quả đối chiếu

Độ chính xác huấn luyện là 179/180 ≈ 99,44% và kiểm tra là 59/60 ≈ 98,33%. Kiểm thử đối chiếu độ chính xác với QuadraticDiscriminantAnalysis của scikit-learn.

[Xem kiểm thử](source:test)
