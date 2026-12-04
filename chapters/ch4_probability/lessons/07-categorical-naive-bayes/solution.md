## 1. Phương pháp

Ước lượng xác suất lớp và tần suất của từng giá trị đặc trưng trong mỗi lớp. Dùng làm trơn cộng một cho xác suất có điều kiện, cộng log xác suất theo giả thiết độc lập có điều kiện rồi chọn lớp có điểm cao nhất.

[Bộ dữ liệu và hàm bài tập](source:exercise) · [Lớp CategoricalNaiveBayes](source:algorithm-1)

## 2. Kết quả đối chiếu

Dự đoán đúng 39/40 mẫu, tương đương 97,5%. Ma trận nhầm lẫn cho biết nhãn nào bị đoán sai. Kiểm thử so cả hậu nghiệm và nhãn dự đoán với CategoricalNB của scikit-learn.

[Xem kiểm thử](source:test)
