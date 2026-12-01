# Phần C1: Mini-Pipeline Tích hợp Toàn bộ 6 Chương

## Mục tiêu
Kết nối các hàm nhóm đã tự cài trong `src/mlmath/` thành một luồng Machine Learning hoàn chỉnh từ đầu đến cuối (end-to-end) không dùng mô hình đóng gói sẵn của `scikit-learn`:

1. **Chia tập train/test** (tránh data leakage: chỉ tính tham số chuẩn hóa trên `train`).
2. **Chuẩn hóa dữ liệu** (dùng `sample_mean`, `sample_variance` từ Chương 6).
3. **Giảm chiều PCA** (lập ma trận hiệp phương sai từ Ch6/Ch2, chéo hóa trực giao bằng `orthogonal_diagonalize` Chương 2, chiếu bằng `mat_mul` Chương 1).
4. **Huấn luyện phân loại nhị phân (Logistic Regression L2)** (dùng `grad_logistic_loss` Chương 3 + `gradient_descent` / `newton_method` Chương 5).
5. **Đánh giá & Khoảng tin cậy độ chính xác** (tính tỷ lệ đúng trên test và khoảng tin cậy tỷ lệ `ci_proportion` Chương 6) + đối chiếu với `GaussianGenerativeClassifier` (Ch4 + Ch6) và `sklearn.linear_model.LogisticRegression` (oracle).
