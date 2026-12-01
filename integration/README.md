# Phần C1: Mini-Pipeline Tích hợp Toàn bộ 6 Chương

## 1. Kiến trúc End-to-End (`integration/pipeline.py`)
Luồng Machine Learning khép kín kết nối toàn bộ 6 chương đã tự cài đặt trong `src/mlmath/` (không dùng mô hình đóng gói sẵn của `scikit-learn`, không dùng toán tử `@`, chống data leakage):

1. **Chuẩn hóa Z-score không rò rỉ dữ liệu (Chương 6):** chỉ ước lượng `sample_mean`, `sample_variance(..., unbiased=True)` trên tập `X_train`, sau đó áp dụng đúng cặp $(\hat{\mu}_{\text{train}}, \hat{\sigma}_{\text{train}})$ lên `X_test`.
2. **Giảm chiều PCA từ đầu (Chương 1 + 2 + 6):** tính ma trận hiệp phương sai `sample_vector_mean_cov` (Ch6), chéo hóa trực giao bằng thuật toán quay Jacobi `orthogonal_diagonalize` (Ch2), và chiếu dữ liệu bằng `mat_mul` (Ch1).
3. **Huấn luyện Logistic Regression có chính quy hóa L2 (Chương 1 + 3 + 5):** dùng `grad_logistic_loss` (Ch3), kiểm tra chuẩn gradient cuối bằng `vec_norm_2` (Ch2) và tối ưu hóa bằng `gradient_descent(..., backtracking=True)` (Ch5).
4. **Phân loại sinh Gaussian & Đánh giá Khoảng tin cậy (Chương 1 + 4 + 6):** huấn luyện song song `GaussianGenerativeClassifier` (MLE theo lớp Ch6 + quy tắc Bayes Ch4 + `det_triangular`/`inverse_gj` Ch1), kèm ước lượng khoảng tin cậy 95% (`ci_proportion`) và ước lượng hậu nghiệm MAP (`map_beta_bernoulli`).

## 2. Kết quả kiểm chứng đối chiếu `scikit-learn`

Đồ thị trực quan lưu tại [docs/c1_integration_pipeline.png](../docs/c1_integration_pipeline.png).

| Bộ dữ liệu | Thành phần PCA | Phương sai giữ lại | `mlmath` Logistic GD | `sklearn` Logistic | KTC 95% (`ci_proportion`) | `mlmath` Gaussian MLE | `sklearn` QDA |
|---|---:|---:|---:|---:|---|---:|---:|
| Tổng hợp (`n=200, d=6`) | 3 | **`93.68%`** | **`90.00%`** | `91.67%` | `[82.41%, 97.59%]` | **`91.67%`** | `91.67%` |
| **Breast Cancer** (`n=569, d=30`) | 5 | **`85.82%`** | **`97.08%`** (344 vòng GD) | `97.66%` | `[94.55%, 99.60%]` | **`95.32%`** | `95.32%` |

- Kiểm thử tự động (`pytest integration/test_integration.py -v`): **3/3 test PASSED** (bao gồm bài kiểm chứng chống Data Leakage khi tâm phân phối `X_test` dịch xa `X_train`).
