## 1. Phương pháp

Với Ridge dùng hàm mất mát $‖Xw − y‖²/n + λ‖w‖²$. Gradient là $2Xᵀ(Xw − y)/n + 2λw$ và Hessian là $2XᵀX/n + 2λI$. Với Logistic dùng cross-entropy trung bình cộng $λ‖w‖²/2$, nên gradient là $Xᵀ(σ(Xw) − y_nhị_phân)/n + λw$.

[Bộ dữ liệu và hàm bài tập](source:exercise) · [Gradient Ridge](source:algorithm-1) · [Hessian Ridge](source:algorithm-2) · [Gradient Logistic](source:algorithm-3)

## 2. Kết quả đối chiếu

Hessian Ridge xác định dương vì $λ > 0$. Thành phần thứ nhất của gradient Ridge và Logistic lần lượt xấp xỉ 0,78404 và 0,20446. Kiểm thử đối chiếu từng thành phần với sai phân số.

[Xem kiểm thử](source:test)
