# Phân tích & Phản biện — Chương 2 (Không gian vector & Ánh xạ tuyến tính)

## 1. Kết quả thực nghiệm & Đối chiếu

### 1.1. Mất tính trực giao của Classical vs Modified Gram–Schmidt (Ma trận Läuchli)
Thử nghiệm trên ma trận gần phụ thuộc tuyến tính $V_\epsilon = \begin{pmatrix} 1 & 1 & 1 \\ \epsilon & 0 & 0 \\ 0 & \epsilon & 0 \\ 0 & 0 & \epsilon \end{pmatrix}$ và đo sai số trực giao $\|Q^T Q - I\|_F$:

| $\epsilon$ | Classical GS (`modified=False`) | Modified GS (`modified=True`) |
|---:|---:|---:|
| `1e-4` | `3.20e-09` | `4.53e-13` |
| `1e-6` | `1.81e-05` | `2.55e-11` |
| `1e-8` | **`7.07e-01`** (mất trực giao hoàn toàn) | `1.15e-08` |

### 1.2. Kết quả Bài ứng dụng ML — PCA từ đầu & Hình cầu đơn vị
- Hình cầu đơn vị chuẩn $\ell_1, \ell_2, \ell_4, \ell_\infty$ trong $\mathbb{R}^2$ được sinh tại [docs/ch2_unit_balls.png](../../docs/ch2_unit_balls.png) qua [notebooks/visualizations.py](../../notebooks/visualizations.py).
- Trên bộ dữ liệu tổng hợp $80 \times 4$ giảm xuống $k = 2$: phương sai giải thích là `[4.985495, 3.887825]` (tỷ lệ tích lũy `99.95%`), dữ liệu tái tạo $X_{\text{recon}}$ khớp `sklearn.decomposition.PCA` với sai số chuẩn `2.80e-14`.

---

## 2. Trả lời các câu hỏi phản biện Chương 2

1. **Gram–Schmidt cổ điển (CGS) mất tính trực giao khi nào, nhận biết bằng cách nào?**
   CGS mất tính trực giao khi các vector đầu vào gần phụ thuộc tuyến tính (số điều kiện $\kappa(V)$ lớn, ví dụ $\epsilon = 10^{-8}$ khiến các phép trừ hình chiếu bị triệt tiêu chữ số có nghĩa, sai số làm tròn khuếch đại). Ta nhận biết bằng cách đo $\|Q^T Q - I\|_F$ (trong thí nghiệm trên vọt lên `0.707`), và khắc phục bằng Modified GS (cập nhật ngay phần dư `u` sau mỗi phép chiếu) hoặc tái trực chuẩn hóa hai lần.

2. **Vì sao ma trận đối xứng thực luôn chéo hóa trực giao được?**
   Theo **Định lý Phổ (Spectral Theorem)**: mọi ma trận đối xứng thực $A = A^T$ đều chỉ có trị riêng thực, tổng số chiều các không gian riêng luôn bằng $n$, và các vector riêng ứng với các trị riêng phân biệt luôn trực giao với nhau (vì $(\lambda_1 - \lambda_2)\langle v_1, v_2 \rangle = \langle Av_1, v_2 \rangle - \langle v_1, Av_2 \rangle = 0$). Trong một không gian riêng có trị riêng bội, ta chỉ cần trực chuẩn hóa Gram–Schmidt để thu được ma trận trực giao $P$ sao cho $P^T A P = D$.

3. **AI có nhầm ma trận chuyển cơ sở $P(B \to S)$ với $P(S \to B)$ không? Cách kiểm tra để không bị nhầm?**
   Rất dễ nhầm nếu chỉ đọc ký hiệu $B \to S$ mà không chốt quy ước viết theo cột. Cách kiểm tra bất biến duy nhất nhóm áp dụng trong `tests/test_ch2.py` là: lấy tọa độ $[u]_S$ bất kỳ, tính tọa độ mới $[u]_B = A \cdot [u]_S$, rồi kiểm tra đẳng thức vector thực $B [u]_B \approx S [u]_S$.
