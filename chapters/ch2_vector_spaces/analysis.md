# Phân tích & Phản biện — Chương 2 (Không gian vector & Ánh xạ tuyến tính)

## 1. Kết quả thực nghiệm & Đối chiếu
- Tóm tắt sai số Gram–Schmidt (Classical vs Modified trên ma trận điều kiện xấu), chéo hóa trực giao, Cholesky, và kết quả bài ứng dụng ML (PCA).

## 2. Trả lời các câu hỏi phản biện Chương 2
1. **Gram–Schmidt cổ điển (CGS) mất tính trực giao khi nào, nhận biết bằng cách nào?**
   *(Thực nghiệm đo $\|Q^T Q - I\|_F$ với ma trận các cột gần phụ thuộc tuyến tính và so với Modified GS)*
2. **Vì sao ma trận đối xứng thực luôn chéo hóa trực giao được?**
   *(Giải thích về trị riêng thực và tính trực giao của các vector riêng ứng với trị riêng khác nhau — Định lý Phổ)*
3. **AI có nhầm ma trận chuyển cơ sở $P(B \to S)$ với $P(S \to B)$ không? Cách nhóm kiểm tra để không bị nhầm?**
   *(Kiểm tra bằng đẳng thức tọa độ $[u]_B = A \cdot [u]_S$)*
