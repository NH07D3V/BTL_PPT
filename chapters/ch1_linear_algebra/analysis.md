# Phân tích & Phản biện — Chương 1 (Ma trận – Định thức)

> Độ dài khuyến nghị: ~1 trang, trình bày thực nghiệm, sai số và trả lời đầy đủ câu hỏi phản biện.

## 1. Kết quả thực nghiệm & Đối chiếu sai số
- **So sánh thời gian chạy $O(n!)$ vs $O(n^3)$ (`det_laplace` vs `det_triangular`):**
  *(Đo thời gian với $n = 3, 5, 7, 8, 9, 10$ và tóm tắt bảng kết quả tại đây)*
- **Sai số số học theo số điều kiện $\kappa(A)$:**
  *(Thử ma trận gần suy biến / Hilbert nhỏ và ghi nhận sai số $\|A A^{-1} - I\|_F$)*

## 2. Trả lời các câu hỏi phản biện Chương 1
1. **Vì sao khai triển Laplace không dùng được khi $n$ lớn?**
   *(Nhóm tự trả lời dựa trên kết quả đo thời gian thực nghiệm và công thức độ phức tạp $O(n!)$)*
2. **Chọn pivot lớn nhất (partial pivoting) có ý nghĩa gì với sai số làm tròn?**
   *(Nhóm tự trả lời: tránh chia cho số rất nhỏ làm khuếch đại sai số dấu phẩy động)*
3. **Mã AI sinh ra ban đầu đã xử lý trường hợp pivot bằng 0 (hoặc xấp xỉ 0) chưa? Nếu chưa, lỗi xảy ra như thế nào?**
   *(Gắn với dẫn chứng thật trong quá trình làm bài)*
