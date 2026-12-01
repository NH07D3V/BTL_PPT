# Phân tích & Phản biện — Chương 3 (Giải tích ma trận)

## 1. Kết quả thực nghiệm
- **Thử nghiệm bước $\delta$ trên thang log:** so sánh sai phân tiến $o(\delta)$ và sai phân trung tâm $o(\delta^2)$, chỉ ra điểm tối ưu ($\delta \approx 10^{-5}$ đến $10^{-6}$).
- **Sai số xấp xỉ Taylor bậc 1 và bậc 2** khi tiến gần tâm $x_0$.

## 2. Trả lời các câu hỏi phản biện Chương 3
1. **Vì sao quy tắc tích cho hàm ma trận không giao hoán được các thừa số?**
2. **AI có nhầm giữa gradient dạng cột (numerator vs denominator layout) và dạng hàng không?**
3. **Vì sao $\delta$ quá nhỏ (ví dụ $\delta = 10^{-14}$) lại làm sai số số học tăng trở lại?**
   *(Phân tích đánh đổi giữa truncation error $O(\delta^2)$ và floating-point cancellation / rounding error $O(\epsilon_{\text{mach}}/\delta)$)*
