"""Script khung vẽ các đồ thị trực quan bắt buộc cho Chương 2–6 (Matplotlib).

Sinh viên có thể chạy trực tiếp từng hàm vẽ hoặc chuyển thành cell trong Jupyter Notebook.
"""

from __future__ import annotations


def plot_ch2_unit_balls(
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Ch2: Vẽ hình cầu đơn vị trong R^2 cho chuẩn l_1, l_2, l_4, l_inf."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from mlmath.ch2 import vec_norm_inf, vec_norm_p

    grid = np.linspace(-1.2, 1.2, 201)
    X, Y = np.meshgrid(grid, grid)
    norms_spec = [("l_1 (p=1)", 1.0), ("l_2 (p=2)", 2.0), ("l_4 (p=4)", 4.0), ("l_inf", float("inf"))]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, (title, p_val) in zip(axes, norms_spec):
        Z = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                pt = [float(X[i, j]), float(Y[i, j])]
                Z[i, j] = vec_norm_inf(pt) if np.isinf(p_val) else vec_norm_p(pt, p_val)
        ax.contour(X, Y, Z, levels=[1.0], colors="tab:blue", linewidths=2.0)
        ax.contourf(X, Y, Z, levels=[0.0, 1.0], colors=["tab:blue"], alpha=0.15)
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.axvline(0, color="gray", linewidth=0.6)
        ax.set_aspect("equal")
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_title(title)

    fig.suptitle("Hình cầu đơn vị ||x||_p <= 1 trong R^2")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_ch3_numerical_diff_error() -> None:
    """Ch3: Vẽ sai số sai phân tiến o(delta) và sai phân trung tâm o(delta^2) theo delta trên thang log-log."""
    raise NotImplementedError("TODO (Ch3): Thử delta = np.logspace(-12, -1, 30) và đối chiếu đạo hàm đúng.")


def plot_ch3_taylor_error() -> None:
    """Ch3: Vẽ sai số xấp xỉ Taylor bậc 1 và bậc 2 của hàm 2 biến khi tiến gần x0."""
    raise NotImplementedError("TODO (Ch3): Minh họa tốc độ giảm O(||dx||^2) vs O(||dx||^3).")


def plot_ch4_lln_clt_and_histograms() -> None:
    """Ch4: Histogram mẫu tự sinh (đều, mũ) vs PDF lý thuyết; mô phỏng Luật số lớn & Xấp xỉ chuẩn."""
    raise NotImplementedError("TODO (Ch4): Vẽ histogram trung bình mẫu và đường cong N(mu, sigma^2/n).")


def plot_ch5_gd_contours() -> None:
    """Ch5: Vẽ đường đồng mức hàm mục tiêu cùng quỹ đạo hội tụ của GD (nhiều step/momentum) và Newton."""
    raise NotImplementedError("TODO (Ch5): Lưu lại history_x từ gradient_descent/newton_method và vẽ quỹ đạo.")


def plot_ch6_map_vs_mle_and_ci_coverage() -> None:
    """Ch6: Minh họa MAP tiến về MLE khi n tăng và tỷ lệ phủ khoảng tin cậy sau 10,000 lần lặp."""
    raise NotImplementedError("TODO (Ch6): Vẽ đường hội tụ theta_MAP vs theta_MLE.")
