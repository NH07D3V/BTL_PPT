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


def plot_ch3_numerical_diff_error(
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Vẽ sai số đo được trên thang log-log với bậc cắt cụt của hai sai phân.

    Sai phân tiến có sai số cắt cụt O(delta) với hàm khả vi liên tục bậc hai.
    Sai phân trung tâm có sai số cắt cụt O(delta^2) với hàm khả vi liên tục bậc ba.
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from mlmath.ch3 import numerical_gradient, numerical_gradient_forward

    f = lambda x: float(np.exp(x[0]) * np.sin(x[1]) + x[0] ** 3)
    x0 = np.array([0.8, 0.6])
    exact = np.array([
        np.exp(0.8) * np.sin(0.6) + 3.0 * (0.8 ** 2),
        np.exp(0.8) * np.cos(0.6),
    ])

    deltas = np.logspace(-12, -1, 35)
    err_fwd = [float(np.linalg.norm(numerical_gradient_forward(f, x0, delta=d) - exact)) for d in deltas]
    err_ctr = [float(np.linalg.norm(numerical_gradient(f, x0, delta=d) - exact)) for d in deltas]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(deltas, err_fwd, "o-", label="Sai phân tiến, cắt cụt O(delta)")
    ax.loglog(deltas, err_ctr, "s-", label="Sai phân trung tâm, cắt cụt O(delta^2)")
    ax.set_xlabel("Bước delta (log scale)")
    ax.set_ylabel("Sai số ||grad_num - grad_exact||_2 (log scale)")
    ax.set_title("Sai số đạo hàm số theo bước delta")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_ch3_taylor_error(
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Ch3: Vẽ sai số xấp xỉ Taylor bậc 1 và bậc 2 của hàm 2 biến khi tiến gần x0."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from mlmath.ch3 import taylor_first_order, taylor_second_order

    f = lambda x: float(np.exp(x[0]) * np.cos(x[1]) + 0.5 * x[0] ** 2 * x[1])
    grad_f = lambda x: np.array([
        np.exp(x[0]) * np.cos(x[1]) + x[0] * x[1],
        -np.exp(x[0]) * np.sin(x[1]) + 0.5 * x[0] ** 2,
    ])
    hess_f = lambda x: np.array([
        [np.exp(x[0]) * np.cos(x[1]) + x[1], -np.exp(x[0]) * np.sin(x[1]) + x[0]],
        [-np.exp(x[0]) * np.sin(x[1]) + x[0], -np.exp(x[0]) * np.cos(x[1])],
    ])

    x0 = np.array([0.5, 0.4])
    direction = np.array([1.0, -0.7]) / np.linalg.norm([1.0, -0.7])
    radii = np.logspace(-4, 0, 25)
    err1 = [abs(f(x0 + r * direction) - taylor_first_order(f, grad_f, x0, x0 + r * direction)) for r in radii]
    err2 = [abs(f(x0 + r * direction) - taylor_second_order(f, grad_f, hess_f, x0, x0 + r * direction)) for r in radii]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(radii, err1, "o-", label="Taylor bậc 1: O(||dx||^2)")
    ax.loglog(radii, err2, "s-", label="Taylor bậc 2: O(||dx||^3)")
    ax.set_xlabel("Khoảng cách ||x - x0||_2 (log scale)")
    ax.set_ylabel("Sai số tuyệt đối |f(x) - T_k(x)| (log scale)")
    ax.set_title("Sai số xấp xỉ Taylor bậc 1 vs bậc 2")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_ch4_lln_clt_and_histograms(
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Ch4: Histogram mẫu Exp tự sinh vs PDF lý thuyết; mô phỏng Luật số lớn & Xấp xỉ chuẩn."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from mlmath.ch4 import exponential_pdf, normal_pdf, sample_exponential

    rng = np.random.default_rng(42)
    lam = 1.5
    samples = sample_exponential(lam, 5000, rng=rng)
    mu = 1.0 / lam
    sigma = 1.0 / lam

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 1. Histogram biến đổi ngược Exp(1.5) vs PDF
    xs = np.linspace(0.0, 4.0, 200)
    axes[0].hist(samples, bins=40, density=True, alpha=0.6, label="Mẫu biến đổi ngược")
    axes[0].plot(xs, exponential_pdf(xs, lam), "r-", linewidth=2.0, label="PDF Exp(1.5)")
    axes[0].set_title("Biến đổi ngược Exp(1.5)")
    axes[0].legend()

    # 2. Luật số lớn: trung bình tích lũy hội tụ về 1/lambda
    cum_mean = np.cumsum(samples) / np.arange(1, len(samples) + 1)
    axes[1].plot(cum_mean, label="Trung bình tích lũy")
    axes[1].axhline(mu, color="r", linestyle="--", label=f"E[X] = {mu:.3f}")
    axes[1].set_title("Luật số lớn (LLN)")
    axes[1].set_xlabel("Số mẫu N")
    axes[1].legend()

    # 3. CLT: trung bình mẫu cỡ n=40 xấp xỉ N(mu, sigma^2/n)
    n_clt = 40
    means = np.mean(sample_exponential(lam, 2000 * n_clt, rng=rng).reshape(2000, n_clt), axis=1)
    grid = np.linspace(float(np.min(means)), float(np.max(means)), 200)
    axes[2].hist(means, bins=35, density=True, alpha=0.6, label="Trung bình mẫu (n=40)")
    axes[2].plot(grid, normal_pdf(grid, mu, sigma / np.sqrt(n_clt)), "r-", linewidth=2.0, label="Chuẩn lý thuyết")
    axes[2].set_title("Xấp xỉ chuẩn (CLT)")
    axes[2].legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_ch4_distribution_comparison(
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Vẽ tần suất c_k/N hoặc mật độ histogram c_i/(N Δ_i) và PMF/PDF lý thuyết.

    Args:
        save_path: Đường dẫn lưu hình, hoặc None nếu chỉ hiển thị.
        show: Bật cửa sổ Matplotlib nếu True.

    Returns:
        None. Hình gồm năm biểu đồ từ năm mảng mẫu có kích thước (20_000,).

    Raises:
        OSError: Nếu không thể ghi hình vào đường dẫn đã cho.

    Việc chuẩn bị biểu đồ dùng O(N + K) thao tác và bộ nhớ, với N là số mẫu
    mỗi phân phối và K là số điểm tính PMF/PDF, khi giữ cố định số khoảng histogram.
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from chapters.ch4_probability.src.exercises import simulate_distribution_samples
    from mlmath.ch4 import binomial_pmf, exponential_pdf, normal_pdf, poisson_pmf, uniform_pdf

    samples = simulate_distribution_samples()
    fig = plt.figure(figsize=(13, 7.4), layout="constrained")
    layout = fig.add_gridspec(2, 6)
    axes = (
        fig.add_subplot(layout[0, :3]),
        fig.add_subplot(layout[0, 3:]),
        fig.add_subplot(layout[1, :2]),
        fig.add_subplot(layout[1, 2:4]),
        fig.add_subplot(layout[1, 4:]),
    )

    binomial_grid = np.arange(13)
    poisson_grid = np.arange(max(12, int(samples["poisson"].max())) + 1)
    discrete = (
        ("binomial", "Nhị thức ($n=12$, $p=0.35$)", binomial_grid,
         [binomial_pmf(k, 12, 0.35) for k in binomial_grid]),
        ("poisson", r"Poisson ($\lambda=4$)", poisson_grid,
         [poisson_pmf(k, 4.0) for k in poisson_grid]),
    )
    for ax, (name, title, grid, probabilities) in zip(axes[:2], discrete):
        counts = np.bincount(samples[name], minlength=grid.size)
        ax.bar(grid, counts[grid] / samples[name].size, color="tab:blue", alpha=0.45,
               label="Tần suất tương đối")
        ax.plot(grid, probabilities, "o", color="tab:red", markersize=4, label="PMF lý thuyết")
        ax.set_xticks(grid[::2])
        ax.set(xlabel="Giá trị k", ylabel="Xác suất", title=title)

    normal_grid = np.linspace(samples["normal"].min(), samples["normal"].max(), 300)
    uniform_grid = np.array([-1.4, np.nextafter(-1.0, -np.inf), -1.0,
                             3.0, np.nextafter(3.0, np.inf), 3.4])
    exponential_grid = np.linspace(0.0, samples["exponential"].max(), 300)
    continuous = (
        ("normal", r"Chuẩn ($\mu=1$, $\sigma=1.5$)", normal_grid,
         normal_pdf(normal_grid, 1.0, 1.5)),
        ("uniform", "Đều trên $[-1, 3]$", uniform_grid, uniform_pdf(uniform_grid, -1.0, 3.0)),
        ("exponential", r"Mũ ($\lambda=1.5$)", exponential_grid,
         exponential_pdf(exponential_grid, 1.5)),
    )
    for ax, (name, title, grid, densities) in zip(axes[2:], continuous):
        ax.hist(samples[name], bins=36, density=True, color="tab:blue", alpha=0.45,
                label="Histogram chuẩn hóa")
        ax.plot(grid, densities, color="tab:red", linewidth=1.7, label="PDF lý thuyết")
        ax.set(xlabel="Giá trị x", ylabel="Mật độ xác suất", title=title)
        ax.margins(y=0.24)

    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper right", fontsize="small")
    fig.suptitle("So sánh mẫu mô phỏng và phân phối lý thuyết\n"
                 "20 000 mẫu mỗi phân phối, hạt giống ngẫu nhiên 42")

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_ch5_gd_contours(
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Ch5: Vẽ đường đồng mức + quỹ đạo GD/Momentum/Backtracking/Newton và vùng chấp nhận LP 2 biến."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from mlmath.ch5 import gradient_descent, newton_method

    A = np.array([[6.0, 2.0], [2.0, 1.5]])
    b = np.array([4.0, 1.0])
    f = lambda x: 0.5 * float(x @ A @ x) - float(b @ x)
    grad = lambda x: A @ x - b
    hess = lambda x: A
    x0 = np.array([-1.5, 2.0])

    res_const = gradient_descent(f, grad, x0, lr=0.12, max_iter=120, tol=1e-6)
    res_decay = gradient_descent(f, grad, x0, lr=0.25, schedule="decay", max_iter=120, tol=1e-6)
    res_bt = gradient_descent(f, grad, x0, backtracking=True, max_iter=120, tol=1e-6)
    res_mom = gradient_descent(f, grad, x0, lr=0.12, momentum=0.7, max_iter=120, tol=1e-6)
    res_nt = newton_method(f, grad, hess, x0, max_iter=10, tol=1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Đường đồng mức & quỹ đạo hội tụ
    gx = np.linspace(-2.0, 2.0, 150)
    gy = np.linspace(-1.5, 2.5, 150)
    XX, YY = np.meshgrid(gx, gy)
    ZZ = np.zeros_like(XX)
    for i in range(XX.shape[0]):
        for j in range(XX.shape[1]):
            ZZ[i, j] = f(np.array([XX[i, j], YY[i, j]]))

    axes[0].contour(XX, YY, ZZ, levels=20, cmap="viridis", alpha=0.6)
    for label, res, style in (
        (f"GD const ({res_const['n_iter']})", res_const, "o-"),
        (f"GD decay ({res_decay['n_iter']})", res_decay, "x:"),
        (f"GD backtrack ({res_bt['n_iter']})", res_bt, "s-"),
        (f"GD momentum ({res_mom['n_iter']})", res_mom, "^-"),
        (f"Newton ({res_nt['n_iter']})", res_nt, "D--"),
    ):
        hx = res["history_x"]
        axes[0].plot(hx[:, 0], hx[:, 1], style, markersize=3.5, label=label)
    axes[0].set_title("Đường đồng mức & Quỹ đạo hội tụ")
    axes[0].set_xlabel("x_1")
    axes[0].set_ylabel("x_2")
    axes[0].legend()

    # 2. Vùng chấp nhận LP 2 biến: x1 + x2 <= 12, 2x1 + x2 <= 16, x >= 0
    x1 = np.linspace(0.0, 10.0, 200)
    y_upper = np.minimum(12.0 - x1, 16.0 - 2.0 * x1)
    y_upper = np.maximum(y_upper, 0.0)
    axes[1].fill_between(x1, 0.0, y_upper, where=(16.0 - 2.0 * x1 >= 0), alpha=0.25, color="tab:green", label="Vùng chấp nhận")
    axes[1].plot(x1, 12.0 - x1, label="x1 + x2 = 12")
    axes[1].plot(x1, 16.0 - 2.0 * x1, label="2x1 + x2 = 16")
    axes[1].scatter([4.0], [8.0], color="red", zorder=5, s=70, label="Tối ưu (4, 8), P=400")
    axes[1].set_xlim(0, 10)
    axes[1].set_ylim(0, 14)
    axes[1].set_title("LP 2 biến: Max 40x1 + 30x2")
    axes[1].set_xlabel("x_1")
    axes[1].set_ylabel("x_2")
    axes[1].legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_ch6_map_vs_mle_and_ci_coverage(
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Ch6: Minh họa MAP tiến về MLE khi n tăng và tỷ lệ phủ khoảng tin cậy sau 10,000 lần lặp."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from mlmath.ch6 import ci_mean_unknown_var, map_beta_bernoulli, mle_binomial

    ns = np.array([4, 8, 16, 32, 64, 128, 256, 512, 1024, 2500, 5000])
    p_true = 0.75
    mle_vals = []
    map_sym = []
    map_skew = []
    for n in ns:
        m = int(round(p_true * int(n)))
        mle_vals.append(mle_binomial(m, int(n)))
        map_sym.append(map_beta_bernoulli(m, int(n), alpha=5.0, beta=5.0))
        map_skew.append(map_beta_bernoulli(m, int(n), alpha=2.0, beta=8.0))

    # Mô phỏng tỷ lệ phủ lũy tiến sau 10,000 lần lặp Student-t 95%
    rng = np.random.default_rng(2026)
    n_trials = 10_000
    true_mu = 3.0
    hits = np.zeros(n_trials, dtype=np.float64)
    for i in range(n_trials):
        sample = rng.normal(loc=true_mu, scale=2.0, size=20)
        lo, hi = ci_mean_unknown_var(sample, confidence=0.95, alternative="two-sided")
        if lo <= true_mu <= hi:
            hits[i] = 1.0
    running_cov = np.cumsum(hits) / np.arange(1, n_trials + 1, dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].semilogx(ns, mle_vals, "k--", linewidth=1.8, label="MLE (m/n ≈ 0.75)")
    axes[0].semilogx(ns, map_sym, "o-", label="MAP Beta(5, 5)")
    axes[0].semilogx(ns, map_skew, "s-", label="MAP Beta(2, 8)")
    axes[0].set_title("Hội tụ MAP về MLE khi n tăng")
    axes[0].set_xlabel("Cỡ mẫu n (log scale)")
    axes[0].set_ylabel("Ước lượng tham số theta")
    axes[0].set_ylim(0.15, 0.85)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    trials_idx = np.arange(50, n_trials + 1)
    axes[1].plot(trials_idx, running_cov[49:], color="tab:blue", label=f"Độ phủ tích lũy ({running_cov[-1]:.4f})")
    axes[1].axhline(0.95, color="red", linestyle="--", label="Mức tin cậy lý thuyết 0.95")
    axes[1].set_title("Tỷ lệ phủ KTC Student-t 95% (10,000 lần lặp)")
    axes[1].set_xlabel("Số lần lặp mô phỏng")
    axes[1].set_ylabel("Tỷ lệ phủ")
    axes[1].set_ylim(0.91, 0.98)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
