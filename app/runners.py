"""Nối các hàm giải của BTL với các kiểu kết quả dùng chung trong app."""

from __future__ import annotations

import numpy as np
from mlmath.ch3 import numerical_gradient, numerical_gradient_forward
from mlmath.ch4 import binomial_pmf, exponential_pdf, normal_pdf, poisson_pmf, uniform_pdf
from mlmath.ch5 import nearest_point_polytope
from mlmath.ch6 import ci_proportion

from chapters.ch1_linear_algebra.src import exercises as ch1
from chapters.ch2_vector_spaces.src import exercises as ch2
from chapters.ch3_matrix_calculus.src import exercises as ch3
from chapters.ch4_probability.src import exercises as ch4
from chapters.ch5_optimization.src import exercises as ch5
from chapters.ch6_estimation.src import exercises as ch6


def table(title: str, columns: list, rows: list) -> dict:
    return {"title": title, "columns": columns, "rows": rows}


def matrix(title: str, values: np.ndarray) -> dict:
    return table(title, [f"Cột {i + 1}" for i in range(values.shape[1])], values.tolist())


def metrics(**values) -> dict:
    return {"metrics": [{"label": label, "value": value} for label, value in values.items()]}


def inverse() -> dict:
    result = ch1.lecture_sample_1_inverse_3x3()
    return {"tables": [matrix("Ma trận nghịch đảo A⁻¹", result)]}


def rank() -> dict:
    return metrics(**{"Hạng của A": ch1.lecture_sample_2_rank_3x5()})


def gram_schmidt() -> dict:
    result = ch2.lecture_sample_1_gram_schmidt()
    error = float(np.max(np.abs(result.T @ result - np.eye(result.shape[1]))))
    return {
        **metrics(**{"Sai lệch lớn nhất của QᵀQ so với I": error}),
        "tables": [matrix("Các cột trực chuẩn của Q", result)],
    }


def diagonalize() -> dict:
    result = ch2.lecture_sample_4_orthogonal_diag()
    return {
        **metrics(**{"Trị riêng": result["evals"].tolist()}),
        "tables": [matrix("Ma trận trực giao P", result["P"]), matrix("Lũy thừa B⁴", result["B_pow4"])],
    }


def quadratic() -> dict:
    result = ch3.lecture_sample_1_quadratic()
    return {
        **metrics(**{"Gradient tại (1; 2)": result["grad"].tolist()}),
        "tables": [matrix("Ma trận Hessian", result["hess"])],
    }


def chain_rule() -> dict:
    result = ch3.lecture_sample_2_chain_rule()
    return {"tables": [
        matrix("Jacobian theo quy tắc chuỗi", result["j_chain"]),
        matrix("Jacobian tính trực tiếp", result["j_direct"]),
    ]}


def finite_difference_error(*, exponent: int) -> dict:
    def cubic(vector):
        return float(vector[0]) ** 3

    # Giữ cả bước được chọn và điểm trên đường vẽ trong một lượt tính.
    steps = [10.0 ** power for power in range(-16, 0)]
    methods = [
        ("Sai phân tiến", numerical_gradient_forward, lambda delta: delta * (3 + delta)),
        ("Sai phân trung tâm", numerical_gradient, lambda delta: delta ** 2),
    ]
    selected = exponent + 16
    delta = steps[selected]
    series = []
    rows = []
    for label, method, truncation_error in methods:
        error = [abs(float(method(cubic, [1.0], delta=step)[0]) - 3.0) for step in steps]
        series.append({"label": label, "values": error})
        rows.append([label, error[selected], truncation_error(delta)])
    return {
        **metrics(**{"Bước đang chọn δ": delta, "Đạo hàm đúng f′(1)": 3}),
        "tables": [table("Sai số tuyệt đối tại bước đang chọn",
                         ["Công thức", "Đo bằng float64", "Cắt cụt lý thuyết"], rows)],
        "logChart": {"steps": steps, "series": series, "selected": selected},
    }


def wald_coverage(*, alternative: str, trials: int = 10_000) -> dict:
    n = 100
    p = 0.6
    confidence = 0.95
    # Cùng seed và cách sinh số đếm với phần Wald của Ch6-04.
    successes = np.random.default_rng(2027).binomial(n, p, size=trials)
    bounds = np.array([
        ci_proportion(count, n, confidence=confidence, alternative=alternative)
        for count in range(n + 1)
    ])
    covered = (bounds[:, 0] <= p) & (p <= bounds[:, 1])
    hits = int(np.count_nonzero(covered[successes]))
    # Hiện các lượt mới nhất trong cùng tiền tố của dãy tái lập theo seed.
    illustrated = successes[-25:]
    rows = [
        {"trial": trial, "successes": int(count), "lower": float(bounds[count, 0]),
         "upper": float(bounds[count, 1]), "covers": bool(covered[count])}
        for trial, count in enumerate(illustrated, start=trials - len(illustrated) + 1)
    ]
    return {
        **metrics(**{
            "Độ phủ thực nghiệm (%)": 100 * hits / trials,
            "Số lượt phủ": hits,
            "Tổng số lượt": trials,
            "Mức danh nghĩa (%)": 100 * confidence,
        }),
        "intervalChart": {"reference": p, "rows": rows},
    }


def bayes() -> dict:
    result = ch4.lecture_sample_1_factories_bayes()
    return {
        **metrics(**{
            "Xác suất sản phẩm bị lỗi (%)": 100 * result["p_defective"],
            "Phân xưởng có xác suất hậu nghiệm cao nhất": result["most_likely_factory"],
        }),
        "tables": [table("Phân xưởng xuất xứ khi biết sản phẩm lỗi", ["Phân xưởng", "Xác suất (%)"], [
            [i, 100 * float(probability)] for i, probability in enumerate(result["posterior"], start=1)
        ])],
    }


def distribution_chart(label, values, probability, *, bounds, discrete=False) -> dict:
    lower, upper = bounds
    if discrete:
        support = range(lower, upper + 1)
        frequencies = np.bincount(values, minlength=upper + 1) / values.size
        bars = [[k - 0.34, k + 0.34, float(frequencies[k])] for k in support]
        theory = [[k, probability(k)] for k in support]
    else:
        frequencies, edges = np.histogram(values, bins=24, range=bounds, density=True)
        bars = np.column_stack((edges[:-1], edges[1:], frequencies)).tolist()
        x = np.linspace(lower, upper, 101)
        theory = np.column_stack((x, probability(x))).tolist()
    return {"title": label, "discrete": discrete, "bars": bars, "theory": theory}


def distributions(*, size: int) -> dict:
    samples = ch4.simulate_distribution_samples(size=size)
    config = [
        ("binomial", "Nhị thức", lambda k: binomial_pmf(k, 12, 0.35), (0, 12), True),
        ("poisson", "Poisson", lambda k: poisson_pmf(k, 4), (0, max(12, int(samples["poisson"].max()))), True),
        ("normal", "Chuẩn", lambda x: normal_pdf(x, 1, 1.5),
         (min(-4, float(samples["normal"].min())), max(6, float(samples["normal"].max()))), False),
        ("uniform", "Đều", lambda x: uniform_pdf(x, -1, 3), (-1, 3), False),
        ("exponential", "Mũ", lambda x: exponential_pdf(x, 1.5),
         (0, max(4, float(samples["exponential"].max()))), False),
    ]
    return {
        "tables": [table("Thống kê từ lần sinh mẫu", ["Phân phối", "Số mẫu", "Trung bình", "Phương sai"], [
            [label, size, float(samples[name].mean()), float(samples[name].var(ddof=1))]
            for name, label, *_ in config
        ])],
        "charts": [
            distribution_chart(label, samples[name], probability, bounds=bounds, discrete=discrete)
            for name, label, probability, bounds, discrete in config
        ],
    }


def publisher() -> dict:
    result = ch5.lecture_sample_1_publisher_lp()
    return {
        **metrics(**{"Chi phí tối thiểu (nghìn đồng)": result["fun"]}),
        "tables": [table("Số sách giao và còn lại", ["Kho", "Đến A", "Đến B", "Còn lại"], [
            ["C", *result["x"][:2].tolist(), float(result["slack"][0])],
            ["D", *result["x"][2:].tolist(), float(result["slack"][1])],
        ])],
    }


def cutting() -> dict:
    result = ch5.lecture_sample_2_cutting_stock()
    return {
        **metrics(**{"Tổng phần dư của nghiệm LP (cm)": result["fun"]}),
        "tables": [table("Số thanh theo mẫu cắt", ["Mẫu cắt (đoạn 45 cm; đoạn 30 cm)", "Số thanh"], [
            [label, float(count)] for label, count in zip(["(2; 0)", "(1; 1)", "(0; 3)"], result["x"])
        ])],
    }


def transport(*, case: str) -> dict:
    supplies = {"balanced": (800, 600), "surplus": (1000, 800), "shortage": (800, 400)}
    supply = supplies[case]
    result = ch5.lecture_sample_3_open_transportation(supply=supply)
    origins = ["Kho C", "Kho D"]
    destinations = ["Đến A", "Đến B"]
    dummy = "Không có"
    if result["dummy_source"] is not None:
        origins.append("Điểm phát giả")
        dummy = f'Điểm phát giả · {result["supply"][-1]:g} cuốn'
    if result["dummy_destination"] is not None:
        destinations.append("Điểm thu giả")
        dummy = f'Điểm thu giả · {result["demand"][-1]:g} cuốn'
    rows = [
        [origin, *sent, total]
        for origin, sent, total in zip(origins, result["shipments"].tolist(), result["supply"].tolist())
    ]
    rows.append(["Tổng cầu", *result["demand"].tolist(), float(result["demand"].sum())])
    return {
        **metrics(**{
            "Cung gốc (cuốn)": supply,
            "Chi phí tối thiểu (nghìn đồng)": result["fun"],
            "Điểm giả": dummy,
            "Ràng buộc hàng, cột và không âm": "Đạt" if result["feasible"] else "Cần kiểm tra",
        }),
        "tables": [table("Phương án giao hàng (cuốn)", ["Điểm phát", *destinations, "Tổng cung"], rows)],
    }


def boat(*, x: float, y: float, compare: bool = True) -> dict:
    position = [x, y]
    bounds = [0, 4, 0, 3]
    xmin, xmax, ymin, ymax = bounds
    G = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    h = [xmax, ymax, -xmin, -ymin]
    choice = nearest_point_polytope(position, G, h, method="projected_gd")
    point = choice["x_opt"].tolist()
    readings = {
        **metrics(**{"Vị trí thuyền": position, "Điểm gần nhất": point, "Khoảng cách": choice["distance"]}),
        "geometry": {"boat": position, "bounds": bounds, "point": point},
    }
    if not compare:
        return readings
    frank_wolfe = nearest_point_polytope(position, G, h, method="frank_wolfe")
    comparisons = [("Chiếu Dykstra", choice), ("Frank–Wolfe", frank_wolfe)]
    try:
        comparisons.append(("CVXOPT", nearest_point_polytope(position, G, h, method="cvxopt")))
    except ImportError:
        cvxopt_status = "Chưa nạp được CVXOPT trong môi trường Python đang chạy."
    except ValueError:
        cvxopt_status = "CVXOPT chưa trả nghiệm tối ưu ở vị trí đang chọn."
    else:
        cvxopt_status = ""
    rows = [
        [method, info["x_opt"].tolist(), info["distance"], info["n_iter"],
         "Hội tụ" if info["converged"] else "Đạt giới hạn vòng lặp"]
        for method, info in comparisons
    ]
    if cvxopt_status:
        rows.append(["CVXOPT", "—", "—", "—", cvxopt_status])
    return {
        **readings,
        "tables": [table("So sánh các bộ giải", ["Phương pháp", "Điểm gần nhất", "Khoảng cách", "Vòng lặp", "Trạng thái"], rows)],
    }


def boat_simulation(*, x: float, y: float) -> dict:
    return boat(x=x, y=y, compare=False)


def linear_program() -> dict:
    result = ch5.self_posed_basic()
    return metrics(**{
        "Nghiệm tối ưu": result["lp"]["x"].tolist(),
        "Lợi nhuận tối đa": result["lp"]["max_profit"],
        "Hàm kiểm tra thứ nhất lồi": result["convex_hessian"],
        "Hàm kiểm tra thứ hai lồi": result["nonconvex_hessian"],
    })


def logistic() -> dict:
    result = ch5.self_posed_ml_logistic_gd_newton()
    return {"tables": [table("Hội tụ trên cùng dữ liệu", ["Phương pháp", "Loss cuối", "Số vòng"], [
        ["Gradient Descent", result["gd"]["f_opt"], result["gd"]["n_iter"]],
        ["Newton", result["newton"]["f_opt"], result["newton"]["n_iter"]],
    ])]}


def ols() -> dict:
    a, b = ch6.lecture_sample_2_ols_line()
    return metrics(**{"Hệ số chặn a": a, "Hệ số góc b": b})


def mle() -> dict:
    result = ch6.lecture_sample_3_mle_suite()
    mu, sigma = result["multivariate_normal"]["gd"]
    return {
        **metrics(**{"Trung bình chuẩn hai chiều": mu.tolist(), "Xác suất categorical": result["categorical"]["gd"].tolist()}),
        "tables": [
            matrix("Hiệp phương sai ước lượng", sigma),
            table("Âm log-likelihood", ["Phân phối", "Ban đầu", "Sau tối ưu"], [
                [label, result[key]["nll_initial"], result[key]["nll_final"]]
                for key, label in [("multivariate_normal", "Chuẩn hai chiều"), ("categorical", "Categorical")]
            ]),
        ],
    }


def parameter_matrix() -> dict:
    result = ch1.lecture_sample_3_param_m_invertible()
    return {
        **metrics(**{"Giá trị m làm A suy biến": result["singular_m"]}),
        "tables": [table("Kiểm tra định thức", ["Điều kiện", "det(A)"], list(result["checks"].items()))],
    }


def matrix_equation() -> dict:
    result = ch1.lecture_sample_4_matrix_equation()
    return {"tables": [matrix("Nghiệm X", result["X"]), matrix("Lũy thừa D⁴", result["D_pow4"])]}


def linear_systems() -> dict:
    result = ch1.self_posed_basic()
    cases = [("unique", "Hệ A, b₁", "Nghiệm duy nhất"), ("inconsistent", "Hệ A′, b₂", "Vô nghiệm"),
             ("infinite", "Hệ A′, b₃", "Vô số nghiệm")]
    rows = []
    for key, label, status in cases:
        case = result[key]
        solution = case["solution"]
        rows.append([label, case["rank_A"], case["rank_Ab"], status,
                     solution.tolist() if solution is not None else "—"])
    return {"tables": [table("So sánh ba hệ", ["Hệ", "Hạng A", "Hạng [A | b]", "Kết luận", "Một nghiệm"], rows)]}


def normal_equation() -> dict:
    result = ch1.self_posed_ml_normal_equation()
    X, y, fitted, true = (result[key] for key in ("X", "y", "w_hat", "w_true"))
    residual = X @ fitted - y
    return {
        **metrics(**{"RMSE trên mẫu": float(np.sqrt(np.mean(residual ** 2))),
                     "Sai số cực đại của phương trình chuẩn": float(np.max(np.abs(X.T @ residual)))}),
        "tables": [table("Hệ số hồi quy", ["Thành phần", "Giá trị gốc", "Ước lượng"],
                         [[name, float(a), float(b)] for name, a, b in zip(
                             ["Hệ số chặn", "Đặc trưng 1", "Đặc trưng 2", "Đặc trưng 3"], true, fitted)])],
    }


def determinant_benchmark() -> dict:
    results = ch1.benchmark_determinant_runtime(sizes=(3, 5, 7))
    return {"tables": [table("Đo thời gian trên máy đang chạy",
                             ["Kích cỡ n", "Laplace (ms)", "Khử (ms)", "Laplace / khử", "Chênh lệch định thức"],
                             [[int(row["n"]), row["t_laplace_ms"], row["t_triangular_ms"],
                               row["speedup"], row["abs_diff"]] for row in results])]}


def change_basis() -> dict:
    result = ch2.lecture_sample_2_change_of_basis()
    return {
        **metrics(**{"Tọa độ theo S": result["u_S"].tolist(), "Tọa độ theo B": result["u_B"].tolist()}),
        "tables": [matrix("Ma trận B⁻¹S", result["P_B_to_S"])],
    }


def linear_map() -> dict:
    result = ch2.lecture_sample_3_linear_map()
    return {
        **metrics(**{"Số chiều ảnh": result["rank"], "Số chiều hạt nhân": result["nullity"],
                     "Hạng cộng số chiều hạt nhân bằng 3": result["rank_nullity_holds"]}),
        "tables": [matrix("Ma trận chuẩn, các cột tạo thành cơ sở ảnh", result["A"])],
    }


def positive_definite() -> dict:
    result = ch2.lecture_sample_5_positive_definite()
    return {
        **metrics(**{"A xác định dương": result["M2_pd"], "B xác định dương": result["M2_not_pd"],
                     "C xác định dương": result["M3_pd"]}),
        "tables": [matrix("Nhân tử Cholesky L của C", result["L3"])],
    }


def polynomial_space() -> dict:
    result = ch2.self_posed_basic()
    return {
        **metrics(**{"Số vector cơ sở mới": result["basis_cols"], "Số chiều ảnh": result["rank"],
                     "Số chiều hạt nhân": result["nullity"]}),
        "tables": [matrix("Ma trận theo cơ sở chuẩn", result["A_std"]),
                   matrix("Ma trận theo cơ sở B", result["A_in_B"])],
    }


def pca_example() -> dict:
    X = np.array([[-2.0, 0.0], [0.0, -1.0], [0.0, 1.0], [2.0, 0.0]])
    result = ch2.self_posed_ml_pca(X, k=1)
    return {
        **metrics(**{"Trung bình": result["mean"].tolist(),
                     "Phương sai giữ lại (%)": 100 * float(result["explained_variance_ratio"][0])}),
        "tables": [
            matrix("Hiệp phương sai mẫu", result["cov"]),
            matrix("Hướng thành phần chính", result["components"]),
            table("Chiếu và tái tạo", ["Mẫu ban đầu", "Tọa độ chiếu", "Mẫu tái tạo"],
                  [[original, score[0], reconstructed] for original, score, reconstructed in zip(
                      X.tolist(), result["X_proj"].tolist(), result["X_reconstructed"].tolist())]),
        ],
    }


def product_rule() -> dict:
    result = ch3.lecture_sample_3_product_rule()
    rule, numerical = result["grad_rule"], result["grad_num"]
    return {
        **metrics(**{"Chênh lệch tuyệt đối lớn nhất": float(np.max(np.abs(rule - numerical)))}),
        "tables": [table("Gradient của fᵀg", ["Cách tính", "Thành phần 1", "Thành phần 2"],
                         [["Quy tắc tích", *rule.tolist()], ["Sai phân trực tiếp", *numerical.tolist()]])],
    }


def norm_gradients() -> dict:
    result = ch3.lecture_sample_4_norms_gradients()
    return {"tables": [
        table("Gradient của bình phương phần dư", ["Cách tính", "Thành phần 1", "Thành phần 2"],
              [["Giải tích", *result["ls_analytic"].tolist()], ["Sai phân", *result["ls_numeric"].tolist()]]),
        matrix("Gradient Frobenius theo công thức", result["frob_analytic"]),
        matrix("Gradient Frobenius theo sai phân", result["frob_numeric"]),
    ]}


def matrix_gradient() -> dict:
    result = ch3.self_posed_basic()
    analytic, numerical = result["grad_analytic"], result["grad_numeric"]
    return {
        **metrics(**{"Chênh lệch tuyệt đối lớn nhất": float(np.max(np.abs(analytic - numerical)))}),
        "tables": [matrix("Gradient giải tích", analytic), matrix("Gradient sai phân", numerical)],
    }


def ridge_logistic() -> dict:
    result = ch3.self_posed_ml_ridge_and_pd_check()
    return {
        **metrics(**{"Hessian Ridge xác định dương": result["is_hessian_pd"]}),
        "tables": [
            table("Gradient tại cùng vector trọng số", ["Hàm mất mát", "w₁", "w₂", "w₃", "w₄"],
                  [["Ridge", *result["g_ridge"].tolist()], ["Logistic L2", *result["g_log"].tolist()]]),
            matrix("Hessian Ridge", result["H_ridge"]),
        ],
    }


def bernoulli_quiz() -> dict:
    result = ch4.lecture_sample_2_mcq_bernoulli()
    return {
        **metrics(**{"Số câu đúng khả dĩ nhất": result["best_k"],
                     "Xác suất tại mốt (%)": 100 * result["max_prob"]}),
        "tables": [table("Phân phối số câu trả lời đúng", ["Số câu đúng", "Xác suất (%)"],
                         [[k, 100 * probability] for k, probability in enumerate(result["probs"])])],
    }


def investment_risk() -> dict:
    result = ch4.lecture_sample_3_investment_risk()
    rows = []
    for project in ("A", "B"):
        values = result[project]
        rows.append([project, values["mean"], values["var"], values["std"], 100 * values["p_loss"]])
    return {
        **metrics(**{"Dự án ít rủi ro hơn": result["safer_project"]}),
        "tables": [table("Lợi suất và rủi ro", ["Dự án", "Kỳ vọng (%)", "Phương sai (điểm %²)",
                                               "Độ lệch chuẩn (điểm %)", "Xác suất lỗ (%)"], rows)],
    }


def portfolio() -> dict:
    result = ch4.lecture_sample_4_portfolio_joint()
    return {
        **metrics(**{"Hiệp phương sai (điểm %²)": result["CovXY"],
                     "Tương quan": result["CorrXY"],
                     "Tỷ trọng cổ phiếu để phương sai nhỏ nhất (%)": 100 * result["optimal_s"],
                     "Tỷ trọng cổ phiếu tối đa hóa kỳ vọng (%)": 100 * result["s_max_return"]}),
        "tables": [
            table("Đặc trưng lợi suất", ["Tài sản", "Kỳ vọng (%)", "Phương sai (điểm %²)"],
                  [["Cổ phiếu", result["EX"], result["VarX"]], ["Trái phiếu", result["EY"], result["VarY"]]]),
            table("Kỳ vọng có điều kiện của trái phiếu", ["Cổ phiếu (%)", "E[Y | X] (%)"],
                  list(result["E_Y_given_X"].items())),
        ],
    }


def monte_carlo_bayes() -> dict:
    result = ch4.self_posed_basic_monte_carlo()
    return {
        **metrics(**{"Hậu nghiệm chính xác P(bệnh | dương tính) (%)": 100 * float(result["exact_posterior"][0])}),
        "tables": [table("Sai số Monte Carlo", ["Số lượt N", "Sai số tuyệt đối (điểm %)", "Sai số × √N (điểm %)"],
                         [[n, 100 * error, 100 * error * np.sqrt(n)] for n, error in result["mc_errors_by_N"].items()])],
    }


def confusion_table(actual: np.ndarray, predicted: np.ndarray) -> dict:
    labels = np.unique(actual).tolist()
    return table("Ma trận nhầm lẫn trên tập kiểm tra",
                 ["Nhãn thật", *[f"Dự đoán {label}" for label in labels]],
                 [[a, *[int(np.count_nonzero((actual == a) & (predicted == b))) for b in labels]] for a in labels])


def categorical_naive_bayes() -> dict:
    result = ch4.self_posed_ml_naive_bayes()
    return {
        **metrics(**{"Số mẫu kiểm tra": len(result["y_test"]), "Độ chính xác kiểm tra (%)": 100 * result["accuracy"]}),
        "tables": [confusion_table(result["y_test"], result["preds"])],
    }


def households() -> dict:
    result = ch6.lecture_sample_1_365_households()
    stats = result["stats"]
    return {
        **metrics(**{"Số hộ": int(stats["n"]), "Thu nhập trung bình (triệu đồng/tháng)": stats["mean"]}),
        "tables": [
            table("Độ phân tán của thu nhập", ["Mẫu số", "Phương sai", "Độ lệch chuẩn"],
                  [["n", stats["var"], stats["std"]], ["n − 1", stats["var_unbiased"], stats["std_unbiased"]]]),
            table("Khoảng tin cậy hai phía 95%", ["Tham số", "Cận dưới", "Cận trên"],
                  [["Trung bình", *result["ci_mean_95"]], ["Phương sai", *result["ci_var_95"]]]),
        ],
    }


def map_bernoulli() -> dict:
    result = ch6.lecture_sample_4_map_beta_bernoulli()
    keys = ["n", "m", "mle", "map_beta_5_5", "map_beta_2_8", "map_uniform"]
    return {"tables": [table("Ảnh hưởng của tiên nghiệm theo cỡ mẫu",
                             ["Số lượt n", "Số thành công m", "MLE", "Beta(5; 5)", "Beta(2; 8)", "Beta(1; 1)"],
                             [[row[key] for key in keys] for row in result["curve"]])]}


def variance_and_coverage() -> dict:
    result = ch6.self_posed_basic_ci_coverage()
    bias = result["bias"]
    normal = result["coverage_10k"]
    wald = result["proportion_coverage_10k"]
    normal_methods = [("Trung bình z, biết phương sai", "z_known_var"),
                      ("Trung bình t, hai phía", "t_unknown_var"), ("Phương sai χ², hai phía", "chi2_variance"),
                      ("Trung bình t, cận dưới", "t_one_sided_greater")]
    wald_methods = [("Hai phía", "two-sided"), ("Cận trên", "less"), ("Cận dưới", "greater")]
    return {
        "tables": [
            table("Kỳ vọng của phương sai mẫu", ["Mẫu số", "Lý thuyết", "Trung bình qua 5.000 mẫu"],
                  [["n", bias["expected_biased"], bias["mean_s2_biased"]],
                   ["n − 1", bias["true_var"], bias["mean_s2_unbiased"]]]),
            table("Mẫu chuẩn · mức danh nghĩa 95%", ["Khoảng tin cậy", "Tổng số lượt", "Độ phủ (%)"],
                  [[label, normal["n_trials"], 100 * normal[key]] for label, key in normal_methods]),
            table("Khoảng Wald cho tỷ lệ · mức danh nghĩa 95%",
                  ["Kiểu khoảng", "Số lượt phủ", "Tổng số lượt", "Độ phủ (%)"],
                  [[label, wald[key]["hits"], wald["n_trials"], 100 * wald[key]["coverage"]]
                   for label, key in wald_methods]),
        ],
    }


def gaussian_classifier() -> dict:
    result = ch6.self_posed_ml_gaussian_classifier()
    return {
        **metrics(**{"Độ chính xác huấn luyện (%)": 100 * result["train_acc"],
                     "Độ chính xác kiểm tra (%)": 100 * result["test_acc"],
                     "Số mẫu kiểm tra": len(result["y_test"])}),
        "tables": [confusion_table(result["y_test"], result["y_pred"])],
    }


def mle_rmse() -> dict:
    result = ch6.mle_convergence_rate_experiment()
    return {"tables": [table("Sai số ước lượng trung bình chuẩn",
                             ["Cỡ mẫu n", "RMSE thực nghiệm", "RMSE lý thuyết", "Thực nghiệm / lý thuyết"],
                             [[int(row["n"]), row["rmse_empirical"], row["rmse_theoretical"],
                               row["ratio_emp_to_theory"]] for row in result])]}


RUNNERS = {
    "inverse": inverse, "rank": rank,
    "parameter_matrix": parameter_matrix, "matrix_equation": matrix_equation,
    "linear_systems": linear_systems, "normal_equation": normal_equation, "determinant_benchmark": determinant_benchmark,
    "gram_schmidt": gram_schmidt, "diagonalize": diagonalize,
    "change_basis": change_basis, "linear_map": linear_map, "positive_definite": positive_definite,
    "polynomial_space": polynomial_space, "pca_example": pca_example,
    "quadratic": quadratic, "chain_rule": chain_rule, "finite_difference_error": finite_difference_error,
    "product_rule": product_rule, "norm_gradients": norm_gradients,
    "matrix_gradient": matrix_gradient, "ridge_logistic": ridge_logistic,
    "bayes": bayes, "distributions": distributions,
    "bernoulli_quiz": bernoulli_quiz, "investment_risk": investment_risk, "portfolio": portfolio,
    "monte_carlo_bayes": monte_carlo_bayes, "categorical_naive_bayes": categorical_naive_bayes,
    "publisher": publisher, "cutting": cutting, "transport": transport, "boat": boat, "boat_simulation": boat_simulation,
    "linear_program": linear_program, "logistic": logistic,
    "ols": ols, "mle": mle, "wald_coverage": wald_coverage,
    "households": households, "map_bernoulli": map_bernoulli, "variance_and_coverage": variance_and_coverage,
    "gaussian_classifier": gaussian_classifier, "mle_rmse": mle_rmse,
}
