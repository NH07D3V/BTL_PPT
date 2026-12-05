"""Nối các hàm giải của BTL với các kiểu kết quả dùng chung trong app."""

from __future__ import annotations

import math
import numpy as np
from mlmath.ch1 import det_triangular, inverse_gj, matrix_rank, rref, solve_linear_gj
from mlmath.ch2 import (
    cholesky_decomp,
    is_positive_definite_sylvester,
    matrix_power_via_diag,
    orthogonal_diagonalize,
    vec_norm_2,
    vec_norm_inf,
    vec_norm_p,
)
from mlmath.ch3 import numerical_gradient, numerical_gradient_forward
from mlmath.ch4 import bayes_posterior, binomial_pmf, exponential_pdf, normal_pdf, poisson_pmf, total_probability, uniform_pdf
from mlmath.ch5 import gradient_descent, nearest_point_polytope, newton_method
from mlmath.ch6 import ci_proportion, map_beta_bernoulli, mle_binomial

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


# ==================== 8 MÔ PHỎNG TƯƠNG TÁC MỞ RỘNG (CHƯƠNG I–VI) ====================

def sim_matrix_param(*, m: float, scale: float = 1.0) -> dict:
    A = float(scale) * np.array([[1.0, 1.0, float(m)], [1.0, float(m), 1.0], [float(m), 1.0, 1.0]], dtype=np.float64)
    det_val = det_triangular(A)
    rk = matrix_rank(A)
    invertible = abs(det_val) > 1e-9
    tables = [matrix("Ma trận A(m)", A)]
    check_err = "Suy biến"
    if invertible:
        inv_a = inverse_gj(A)
        err = float(np.max(np.abs(A @ inv_a - np.eye(3))))
        check_err = err
        tables.append(matrix("Ma trận nghịch đảo A⁻¹(m)", inv_a))
    else:
        R, pivots = rref(A)
        tables.append(matrix(f"Dạng bậc thang rút gọn RREF (cột pivot: {pivots})", R))
    return {
        **metrics(**{
            "Định thức det(A)": det_val,
            "Hạng rank(A)": rk,
            "Khả nghịch": invertible,
            "Sai số ‖A·A⁻¹ − I‖∞": check_err,
        }),
        "tables": tables,
    }


def _line_segment_in_box(a: float, b: float, c: float, lo: float, hi: float) -> list[list[float]]:
    """Cắt đường thẳng ax + by = c vào hộp [lo, hi]^2 để vẽ sạch trên SVG."""
    pts: list[list[float]] = []
    if abs(b) > 1e-12:
        for x in (lo, hi):
            y = (c - a * x) / b
            if lo - 1e-9 <= y <= hi + 1e-9:
                pts.append([float(x), float(y)])
    if abs(a) > 1e-12:
        for y in (lo, hi):
            x = (c - b * y) / a
            if lo - 1e-9 <= x <= hi + 1e-9:
                pts.append([float(x), float(y)])
    unique: list[list[float]] = []
    for p in pts:
        if not any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-6 for q in unique):
            unique.append(p)
    return unique[:2]


def sim_linear_system_2x2(
    *, a11: float, a12: float, b1: float, a21: float, a22: float, b2: float
) -> dict:
    A = np.array([[a11, a12], [a21, a22]], dtype=np.float64)
    b = np.array([b1, b2], dtype=np.float64)
    det_val = det_triangular(A)
    sol_info = solve_linear_gj(A, b)
    status_map = {
        "unique": "Nghiệm duy nhất",
        "infinite": "Vô số nghiệm",
        "inconsistent": "Vô nghiệm",
    }
    sol = sol_info["solution"]
    span = 6.0
    if sol is not None:
        span = max(6.0, float(np.max(np.abs(sol))) + 3.0)
    span = min(span, 30.0)
    lo, hi = -span, span

    paths = []
    seg1 = _line_segment_in_box(a11, a12, b1, lo, hi)
    seg2 = _line_segment_in_box(a21, a22, b2, lo, hi)
    if len(seg1) == 2:
        paths.append({"label": f"PT 1: {a11:g}x₁ + {a12:g}x₂ = {b1:g}", "points": seg1, "style": "first"})
    if len(seg2) == 2:
        paths.append({"label": f"PT 2: {a21:g}x₁ + {a22:g}x₂ = {b2:g}", "points": seg2, "style": "second"})

    points = []
    if sol_info["status"] == "unique" and sol is not None:
        points.append({"x": float(sol[0]), "y": float(sol[1]), "label": f"Giao điểm ({sol[0]:.2f}; {sol[1]:.2f})", "style": "sage"})

    R, _ = rref(np.column_stack([A, b]))
    return {
        **metrics(**{
            "Trạng thái hệ": status_map[sol_info["status"]],
            "Định thức det(A)": det_val,
            "Hạng A / Hạng [A|b]": f"{sol_info['rank_A']} / {sol_info['rank_Ab']}",
            "Nghiệm (x₁; x₂)": sol.tolist() if sol is not None else "Không có",
        }),
        "planePlot": {
            "title": "Hình học hai phương trình trong ℝ²",
            "xLabel": "x₁",
            "yLabel": "x₂",
            "bounds": [lo, hi, lo, hi],
            "paths": paths,
            "points": points,
            "note": "Hai đường cắt nhau ↔ nghiệm duy nhất; song song ↔ vô nghiệm; trùng nhau ↔ vô số nghiệm.",
        },
        "tables": [table("Dạng bậc thang rút gọn RREF của [A | b]", ["x₁", "x₂", "Vế phải b"], R.tolist())],
    }


def sim_norm_balls(*, p: float, x1: float, x2: float) -> dict:
    vx = np.array([x1, x2], dtype=np.float64)
    n1 = vec_norm_p(vx, 1.0)
    n2 = vec_norm_2(vx)
    np_val = vec_norm_p(vx, float(p))
    ninf = vec_norm_inf(vx)

    angles = np.linspace(0.0, 2.0 * math.pi, 181)
    ball_pts = []
    for th in angles:
        u = np.array([math.cos(th), math.sin(th)], dtype=np.float64)
        rad = vec_norm_p(u, float(p))
        ball_pts.append([float(u[0] / rad), float(u[1] / rad)])

    lim = max(1.6, abs(x1) + 0.5, abs(x2) + 0.5)
    return {
        **metrics(**{
            f"Chuẩn ‖x‖_p (p={p:g})": np_val,
            "Chuẩn Euclid ‖x‖₂": n2,
            "Chuẩn ‖x‖₁": n1,
            "Chuẩn ‖x‖∞": ninf,
            "Trong hình cầu đơn vị": np_val <= 1.0 + 1e-12,
        }),
        "planePlot": {
            "title": f"Hình cầu đơn vị ‖u‖_p ≤ 1 (p = {p:g}) và vector x",
            "xLabel": "x₁",
            "yLabel": "x₂",
            "bounds": [-lim, lim, -lim, lim],
            "shapes": [{"points": ball_pts, "closed": True, "style": "fill"}],
            "vectors": [{"from": [0.0, 0.0], "to": [float(x1), float(x2)], "label": f"x = ({x1:g}; {x2:g})", "style": "second"}],
            "points": [{"x": float(x1), "y": float(x2), "label": "", "style": "second"}],
            "note": "Thử p = 1 (hình thoi), p = 2 (hình tròn), p = 4 và p = 20 (tiến dần về hình vuông chuẩn ℓ∞).",
        },
        "tables": [table("So sánh các chuẩn trên cùng vector x", ["Chuẩn", "Giá trị", "Thuộc hình cầu đơn vị?"], [
            ["ℓ₁ (Manhattan)", n1, n1 <= 1.0 + 1e-12],
            ["ℓ₂ (Euclid)", n2, n2 <= 1.0 + 1e-12],
            [f"ℓ_p (p = {p:g})", np_val, np_val <= 1.0 + 1e-12],
            ["ℓ∞ (Chebyshev)", ninf, ninf <= 1.0 + 1e-12],
        ])],
    }


def sim_eigen_2x2(*, a: float, b: float, c: float, power: int) -> dict:
    A = np.array([[a, b], [b, c]], dtype=np.float64)
    P, evals = orthogonal_diagonalize(A)
    is_pd = is_positive_definite_sylvester(A)
    A_pow = matrix_power_via_diag(A, int(power))
    det_val = det_triangular(A)
    tr_val = float(a + c)

    # Vẽ ảnh của vòng tròn đơn vị qua A và hai trục vector riêng trực chuẩn
    angles = np.linspace(0.0, 2.0 * math.pi, 121)
    circle_pts = [[math.cos(t), math.sin(t)] for t in angles]
    image_pts = [[float(a * p[0] + b * p[1]), float(b * p[0] + c * p[1])] for p in circle_pts]
    max_r = max(1.5, max(abs(float(evals[0])), abs(float(evals[1]))) + 0.8)
    max_r = min(max_r, 18.0)

    v1 = P[:, 0]
    v2 = P[:, 1]
    scale1 = max(-max_r * 0.85, min(max_r * 0.85, float(evals[0])))
    scale2 = max(-max_r * 0.85, min(max_r * 0.85, float(evals[1])))

    tables = [
        matrix("Ma trận trực giao P (các cột là vector riêng)", P),
        matrix(f"Lũy thừa A^{int(power)} = P D^{int(power)} Pᵀ", A_pow),
    ]
    if is_pd:
        L = cholesky_decomp(A)
        tables.insert(1, matrix("Nhân tử Cholesky L (A = L Lᵀ)", L))

    return {
        **metrics(**{
            "Trị riêng (λ₁; λ₂)": [float(evals[0]), float(evals[1])],
            "Vết tr(A) = λ₁ + λ₂": tr_val,
            "Định thức det(A) = λ₁λ₂": det_val,
            "Xác định dương (Sylvester)": is_pd,
        }),
        "planePlot": {
            "title": "Ảnh vòng tròn đơn vị qua A và hai trục vector riêng trực giao",
            "xLabel": "x₁",
            "yLabel": "x₂",
            "bounds": [-max_r, max_r, -max_r, max_r],
            "shapes": [
                {"points": circle_pts, "closed": True, "style": "subtle"},
                {"points": image_pts, "closed": True, "style": "fill"},
            ],
            "vectors": [
                {"from": [0.0, 0.0], "to": [float(v1[0] * scale1), float(v1[1] * scale1)], "label": f"λ₁={evals[0]:.2f}", "style": "sage"},
                {"from": [0.0, 0.0], "to": [float(v2[0] * scale2), float(v2[1] * scale2)], "label": f"λ₂={evals[1]:.2f}", "style": "second"},
            ],
            "note": "Ma trận đối xứng luôn có 2 vector riêng vuông góc nhau; ảnh vòng tròn đơn vị là elip có bán trục |λ₁|, |λ₂|.",
        },
        "tables": tables,
    }


def sim_taylor_approx(*, fn: str, x0: float, dx: float) -> dict:
    specs = {
        "exp": (
            "eˣ",
            lambda x: math.exp(x),
            lambda x: math.exp(x),
            lambda x: math.exp(x),
        ),
        "sin": (
            "sin(x)",
            lambda x: math.sin(x),
            lambda x: math.cos(x),
            lambda x: -math.sin(x),
        ),
        "poly": (
            "x³ − 2x",
            lambda x: x ** 3 - 2.0 * x,
            lambda x: 3.0 * x ** 2 - 2.0,
            lambda x: 6.0 * x,
        ),
        "log": (
            "ln(1 + x²)",
            lambda x: math.log(1.0 + x * x),
            lambda x: 2.0 * x / (1.0 + x * x),
            lambda x: (2.0 - 2.0 * x * x) / ((1.0 + x * x) ** 2),
        ),
    }
    label, f, df, d2f = specs[fn]
    x_eval = float(x0) + float(dx)
    f0 = f(float(x0))
    g0 = df(float(x0))
    h0 = d2f(float(x0))

    f_exact = f(x_eval)
    t1 = f0 + g0 * float(dx)
    t2 = f0 + g0 * float(dx) + 0.5 * h0 * (float(dx) ** 2)
    err1 = abs(f_exact - t1)
    err2 = abs(f_exact - t2)

    half_span = max(1.8, abs(float(dx)) + 0.9)
    x_lo = float(x0) - half_span
    x_hi = float(x0) + half_span
    xs = np.linspace(x_lo, x_hi, 121)
    f_pts = [[float(x), float(f(float(x)))] for x in xs]
    t1_pts = [[float(x), float(f0 + g0 * (float(x) - float(x0)))] for x in xs]
    t2_pts = [[float(x), float(f0 + g0 * (float(x) - float(x0)) + 0.5 * h0 * ((float(x) - float(x0)) ** 2))] for x in xs]

    ys_core = [pt[1] for pt in f_pts] + [t1, t2]
    y_min = min(ys_core)
    y_max = max(ys_core)
    pad = max(0.5, 0.16 * (y_max - y_min))

    return {
        **metrics(**{
            f"Giá trị đúng {label}": f_exact,
            "Taylor bậc 1 (T₁)": t1,
            "Taylor bậc 2 (T₂)": t2,
            "Sai số |f − T₁|": err1,
            "Sai số |f − T₂|": err2,
        }),
        "curvePlot": {
            "title": f"So sánh {label} với T₁(x) và T₂(x) quanh x₀ = {x0:g}",
            "xLabel": "x",
            "yLabel": "y",
            "xRange": [x_lo, x_hi],
            "yRange": [y_min - pad, y_max + pad],
            "curves": [
                {"label": f"Hàm gốc {label}", "points": f_pts, "style": "first"},
                {"label": "Taylor bậc 1 (tiếp tuyến)", "points": t1_pts, "style": "second"},
                {"label": "Taylor bậc 2 (parabol)", "points": t2_pts, "style": "sage"},
            ],
            "vlines": [
                {"x": float(x0), "label": f"x₀={x0:g}", "style": "subtle"},
                {"x": x_eval, "label": f"x={x_eval:g}", "style": "ref"},
            ],
            "points": [
                {"x": float(x0), "y": f0, "label": "x₀", "style": "first"},
                {"x": x_eval, "y": f_exact, "label": "f(x)", "style": "sage"},
            ],
            "note": "Giảm |Δx| đi một nửa: sai số T₁ giảm khoảng 4 lần (O(Δx²)), còn sai số T₂ giảm khoảng 8 lần (O(Δx³)).",
        },
        "tables": [table("Chi tiết khai triển tại x = x₀ + Δx", ["Xấp xỉ", "Giá trị", "Sai số tuyệt đối"], [
            ["Giá trị đúng f(x)", f_exact, 0.0],
            ["Taylor bậc 1: f(x₀) + f′(x₀)Δx", t1, err1],
            ["Taylor bậc 2: T₁ + ½f″(x₀)Δx²", t2, err2],
        ])],
    }


def sim_bayes_diagnostic(*, prevalence: float, sensitivity: float, specificity: float) -> dict:
    p_dis = float(prevalence) / 100.0
    sens = float(sensitivity) / 100.0
    spec = float(specificity) / 100.0
    priors = np.array([p_dis, 1.0 - p_dis], dtype=np.float64)
    lik_pos = np.array([sens, 1.0 - spec], dtype=np.float64)
    lik_neg = np.array([1.0 - sens, spec], dtype=np.float64)

    p_pos = total_probability(priors, lik_pos)
    post_pos = bayes_posterior(priors, lik_pos)
    post_neg = bayes_posterior(priors, lik_neg)

    pop = 10_000.0
    tp = pop * p_dis * sens
    fn = pop * p_dis * (1.0 - sens)
    fp = pop * (1.0 - p_dis) * (1.0 - spec)
    tn = pop * (1.0 - p_dis) * spec

    # Đường cong P(Bệnh | +) theo tỷ lệ mắc bệnh từ 0.1% đến 50%
    grid_prev = np.linspace(0.1, 50.0, 100)
    curve_pts = []
    for pv in grid_prev:
        pr = pv / 100.0
        post = (pr * sens) / (pr * sens + (1.0 - pr) * (1.0 - spec))
        curve_pts.append([float(pv), float(100.0 * post)])

    return {
        **metrics(**{
            "P(Bệnh | Dương tính) (%)": 100.0 * float(post_pos[0]),
            "P(Khỏe | Âm tính) (%)": 100.0 * float(post_neg[1]),
            "Tỷ lệ dương tính chung P(+) (%)": 100.0 * p_pos,
            "Dương tính giả / 10.000 người": round(fp, 1),
        }),
        "curvePlot": {
            "title": "Xác suất hậu nghiệm P(Bệnh | +) theo tỷ lệ mắc bệnh trong cộng đồng",
            "xLabel": "Tỷ lệ mắc bệnh (%)",
            "yLabel": "P(Bệnh | +) (%)",
            "xRange": [0.0, 50.0],
            "yRange": [0.0, 100.0],
            "curves": [{"label": "Đường cong Bayes P(Bệnh | +)", "points": curve_pts, "style": "sage"}],
            "vlines": [{"x": float(prevalence), "label": f"{prevalence:g}%", "style": "ref"}],
            "points": [{"x": float(prevalence), "y": 100.0 * float(post_pos[0]), "label": f"{100.0 * float(post_pos[0]):.1f}%", "style": "second"}],
            "note": "Khi bệnh hiếm (1%), số người khỏe rất đông nên dù độ đặc hiệu 96%, dương tính giả vẫn áp đảo dương tính thật.",
        },
        "tables": [table("Phân rã trên quần thể giả định 10.000 người", ["Nhóm thực tế", "Dương tính (+)", "Âm tính (−)", "Tổng"], [
            ["Mắc bệnh", round(tp, 1), round(fn, 1), round(tp + fn, 1)],
            ["Khỏe mạnh", round(fp, 1), round(tn, 1), round(fp + tn, 1)],
            ["Tổng cộng", round(tp + fp, 1), round(fn + tn, 1), 10000.0],
        ])],
    }


def sim_gd_contour(*, lr: float, momentum: float, x1: float, x2: float, kappa: float) -> dict:
    # A = [[kappa, 1], [1, 1.5]] luôn xác định dương với mọi kappa >= 1 (det = 1.5*kappa - 1 >= 0.5)
    A = np.array([[float(kappa), 1.0], [1.0, 1.5]], dtype=np.float64)
    b = np.array([4.0, 1.0], dtype=np.float64)
    f = lambda x: 0.5 * float(x[0] * (A[0, 0] * x[0] + A[0, 1] * x[1]) + x[1] * (A[1, 0] * x[0] + A[1, 1] * x[1])) - float(b[0] * x[0] + b[1] * x[1])
    grad = lambda x: np.array([A[0, 0] * x[0] + A[0, 1] * x[1] - b[0], A[1, 0] * x[0] + A[1, 1] * x[1] - b[1]], dtype=np.float64)
    hess = lambda _x: A

    x0 = np.array([float(x1), float(x2)], dtype=np.float64)
    x_star = solve_linear_gj(A, b)["solution"]
    f_star = f(x_star)

    res_const = gradient_descent(f, grad, x0, lr=float(lr), max_iter=120, tol=1e-6)
    res_mom = gradient_descent(f, grad, x0, lr=float(lr), momentum=float(momentum), max_iter=120, tol=1e-6)
    res_bt = gradient_descent(f, grad, x0, lr=max(0.5, float(lr)), backtracking=True, max_iter=120, tol=1e-6)
    res_nt = newton_method(f, grad, hess, x0, max_iter=20, tol=1e-8)

    def clip_path(hx: np.ndarray, lo: float, hi: float) -> list[list[float]]:
        pts = []
        for row in hx[:60]:
            if abs(float(row[0])) <= hi * 1.4 and abs(float(row[1])) <= hi * 1.4:
                pts.append([float(row[0]), float(row[1])])
            else:
                break
        return pts

    lim = max(3.2, abs(float(x1)) + 0.8, abs(float(x2)) + 0.8, float(np.max(np.abs(x_star))) + 1.2)
    lim = min(lim, 8.0)

    # Dựng 5 đường đồng mức elip chuẩn quanh x* từ chéo hóa trực giao A = P D P^T
    P, evals = orthogonal_diagonalize(A)
    base_delta = max(0.5, f(x0) - f_star)
    levels = [base_delta * r for r in (0.08, 0.25, 0.55, 1.0, 1.6)]
    contours = []
    angles = np.linspace(0.0, 2.0 * math.pi, 97)
    for lv in levels:
        r1 = math.sqrt(2.0 * lv / float(evals[0]))
        r2 = math.sqrt(2.0 * lv / float(evals[1]))
        ring = []
        for th in angles:
            local = np.array([r1 * math.cos(th), r2 * math.sin(th)], dtype=np.float64)
            pt = x_star + P @ local
            ring.append([float(pt[0]), float(pt[1])])
        contours.append(ring)

    def status_text(res: dict) -> str:
        if res["converged"]:
            return "Hội tụ"
        if not np.all(np.isfinite(res["x_opt"])) or float(np.max(np.abs(res["x_opt"]))) > 1e6 or res["f_opt"] > f(x0) * 5.0 + 1e3:
            return "Phân kỳ"
        return "Chưa hội tụ (hết vòng)"

    rows = []
    for name, res in (
        (f"GD cố định (η={lr:g})", res_const),
        (f"GD Momentum (γ={momentum:g})", res_mom),
        ("GD Backtracking Armijo", res_bt),
        ("Newton bậc 2", res_nt),
    ):
        err = float(vec_norm_2(res["x_opt"] - x_star)) if np.all(np.isfinite(res["x_opt"])) else float("inf")
        f_val = res["f_opt"] if math.isfinite(res["f_opt"]) and abs(res["f_opt"]) < 1e15 else "Tràn số"
        rows.append([name, res["n_iter"], f_val, err if math.isfinite(err) else "Tràn số", status_text(res)])

    return {
        **metrics(**{
            "Nghiệm chính xác x*": x_star.tolist(),
            "Giá trị nhỏ nhất f(x*)": f_star,
            "Số điều kiện κ(A)": float(evals[0] / evals[1]),
            "Newton hội tụ sau": f"{res_nt['n_iter']} vòng",
        }),
        "planePlot": {
            "title": "Đường đồng mức hàm toàn phương & quỹ đạo hội tụ",
            "xLabel": "x₁",
            "yLabel": "x₂",
            "bounds": [-lim, lim, -lim, lim],
            "contours": contours,
            "paths": [
                {"label": "GD cố định", "points": clip_path(res_const["history_x"], -lim, lim), "style": "second"},
                {"label": "GD Momentum", "points": clip_path(res_mom["history_x"], -lim, lim), "style": "lavender"},
                {"label": "GD Armijo", "points": clip_path(res_bt["history_x"], -lim, lim), "style": "first"},
                {"label": "Newton", "points": clip_path(res_nt["history_x"], -lim, lim), "style": "sage"},
            ],
            "points": [
                {"x": float(x0[0]), "y": float(x0[1]), "label": "x₀", "style": "second"},
                {"x": float(x_star[0]), "y": float(x_star[1]), "label": "x*", "style": "sage"},
            ],
            "note": "Tăng η lên > 0,3 hoặc tăng độ lệch trục κ để xem GD cố định dao động/phân kỳ trong khi Armijo và Newton vẫn hội tụ.",
        },
        "tables": [table("So sánh 4 bộ tối ưu trên cùng điểm xuất phát", ["Thuật toán", "Số vòng", "f cuối", "‖x − x*‖₂", "Trạng thái"], rows)],
    }


def _beta_pdf_grid(a: float, b: float, xs: np.ndarray) -> list[list[float]]:
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    pts = []
    for x in xs:
        xv = float(x)
        if xv <= 0.0 or xv >= 1.0:
            val = 0.0
        else:
            val = math.exp(log_norm + (a - 1.0) * math.log(xv) + (b - 1.0) * math.log1p(-xv))
        pts.append([xv, val])
    return pts


def sim_map_vs_mle(*, n: int, successes: int, alpha: float, beta: float) -> dict:
    n_int = int(n)
    m_int = min(int(successes), n_int)
    mle_val = mle_binomial(m_int, n_int)
    map_val = map_beta_bernoulli(m_int, n_int, alpha=float(alpha), beta=float(beta))
    post_a = float(alpha) + m_int
    post_b = float(beta) + (n_int - m_int)
    post_mean = post_a / (post_a + post_b)
    lo, hi = ci_proportion(m_int, n_int, confidence=0.95, alternative="two-sided")

    xs = np.linspace(0.005, 0.995, 160)
    prior_pts = _beta_pdf_grid(float(alpha), float(beta), xs)
    post_pts = _beta_pdf_grid(post_a, post_b, xs)
    y_max = max(max(pt[1] for pt in prior_pts), max(pt[1] for pt in post_pts), 1.5)

    growth_rows = []
    for mult in (1, 5, 25, 100):
        nk = n_int * mult
        mk = m_int * mult
        mle_k = mle_binomial(mk, nk)
        map_k = map_beta_bernoulli(mk, nk, alpha=float(alpha), beta=float(beta))
        growth_rows.append([nk, mk, mle_k, map_k, abs(map_k - mle_k)])

    return {
        **metrics(**{
            "MLE (m / n)": mle_val,
            f"MAP Beta({alpha:g}; {beta:g})": map_val,
            "Kỳ vọng hậu nghiệm": post_mean,
            "Độ lệch |MAP − MLE|": abs(map_val - mle_val),
            "KTC Wald 95%": [lo, hi],
        }),
        "curvePlot": {
            "title": f"Mật độ tiên nghiệm Beta({alpha:g}; {beta:g}) và hậu nghiệm Beta({post_a:g}; {post_b:g})",
            "xLabel": "Tham số θ",
            "yLabel": "Mật độ xác suất",
            "xRange": [0.0, 1.0],
            "yRange": [0.0, y_max * 1.12],
            "curves": [
                {"label": f"Tiên nghiệm Beta({alpha:g}; {beta:g})", "points": prior_pts, "style": "second"},
                {"label": f"Hậu nghiệm Beta({post_a:g}; {post_b:g})", "points": post_pts, "style": "sage"},
            ],
            "vlines": [
                {"x": mle_val, "label": f"MLE={mle_val:.3f}", "style": "first"},
                {"x": map_val, "label": f"MAP={map_val:.3f}", "style": "ref"},
            ],
            "points": [],
            "note": (
                f"Đã giữ số thành công m = {m_int} (không vượt quá n = {n_int}). "
                "Tăng n lên lớn sẽ thấy đường hậu nghiệm thu hẹp và đỉnh MAP trùng dần vào vạch MLE."
            ),
        },
        "tables": [table("Hội tụ của MAP về MLE khi nhân cỡ mẫu cùng tỷ lệ", ["Cỡ mẫu", "Thành công", "MLE", "MAP", "|MAP − MLE|"], growth_rows)],
    }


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
    "sim_matrix_param": sim_matrix_param,
    "sim_linear_system_2x2": sim_linear_system_2x2,
    "sim_norm_balls": sim_norm_balls,
    "sim_eigen_2x2": sim_eigen_2x2,
    "sim_taylor_approx": sim_taylor_approx,
    "sim_bayes_diagnostic": sim_bayes_diagnostic,
    "sim_gd_contour": sim_gd_contour,
    "sim_map_vs_mle": sim_map_vs_mle,
}
