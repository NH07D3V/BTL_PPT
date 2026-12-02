"""Nối các hàm giải của BTL với các kiểu kết quả dùng chung trong app."""

from __future__ import annotations

import numpy as np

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


def distributions() -> dict:
    labels = {
        "binomial": "Nhị thức", "poisson": "Poisson", "normal": "Chuẩn",
        "uniform": "Đều", "exponential": "Mũ",
    }
    samples = ch4.simulate_distribution_samples()
    return {
        "tables": [table("Thống kê từ lần sinh mẫu", ["Phân phối", "Số mẫu", "Trung bình", "Phương sai"], [
            [labels[name], values.size, float(values.mean()), float(values.var(ddof=1))]
            for name, values in samples.items()
        ])],
        "figure": {"url": "/figures/distributions.png", "alt": "Tần suất và histogram của năm phân phối với PMF và PDF lý thuyết."},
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


def transport() -> dict:
    cases = [("Cân bằng", (800, 600)), ("Dư cung", (1000, 800)), ("Thiếu cung", (800, 400))]
    rows = []
    for label, supply in cases:
        result = ch5.lecture_sample_3_open_transportation(supply=supply)
        dummy = "Điểm phát giả" if result["dummy_source"] is not None else "Điểm thu giả" if result["dummy_destination"] is not None else "—"
        rows.append([label, sum(supply), dummy, result["fun"], "Đạt" if result["feasible"] else "Cần kiểm tra"])
    surplus = ch5.lecture_sample_3_open_transportation()["shipments"].tolist()
    return {"tables": [
        table("Đối chiếu ba trường hợp", ["Trường hợp", "Cung (cuốn)", "Điểm giả", "Chi phí (nghìn đồng)", "Ràng buộc"], rows),
        table("Phương án giao khi dư cung (cuốn)", ["Kho", "Đến A", "Đến B", "Thu giả"], [
            ["C", *surplus[0]], ["D", *surplus[1]],
        ]),
    ]}


def boat() -> dict:
    result = ch5.lecture_sample_4_boat_to_island_qp()
    choice = result["cvxopt"]
    return {
        **metrics(**{"Điểm gần nhất": choice["x_opt"].tolist(), "Khoảng cách": choice["distance"]}),
        "geometry": {"boat": [6, 5], "bounds": [0, 4, 0, 3], "point": choice["x_opt"].tolist()},
        "tables": [table("So sánh các bộ giải", ["Phương pháp", "Điểm gần nhất", "Khoảng cách", "Vòng lặp"], [
            [method, info["x_opt"].tolist(), info["distance"], info["n_iter"]]
            for method, info in result.items()
        ])],
    }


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


RUNNERS = {
    "inverse": inverse, "rank": rank,
    "gram_schmidt": gram_schmidt, "diagonalize": diagonalize,
    "quadratic": quadratic, "chain_rule": chain_rule,
    "bayes": bayes, "distributions": distributions,
    "publisher": publisher, "cutting": cutting, "transport": transport, "boat": boat,
    "linear_program": linear_program, "logistic": logistic,
    "ols": ols, "mle": mle,
}
