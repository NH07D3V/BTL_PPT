"""Unit tests hồi quy cho các lỗi logic & ca biên phát hiện trong đợt rà soát toàn bộ mã nguồn A–Z."""

from __future__ import annotations

import numpy as np
import pytest

from chapters.ch2_vector_spaces.src.exercises import self_posed_ml_pca
from mlmath.ch2 import cholesky_decomp, eigenspace_basis, orthogonal_diagonalize
from mlmath.ch3 import grad_logistic_loss, grad_ridge_loss, hess_ridge_loss, product_rule_grad
from mlmath.ch4 import (
    CategoricalNaiveBayes,
    binomial_cdf,
    binomial_pmf,
    chebyshev_bound,
    discrete_summary,
    exponential_pdf,
    hypergeometric_pmf,
    markov_bound,
    normal_cdf,
    normal_pdf,
    poisson_cdf,
    poisson_pmf,
)
from mlmath.ch5 import (
    gradient_descent,
    lagrange_quadratic_equality,
    nearest_point_polytope,
    newton_method,
    verify_lp_constraints,
)
from mlmath.ch6 import (
    GaussianGenerativeClassifier,
    ci_mean_known_var,
    ci_proportion,
    ci_variance,
    map_beta_bernoulli,
    mle_binomial,
)


def test_ch2_validation_and_pca_edge_cases():
    A = np.array([[2.0, 0.0], [0.0, 3.0]])
    with pytest.raises(ValueError):
        orthogonal_diagonalize(A, tol=-1e-5)
    with pytest.raises(ValueError):
        cholesky_decomp(A, tol=float("nan"))
    with pytest.raises(ValueError):
        eigenspace_basis(A, eigenvalue=float("inf"))
    with pytest.raises(ValueError):
        self_posed_ml_pca(np.array([[1.0, 2.0]]), k=1)

    # Dữ liệu hằng số (tổng phương sai = 0) không được sinh NaN ở explained_variance_ratio
    const_pca = self_posed_ml_pca(np.ones((4, 2)), k=1)
    assert np.all(np.isfinite(const_pca["explained_variance_ratio"]))
    assert np.allclose(const_pca["explained_variance_ratio"], [0.0])


def test_ch3_product_rule_and_lambda_guards():
    with pytest.raises(ValueError):
        product_rule_grad([1.0, 2.0], [1.0, 2.0, 3.0], np.ones((3, 2)), np.ones((2, 2)))

    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([1.0, 0.0])
    w = np.array([0.5, -0.5])
    for bad_lam in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            grad_ridge_loss(X, y, w, lam=bad_lam)
        with pytest.raises(ValueError):
            hess_ridge_loss(X, lam=bad_lam)
        with pytest.raises(ValueError):
            grad_logistic_loss(X, y, w, lam=bad_lam)


def test_ch4_cdf_validation_nan_guards_and_zero_prob_median():
    # Trước khi sửa, early-return bỏ qua kiểm tra p/lam không hợp lệ
    with pytest.raises(ValueError):
        binomial_cdf(-1, 10, -0.5)
    with pytest.raises(ValueError):
        binomial_cdf(10, 10, 1.5)
    with pytest.raises(ValueError):
        poisson_cdf(-1, -3.0)

    # Chặn NaN / Inf cho tham số vô hướng
    with pytest.raises(ValueError):
        binomial_pmf(2, 5, float("nan"))
    with pytest.raises(ValueError):
        poisson_pmf(2, float("inf"))
    with pytest.raises(ValueError):
        hypergeometric_pmf(1.5, 10, 5, 3)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        exponential_pdf([1.0], float("nan"))
    with pytest.raises(ValueError):
        normal_pdf([0.0], mu=0.0, sigma=float("nan"))
    with pytest.raises(ValueError):
        normal_cdf([0.0], mu=float("inf"), sigma=1.0)
    with pytest.raises(ValueError):
        markov_bound(float("nan"), 1.0)
    with pytest.raises(ValueError):
        chebyshev_bound(1.0, float("nan"))
    with pytest.raises(ValueError):
        CategoricalNaiveBayes(alpha=float("nan"))

    # Trung vị bỏ qua giá trị có xác suất 0 nằm giữa hai nửa 0.5
    summary = discrete_summary([1.0, 2.0, 3.0], [0.5, 0.0, 0.5])
    assert np.isclose(summary["median"], 2.0)
    summary_gap = discrete_summary([1.0, 10.0, 5.0], [0.5, 0.5, 0.0])
    assert np.isclose(summary_gap["median"], 5.5)


def test_ch5_optimizer_guards_and_asymmetric_q_kkt():
    f = lambda x: float(np.sum(x * x))
    g = lambda x: 2.0 * x
    h = lambda x: 2.0 * np.eye(len(x))

    # Chặn beta >= 1 (gây vòng lặp vô hạn trong backtracking) và alpha ngoài (0, 1)
    with pytest.raises(ValueError):
        gradient_descent(f, g, [1.0], backtracking=True, beta=1.0)
    with pytest.raises(ValueError):
        gradient_descent(f, g, [1.0], backtracking=True, alpha=0.0)
    with pytest.raises(ValueError):
        gradient_descent(f, g, [1.0], lr=float("nan"))
    with pytest.raises(ValueError):
        newton_method(f, g, h, [1.0], max_iter=0)
    with pytest.raises(ValueError):
        nearest_point_polytope([1.0], [[1.0]], [0.0], method="projected_gd", tol=float("nan"))

    # Ràng buộc truyền thiếu một nửa phải báo lỗi thay vì bỏ qua âm thầm
    with pytest.raises(ValueError):
        verify_lp_constraints([1.0], A_ub=[[1.0]], b_ub=None)
    with pytest.raises(ValueError):
        verify_lp_constraints([1.0], A_eq=None, b_eq=[1.0])

    # Ma trận Q bất đối xứng trong 0.5 x^T Q x + c^T x phải giải đúng theo 0.5(Q + Q^T)
    Q_asym = np.array([[2.0, 2.0], [0.0, 2.0]])
    Q_sym = 0.5 * (Q_asym + Q_asym.T)
    c = np.array([-1.0, -2.0])
    A = np.array([[1.0, 1.0]])
    b = np.array([1.0])
    x_asym, nu_asym = lagrange_quadratic_equality(Q_asym, c, A, b)
    x_sym, nu_sym = lagrange_quadratic_equality(Q_sym, c, A, b)
    assert np.allclose(x_asym, x_sym)
    assert np.allclose(nu_asym, nu_sym)


def test_ch6_ci_variance_zero_and_scalar_validation():
    # Khớp docstring: phương sai mẫu bằng 0 phải raise ValueError
    with pytest.raises(ValueError):
        ci_variance([5.0, 5.0, 5.0])
    with pytest.raises(ValueError):
        ci_mean_known_var([1.0, 2.0], sigma=float("nan"))
    with pytest.raises(ValueError):
        ci_proportion(True, 10)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mle_binomial(1.5, 10)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        map_beta_bernoulli(5, 10, alpha=float("nan"), beta=1.0)
    with pytest.raises(ValueError):
        GaussianGenerativeClassifier(reg_param=float("inf"))


def test_rules_md_ast_compliance_across_core_and_chapters():
    """Kiểm chứng tự động flow/RULES.md: không dùng @ hay thư viện/hàm bị cấm trong mã tự cài."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    targets = (
        sorted((root / "src" / "mlmath").glob("*.py"))
        + sorted((root / "chapters").glob("*/src/*.py"))
        + [root / "integration" / "pipeline.py"]
    )
    assert len(targets) >= 15

    forbidden_attrs = {
        "dot", "matmul", "einsum", "solve", "inv", "det", "eig", "eigh",
        "cholesky", "qr", "svd", "matrix_rank", "matrix_power", "norm",
        "var", "cov", "polyfit", "minimize", "lstsq",
    }
    forbidden_roots = {"sklearn", "torch", "jax"}

    violations: list[str] = []
    for path in targets:
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        is_ch1_ex = rel == "chapters/ch1_linear_algebra/src/exercises.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.MatMult):
                violations.append(f"{rel}:{node.lineno} dùng toán tử cấm '@'")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    pkg = alias.name.split(".")[0]
                    if pkg in forbidden_roots or (pkg == "sympy" and not is_ch1_ex):
                        violations.append(f"{rel}:{node.lineno} import cấm '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                pkg = node.module.split(".")[0]
                if (
                    pkg in forbidden_roots
                    or node.module.startswith("scipy.stats")
                    or (pkg == "sympy" and not is_ch1_ex)
                ):
                    violations.append(f"{rel}:{node.lineno} from-import cấm '{node.module}'")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                # Cho phép SymPy symbolic det()/sp.solve() trong Đề mẫu 3 Chương 1 (tham số m)
                if is_ch1_ex and node.attr in {"det", "solve"}:
                    continue
                violations.append(f"{rel}:{node.lineno} gọi thuộc tính cấm '.{node.attr}'")

    assert not violations, "Phát hiện vi phạm flow/RULES.md:\n" + "\n".join(violations)
