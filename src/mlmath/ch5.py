"""Chương 5: Các bài toán tối ưu (Tính lồi, LP, QP, Gradient Descent, Newton, Lagrange).

Được phép dùng `scipy.optimize.linprog` hoặc `cvxopt` cho LP/QP.
Không dùng `scipy.optimize.minimize` hay `sklearn` thay cho Gradient Descent / Newton tự cài.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog

from mlmath.ch1 import mat_mul, mat_transpose, solve_linear_gj
from mlmath.ch2 import inner_product, orthogonal_diagonalize, vec_norm_2
from mlmath.ch3 import numerical_hessian
from mlmath.utils import as_float_array, validate_square_matrix, validate_vector

ScalarFunc = Callable[[NDArray[np.float64]], float]
GradFunc = Callable[[NDArray[np.float64]], NDArray[np.float64]]
HessFunc = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def check_convexity_sampling(
    f: ScalarFunc,
    dim: int,
    bounds: tuple[float, float] = (-5.0, 5.0),
    n_pairs: int = 500,
    tol: float = 1e-9,
    rng: np.random.Generator | None = None,
) -> bool:
    """Kiểm tra điều kiện hàm lồi bằng bất đẳng thức Jensen trên các cặp điểm ngẫu nhiên."""
    if dim < 1 or n_pairs < 1 or bounds[1] <= bounds[0]:
        raise ValueError("Tham số dim, bounds hoặc n_pairs không hợp lệ.")
    gen = rng if rng is not None else np.random.default_rng(0)
    lo, hi = float(bounds[0]), float(bounds[1])
    xs = gen.uniform(lo, hi, size=(n_pairs, dim))
    ys = gen.uniform(lo, hi, size=(n_pairs, dim))
    thetas = gen.uniform(0.0, 1.0, size=n_pairs)

    for i in range(n_pairs):
        t = float(thetas[i])
        mid = t * xs[i] + (1.0 - t) * ys[i]
        lhs = float(f(mid))
        rhs = t * float(f(xs[i])) + (1.0 - t) * float(f(ys[i]))
        if lhs > rhs + tol:
            return False
    return True


def check_convexity_hessian(
    f: ScalarFunc,
    sample_points: ArrayLike,
    delta: float = 1e-4,
    tol: float = -1e-7,
) -> dict[str, Any]:
    """Kiểm tra tính lồi bằng Hessian tại nhiều điểm (dùng `ch3.numerical_hessian` & `ch2`)."""
    pts = as_float_array(sample_points, ndim=2, name="sample_points")
    min_eig = float("inf")
    for pt in pts:
        H = numerical_hessian(f, pt, delta=delta)
        _, evals = orthogonal_diagonalize(H)
        pt_min = float(np.min(evals))
        if pt_min < min_eig:
            min_eig = pt_min

    return {
        "is_convex": min_eig >= tol,
        "is_strictly_convex": min_eig > abs(tol),
        "min_eigenvalue": min_eig,
    }


def solve_lp(
    c: ArrayLike,
    A_ub: ArrayLike | None = None,
    b_ub: ArrayLike | None = None,
    A_eq: ArrayLike | None = None,
    b_eq: ArrayLike | None = None,
    bounds: list[tuple[float | None, float | None]] | tuple[float | None, float | None] | None = None,
) -> dict[str, Any]:
    """Giải bài toán quy hoạch tuyến tính min c^T x bằng `scipy.optimize.linprog` (HiGHS)."""
    vc = validate_vector(c, name="c")
    lp_bounds = (0.0, None) if bounds is None else bounds
    res = linprog(
        vc,
        A_ub=np.asarray(A_ub, dtype=np.float64) if A_ub is not None else None,
        b_ub=np.asarray(b_ub, dtype=np.float64) if b_ub is not None else None,
        A_eq=np.asarray(A_eq, dtype=np.float64) if A_eq is not None else None,
        b_eq=np.asarray(b_eq, dtype=np.float64) if b_eq is not None else None,
        bounds=lp_bounds,
        method="highs",
    )
    if not res.success or res.x is None:
        raise ValueError(f"Bài toán LP không có nghiệm tối ưu: {res.message}")
    return {
        "x": np.array(res.x, dtype=np.float64, copy=True),
        "fun": float(res.fun),
        "success": bool(res.success),
        "message": str(res.message),
    }


def verify_lp_constraints(
    x: ArrayLike,
    A_ub: ArrayLike | None = None,
    b_ub: ArrayLike | None = None,
    A_eq: ArrayLike | None = None,
    b_eq: ArrayLike | None = None,
    tol: float = 1e-7,
    *,
    nonneg: bool = True,
) -> bool:
    """Kiểm tra nghiệm x thỏa mọi ràng buộc A_ub x <= b_ub, A_eq x = b_eq và x >= 0."""
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"Ngưỡng tol phải hữu hạn và >= 0, nhận được: {tol}.")
    if (A_ub is None) != (b_ub is None):
        raise ValueError("A_ub và b_ub phải cùng được truyền hoặc cùng là None.")
    if (A_eq is None) != (b_eq is None):
        raise ValueError("A_eq và b_eq phải cùng được truyền hoặc cùng là None.")
    vx = validate_vector(x, name="x")
    if nonneg and np.any(vx < -tol):
        return False
    if A_ub is not None and b_ub is not None:
        Aub = as_float_array(A_ub, ndim=2, name="A_ub")
        bub = validate_vector(b_ub, name="b_ub")
        lhs_ub = mat_mul(Aub, vx.reshape(-1, 1)).ravel()
        if np.any(lhs_ub > bub + tol):
            return False
    if A_eq is not None and b_eq is not None:
        Aeq = as_float_array(A_eq, ndim=2, name="A_eq")
        beq = validate_vector(b_eq, name="b_eq")
        lhs_eq = mat_mul(Aeq, vx.reshape(-1, 1)).ravel()
        if np.any(np.abs(lhs_eq - beq) > tol):
            return False
    return True


def solve_transportation(supply: ArrayLike, demand: ArrayLike, costs: ArrayLike) -> dict[str, Any]:
    """Tối thiểu hóa tổng cước sum(costs[i, j] * shipments[i, j]).

    Args:
        supply: Cung không âm của m điểm phát, shape (m,).
        demand: Cầu không âm của n điểm thu, shape (n,).
        costs: Đơn giá hữu hạn cho mỗi tuyến, shape (m, n).

    Returns:
        Nghiệm LP cùng ma trận shipments (có thể gồm một hàng hoặc cột giả),
        cung/cầu sau cân bằng, chỉ số điểm giả bắt đầu từ 0 và cờ feasible.

    Raises:
        ValueError: Kích thước không khớp, cung/cầu âm hoặc LP không có nghiệm tối ưu.

    Mô hình có m*n biến và m+n đẳng thức sau khi cân bằng.
    """
    source_totals = validate_vector(supply, name="supply")
    destination_totals = validate_vector(demand, name="demand")
    route_costs = as_float_array(costs, ndim=2, name="costs")
    if route_costs.shape != (source_totals.size, destination_totals.size):
        raise ValueError("Kích thước ma trận cước phải khớp số điểm phát và điểm thu.")
    if np.any(source_totals < 0.0) or np.any(destination_totals < 0.0):
        raise ValueError("Cung và cầu phải không âm.")

    excess = float(np.sum(source_totals) - np.sum(destination_totals))
    dummy_source = None
    dummy_destination = None
    if excess > 1e-10:
        dummy_destination = destination_totals.size
        destination_totals = np.append(destination_totals, excess)
        route_costs = np.pad(route_costs, ((0, 0), (0, 1)))
    elif excess < -1e-10:
        dummy_source = source_totals.size
        source_totals = np.append(source_totals, -excess)
        route_costs = np.pad(route_costs, ((0, 1), (0, 0)))

    m, n = route_costs.shape
    source_constraints = np.repeat(np.eye(m), n, axis=1)
    destination_constraints = np.tile(np.eye(n), (1, m))
    A_eq = np.vstack((source_constraints, destination_constraints))
    b_eq = np.concatenate((source_totals, destination_totals))
    result = solve_lp(route_costs.ravel(), A_eq=A_eq, b_eq=b_eq)
    return {
        **result,
        "shipments": result["x"].reshape(m, n),
        "supply": source_totals,
        "demand": destination_totals,
        "dummy_source": dummy_source,
        "dummy_destination": dummy_destination,
        "feasible": verify_lp_constraints(result["x"], A_eq=A_eq, b_eq=b_eq),
    }


def gradient_descent(
    f: ScalarFunc,
    grad_f: GradFunc,
    x0: ArrayLike,
    *,
    lr: float = 0.05,
    schedule: str = "constant",
    momentum: float = 0.0,
    backtracking: bool = False,
    alpha: float = 0.3,
    beta: float = 0.8,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Thuật toán Gradient Descent (hỗ trợ constant/decaying step, backtracking line search, momentum)."""
    if (
        not np.isfinite(lr)
        or lr <= 0.0
        or isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or max_iter < 1
        or not np.isfinite(tol)
        or tol <= 0.0
    ):
        raise ValueError("Tham số lr, max_iter, tol phải hữu hạn và dương.")
    if schedule not in {"constant", "decay"}:
        raise ValueError("schedule phải là 'constant' hoặc 'decay'.")
    if not np.isfinite(momentum) or not (0.0 <= momentum < 1.0):
        raise ValueError("momentum phải hữu hạn và thuộc [0, 1).")
    if backtracking:
        if not np.isfinite(alpha) or not (0.0 < alpha < 1.0):
            raise ValueError("alpha của backtracking Armijo phải thuộc (0, 1).")
        if not np.isfinite(beta) or not (0.0 < beta < 1.0):
            raise ValueError("beta của backtracking phải thuộc (0, 1) để tránh lặp vô hạn.")

    x = validate_vector(x0, name="x0")
    v = np.zeros_like(x)
    history_x: list[NDArray[np.float64]] = [x.copy()]
    history_f: list[float] = [float(f(x.copy()))]
    history_grad_norm: list[float] = []
    converged = False
    n_iter = 0

    for step in range(max_iter):
        g = validate_vector(grad_f(x.copy()), name="grad")
        g_norm = vec_norm_2(g)
        history_grad_norm.append(g_norm)
        if g_norm <= tol:
            converged = True
            break

        if backtracking:
            eta = max(1.0, float(lr))
            fx = history_f[-1]
            g_sq = g_norm * g_norm
            while eta > 1e-12:
                cand = x - eta * g
                if float(f(cand)) <= fx - alpha * eta * g_sq:
                    break
                eta *= beta
        elif schedule == "decay":
            eta = float(lr) / np.sqrt(float(step + 1))
        else:
            eta = float(lr)

        if momentum > 0.0 and not backtracking:
            v = momentum * v - eta * g
            x_next = x + v
        else:
            x_next = x - eta * g

        n_iter = step + 1
        if not np.all(np.isfinite(x_next)) or float(np.max(np.abs(x_next))) > 1e12:
            break

        x = x_next
        history_x.append(x.copy())
        history_f.append(float(f(x.copy())))

    if not converged and len(history_grad_norm) < len(history_x):
        g_final = validate_vector(grad_f(x.copy()), name="grad")
        g_norm_final = vec_norm_2(g_final)
        history_grad_norm.append(g_norm_final)
        converged = g_norm_final <= tol

    return {
        "x_opt": x,
        "f_opt": history_f[-1],
        "history_x": np.array(history_x, dtype=np.float64),
        "history_f": np.array(history_f, dtype=np.float64),
        "history_grad_norm": np.array(history_grad_norm, dtype=np.float64),
        "converged": converged,
        "n_iter": n_iter,
    }


def newton_method(
    f: ScalarFunc,
    grad_f: GradFunc,
    hess_f: HessFunc,
    x0: ArrayLike,
    *,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Phương pháp Newton x_{k+1} = x_k - H(x_k)^{-1} grad(x_k) dùng `solve_linear_gj` (Ch1)."""
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or max_iter < 1
        or not np.isfinite(tol)
        or tol <= 0.0
    ):
        raise ValueError("Tham số max_iter phải nguyên >= 1 và tol phải hữu hạn, dương.")
    x = validate_vector(x0, name="x0")
    history_x: list[NDArray[np.float64]] = [x.copy()]
    history_f: list[float] = [float(f(x.copy()))]
    history_grad_norm: list[float] = []
    converged = False
    n_iter = 0

    for step in range(max_iter):
        g = validate_vector(grad_f(x.copy()), name="grad")
        g_norm = vec_norm_2(g)
        history_grad_norm.append(g_norm)
        if g_norm <= tol:
            converged = True
            break

        H = validate_square_matrix(hess_f(x.copy()), name="hess")
        sol_info = solve_linear_gj(H, -g)
        if sol_info["status"] != "unique" or sol_info["solution"] is None:
            raise ValueError("Hessian suy biến trong bước Newton.")
        direction = sol_info["solution"]

        x = x + direction
        n_iter = step + 1
        history_x.append(x.copy())
        history_f.append(float(f(x.copy())))

    if not converged and len(history_grad_norm) < len(history_x):
        g_final = validate_vector(grad_f(x.copy()), name="grad")
        g_norm_final = vec_norm_2(g_final)
        history_grad_norm.append(g_norm_final)
        converged = g_norm_final <= tol

    return {
        "x_opt": x,
        "f_opt": history_f[-1],
        "history_x": np.array(history_x, dtype=np.float64),
        "history_f": np.array(history_f, dtype=np.float64),
        "history_grad_norm": np.array(history_grad_norm, dtype=np.float64),
        "converged": converged,
        "n_iter": n_iter,
    }


def lagrange_quadratic_equality(
    Q: ArrayLike,
    c: ArrayLike,
    A: ArrayLike,
    b: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Giải min 0.5 x^T Q x + c^T x s.t. A x = b bằng hệ KKT nhân tử Lagrange."""
    mat_q = validate_square_matrix(Q, name="Q")
    vc = validate_vector(c, name="c")
    mat_a = as_float_array(A, ndim=2, name="A")
    vb = validate_vector(b, name="b")
    n = mat_q.shape[0]
    m = mat_a.shape[0]
    if vc.shape[0] != n or mat_a.shape[1] != n or vb.shape[0] != m:
        raise ValueError("Kích thước Q, c, A, b không tương thích trong hệ KKT.")

    q_sym = 0.5 * (mat_q + mat_transpose(mat_q))
    top = np.hstack([q_sym, mat_transpose(mat_a)])
    bottom = np.hstack([mat_a, np.zeros((m, m), dtype=np.float64)])
    kkt = np.vstack([top, bottom])
    rhs = np.concatenate([-vc, vb])
    sol_info = solve_linear_gj(kkt, rhs)
    if sol_info["status"] != "unique" or sol_info["solution"] is None:
        raise ValueError("Hệ KKT suy biến, không tìm được nghiệm duy nhất.")
    sol = sol_info["solution"]
    return sol[:n], sol[n:]


def nearest_point_polytope(
    x0: ArrayLike,
    G: ArrayLike,
    h: ArrayLike,
    *,
    method: str = "projected_gd",
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Tìm điểm gần x0 nhất trên đa diện lồi {x : Gx <= h}.

    Args:
        x0: Điểm cần chiếu, shape (d,).
        G: Ma trận bất đẳng thức, shape (m, d).
        h: Vế phải của bất đẳng thức, shape (m,).
        method: 'projected_gd' (Dykstra), 'frank_wolfe' hoặc 'cvxopt'.
        max_iter: Số vòng lặp tối đa.
        tol: Dung sai dừng.

    Returns:
        Nghiệm shape (d,), khoảng cách, giá trị mục tiêu, trạng thái hội tụ
        và số vòng lặp. CVXOPT chỉ cung cấp giá trị mục tiêu cuối trong history_f.

    Raises:
        ValueError: Kích thước hoặc phương pháp sai, hoặc CVXOPT không giải được.

    CVXOPT giải QP d biến và m bất đẳng thức với P = I và q = -x0.
    """
    vx0 = validate_vector(x0, name="x0")
    mat_g = as_float_array(G, ndim=2, name="G")
    vh = validate_vector(h, name="h")
    m, d = mat_g.shape
    if vx0.shape[0] != d or vh.shape[0] != m:
        raise ValueError("Kích thước x0, G, h không tương thích.")
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or max_iter < 1
        or not np.isfinite(tol)
        or tol <= 0.0
    ):
        raise ValueError("Tham số max_iter phải nguyên >= 1 và tol phải hữu hạn, dương.")

    if method == "cvxopt":
        from cvxopt import matrix, solvers

        if max_iter < 1 or not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("CVXOPT yêu cầu max_iter >= 1 và tol hữu hạn, dương.")
        solver_tol = min(tol, 1e-9)
        options = {
            "show_progress": False,
            "maxiters": max_iter,
            "abstol": solver_tol,
            "reltol": solver_tol,
            "feastol": solver_tol,
        }
        try:
            result = solvers.qp(
                matrix(np.eye(d)), matrix(-vx0), matrix(mat_g), matrix(vh), options=options
            )
        except (ArithmeticError, ValueError) as error:
            raise ValueError(f"CVXOPT không giải được bài toán QP: {error}") from error
        if result["status"] != "optimal":
            raise ValueError(f"CVXOPT không trả nghiệm tối ưu: {result['status']}.")

        x = np.asarray(result["x"], dtype=np.float64).ravel()
        distance = vec_norm_2(x - vx0)
        return {
            "x_opt": x,
            "distance": distance,
            "history_f": np.array([0.5 * distance**2]),
            "converged": True,
            "n_iter": result["iterations"],
        }

    if method == "frank_wolfe":
        # Tìm một điểm chấp nhận được khởi đầu bằng solve_lp với bounds tự do (None, None)
        free_bounds = [(None, None)] * d
        init_res = solve_lp(np.zeros(d), A_ub=mat_g, b_ub=vh, bounds=free_bounds)
        x = init_res["x"]
        history_f: list[float] = [0.5 * vec_norm_2(x - vx0) ** 2]
        converged = False
        n_iter = 0
        for step in range(max_iter):
            grad = x - vx0
            lmo = solve_lp(grad, A_ub=mat_g, b_ub=vh, bounds=free_bounds)
            s = lmo["x"]
            diff = s - x
            gap = inner_product(-grad, diff)
            if gap <= tol:
                converged = True
                break
            denom = inner_product(diff, diff)
            gamma = float(np.clip(gap / denom, 0.0, 1.0)) if denom > 1e-15 else 0.0
            x = x + gamma * diff
            n_iter = step + 1
            history_f.append(0.5 * vec_norm_2(x - vx0) ** 2)
        return {
            "x_opt": x,
            "distance": vec_norm_2(x - vx0),
            "history_f": np.array(history_f, dtype=np.float64),
            "converged": converged,
            "n_iter": n_iter,
        }

    if method != "projected_gd":
        raise ValueError("method phải là 'projected_gd', 'frank_wolfe' hoặc 'cvxopt'.")

    # Thuật toán chiếu Dykstra lên giao các nửa không gian {x : g_i^T x <= h_i}
    x = vx0.copy()
    increments = np.zeros((m, d), dtype=np.float64)
    history_f = [0.5 * vec_norm_2(x - vx0) ** 2]
    converged = False
    n_iter = 0

    for step in range(max_iter):
        x_prev = x.copy()
        for i in range(m):
            y = x + increments[i]
            g_i = mat_g[i]
            g_sq = inner_product(g_i, g_i)
            viol = inner_product(g_i, y) - float(vh[i])
            if viol > 0.0 and g_sq > 1e-15:
                x_new = y - (viol / g_sq) * g_i
            else:
                x_new = y
            increments[i] = y - x_new
            x = x_new

        n_iter = step + 1
        history_f.append(0.5 * vec_norm_2(x - vx0) ** 2)
        max_viol = float(np.max(mat_mul(mat_g, x.reshape(d, 1)).ravel() - vh))
        if max_viol <= tol and vec_norm_2(x - x_prev) <= tol:
            converged = True
            break

    return {
        "x_opt": x,
        "distance": vec_norm_2(x - vx0),
        "history_f": np.array(history_f, dtype=np.float64),
        "converged": converged,
        "n_iter": n_iter,
    }
