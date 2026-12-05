"use strict";

/* Bộ giải toán học phía trình duyệt (client-side) cho chế độ tĩnh GitHub Pages.
 * Khớp 1-1 công thức và cấu trúc JSON đầu ra với app/runners.py & src/mlmath/.
 */
(function () {
  function fmtNum(v) {
    return Number(Number(v).toPrecision(6)).toString();
  }

  function makeTable(title, columns, rows) {
    return {title, columns, rows};
  }

  function makeMatrix(title, mat) {
    const cols = mat[0].map((_, i) => "Cột " + (i + 1));
    return makeTable(title, cols, mat);
  }

  function cloneMat(A) {
    return A.map(row => row.map(Number));
  }

  // --- Chương I: RREF, det, inverse, solve_linear_gj ---
  function rrefJS(A, tol = 1e-12) {
    const R = cloneMat(A);
    const rows = R.length;
    const cols = R[0].length;
    const pivots = [];
    let pr = 0;
    for (let c = 0; c < cols && pr < rows; c += 1) {
      let best = pr;
      let maxAbs = Math.abs(R[pr][c]);
      for (let r = pr + 1; r < rows; r += 1) {
        const cand = Math.abs(R[r][c]);
        if (cand > maxAbs) { maxAbs = cand; best = r; }
      }
      if (maxAbs <= tol) continue;
      if (best !== pr) { const tmp = R[pr]; R[pr] = R[best]; R[best] = tmp; }
      const pv = R[pr][c];
      for (let j = c; j < cols; j += 1) R[pr][j] /= pv;
      R[pr][c] = 1;
      for (let r = 0; r < rows; r += 1) {
        if (r !== pr && Math.abs(R[r][c]) > tol) {
          const factor = R[r][c];
          for (let j = c; j < cols; j += 1) R[r][j] -= factor * R[pr][j];
          R[r][c] = 0;
        }
      }
      pivots.push(c);
      pr += 1;
    }
    return {R, pivots};
  }

  function detTriangularJS(A, tol = 1e-12) {
    const u = cloneMat(A);
    const n = u.length;
    let sign = 1;
    let det = 1;
    for (let k = 0; k < n; k += 1) {
      let pr = k;
      let maxAbs = Math.abs(u[k][k]);
      for (let r = k + 1; r < n; r += 1) {
        const cand = Math.abs(u[r][k]);
        if (cand > maxAbs) { maxAbs = cand; pr = r; }
      }
      if (maxAbs <= tol) return 0;
      if (pr !== k) { const tmp = u[k]; u[k] = u[pr]; u[pr] = tmp; sign = -sign; }
      const pv = u[k][k];
      det *= pv;
      for (let i = k + 1; i < n; i += 1) {
        const factor = u[i][k] / pv;
        for (let j = k; j < n; j += 1) u[i][j] -= factor * u[k][j];
        u[i][k] = 0;
      }
    }
    return sign * det;
  }

  function inverseGJ(A, tol = 1e-12) {
    const n = A.length;
    const aug = A.map((row, i) => [...row, ...Array.from({length: n}, (_, j) => (i === j ? 1 : 0))]);
    const {R, pivots} = rrefJS(aug, tol);
    if (pivots.length < n || pivots.some((c, i) => c !== i)) return null;
    return R.map(row => row.slice(n));
  }

  function solveLinearGJ(A, b, tol = 1e-12) {
    const m = A.length;
    const n = A[0].length;
    const aug = A.map((row, i) => [...row, b[i]]);
    const {R, pivots} = rrefJS(aug, tol);
    const rankAb = pivots.length;
    const pivA = pivots.filter(c => c < n);
    const rankA = pivA.length;
    if (pivots.includes(n)) {
      return {status: "inconsistent", solution: null, rankA, rankAb, R};
    }
    if (rankA === n) {
      return {status: "unique", solution: Array.from({length: n}, (_, i) => R[i][n]), rankA, rankAb, R};
    }
    const sol = Array(n).fill(0);
    pivA.forEach((col, row) => { sol[col] = R[row][n]; });
    return {status: "infinite", solution: sol, rankA, rankAb, R};
  }

  function lineSegmentInBox(a, b, c, lo, hi) {
    const pts = [];
    if (Math.abs(b) > 1e-12) {
      for (const x of [lo, hi]) {
        const y = (c - a * x) / b;
        if (y >= lo - 1e-9 && y <= hi + 1e-9) pts.push([x, y]);
      }
    }
    if (Math.abs(a) > 1e-12) {
      for (const y of [lo, hi]) {
        const x = (c - b * y) / a;
        if (x >= lo - 1e-9 && x <= hi + 1e-9) pts.push([x, y]);
      }
    }
    const unique = [];
    for (const p of pts) {
      if (!unique.some(q => Math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-6)) unique.push(p);
    }
    return unique.slice(0, 2);
  }

  function simMatrixParam({m, scale = 1}) {
    const A = [
      [scale, scale, scale * m],
      [scale, scale * m, scale],
      [scale * m, scale, scale],
    ];
    const detVal = detTriangularJS(A);
    const {R, pivots} = rrefJS(A);
    const rk = pivots.length;
    const invertible = Math.abs(detVal) > 1e-9;
    const tables = [makeMatrix("Ma trận A(m)", A)];
    let checkErr = "Suy biến";
    if (invertible) {
      const inv = inverseGJ(A);
      let maxErr = 0;
      for (let i = 0; i < 3; i += 1) {
        for (let j = 0; j < 3; j += 1) {
          let s = 0;
          for (let k = 0; k < 3; k += 1) s += A[i][k] * inv[k][j];
          maxErr = Math.max(maxErr, Math.abs(s - (i === j ? 1 : 0)));
        }
      }
      checkErr = maxErr;
      tables.push(makeMatrix("Ma trận nghịch đảo A⁻¹(m)", inv));
    } else {
      tables.push(makeMatrix("Dạng bậc thang rút gọn RREF (cột pivot: [" + pivots.join(", ") + "])", R));
    }
    return {
      metrics: [
        {label: "Định thức det(A)", value: detVal},
        {label: "Hạng rank(A)", value: rk},
        {label: "Khả nghịch", value: invertible},
        {label: "Sai số ‖A·A⁻¹ − I‖∞", value: checkErr},
      ],
      tables,
    };
  }

  function simLinearSystem2x2({a11, a12, b1, a21, a22, b2}) {
    const A = [[a11, a12], [a21, a22]];
    const b = [b1, b2];
    const detVal = detTriangularJS(A);
    const info = solveLinearGJ(A, b);
    const statusMap = {unique: "Nghiệm duy nhất", infinite: "Vô số nghiệm", inconsistent: "Vô nghiệm"};
    let span = 6;
    if (info.solution) span = Math.max(6, Math.max(Math.abs(info.solution[0]), Math.abs(info.solution[1])) + 3);
    span = Math.min(span, 30);
    const lo = -span;
    const hi = span;
    const paths = [];
    const seg1 = lineSegmentInBox(a11, a12, b1, lo, hi);
    const seg2 = lineSegmentInBox(a21, a22, b2, lo, hi);
    if (seg1.length === 2) paths.push({label: `PT 1: ${fmtNum(a11)}x₁ + ${fmtNum(a12)}x₂ = ${fmtNum(b1)}`, points: seg1, style: "first"});
    if (seg2.length === 2) paths.push({label: `PT 2: ${fmtNum(a21)}x₁ + ${fmtNum(a22)}x₂ = ${fmtNum(b2)}`, points: seg2, style: "second"});
    const points = [];
    if (info.status === "unique" && info.solution) {
      points.push({
        x: info.solution[0],
        y: info.solution[1],
        label: `Giao điểm (${info.solution[0].toFixed(2)}; ${info.solution[1].toFixed(2)})`,
        style: "sage",
      });
    }
    return {
      metrics: [
        {label: "Trạng thái hệ", value: statusMap[info.status]},
        {label: "Định thức det(A)", value: detVal},
        {label: "Hạng A / Hạng [A|b]", value: `${info.rankA} / ${info.rankAb}`},
        {label: "Nghiệm (x₁; x₂)", value: info.solution || "Không có"},
      ],
      planePlot: {
        title: "Hình học hai phương trình trong ℝ²",
        xLabel: "x₁",
        yLabel: "x₂",
        bounds: [lo, hi, lo, hi],
        paths,
        points,
        note: "Hai đường cắt nhau ↔ nghiệm duy nhất; song song ↔ vô nghiệm; trùng nhau ↔ vô số nghiệm.",
      },
      tables: [makeTable("Dạng bậc thang rút gọn RREF của [A | b]", ["x₁", "x₂", "Vế phải b"], info.R)],
    };
  }

  // --- Chương II: Chuẩn l_p & Chéo hóa 2x2 ---
  function normP(v, p) {
    const m = Math.max(...v.map(Math.abs));
    if (m === 0) return 0;
    let sum = 0;
    for (const x of v) sum += Math.pow(Math.abs(x) / m, p);
    return m * Math.pow(sum, 1 / p);
  }

  function simNormBalls({p, x1, x2}) {
    const vx = [x1, x2];
    const n1 = normP(vx, 1);
    const n2 = normP(vx, 2);
    const npVal = normP(vx, p);
    const ninf = Math.max(Math.abs(x1), Math.abs(x2));
    const ballPts = [];
    for (let i = 0; i <= 180; i += 1) {
      const th = (2 * Math.PI * i) / 180;
      const u = [Math.cos(th), Math.sin(th)];
      const rad = normP(u, p);
      ballPts.push([u[0] / rad, u[1] / rad]);
    }
    const lim = Math.max(1.6, Math.abs(x1) + 0.5, Math.abs(x2) + 0.5);
    return {
      metrics: [
        {label: `Chuẩn ‖x‖_p (p=${fmtNum(p)})`, value: npVal},
        {label: "Chuẩn Euclid ‖x‖₂", value: n2},
        {label: "Chuẩn ‖x‖₁", value: n1},
        {label: "Chuẩn ‖x‖∞", value: ninf},
        {label: "Trong hình cầu đơn vị", value: npVal <= 1 + 1e-12},
      ],
      planePlot: {
        title: `Hình cầu đơn vị ‖u‖_p ≤ 1 (p = ${fmtNum(p)}) và vector x`,
        xLabel: "x₁",
        yLabel: "x₂",
        bounds: [-lim, lim, -lim, lim],
        shapes: [{points: ballPts, closed: true, style: "fill"}],
        vectors: [{from: [0, 0], to: [x1, x2], label: `x = (${fmtNum(x1)}; ${fmtNum(x2)})`, style: "second"}],
        points: [{x: x1, y: x2, label: "", style: "second"}],
        note: "Thử p = 1 (hình thoi), p = 2 (hình tròn), p = 4 và p = 20 (tiến dần về hình vuông chuẩn ℓ∞).",
      },
      tables: [makeTable("So sánh các chuẩn trên cùng vector x", ["Chuẩn", "Giá trị", "Thuộc hình cầu đơn vị?"], [
        ["ℓ₁ (Manhattan)", n1, n1 <= 1 + 1e-12],
        ["ℓ₂ (Euclid)", n2, n2 <= 1 + 1e-12],
        [`ℓ_p (p = ${fmtNum(p)})`, npVal, npVal <= 1 + 1e-12],
        ["ℓ∞ (Chebyshev)", ninf, ninf <= 1 + 1e-12],
      ])],
    };
  }

  function symEigen2x2(a, b, c) {
    // Phép quay Jacobi chính xác 1 bước cho ma trận đối xứng 2x2
    let lam1, lam2, v1, v2;
    if (Math.abs(b) <= 1e-14) {
      if (a >= c) { lam1 = a; lam2 = c; v1 = [1, 0]; v2 = [0, 1]; }
      else { lam1 = c; lam2 = a; v1 = [0, 1]; v2 = [1, 0]; }
    } else {
      const tr = a + c;
      const disc = Math.hypot(a - c, 2 * b);
      lam1 = 0.5 * (tr + disc);
      lam2 = 0.5 * (tr - disc);
      const u1 = [b, lam1 - a];
      const n1 = Math.hypot(u1[0], u1[1]);
      v1 = [u1[0] / n1, u1[1] / n1];
      v2 = [-v1[1], v1[0]];
    }
    return {
      evals: [lam1, lam2],
      P: [[v1[0], v2[0]], [v1[1], v2[1]]],
    };
  }

  function simEigen2x2({a, b, c, power}) {
    const {evals, P} = symEigen2x2(a, b, c);
    const detVal = a * c - b * b;
    const trVal = a + c;
    const isPd = a > 1e-12 && detVal > 1e-12;
    const k = Math.round(power);
    const d0 = Math.pow(evals[0], k);
    const d1 = Math.pow(evals[1], k);
    const Apow = [
      [P[0][0] * P[0][0] * d0 + P[0][1] * P[0][1] * d1, P[0][0] * P[1][0] * d0 + P[0][1] * P[1][1] * d1],
      [P[1][0] * P[0][0] * d0 + P[1][1] * P[0][1] * d1, P[1][0] * P[1][0] * d0 + P[1][1] * P[1][1] * d1],
    ];
    const circlePts = [];
    const imagePts = [];
    for (let i = 0; i <= 120; i += 1) {
      const t = (2 * Math.PI * i) / 120;
      const cx = Math.cos(t);
      const cy = Math.sin(t);
      circlePts.push([cx, cy]);
      imagePts.push([a * cx + b * cy, b * cx + c * cy]);
    }
    const maxR = Math.min(18, Math.max(1.5, Math.max(Math.abs(evals[0]), Math.abs(evals[1])) + 0.8));
    const clampS = val => Math.max(-maxR * 0.85, Math.min(maxR * 0.85, val));
    const s1 = clampS(evals[0]);
    const s2 = clampS(evals[1]);
    const tables = [
      makeMatrix("Ma trận trực giao P (các cột là vector riêng)", P),
      makeMatrix(`Lũy thừa A^${k} = P D^${k} Pᵀ`, Apow),
    ];
    if (isPd) {
      const l11 = Math.sqrt(a);
      const l21 = b / l11;
      const l22 = Math.sqrt(c - l21 * l21);
      tables.splice(1, 0, makeMatrix("Nhân tử Cholesky L (A = L Lᵀ)", [[l11, 0], [l21, l22]]));
    }
    return {
      metrics: [
        {label: "Trị riêng (λ₁; λ₂)", value: evals},
        {label: "Vết tr(A) = λ₁ + λ₂", value: trVal},
        {label: "Định thức det(A) = λ₁λ₂", value: detVal},
        {label: "Xác định dương (Sylvester)", value: isPd},
      ],
      planePlot: {
        title: "Ảnh vòng tròn đơn vị qua A và hai trục vector riêng trực giao",
        xLabel: "x₁",
        yLabel: "x₂",
        bounds: [-maxR, maxR, -maxR, maxR],
        shapes: [
          {points: circlePts, closed: true, style: "subtle"},
          {points: imagePts, closed: true, style: "fill"},
        ],
        vectors: [
          {from: [0, 0], to: [P[0][0] * s1, P[1][0] * s1], label: `λ₁=${evals[0].toFixed(2)}`, style: "sage"},
          {from: [0, 0], to: [P[0][1] * s2, P[1][1] * s2], label: `λ₂=${evals[1].toFixed(2)}`, style: "second"},
        ],
        note: "Ma trận đối xứng luôn có 2 vector riêng vuông góc nhau; ảnh vòng tròn đơn vị là elip có bán trục |λ₁|, |λ₂|.",
      },
      tables,
    };
  }

  // --- Chương III: Taylor bậc 1 & bậc 2 ---
  function simTaylorApprox({fn, x0, dx}) {
    const specs = {
      exp: ["eˣ", x => Math.exp(x), x => Math.exp(x), x => Math.exp(x)],
      sin: ["sin(x)", x => Math.sin(x), x => Math.cos(x), x => -Math.sin(x)],
      poly: ["x³ − 2x", x => x * x * x - 2 * x, x => 3 * x * x - 2, x => 6 * x],
      log: ["ln(1 + x²)", x => Math.log(1 + x * x), x => (2 * x) / (1 + x * x), x => (2 - 2 * x * x) / Math.pow(1 + x * x, 2)],
    };
    const [label, f, df, d2f] = specs[fn] || specs.exp;
    const xEval = x0 + dx;
    const f0 = f(x0);
    const g0 = df(x0);
    const h0 = d2f(x0);
    const fExact = f(xEval);
    const t1 = f0 + g0 * dx;
    const t2 = f0 + g0 * dx + 0.5 * h0 * dx * dx;
    const err1 = Math.abs(fExact - t1);
    const err2 = Math.abs(fExact - t2);

    const halfSpan = Math.max(1.8, Math.abs(dx) + 0.9);
    const xLo = x0 - halfSpan;
    const xHi = x0 + halfSpan;
    const fPts = [];
    const t1Pts = [];
    const t2Pts = [];
    let yMin = Math.min(t1, t2);
    let yMax = Math.max(t1, t2);
    for (let i = 0; i <= 120; i += 1) {
      const x = xLo + ((xHi - xLo) * i) / 120;
      const d = x - x0;
      const fv = f(x);
      fPts.push([x, fv]);
      t1Pts.push([x, f0 + g0 * d]);
      t2Pts.push([x, f0 + g0 * d + 0.5 * h0 * d * d]);
      if (fv < yMin) yMin = fv;
      if (fv > yMax) yMax = fv;
    }
    const pad = Math.max(0.5, 0.16 * (yMax - yMin));
    return {
      metrics: [
        {label: `Giá trị đúng ${label}`, value: fExact},
        {label: "Taylor bậc 1 (T₁)", value: t1},
        {label: "Taylor bậc 2 (T₂)", value: t2},
        {label: "Sai số |f − T₁|", value: err1},
        {label: "Sai số |f − T₂|", value: err2},
      ],
      curvePlot: {
        title: `So sánh ${label} với T₁(x) và T₂(x) quanh x₀ = ${fmtNum(x0)}`,
        xLabel: "x",
        yLabel: "y",
        xRange: [xLo, xHi],
        yRange: [yMin - pad, yMax + pad],
        curves: [
          {label: `Hàm gốc ${label}`, points: fPts, style: "first"},
          {label: "Taylor bậc 1 (tiếp tuyến)", points: t1Pts, style: "second"},
          {label: "Taylor bậc 2 (parabol)", points: t2Pts, style: "sage"},
        ],
        vlines: [
          {x: x0, label: `x₀=${fmtNum(x0)}`, style: "subtle"},
          {x: xEval, label: `x=${fmtNum(xEval)}`, style: "ref"},
        ],
        points: [
          {x: x0, y: f0, label: "x₀", style: "first"},
          {x: xEval, y: fExact, label: "f(x)", style: "sage"},
        ],
        note: "Giảm |Δx| đi một nửa: sai số T₁ giảm khoảng 4 lần (O(Δx²)), còn sai số T₂ giảm khoảng 8 lần (O(Δx³)).",
      },
      tables: [makeTable("Chi tiết khai triển tại x = x₀ + Δx", ["Xấp xỉ", "Giá trị", "Sai số tuyệt đối"], [
        ["Giá trị đúng f(x)", fExact, 0],
        ["Taylor bậc 1: f(x₀) + f′(x₀)Δx", t1, err1],
        ["Taylor bậc 2: T₁ + ½f″(x₀)Δx²", t2, err2],
      ])],
    };
  }

  // --- Chương IV: Xét nghiệm y tế Bayes ---
  function simBayesDiagnostic({prevalence, sensitivity, specificity}) {
    const pDis = prevalence / 100;
    const sens = sensitivity / 100;
    const spec = specificity / 100;
    const pPos = pDis * sens + (1 - pDis) * (1 - spec);
    const pNeg = 1 - pPos;
    const postDisPos = (pDis * sens) / pPos;
    const postHealthyNeg = ((1 - pDis) * spec) / pNeg;
    const pop = 10000;
    const tp = Math.round(pop * pDis * sens * 10) / 10;
    const fn = Math.round(pop * pDis * (1 - sens) * 10) / 10;
    const fp = Math.round(pop * (1 - pDis) * (1 - spec) * 10) / 10;
    const tn = Math.round(pop * (1 - pDis) * spec * 10) / 10;
    const curvePts = [];
    for (let i = 0; i < 100; i += 1) {
      const pv = 0.1 + (49.9 * i) / 99;
      const pr = pv / 100;
      const post = (pr * sens) / (pr * sens + (1 - pr) * (1 - spec));
      curvePts.push([pv, 100 * post]);
    }
    return {
      metrics: [
        {label: "P(Bệnh | Dương tính) (%)", value: 100 * postDisPos},
        {label: "P(Khỏe | Âm tính) (%)", value: 100 * postHealthyNeg},
        {label: "Tỷ lệ dương tính chung P(+) (%)", value: 100 * pPos},
        {label: "Dương tính giả / 10.000 người", value: fp},
      ],
      curvePlot: {
        title: "Xác suất hậu nghiệm P(Bệnh | +) theo tỷ lệ mắc bệnh trong cộng đồng",
        xLabel: "Tỷ lệ mắc bệnh (%)",
        yLabel: "P(Bệnh | +) (%)",
        xRange: [0, 50],
        yRange: [0, 100],
        curves: [{label: "Đường cong Bayes P(Bệnh | +)", points: curvePts, style: "sage"}],
        vlines: [{x: prevalence, label: `${fmtNum(prevalence)}%`, style: "ref"}],
        points: [{x: prevalence, y: 100 * postDisPos, label: `${(100 * postDisPos).toFixed(1)}%`, style: "second"}],
        note: "Khi bệnh hiếm (1%), số người khỏe rất đông nên dù độ đặc hiệu 96%, dương tính giả vẫn áp đảo dương tính thật.",
      },
      tables: [makeTable("Phân rã trên quần thể giả định 10.000 người", ["Nhóm thực tế", "Dương tính (+)", "Âm tính (−)", "Tổng"], [
        ["Mắc bệnh", tp, fn, Math.round((tp + fn) * 10) / 10],
        ["Khỏe mạnh", fp, tn, Math.round((fp + tn) * 10) / 10],
        ["Tổng cộng", Math.round((tp + fp) * 10) / 10, Math.round((fn + tn) * 10) / 10, 10000],
      ])],
    };
  }

  // --- Chương V: Quỹ đạo Gradient Descent & Newton ---
  function simGdContour({lr, momentum, x1, x2, kappa}) {
    const a00 = kappa;
    const a01 = 1;
    const a11 = 1.5;
    const b0 = 4;
    const b1 = 1;
    const f = x => 0.5 * (a00 * x[0] * x[0] + 2 * a01 * x[0] * x[1] + a11 * x[1] * x[1]) - (b0 * x[0] + b1 * x[1]);
    const grad = x => [a00 * x[0] + a01 * x[1] - b0, a01 * x[0] + a11 * x[1] - b1];
    const detA = a00 * a11 - a01 * a01;
    const xStar = [(a11 * b0 - a01 * b1) / detA, (-a01 * b0 + a00 * b1) / detA];
    const fStar = f(xStar);
    const x0 = [x1, x2];
    const f0 = f(x0);

    function runGD(opts) {
      let x = [...x0];
      let v = [0, 0];
      const hx = [[...x]];
      let converged = false;
      let nIter = 0;
      for (let step = 0; step < 120; step += 1) {
        const g = grad(x);
        const gn = Math.hypot(g[0], g[1]);
        if (gn <= 1e-6) { converged = true; break; }
        let eta = opts.lr;
        if (opts.backtracking) {
          eta = Math.max(1, opts.lr);
          const fx = f(x);
          const gsq = gn * gn;
          while (eta > 1e-12) {
            const cand = [x[0] - eta * g[0], x[1] - eta * g[1]];
            if (f(cand) <= fx - 0.3 * eta * gsq) break;
            eta *= 0.8;
          }
        }
        let next;
        if (opts.momentum > 0 && !opts.backtracking) {
          v = [opts.momentum * v[0] - eta * g[0], opts.momentum * v[1] - eta * g[1]];
          next = [x[0] + v[0], x[1] + v[1]];
        } else {
          next = [x[0] - eta * g[0], x[1] - eta * g[1]];
        }
        nIter = step + 1;
        if (!Number.isFinite(next[0]) || !Number.isFinite(next[1]) || Math.max(Math.abs(next[0]), Math.abs(next[1])) > 1e12) {
          break;
        }
        x = next;
        hx.push([...x]);
      }
      if (!converged) {
        const gf = grad(x);
        if (Math.hypot(gf[0], gf[1]) <= 1e-6) converged = true;
      }
      return {xOpt: x, fOpt: f(x), hx, converged, nIter};
    }

    const resConst = runGD({lr, momentum: 0, backtracking: false});
    const resMom = runGD({lr, momentum, backtracking: false});
    const resBt = runGD({lr: Math.max(0.5, lr), momentum: 0, backtracking: true});
    // Newton cho hàm toàn phương giải chính xác A d = -g -> 1 bước
    const g0 = grad(x0);
    const resNt = Math.hypot(g0[0], g0[1]) <= 1e-8
      ? {xOpt: [...x0], fOpt: f0, hx: [[...x0]], converged: true, nIter: 0}
      : {xOpt: [...xStar], fOpt: fStar, hx: [[...x0], [...xStar]], converged: true, nIter: 1};

    const lim = Math.min(8, Math.max(3.2, Math.abs(x1) + 0.8, Math.abs(x2) + 0.8, Math.max(Math.abs(xStar[0]), Math.abs(xStar[1])) + 1.2));
    const clipPath = hx => {
      const out = [];
      for (const p of hx.slice(0, 60)) {
        if (Math.abs(p[0]) <= lim * 1.4 && Math.abs(p[1]) <= lim * 1.4) out.push(p);
        else break;
      }
      return out;
    };

    const {evals, P} = symEigen2x2(a00, a01, a11);
    const baseDelta = Math.max(0.5, f0 - fStar);
    const contours = [0.08, 0.25, 0.55, 1.0, 1.6].map(ratio => {
      const lv = baseDelta * ratio;
      const r1 = Math.sqrt((2 * lv) / evals[0]);
      const r2 = Math.sqrt((2 * lv) / evals[1]);
      const ring = [];
      for (let i = 0; i <= 96; i += 1) {
        const th = (2 * Math.PI * i) / 96;
        const l0 = r1 * Math.cos(th);
        const l1 = r2 * Math.sin(th);
        ring.push([xStar[0] + P[0][0] * l0 + P[0][1] * l1, xStar[1] + P[1][0] * l0 + P[1][1] * l1]);
      }
      return ring;
    });

    const statusText = res => {
      if (res.converged) return "Hội tụ";
      if (!Number.isFinite(res.xOpt[0]) || Math.max(Math.abs(res.xOpt[0]), Math.abs(res.xOpt[1])) > 1e6 || res.fOpt > f0 * 5 + 1e3) {
        return "Phân kỳ";
      }
      return "Chưa hội tụ (hết vòng)";
    };

    const rows = [
      [`GD cố định (η=${fmtNum(lr)})`, resConst],
      [`GD Momentum (γ=${fmtNum(momentum)})`, resMom],
      ["GD Backtracking Armijo", resBt],
      ["Newton bậc 2", resNt],
    ].map(([name, res]) => {
      const err = Number.isFinite(res.xOpt[0]) ? Math.hypot(res.xOpt[0] - xStar[0], res.xOpt[1] - xStar[1]) : Infinity;
      const fVal = Number.isFinite(res.fOpt) && Math.abs(res.fOpt) < 1e15 ? res.fOpt : "Tràn số";
      return [name, res.nIter, fVal, Number.isFinite(err) ? err : "Tràn số", statusText(res)];
    });

    return {
      metrics: [
        {label: "Nghiệm chính xác x*", value: xStar},
        {label: "Giá trị nhỏ nhất f(x*)", value: fStar},
        {label: "Số điều kiện κ(A)", value: evals[0] / evals[1]},
        {label: "Newton hội tụ sau", value: `${resNt.nIter} vòng`},
      ],
      planePlot: {
        title: "Đường đồng mức hàm toàn phương & quỹ đạo hội tụ",
        xLabel: "x₁",
        yLabel: "x₂",
        bounds: [-lim, lim, -lim, lim],
        contours,
        paths: [
          {label: "GD cố định", points: clipPath(resConst.hx), style: "second"},
          {label: "GD Momentum", points: clipPath(resMom.hx), style: "lavender"},
          {label: "GD Armijo", points: clipPath(resBt.hx), style: "first"},
          {label: "Newton", points: clipPath(resNt.hx), style: "sage"},
        ],
        points: [
          {x: x0[0], y: x0[1], label: "x₀", style: "second"},
          {x: xStar[0], y: xStar[1], label: "x*", style: "sage"},
        ],
        note: "Tăng η lên > 0,3 hoặc tăng độ lệch trục κ để xem GD cố định dao động/phân kỳ trong khi Armijo và Newton vẫn hội tụ.",
      },
      tables: [makeTable("So sánh 4 bộ tối ưu trên cùng điểm xuất phát", ["Thuật toán", "Số vòng", "f cuối", "‖x − x*‖₂", "Trạng thái"], rows)],
    };
  }

  // --- Chương VI: MAP Beta–Bernoulli vs MLE ---
  function lgammaJS(z) {
    const p = [
      676.5203681218851, -1259.1392167224028, 771.32342877765313,
      -176.61502916214059, 12.507343278686905, -0.13857109526572012,
      9.9843695780195716e-6, 1.5056327351493116e-7,
    ];
    if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgammaJS(1 - z);
    const zm = z - 1;
    let x = 0.99999999999980993;
    for (let i = 0; i < p.length; i += 1) x += p[i] / (zm + i + 1);
    const t = zm + p.length - 0.5;
    return 0.5 * Math.log(2 * Math.PI) + (zm + 0.5) * Math.log(t) - t + Math.log(x);
  }

  function betaPdfGrid(a, b) {
    const logNorm = lgammaJS(a + b) - lgammaJS(a) - lgammaJS(b);
    const pts = [];
    for (let i = 0; i < 160; i += 1) {
      const x = 0.005 + (0.99 * i) / 159;
      const val = Math.exp(logNorm + (a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x));
      pts.push([x, val]);
    }
    return pts;
  }

  function simMapVsMle({n, successes, alpha, beta}) {
    const nInt = Math.max(1, Math.round(n));
    const mInt = Math.min(Math.max(0, Math.round(successes)), nInt);
    const mleVal = mInt / nInt;
    const denom = nInt + alpha + beta - 2;
    const mapVal = denom > 0 ? Math.max(0, Math.min(1, (mInt + alpha - 1) / denom)) : mleVal;
    const postA = alpha + mInt;
    const postB = beta + (nInt - mInt);
    const postMean = postA / (postA + postB);
    const z975 = 1.959963984540054;
    const se = Math.sqrt((mleVal * (1 - mleVal)) / nInt);
    const lo = Math.max(0, mleVal - z975 * se);
    const hi = Math.min(1, mleVal + z975 * se);

    const priorPts = betaPdfGrid(alpha, beta);
    const postPts = betaPdfGrid(postA, postB);
    let yMax = 1.5;
    for (const pt of priorPts) if (pt[1] > yMax) yMax = pt[1];
    for (const pt of postPts) if (pt[1] > yMax) yMax = pt[1];

    const growthRows = [1, 5, 25, 100].map(mult => {
      const nk = nInt * mult;
      const mk = mInt * mult;
      const mleK = mk / nk;
      const mapK = Math.max(0, Math.min(1, (mk + alpha - 1) / (nk + alpha + beta - 2)));
      return [nk, mk, mleK, mapK, Math.abs(mapK - mleK)];
    });

    return {
      metrics: [
        {label: "MLE (m / n)", value: mleVal},
        {label: `MAP Beta(${fmtNum(alpha)}; ${fmtNum(beta)})`, value: mapVal},
        {label: "Kỳ vọng hậu nghiệm", value: postMean},
        {label: "Độ lệch |MAP − MLE|", value: Math.abs(mapVal - mleVal)},
        {label: "KTC Wald 95%", value: [lo, hi]},
      ],
      curvePlot: {
        title: `Mật độ tiên nghiệm Beta(${fmtNum(alpha)}; ${fmtNum(beta)}) và hậu nghiệm Beta(${fmtNum(postA)}; ${fmtNum(postB)})`,
        xLabel: "Tham số θ",
        yLabel: "Mật độ xác suất",
        xRange: [0, 1],
        yRange: [0, yMax * 1.12],
        curves: [
          {label: `Tiên nghiệm Beta(${fmtNum(alpha)}; ${fmtNum(beta)})`, points: priorPts, style: "second"},
          {label: `Hậu nghiệm Beta(${fmtNum(postA)}; ${fmtNum(postB)})`, points: postPts, style: "sage"},
        ],
        vlines: [
          {x: mleVal, label: `MLE=${mleVal.toFixed(3)}`, style: "first"},
          {x: mapVal, label: `MAP=${mapVal.toFixed(3)}`, style: "ref"},
        ],
        points: [],
        note: `Đã giữ số thành công m = ${mInt} (không vượt quá n = ${nInt}). Tăng n lên lớn sẽ thấy đường hậu nghiệm thu hẹp và đỉnh MAP trùng dần vào vạch MLE.`,
      },
      tables: [makeTable("Hội tụ của MAP về MLE khi nhân cỡ mẫu cùng tỷ lệ", ["Cỡ mẫu", "Thành công", "MLE", "MAP", "|MAP − MLE|"], growthRows)],
    };
  }

  window.StaticSolvers = {
    sim_matrix_param: simMatrixParam,
    sim_linear_system_2x2: simLinearSystem2x2,
    sim_norm_balls: simNormBalls,
    sim_eigen_2x2: simEigen2x2,
    sim_taylor_approx: simTaylorApprox,
    sim_bayes_diagnostic: simBayesDiagnostic,
    sim_gd_contour: simGdContour,
    sim_map_vs_mle: simMapVsMle,
  };
})();
