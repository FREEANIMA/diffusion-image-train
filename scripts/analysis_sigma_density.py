import numpy as np
import sympy as sp
import pyqtgraph as pg

# 밀도 함수 -> 원래 함수로 복원

x = sp.Symbol("x", positive=True)
y, t = sp.symbols("y t", positive=True)


def invert_density(p_expr, y_range=(0, 1)):
    a, b = y_range

    # 1) 정규화 상수
    Z = sp.integrate(p_expr, (t, a, b))
    p_norm = p_expr / Z

    # 2) CDF: F(y) = ∫_a^y p(t) dt
    F = sp.simplify(sp.integrate(p_norm, (t, a, y)))

    # 3) F(y) = x 를 y에 대해 풀기 → f(x)
    f_expr = None
    try:
        sols = sp.solve(sp.Eq(F, x), y)
        # 값이 [a, b] 안에 들어오는 해만 선택 (x=0.5로 검사)
        good = [s for s in sols
                if s.subs(x, 0.5).is_real and a <= float(s.subs(x, 0.5)) <= b]
        if good:
            f_expr = sp.simplify(good[0])
    except Exception:
        pass

    if f_expr is not None:
        f_np = sp.lambdify(x, f_expr, "numpy")
    else:
        # 해석해 실패 → 수치 역함수 (F를 격자에서 계산 후 보간)
        F_np = sp.lambdify(y, F, "numpy")
        yg = np.linspace(a, b, 200_001)
        cdf = F_np(yg) + 0 * yg
        f_np = lambda xx: np.interp(xx, cdf, yg)

    return F, f_expr, f_np


def check(p_expr, f_np, y_range=(0, 1), n=5_000_000, bins=100):
    """f로 뽑은 y의 히스토그램이 목표 p와 맞는지 확인"""
    a, b = y_range
    xs = np.random.default_rng().random(n)
    ys = f_np(xs)
    h, edges = np.histogram(ys, bins=bins, range=(a, b), density=True)
    mid = (edges[:-1] + edges[1:]) / 2

    Z = float(sp.integrate(p_expr, (t, a, b)))
    p_np = sp.lambdify(t, p_expr / Z, "numpy")
    with np.errstate(all="ignore"):
        th = p_np(mid) + 0 * mid
    # 발산하는 끝 칸을 빼고 상대오차 확인
    err = np.abs(h[2:-2] - th[2:-2]) / th[2:-2]
    return mid, h, th, err.mean()

def show_results(cases, y_range=(0, 1)):
    app = pg.mkQApp("inverse density")
    win = pg.GraphicsLayoutWidget(title="inverse density")
    win.resize(1200, 280 * len(cases))

    xs = np.linspace(0, 1, 1000)
    dash = pg.QtCore.Qt.PenStyle.DashLine

    for row, (name, p_expr) in enumerate(cases):
        F, f_expr, f_np = invert_density(p_expr, y_range)
        mid, h, th, err = check(p_expr, f_np, y_range)

        # 왼쪽: f(x)
        p1 = win.addPlot(row=row, col=0, title=f"f(x)   (목표 p(y) = {name})")
        p1.showGrid(x=True, y=True, alpha=0.3)
        p1.setLabel("bottom", "x")
        p1.setLabel("left", "y = f(x)")
        p1.plot(xs, f_np(xs) + 0 * xs, pen=pg.mkPen("c", width=2))

        # 오른쪽: 생성된 y 분포 vs 목표 밀도
        p2 = win.addPlot(row=row, col=1, title=f"y 분포 vs 목표   (평균 상대오차 {err:.4f})")
        p2.showGrid(x=True, y=True, alpha=0.3)
        p2.setLabel("bottom", "y")
        p2.setLabel("left", "density")
        p2.addLegend()
        p2.plot(mid, h, pen=pg.mkPen("y", width=2), name="생성된 y")
        p2.plot(mid, th, pen=pg.mkPen("w", width=1, style=dash), name="목표 p(y)")
        p2.setYRange(0, min(float(np.nanmax(th[2:-2])) * 1.5, 10))  # 발산 끝점 잘라서 표시

    win.show()
    app.exec()


if __name__ == "__main__":
    a = 0.7
    b = 1
    c = 2
    # 원하는 밀도 함수 집어넣기
    cases = [
        (f"sin(π({a} + t * {b})/{c})", sp.sin(sp.pi* (a + t * b) /c)),
    ]

    for name, p_expr in cases:
        F, f_expr, f_np = invert_density(p_expr)
        print(f"[p(y) = {name}]")
        print("  CDF F(y) =", F)
        print("  f(x)     =", f_expr if f_expr is not None else "(해석해 없음 → 수치 역함수 사용)")
        _, _, _, err = check(p_expr, f_np)
        print(f"  검증: 평균 상대오차 = {err:.4f}\n")

    show_results([
        (f"sin(π({a} + t * {b})/{c})", sp.sin(sp.pi* (a + t * b) /c)),
    ])