import signal
import threading
import queue
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from dataclasses import dataclass, field

NB = 10000
bins = np.linspace(0, 1, NB)


@dataclass
class BatchInfo:
    X_COUNT: np.ndarray = field(default_factory=lambda: np.zeros(NB, dtype=np.int64))
    Y_COUNT: np.ndarray = field(default_factory=lambda: np.zeros(NB, dtype=np.int64))


def to_idx(v):
    return np.clip(np.rint(v * (NB - 1)).astype(np.int64), 0, NB - 1)

# 기울기 크기가 클수록 밀도 자아짐 -> 갯수 감소
# 기울기가 작을수록 밀도 커짐 -> 겟수 증가
def caculate(ram_q, stop_event, batch, shift, width, lock):
    while not stop_event.is_set():
        try:
            x = ram_q.get(timeout=1)
        except queue.Empty:
            continue

        y = 1.27323954473516 * np.arccos(0.418659737537428 - 0.764776794614921*x) - 1.45
        y = np.clip(y, 0.001, 0.999)
        cx = np.bincount(to_idx(x), minlength=NB)
        cy = np.bincount(to_idx(y), minlength=NB)
        with lock:
            batch.X_COUNT += cx
            batch.Y_COUNT += cy

def make_chunk(B, width, ram_q, stop_event):
    rng = np.random.default_rng()
    while not stop_event.is_set():
        x = rng.uniform(0, width, B).astype(np.float32)
        try:
            ram_q.put(x, timeout=1)
        except queue.Full:
            continue

def make_plot(title, color):
    plot = pg.PlotWidget(title=title)
    plot.setLabel("bottom", "bin value")
    plot.setLabel("left", "count")
    plot.showGrid(x=True, y=True, alpha=0.3)
    curve = plot.plot(bins, np.zeros(NB), pen=color)
    plot.resize(900, 350)
    plot.show()
    return plot, curve

def run_gui(batch, stop_event, lock, interval_ms=300, groups=200):
    app = pg.mkQApp("distribution")

    xs = bins.reshape(groups, -1).mean(axis=1)

    def make_plot(title, color):
        p = pg.PlotWidget(title=title)
        p.setLabel("bottom", "bin value")
        p.setLabel("left", "count")
        p.showGrid(x=True, y=True, alpha=0.3)
        c = p.plot(xs, np.zeros(groups), pen=pg.mkPen(color, width=2))
        return p, c

    plot_x, curve_x = make_plot("x 분포", "r")
    plot_y, curve_y = make_plot("y 분포 (y = x*x)", "y")

    win = QtWidgets.QWidget()
    win.setWindowTitle("distribution")
    layout = QtWidgets.QHBoxLayout(win)
    layout.addWidget(plot_x)
    layout.addWidget(plot_y)
    win.resize(1400, 500)
    win.show()

    def group(c):
        return c.reshape(groups, -1).sum(axis=1)

    def update():
        with lock:
            cx = batch.X_COUNT.copy()
            cy = batch.Y_COUNT.copy()
        assert cx.sum() == cy.sum(), f"총합 불일치: {cx.sum()} vs {cy.sum()}"
        cx = batch.X_COUNT.copy()
        cy = batch.Y_COUNT.copy()
        curve_x.setData(xs, group(cx))
        curve_y.setData(xs, group(cy))
        plot_x.setTitle(f"x 분포   samples: {cx.sum():,}")
        plot_y.setTitle(f"y = x*x 분포   samples: {cy.sum():,}")

    timer = QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(interval_ms)

    signal.signal(signal.SIGINT, lambda *a: app.quit())
    wake = QtCore.QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(200)

    app.aboutToQuit.connect(stop_event.set)
    app.exec()

if __name__ == "__main__":
    batch = BatchInfo()
    shift = 2.0
    width = 1
    B = 32
    lock = threading.Lock()

    ram_q = queue.Queue(maxsize=64)
    stop_event = threading.Event()

    threads = [
        threading.Thread(target=make_chunk, args=(B, width, ram_q, stop_event), daemon=True),
        threading.Thread(target=caculate, args=(ram_q, stop_event, batch, shift, width, lock), daemon=True),
    ]
    for t in threads:
        t.start()
    try:
        run_gui(batch, stop_event, lock)
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=5)