"""Graph digitiser window: load a picture of a graph, calibrate both axes, click the data."""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ..analysis.digitize import Axis, to_data
from .dialogs import ask

STEPS = ["Click a labelled mark on the X axis (first reference).", "Click a second labelled mark on the X axis.",
         "Click a labelled mark on the Y axis (first reference).", "Click a second labelled mark on the Y axis.",
         "Click each data point. Right-click removes the last one. Then press Finish."]


class Digitizer(QDialog):
    def __init__(self, main, image_path):
        super().__init__(main)
        import matplotlib.image as mpimg
        self.main = main
        self.setWindowTitle("Graph Digitizer")
        self.resize(980, 760)
        self.img = mpimg.imread(image_path)
        self.refs, self.points, self.xaxis, self.yaxis = [], [], None, None
        self.fig = Figure()
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.help = QLabel()
        self.finish = QPushButton("Finish: send points to a workbook")
        self.finish.setEnabled(False)
        self.finish.clicked.connect(self.done_points)
        restart = QPushButton("Start over")
        restart.clicked.connect(self.restart)
        lay = QVBoxLayout(self)
        lay.addWidget(self.help)
        lay.addWidget(self.canvas, 1)
        row = QHBoxLayout()
        row.addWidget(restart)
        row.addStretch()
        row.addWidget(self.finish)
        lay.addLayout(row)
        self.canvas.mpl_connect("button_press_event", self.click)
        self.restart()

    def restart(self):
        self.refs, self.points, self.xaxis, self.yaxis = [], [], None, None
        self.finish.setEnabled(False)
        self.redraw()

    def step(self):
        return min(len(self.refs), 4)

    def redraw(self):
        self.ax.clear()
        self.ax.imshow(self.img)
        self.ax.set_axis_off()
        for k, (px, py) in enumerate(self.refs):
            self.ax.plot(px, py, "+", color="#1f4fd8" if k < 2 else "#1a9850", markersize=16, mew=2)
        if self.points:
            p = np.asarray(self.points)
            self.ax.plot(p[:, 0], p[:, 1], "o", color="#e41a1c", markersize=5, mfc="none", mew=1.5)
        self.help.setText(f"Step {self.step() + 1} of 5: {STEPS[self.step()]}"
                          + (f"   ({len(self.points)} points)" if self.step() == 4 else ""))
        self.canvas.draw_idle()

    def click(self, ev):
        if ev.inaxes is None or ev.xdata is None:
            return
        if self.step() == 4:
            if ev.button == 3 and self.points:
                self.points.pop()
            elif ev.button == 1:
                self.points.append((ev.xdata, ev.ydata))
            self.finish.setEnabled(bool(self.points))
            self.redraw()
            return
        self.refs.append((ev.xdata, ev.ydata))
        if len(self.refs) in (2, 4):
            self.calibrate("X" if len(self.refs) == 2 else "Y")
        self.redraw()

    def calibrate(self, which, answers=None):
        r = answers or ask(self, f"{which} axis", [("v1", f"Value at the first {which} mark", "0"),
                                                    ("v2", f"Value at the second {which} mark", "1"),
                                                    ("log", "Logarithmic axis", False)])
        p1, p2 = self.refs[-2], self.refs[-1]
        try:
            axis = Axis(p1, float(r["v1"]), p2, float(r["v2"]), bool(r["log"]))
        except (TypeError, ValueError) as ex:
            del self.refs[-2:]  # ask for this axis again
            self.help.setText(f"Could not use those marks ({ex}). {STEPS[self.step()]}")
            return False
        if which == "X":
            self.xaxis = axis
        else:
            self.yaxis = axis
        return True

    def done_points(self):
        xs, ys = to_data(self.points, self.xaxis, self.yaxis)
        order = np.argsort(xs)
        bv = self.main.results_book("Digitized", [("X", "X", xs[order].tolist()), ("Y", "Y", ys[order].tolist())])
        self.main.say(f"Digitized {len(xs)} points into {bv.name}.")
        self.accept()
        return bv
