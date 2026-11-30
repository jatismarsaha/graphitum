"""Graph window: canvas, pan/zoom, data reader, copy as image."""
import io

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtGui import QAction, QImage
from PySide6.QtWidgets import QApplication, QToolBar, QVBoxLayout, QWidget

from .. import plotting


class GraphView(QWidget):
    kind = "Graph"

    def __init__(self, main, spec):
        super().__init__()
        self.main, self.spec = main, spec
        self.fig = Figure(figsize=(6.4, 4.8), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.nav = NavigationToolbar2QT(self.canvas, self)  # drives pan/zoom; our buttons replace its bar
        self.nav.hide()
        bar = QToolBar()
        bar.setIconSize(main.icon_size_small)
        self.tools = {}
        for key, tip, checkable in [("home", "Rescale to show all data", False),
                                    ("pan", "Pan (drag)", True), ("zoom", "Zoom to rectangle", True),
                                    ("reader", "Data reader: click a point to read its values", True),
                                    ("axes", "Graph and axis settings", False),
                                    ("copy", "Copy graph as image", False)]:
            a = QAction(main.ic(key), tip, self)
            a.setCheckable(checkable)
            a.triggered.connect(lambda checked=False, k=key: self._tool(k))
            bar.addAction(a)
            self.tools[key] = a
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(bar)
        lay.addWidget(self.canvas)
        self.canvas.mpl_connect("button_press_event", self._click)
        self.canvas.mpl_connect("motion_notify_event", self._readout)
        self._marks = []
        self.render()

    @property
    def name(self):
        return self.spec["name"]

    def _tool(self, key):
        if key == "home":
            self.main.rescale(self)
        elif key == "axes":
            self.main.focus_properties()
        elif key == "copy":
            self.copy_image()
        else:
            on = self.tools[key].isChecked()
            for other in ("pan", "zoom", "reader"):
                if other != key and self.tools[other].isChecked():
                    self.tools[other].setChecked(False)
                    if other in ("pan", "zoom"):
                        getattr(self.nav, other)()  # matplotlib toggles: call again to switch off
            if key in ("pan", "zoom"):
                getattr(self.nav, key)()
            if not on:
                self._clear_marks()

    def _readout(self, ev):
        if ev.inaxes is not None and ev.xdata is not None:
            self.main.statusBar().showMessage(f"x = {ev.xdata:.6g}    y = {ev.ydata:.6g}")

    def _click(self, ev):
        if ev.dblclick:
            self.main.focus_properties()
        elif self.tools["reader"].isChecked() and ev.inaxes is not None:
            self.read_point(ev.x, ev.y, ev.inaxes)

    def _clear_marks(self):
        for m in self._marks:
            m.remove()
        self._marks = []
        self.canvas.draw_idle()

    def read_point(self, px, py, ax):
        """Snap to the data point nearest to the click (in screen pixels) and show its values."""
        best = None
        for line in ax.get_lines():
            x, y = (np.asarray(v, float) for v in line.get_data())
            if not len(x) or line.get_label().startswith("_"):
                continue
            pts = ax.transData.transform(np.c_[x, y])
            d = np.hypot(pts[:, 0] - px, pts[:, 1] - py)
            d[~np.isfinite(d)] = np.inf
            i = int(np.argmin(d))
            if best is None or d[i] < best[0]:
                best = (d[i], x[i], y[i], line.get_label(), i)
        if best is None or not np.isfinite(best[0]):
            return None
        _, x, y, label, i = best
        self._clear_marks()
        self._marks = [ax.axvline(x, color="#2f6fed", lw=0.8, ls=":"), ax.axhline(y, color="#2f6fed", lw=0.8, ls=":"),
                       ax.annotate(f"{label}\n[{i + 1}]  x = {x:.6g}\ny = {y:.6g}", (x, y), xytext=(12, 12),
                                   textcoords="offset points", fontsize=9,
                                   bbox={"boxstyle": "round", "fc": "white", "ec": "#2f6fed"})]
        self.canvas.draw_idle()
        self.main.statusBar().showMessage(f"{label}  point {i + 1}:  x = {x:.10g}   y = {y:.10g}")
        return x, y

    def render(self):
        self._marks = []
        plotting.render_graph(self.fig, self.spec, self.main.books, self.main.matrices)
        self.canvas.draw_idle()

    def data_plots(self):
        if self.spec.get("special"):
            return []
        return [p for p in self.spec["plots"] if "ydata" not in p and "matrix" not in p]

    def xview(self):
        """The visible x range of the main axes."""
        return tuple(self.fig.axes[0].get_xlim()) if self.fig.axes else None

    def copy_image(self):
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
        QApplication.clipboard().setImage(QImage.fromData(buf.getvalue()))
        self.main.statusBar().showMessage("Graph copied to the clipboard (300 dpi)", 4000)
