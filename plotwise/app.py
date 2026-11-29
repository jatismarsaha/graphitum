"""Plotwise desktop app: workbooks, graphs, fitting and analysis in one window."""
import contextlib
import copy
import io
import json
import math
import os
import sys
import traceback

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QColorDialog, QComboBox, QDialog,
    QDialogButtonBox, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget, QMainWindow,
    QMdiArea, QMdiSubWindow, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox,
    QTableView, QTableWidget, QTableWidgetItem, QToolBar, QVBoxLayout, QWidget,
)

from . import __version__, analysis, core, fitting, graphs, theme

META = ["Long Name", "Units", "Comments"]
NM = len(META)
TEMPLATE_DIR = os.path.join(os.path.expanduser("~"), ".plotwise", "templates")


def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.10g}" if isinstance(v, float) else str(v)


def num_or_none(text):
    t = str(text).strip()
    return float(t) if core.is_num(t) else None


# ---------------------------------------------------------------- workbook

class BookModel(QAbstractTableModel):
    edited = Signal()

    def __init__(self, wb, before=None):
        super().__init__()
        self.wb = wb
        self.before = before or (lambda wb: None)  # undo snapshot hook

    def rowCount(self, parent=QModelIndex()):
        return NM + max(self.wb.nrows() + 20, 50)

    def columnCount(self, parent=QModelIndex()):
        return len(self.wb.columns)

    def data(self, idx, role=Qt.DisplayRole):
        c, r = self.wb.columns[idx.column()], idx.row()
        if role in (Qt.DisplayRole, Qt.EditRole):
            if r < NM:
                return getattr(c, core.META_FIELDS[r])
            i = r - NM
            return fmt(c.values[i]) if i < len(c.values) else ""
        if role == Qt.BackgroundRole and r < NM:
            return QApplication.palette().alternateBase()
        if role == Qt.ForegroundRole and r < NM:
            return QApplication.palette().placeholderText()
        if role == Qt.TextAlignmentRole and r >= NM:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def setData(self, idx, value, role=Qt.EditRole):
        if role != Qt.EditRole:
            return False
        self.before(self.wb)
        rows = self.rowCount()
        self.set_cell(idx.row(), idx.column(), value)
        if self.rowCount() != rows:
            self.refresh()  # grid grows as you type near the bottom
        else:
            self.dataChanged.emit(idx, idx)  # keep the cursor where it is
            self.edited.emit()
        return True

    def set_cell(self, r, j, value):
        while j >= len(self.wb.columns):
            self.wb.add_column("Y")
        c = self.wb.columns[j]
        if r < NM:
            setattr(c, core.META_FIELDS[r], str(value))
            return
        i = r - NM
        if i >= len(c.values):
            c.values.extend([None] * (i + 1 - len(c.values)))
        c.values[i] = core.parse_cell(value)

    def flags(self, idx):
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable

    def headerData(self, s, orient, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orient == Qt.Horizontal:
            c = self.wb.columns[s]
            return f"{c.name} ({c.role})"
        return META[s] if s < NM else str(s - NM + 1)

    def refresh(self):
        self.beginResetModel()
        self.endResetModel()
        self.edited.emit()


class BookView(QTableView):
    kind = "Workbook"

    def __init__(self, wb, before=None):
        super().__init__()
        self.wb = wb
        self.model_ = BookModel(wb, before)
        self.setModel(self.model_)
        self.horizontalHeader().setDefaultSectionSize(120)
        self.verticalHeader().setDefaultSectionSize(26)
        self.setAlternatingRowColors(False)

    @property
    def name(self):
        return self.wb.name

    def selected_columns(self):
        return sorted({i.column() for i in self.selectedIndexes()})

    def keyPressEvent(self, e):
        if e.matches(QKeySequence.Paste):
            self.paste(QApplication.clipboard().text())
        elif e.matches(QKeySequence.Copy):
            self.copy()
        elif e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.state() != QTableView.EditingState:
            self.model_.before(self.wb)
            for i in self.selectedIndexes():
                self.model_.set_cell(i.row(), i.column(), "")
            self.model_.refresh()
        else:
            super().keyPressEvent(e)

    def paste(self, text):
        """Paste a tab/comma separated block (e.g. from Excel) at the current cell."""
        if not text:
            return
        cur = self.currentIndex()
        # no cursor yet: start at data row 1, not in the Long Name / Units rows
        r0, c0 = (cur.row(), cur.column()) if cur.isValid() else (NM, 0)
        sep = "\t" if "\t" in text else ","
        self.model_.before(self.wb)
        for dr, line in enumerate(text.rstrip("\r\n").splitlines()):
            for dc, v in enumerate(line.split(sep)):
                self.model_.set_cell(r0 + dr, c0 + dc, v)
        self.model_.refresh()

    def copy(self):
        idx = self.selectedIndexes()
        if not idx:
            return
        rows = range(min(i.row() for i in idx), max(i.row() for i in idx) + 1)
        cols = range(min(i.column() for i in idx), max(i.column() for i in idx) + 1)
        m = self.model_
        QApplication.clipboard().setText("\n".join(
            "\t".join(m.data(m.index(r, c)) or "" for c in cols) for r in rows))


# ---------------------------------------------------------------- graph

class GraphView(QWidget):
    kind = "Graph"

    def __init__(self, main, spec):
        super().__init__()
        self.main, self.spec = main, spec
        self.fig = Figure(figsize=(6.4, 4.8), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.nav = NavigationToolbar2QT(self.canvas, self)  # drives pan/zoom; our own buttons replace its bar
        self.nav.hide()
        bar = QToolBar()
        bar.setIconSize(main.icon_size_small)
        self.tools = {}
        for key, tip, slot, checkable in [("home", "Rescale to show all data", self.home, False),
                                          ("pan", "Pan (drag)", self.nav.pan, True),
                                          ("zoom", "Zoom to rectangle", self.nav.zoom, True),
                                          ("axes", "Axes and graph settings", lambda: main.focus_properties(), False),
                                          ("copy", "Copy graph as image", self.copy_image, False)]:
            a = QAction(main.ic(key), tip, self)
            a.setCheckable(checkable)
            a.triggered.connect(lambda checked=False, s=slot, k=key: self._tool(k, s))
            bar.addAction(a)
            self.tools[key] = a
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(bar)
        lay.addWidget(self.canvas)
        self.canvas.mpl_connect("button_press_event", lambda ev: ev.dblclick and main.focus_properties())
        self.canvas.mpl_connect("motion_notify_event", self._readout)
        self.render()

    def _tool(self, key, slot):
        slot()
        if key in ("pan", "zoom"):
            other = self.tools["zoom" if key == "pan" else "pan"]
            other.setChecked(False)

    def _readout(self, ev):
        if ev.inaxes is not None and ev.xdata is not None:
            self.main.statusBar().showMessage(f"x = {ev.xdata:.6g}    y = {ev.ydata:.6g}")

    @property
    def name(self):
        return self.spec["name"]

    def home(self):
        self.main.rescale(self)

    def render(self):
        graphs.render_graph(self.fig, self.spec, self.main.books)
        self.canvas.draw_idle()

    def data_plots(self):
        return [p for p in self.spec["plots"] if "ydata" not in p]

    def xview(self):
        """The visible x range of the main axes."""
        return tuple(self.fig.axes[0].get_xlim()) if self.fig.axes else None

    def copy_image(self):
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
        QApplication.clipboard().setImage(QImage.fromData(buf.getvalue()))
        self.main.statusBar().showMessage("Graph copied to the clipboard (300 dpi)", 4000)


# ---------------------------------------------------------------- dialogs

def ask(parent, title, fields):
    """A small form. fields: [(key, label, default)], where default is a str/float/int/bool
    or a list of choices (first is selected). Returns {key: value} or None."""
    d = QDialog(parent)
    d.setWindowTitle(title)
    f = QFormLayout(d)
    widgets = {}
    for key, label, default in fields:
        if isinstance(default, bool):
            w = QCheckBox()
            w.setChecked(default)
        elif isinstance(default, list):
            w = QComboBox()
            w.addItems([str(c) for c in default])
        elif isinstance(default, int):
            w = QSpinBox()
            w.setRange(-10 ** 9, 10 ** 9)
            w.setValue(default)
        else:
            w = QLineEdit("" if default is None else str(default))
        widgets[key] = w
        f.addRow(label, w)
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.accepted.connect(d.accept)
    bb.rejected.connect(d.reject)
    f.addRow(bb)
    if not d.exec():
        return None
    out = {}
    for key, w in widgets.items():
        if isinstance(w, QCheckBox):
            out[key] = w.isChecked()
        elif isinstance(w, QComboBox):
            out[key] = w.currentText()
        elif isinstance(w, QSpinBox):
            out[key] = w.value()
        else:
            out[key] = w.text()
    return out


class FitDialog(QDialog):
    """Nonlinear curve fit: model, parameters (value / fixed / limits), range and band."""

    def __init__(self, main, graph, default="Gauss"):
        super().__init__(main)
        self.main, self.graph = main, graph
        self.setWindowTitle("Nonlinear Curve Fit")
        self.resize(560, 560)
        lay = QVBoxLayout(self)
        f = QFormLayout()
        lay.addLayout(f)
        self.plot = QComboBox()
        for p in graph.data_plots():
            self.plot.addItem(f"{p['book']}  {p['y']}")
        self.func = QComboBox()
        self.func.addItems(fitting.FIT_NAMES)
        self.func.setCurrentText(default)
        self.order = QSpinBox()
        self.order.setRange(1, 9)
        self.order.setValue(2)
        self.expr = QLineEdit("a*exp(-x/t) + c")
        self.pnames = QLineEdit("a, t, c")
        self.formula = QLabel()
        self.formula.setWordWrap(True)
        f.addRow("Dataset", self.plot)
        f.addRow("Function", self.func)
        f.addRow("Polynomial order", self.order)
        f.addRow("Custom y =", self.expr)
        f.addRow("Custom parameters", self.pnames)
        f.addRow("Formula", self.formula)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Parameter", "Start value", "Fixed", "Lower limit", "Upper limit"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        lay.addWidget(self.table)
        row = QHBoxLayout()
        guess = QPushButton("Guess start values")
        guess.clicked.connect(self.fill)
        row.addWidget(guess)
        row.addStretch()
        lay.addLayout(row)
        self.in_view = QCheckBox("Fit only the visible X range (zoom in first)")
        self.band = QCheckBox("Show 95% confidence band")
        self.band.setChecked(True)
        lay.addWidget(self.in_view)
        lay.addWidget(self.band)
        lay.addWidget(QLabel("Error bars on the data, when present, weight the fit (1/σ²)."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Fit")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        for w in (self.func, self.plot):
            w.currentIndexChanged.connect(self.fill)
        self.order.valueChanged.connect(self.fill)
        self.expr.editingFinished.connect(self.fill)
        self.pnames.editingFinished.connect(self.fill)
        self.fill()

    def opts(self):
        return {"order": self.order.value(), "expr": self.expr.text(),
                "params": self.pnames.text().split(",")}

    def fill(self):
        name = self.func.currentText()
        custom = name == "Custom"
        self.order.setEnabled(name == "Polynomial")
        self.expr.setEnabled(custom)
        self.pnames.setEnabled(custom)
        try:
            _, _, _, formula = fitting.model(name, self.order.value(), self.expr.text(), self.pnames.text().split(","))
            plots = self.graph.data_plots()
            x, y, _, _ = graphs.plot_data(plots[max(self.plot.currentIndex(), 0)], self.main.books)
            names, vals = fitting.initial_guess(name, x, y, **self.opts())
        except Exception as ex:
            self.formula.setText(f"⚠ {ex}")
            self.table.setRowCount(0)
            return
        self.formula.setText(formula)
        self.table.setRowCount(len(names))
        for i, (n, v) in enumerate(zip(names, vals)):
            it = QTableWidgetItem(n)
            it.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(i, 0, it)
            self.table.setItem(i, 1, QTableWidgetItem(f"{v:.6g}"))
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            chk.setCheckState(Qt.Unchecked)
            self.table.setItem(i, 2, chk)
            self.table.setItem(i, 3, QTableWidgetItem(""))
            self.table.setItem(i, 4, QTableWidgetItem(""))

    def settings(self):
        """(p0, fixed, bounds) from the parameter table."""
        p0, fixed, bounds = [], {}, {}
        for i in range(self.table.rowCount()):
            n = self.table.item(i, 0).text()
            v = num_or_none(self.table.item(i, 1).text())
            p0.append(1.0 if v is None else v)
            if self.table.item(i, 2).checkState() == Qt.Checked:
                fixed[n] = p0[-1]
            lo, hi = num_or_none(self.table.item(i, 3).text()), num_or_none(self.table.item(i, 4).text())
            if lo is not None or hi is not None:
                bounds[n] = (lo, hi)
        return p0, fixed, bounds


# ---------------------------------------------------------------- properties panel

class Properties(QScrollArea):
    """Live settings for the active window: graph, axes and each plot, or the workbook's columns."""

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.setWidgetResizable(True)
        self.view = None
        self.show_for(None)

    def show_for(self, view):
        self.view = view
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(8, 8, 8, 8)
        if isinstance(view, GraphView):
            self._graph(lay, view)
        elif isinstance(view, BookView):
            self._book(lay, view)
        else:
            lay.addWidget(QLabel("Select a workbook or graph."))
        lay.addStretch()
        self.setWidget(body)

    def _changed(self):
        self.view.render()
        self.main.touch()

    def _graph(self, lay, gv):
        g = gv.spec
        box = QGroupBox("Graph")
        f = QFormLayout(box)
        self._line(f, "Title", g, "title")
        self._spin(f, "Font size", g, "font", 6, 32)
        self._combo(f, "Legend", g, "legend_loc", graphs.LEGEND_LOCS)
        self._check(f, "Grid lines", g, "grid")
        self._combo(f, "Layout", g, "layout", ["single", "stack"])
        self._combo(f, "Coordinates", g, "type", ["cartesian", "polar"])
        self._dspin(f, "Waterfall offset", g, "offset")
        self._combo(f, "Color map", g, "cmap", graphs.CMAPS)
        lay.addWidget(box)
        right = any(p.get("axis") == "right" for p in g["plots"])
        for key, label in [("x", "Bottom X axis"), ("y", "Left Y axis")] + ([("y2", "Right Y axis")] if right else []):
            box = QGroupBox(label)
            f = QFormLayout(box)
            cfg = g.setdefault(key, {})
            self._line(f, "Title", cfg, "title", placeholder="from column")
            self._num(f, "From", cfg, "min")
            self._num(f, "To", cfg, "max")
            self._check(f, "Log scale", cfg, "log")
            lay.addWidget(box)
        for k, p in enumerate(g["plots"]):
            name = p.get("label") or (f"{p.get('book')} {p.get('y')}" if "ydata" not in p else p.get("kind", "curve"))
            box = QGroupBox(f"Plot {k + 1}: {name}")
            f = QFormLayout(box)
            self._line(f, "Legend text", p, "label", placeholder="from Long Name")
            if "ydata" not in p:
                self._combo(f, "Type", p, "kind", graphs.KINDS)
                self._combo(f, "Y axis", p, "axis", ["left", "right"])
            self._color(f, p, k)
            self._combo(f, "Symbol", p, "marker", list(graphs.MARKERS),
                        default=graphs.MARKER_CYCLE[k % len(graphs.MARKER_CYCLE)])
            self._dspin(f, "Symbol size", p, "size", 6.0)
            self._check(f, "Hollow symbol", p, "hollow")
            self._combo(f, "Line style", p, "linestyle", list(graphs.LINESTYLES))
            self._dspin(f, "Line width", p, "linewidth", 1.5)
            rm = QPushButton("Remove from graph")
            rm.clicked.connect(lambda checked=False, i=k: self._remove(gv, i))
            f.addRow(rm)
            lay.addWidget(box)

    def _remove(self, gv, i):
        self.main.snapshot(gv)
        del gv.spec["plots"][i]
        self._changed()
        self.show_for(gv)

    def _book(self, lay, bv):
        for c in bv.wb.columns:
            box = QGroupBox(f"Column {c.name}")
            f = QFormLayout(box)
            combo = QComboBox()
            combo.addItems(core.ROLES)
            combo.setCurrentText(c.role)
            combo.currentTextChanged.connect(lambda r, c=c: self._set_col(bv, c, "role", r))
            f.addRow("Plot as", combo)
            for field, label in zip(core.META_FIELDS, META):
                e = QLineEdit(getattr(c, field))
                e.editingFinished.connect(lambda c=c, field=field, e=e: self._set_col(bv, c, field, e.text()))
                f.addRow(label, e)
            lay.addWidget(box)

    def _set_col(self, bv, c, field, value):
        if getattr(c, field) != value:
            self.main.snapshot(bv)
            setattr(c, field, value)
            bv.model_.refresh()

    # -- small editors bound to a dict key
    def _line(self, f, label, d, key, placeholder=""):
        e = QLineEdit(str(d.get(key) or ""))
        e.setPlaceholderText(placeholder)
        e.editingFinished.connect(lambda: self._set(d, key, e.text().strip()))
        f.addRow(label, e)

    def _num(self, f, label, d, key):
        e = QLineEdit("" if d.get(key) is None else f"{d[key]:g}")
        e.setPlaceholderText("auto")
        e.editingFinished.connect(lambda: self._set(d, key, num_or_none(e.text())))
        f.addRow(label, e)

    def _spin(self, f, label, d, key, lo, hi):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(int(d.get(key, 11)))
        s.valueChanged.connect(lambda v: self._set(d, key, v))
        f.addRow(label, s)

    def _dspin(self, f, label, d, key, default=0.0):
        s = QDoubleSpinBox()
        s.setRange(-1e9, 1e9)
        s.setDecimals(3)
        s.setValue(float(d.get(key, default) or 0))
        s.valueChanged.connect(lambda v: self._set(d, key, v))
        f.addRow(label, s)

    def _check(self, f, label, d, key):
        c = QCheckBox()
        c.setChecked(bool(d.get(key)))
        c.toggled.connect(lambda v: self._set(d, key, v))
        f.addRow(label, c)

    def _combo(self, f, label, d, key, items, default=None):
        c = QComboBox()
        c.addItems(items)
        c.setCurrentText(str(d.get(key) or default or items[0]))
        c.currentTextChanged.connect(lambda v: self._set(d, key, v))
        f.addRow(label, c)

    def _color(self, f, p, k):
        b = QPushButton()
        cur = p.get("color") or graphs.COLORS[k % len(graphs.COLORS)]
        b.setStyleSheet(f"background:{cur}; min-height:18px; border-radius:5px;")

        def pick():
            c = QColorDialog.getColor(QColor(p.get("color") or cur), self, "Plot color")
            if c.isValid():
                b.setStyleSheet(f"background:{c.name()}; min-height:18px; border-radius:5px;")
                self._set(p, "color", c.name())
        b.clicked.connect(pick)
        f.addRow("Color", b)

    def _set(self, d, key, value):
        if d.get(key) == value:
            return
        self.main.snapshot(self.view)
        d[key] = value
        self._changed()


# ---------------------------------------------------------------- console

class Console(QWidget):
    """A Python console with the project in scope: books, np, analysis, fitting, app."""

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.inp = QLineEdit()
        self.inp.setPlaceholderText("Python: books['Book1'].col('B').numeric().mean()   ↑/↓ history")
        self.inp.returnPressed.connect(self.run)
        self.inp.installEventFilter(self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.out)
        lay.addWidget(self.inp)
        self.hist, self.pos = [], 0
        self.ns = {"np": np, "core": core, "analysis": analysis, "fitting": fitting, "graphs": graphs,
                   "app": main, "books": main.books}

    def eventFilter(self, obj, e):
        if obj is self.inp and e.type() == e.Type.KeyPress and e.key() in (Qt.Key_Up, Qt.Key_Down) and self.hist:
            self.pos = max(0, min(len(self.hist), self.pos + (-1 if e.key() == Qt.Key_Up else 1)))
            self.inp.setText(self.hist[self.pos] if self.pos < len(self.hist) else "")
            return True
        return False

    def run(self, code=None):
        code = code if code is not None else self.inp.text()
        if not code.strip():
            return
        self.hist.append(code)
        self.pos = len(self.hist)
        self.inp.clear()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                try:
                    r = eval(code, self.ns)
                    if r is not None:
                        print(repr(r))
                except SyntaxError:
                    exec(code, self.ns)
        except Exception:
            buf.write(traceback.format_exc(limit=2))
        self.out.appendPlainText(f">>> {code}\n{buf.getvalue()}".rstrip())
        self.main.refresh_all()


# ---------------------------------------------------------------- main window

class Sub(QMdiSubWindow):
    def __init__(self, main, view):
        super().__init__()
        self.main = main
        self.setWidget(view)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle(view.name)

    def closeEvent(self, e):
        if not self.main.remove_window(self.widget()):
            e.ignore()
            return
        super().closeEvent(e)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        app = QApplication.instance()
        self.t = theme.apply(app)
        from PySide6.QtCore import QSize
        self.icon_size = QSize(20, 20)
        self.icon_size_small = QSize(17, 17)
        self.books = {}
        self.views = []
        self.path = None
        self.dirty = False
        self.quiet = False
        self.undo_stack, self.redo_stack = [], []
        self.setAcceptDrops(True)
        self.setUnifiedTitleAndToolBarOnMac(True)
        self.mdi = QMdiArea()
        self.mdi.setViewMode(QMdiArea.TabbedView)
        self.mdi.setTabsClosable(True)
        self.mdi.setTabsMovable(True)
        self.mdi.setDocumentMode(True)
        self.mdi.subWindowActivated.connect(self._activated)
        self.setCentralWidget(self.mdi)
        self.explorer = QListWidget()
        self.explorer.itemClicked.connect(lambda it: self.activate(it.text()))
        self.props = Properties(self)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.console = Console(self)
        self.docks = {}
        for title, w, area in [("Project", self.explorer, Qt.LeftDockWidgetArea),
                               ("Properties", self.props, Qt.RightDockWidgetArea),
                               ("Results Log", self.log, Qt.BottomDockWidgetArea),
                               ("Console", self.console, Qt.BottomDockWidgetArea)]:
            d = QDockWidget(title, self)
            d.setObjectName(title)
            d.setWidget(w)
            d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetFloatable)
            self.addDockWidget(area, d)
            self.docks[title] = d
        self.tabifyDockWidget(self.docks["Results Log"], self.docks["Console"])
        self.docks["Results Log"].raise_()
        self.resizeDocks([self.docks["Project"], self.docks["Properties"]], [190, 300], Qt.Horizontal)
        self.resizeDocks([self.docks["Results Log"]], [170], Qt.Vertical)
        self._menus()
        self.resize(1400, 880)
        self.statusBar().showMessage("Ready")
        self.new_book()
        self.dirty = False
        self.undo_stack.clear()
        self._title()

    def ic(self, name):
        return theme.icon(name, self.t["text"])

    # ---------------------------------------------------------- menus
    def _menus(self):
        mb = self.menuBar()
        self.acts = {}

        def add(menu, text, slot, key=None, icon=None):
            a = QAction(text, self)
            if icon:
                a.setIcon(self.ic(icon))
            a.triggered.connect(lambda checked=False, s=slot: self.guard(s))
            if key:
                a.setShortcut(key)
            menu.addAction(a)
            self.acts[text] = a
            return a

        m = mb.addMenu("&File")
        add(m, "New Project", self.new_project)
        add(m, "New Workbook", self.new_book, QKeySequence.New, "book")
        m.addSeparator()
        add(m, "Open Project...", self.open_project, QKeySequence.Open, "open")
        add(m, "Save Project", self.save, QKeySequence.Save, "save")
        add(m, "Save Project As...", self.save_as, QKeySequence.SaveAs)
        m.addSeparator()
        add(m, "Import Data (CSV, TXT, Excel)...", self.import_dialog, "Ctrl+I", "import")
        add(m, "Export Graph...", self.export_dialog, "Ctrl+E", "export")
        add(m, "Copy Graph as Image", lambda: self.need(GraphView).copy_image(), "Ctrl+Shift+C")
        m.addSeparator()
        add(m, "Quit", self.close, QKeySequence.Quit)

        m = mb.addMenu("&Edit")
        add(m, "Undo", self.undo, QKeySequence.Undo, "undo")
        add(m, "Redo", self.redo, QKeySequence.Redo, "redo")

        m = mb.addMenu("&Column")
        for r in core.ROLES:
            add(m, f"Set as {r}", lambda r=r: self.set_role(r))
        m.addSeparator()
        add(m, "Add New Column", self.add_column, "Ctrl+D")
        add(m, "Delete Column", self.delete_columns)
        add(m, "Set Column Values...", self.set_values_dialog, "Ctrl+Shift+F")
        add(m, "Sort Worksheet by Column...", self.sort_dialog)

        m = mb.addMenu("&Plot")
        icons = {"line": "line", "scatter": "scatter", "column": "column", "area": "area",
                 "histogram": "histogram", "box": "box", "contour": "contour", "3D surface": "cube"}
        for k in graphs.KINDS:
            add(m, k[0].upper() + k[1:], lambda k=k: self.plot(k), icon=icons.get(k))
            if k in ("area", "pie", "heatmap"):
                m.addSeparator()
        m.addSeparator()
        add(m, "Double-Y Axis", lambda: self.plot("line+symbol", double_y=True))
        add(m, "Stacked Panels", lambda: self.plot("line", layout="stack"))
        add(m, "Waterfall (offset lines)", lambda: self.plot("line", waterfall=True))
        add(m, "Polar", lambda: self.plot("line+symbol", type="polar"))

        m = mb.addMenu("&Graph")
        add(m, "Add Selected Columns to Graph...", self.add_to_graph)
        add(m, "Add Text...", self.add_text)
        add(m, "Add Reference Line...", self.add_refline)
        add(m, "Rescale", lambda: self.rescale(), "Ctrl+R", "home")
        m.addSeparator()
        add(m, "Save Graph as Template...", self.save_template)
        add(m, "Apply Template...", self.apply_template)

        m = mb.addMenu("&Analysis")
        mm = m.addMenu("Mathematics")
        add(mm, "Integrate", lambda: self.math_op("Integrate"))
        add(mm, "Differentiate", lambda: self.math_op("Differentiate"))
        add(mm, "Normalize...", lambda: self.math_op("Normalize"))
        add(mm, "Interpolate...", lambda: self.math_op("Interpolate"))
        ms = m.addMenu("Signal Processing")
        add(ms, "Smooth...", lambda: self.math_op("Smooth"), icon="smooth")
        add(ms, "FFT", lambda: self.math_op("FFT"))
        mf = m.addMenu("Fitting")
        add(mf, "Fit Linear", lambda: self.quick_fit("Linear"))
        add(mf, "Fit Polynomial...", lambda: self.fit_dialog("Polynomial"))
        add(mf, "Nonlinear Curve Fit...", lambda: self.fit_dialog("Gauss"), "Ctrl+Y", "fit")
        mp = m.addMenu("Peaks and Baseline")
        add(mp, "Subtract Baseline...", self.baseline_dialog)
        add(mp, "Find Peaks...", self.find_peaks_dialog, icon="peak")
        add(mp, "Multiple Peak Fit...", self.multipeak_dialog)

        m = mb.addMenu("&Statistics")
        add(m, "Descriptive Statistics", self.stats_descriptive, icon="stats")
        add(m, "Normality Test (Shapiro-Wilk)", self.stats_normality)
        add(m, "Frequency Count / Histogram...", self.stats_frequency)
        m.addSeparator()
        add(m, "One-Sample t-Test...", self.stats_t1)
        add(m, "Two-Sample t-Test...", self.stats_t2)
        add(m, "Paired t-Test", self.stats_paired)
        add(m, "One-Way ANOVA (with Tukey)", self.stats_anova)
        add(m, "Correlation (Pearson, Spearman)", self.stats_corr)

        m = mb.addMenu("&Tools")
        add(m, "Tauc Plot (UV-Vis band gap)...", self.tauc_dialog)
        add(m, "Band Gap from Visible Range", self.tauc_gap)
        m.addSeparator()
        add(m, "Python Console", lambda: (self.docks["Console"].show(), self.docks["Console"].raise_(),
                                          self.console.inp.setFocus()), "Ctrl+`", "console")

        m = mb.addMenu("&Window")
        add(m, "Tabbed Windows", lambda: self.mdi.setViewMode(QMdiArea.TabbedView))
        add(m, "Floating Windows", lambda: self.mdi.setViewMode(QMdiArea.SubWindowView))
        add(m, "Tile", self.mdi.tileSubWindows)
        add(m, "Cascade", self.mdi.cascadeSubWindows)
        m.addSeparator()
        for d in self.docks.values():
            m.addAction(d.toggleViewAction())
        m = mb.addMenu("&Help")
        add(m, "About Plotwise", self.about)

        tb = QToolBar("Main")
        tb.setObjectName("Main")
        tb.setIconSize(self.icon_size)
        tb.setMovable(False)
        self.addToolBar(tb)
        for name in ["New Workbook", "Open Project...", "Save Project", "Import Data (CSV, TXT, Excel)...",
                     None, "Undo", "Redo", None, "Line", "Scatter", "Column", "Area", "Histogram", "Box",
                     "Contour", "3D surface", None, "Nonlinear Curve Fit...", "Smooth...", "Find Peaks...",
                     "Descriptive Statistics", None, "Export Graph...", "Python Console"]:
            if name is None:
                tb.addSeparator()
            else:
                tb.addAction(self.acts[name])

    def guard(self, slot):
        """Run a menu action; an unexpected error becomes a message, never a crash."""
        try:
            slot()
        except Exception as ex:
            traceback.print_exc()
            QMessageBox.critical(self, "Plotwise", f"{type(ex).__name__}: {ex}")

    # ---------------------------------------------------------- window bookkeeping
    def _title(self):
        name = os.path.basename(self.path) if self.path else "Untitled"
        self.setWindowTitle(f"{name}{' •' if self.dirty else ''} — Plotwise")

    def touch(self):
        self.dirty = True
        self._title()

    def unique(self, prefix):
        used = {v.name for v in self.views} | set(self.books)
        k = 1
        while f"{prefix}{k}" in used:
            k += 1
        return f"{prefix}{k}"

    def active(self, cls):
        sub = self.mdi.activeSubWindow()
        if sub and isinstance(sub.widget(), cls):
            return sub.widget()
        # graphs: menus act on the latest graph even when a workbook has focus;
        # anything: with no active window (focus in a dock, or hidden), use the latest one
        if cls is GraphView or sub is None:
            for v in reversed(self.views):
                if isinstance(v, cls):
                    return v
        return None

    def need(self, cls):
        v = self.active(cls)
        if v is None:
            raise UserError(f"Open or activate a {cls.kind.lower()} first.")
        return v

    def _activated(self, sub):
        view = sub.widget() if sub else None
        self.props.show_for(view)
        if isinstance(view, BookView):
            self.statusBar().showMessage(f"{view.name}: {len(view.wb.columns)} columns, {view.wb.nrows()} rows")

    def focus_properties(self):
        self.docks["Properties"].show()
        self.docks["Properties"].raise_()

    def add_window(self, view):
        self.views.append(view)
        sub = Sub(self, view)
        self.mdi.addSubWindow(sub)
        sub.resize(700, 500)
        sub.show()
        self.explorer.addItem(view.name)
        it = self.explorer.item(self.explorer.count() - 1)
        it.setIcon(self.ic("book" if isinstance(view, BookView) else "line"))
        if isinstance(view, BookView):
            view.model_.edited.connect(lambda wb=view.wb: self.book_changed(wb))
        self.mdi.setActiveSubWindow(sub)
        self.touch()
        return view

    def remove_window(self, view):
        if not self.quiet:
            q = QMessageBox.question(self, "Plotwise", f"Delete {view.name} from the project?")
            if q != QMessageBox.Yes:
                return False
        self.views.remove(view)
        if isinstance(view, BookView):
            self.books.pop(view.name, None)
            if not self.quiet:  # closing the whole project: no point redrawing
                self.refresh_graphs(view.name)
        for i in range(self.explorer.count()):
            if self.explorer.item(i).text() == view.name:
                self.explorer.takeItem(i)
                break
        if self.props.view is view:
            self.props.show_for(None)
        self.touch()
        return True

    def activate(self, name):
        for sub in self.mdi.subWindowList():
            if sub.widget().name == name:
                self.mdi.setActiveSubWindow(sub)

    def book_changed(self, wb):
        self.touch()
        self.refresh_graphs(wb.name)

    def refresh_graphs(self, book=None):
        for v in self.views:
            if isinstance(v, GraphView) and (book is None or any(p.get("book") == book for p in v.spec["plots"])):
                v.render()

    def refresh_all(self):
        for v in self.views:
            if isinstance(v, BookView):
                v.model_.beginResetModel()
                v.model_.endResetModel()
        self.refresh_graphs()

    def say(self, text):
        self.log.appendPlainText(text + "\n")
        self.docks["Results Log"].raise_()

    # ---------------------------------------------------------- undo / redo
    def _state(self, view):
        if isinstance(view, BookView):
            return ("book", view.name, view.wb.to_dict())
        return ("graph", view.name, copy.deepcopy(view.spec))

    def snapshot(self, view):
        """Remember a window's state before a change (called by every editing path)."""
        if view is None:
            return
        self.undo_stack.append(self._state(view))
        del self.undo_stack[:-100]
        self.redo_stack.clear()

    def _book_snapshot(self, wb):
        v = next((x for x in self.views if isinstance(x, BookView) and x.wb is wb), None)
        self.snapshot(v)

    def _restore(self, src, dst):
        if not src:
            return
        kind, name, state = src.pop()
        view = next((v for v in self.views if v.name == name), None)
        if view is None:
            return
        dst.append(self._state(view))
        if kind == "book":
            view.wb.columns = core.Workbook.from_dict(state).columns
            view.model_.refresh()
        else:
            view.spec.clear()
            view.spec.update(state)
            view.render()
        self.props.show_for(self.props.view)
        self.touch()

    def undo(self):
        self._restore(self.undo_stack, self.redo_stack)

    def redo(self):
        self._restore(self.redo_stack, self.undo_stack)

    # ---------------------------------------------------------- project
    def new_book(self, wb=None):
        wb = wb or core.Workbook(self.unique("Book"))
        self.books[wb.name] = wb
        return self.add_window(BookView(wb, self._book_snapshot))

    def new_graph(self, spec):
        return self.add_window(GraphView(self, spec))

    def ok_to_discard(self):
        if not self.dirty:
            return True
        q = QMessageBox.question(self, "Plotwise", "Save changes to the current project?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return q == QMessageBox.Discard or (q == QMessageBox.Save and self.save())

    def clear(self):
        self.quiet = True
        self.mdi.closeAllSubWindows()
        self.quiet = False
        self.books.clear()
        self.undo_stack.clear()
        self.redo_stack.clear()

    def new_project(self):
        if self.ok_to_discard():
            self.clear()
            self.path = None
            self.new_book()
            self.dirty = False
            self._title()

    def open_project(self, path=None):
        if not self.ok_to_discard():
            return
        path = path or QFileDialog.getOpenFileName(self, "Open Project", "", "Plotwise project (*.plotwise)")[0]
        if not path:
            return
        try:
            books, specs = core.load_project(path)
        except Exception as ex:
            QMessageBox.critical(self, "Open failed", str(ex))
            return
        self.clear()
        for wb in books:
            self.new_book(wb)
        for g in specs:
            self.new_graph(g)
        self.path = path
        self.dirty = False
        self._title()

    def save(self):
        return self.save_as(self.path) if self.path else self.save_as()

    def save_as(self, path=None):
        path = path or QFileDialog.getSaveFileName(self, "Save Project", "", "Plotwise project (*.plotwise)")[0]
        if not path:
            return False
        if not path.endswith(".plotwise"):
            path += ".plotwise"
        books = [v.wb for v in self.views if isinstance(v, BookView)]
        specs = [v.spec for v in self.views if isinstance(v, GraphView)]
        try:
            core.save_project(path, books, specs)
        except Exception as ex:
            QMessageBox.critical(self, "Save failed", str(ex))
            return False
        self.path = path
        self.dirty = False
        self._title()
        self.statusBar().showMessage(f"Saved {path}", 4000)
        return True

    def closeEvent(self, e):
        if self.ok_to_discard():
            e.accept()
        else:
            e.ignore()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.endswith(".plotwise"):
                self.open_project(p)
            elif p:
                self.import_file(p)

    def import_dialog(self):
        paths = QFileDialog.getOpenFileNames(self, "Import Data", "",
                                             "Data (*.csv *.txt *.dat *.tsv *.xlsx);;All files (*)")[0]
        for p in paths:
            self.import_file(p)

    def import_file(self, path):
        try:
            stem = os.path.splitext(os.path.basename(path))[0][:24] or "Data"
            wb = core.workbook_from_rows(self.unique(stem + "_"), core.read_rows(path))
        except Exception as ex:
            QMessageBox.critical(self, "Import failed", f"{path}\n{ex}")
            return None
        self.say(f"Imported {path}: {len(wb.columns)} columns, {wb.nrows()} rows.")
        return self.new_book(wb)

    def export_dialog(self):
        g = self.need(GraphView)
        path, _ = QFileDialog.getSaveFileName(self, "Export Graph", g.name,
                                              "PNG (*.png);;SVG (*.svg);;PDF (*.pdf);;TIFF (*.tif)")
        if path:
            g.fig.savefig(path, dpi=300, bbox_inches="tight")
            self.say(f"Exported {g.name} to {path}")

    # ---------------------------------------------------------- columns
    def chosen(self):
        v = self.need(BookView)
        cols = v.selected_columns()
        if not cols:
            raise UserError("Select one or more columns first (click a column header).")
        return v, [v.wb.columns[j] for j in cols]

    def set_role(self, role):
        v, cols = self.chosen()
        self.snapshot(v)
        for c in cols:
            c.role = role
        v.model_.refresh()
        self.props.show_for(v)

    def add_column(self):
        v = self.need(BookView)
        self.snapshot(v)
        v.wb.add_column("Y")
        v.model_.refresh()
        self.props.show_for(v)

    def delete_columns(self):
        v, cols = self.chosen()
        self.snapshot(v)
        for c in cols:
            v.wb.columns.remove(c)
        v.model_.refresh()
        self.props.show_for(v)

    def set_values_dialog(self):
        v, cols = self.chosen()
        expr, ok = QInputDialog.getText(
            self, "Set Column Values",
            f"{cols[0].name} =   e.g.  A*2   col(B)^2   sin(i/10)   (B-mean(B))/std(B)")
        if ok and expr.strip():
            self.snapshot(v)
            try:
                for c in cols:
                    core.set_column_values(v.wb, c, expr, max(v.wb.nrows(), 1))
            except Exception as ex:
                self.undo_stack.pop()
                raise UserError(f"Formula error: {ex}") from ex
            v.model_.refresh()

    def sort_dialog(self):
        v, cols = self.chosen()
        r = ask(self, "Sort Worksheet", [("order", "Order", ["Ascending", "Descending"])])
        if r:
            self.snapshot(v)
            key = cols[0].numeric()
            key = np.concatenate([key, np.full(v.wb.nrows() - len(key), np.nan)])
            o = np.argsort(np.where(np.isnan(key), np.inf, key if r["order"] == "Ascending" else -key), kind="stable")
            for c in v.wb.columns:
                vals = c.values + [None] * (v.wb.nrows() - len(c.values))
                c.values = [vals[i] for i in o]
            v.model_.refresh()

    # ---------------------------------------------------------- plotting
    def plot_specs(self, v, cols, kind, double_y=False):
        ys = [c for c in cols if c.role == "Y"] or [c for c in v.wb.columns if c.role == "Y"]
        sel_x = next((c for c in cols if c.role == "X"), None)
        z = next((c for c in cols if c.role == "Z"), None) or next((c for c in v.wb.columns if c.role == "Z"), None)
        if kind in graphs.NEEDS_Z and z is None:
            raise UserError(f"A {kind} plot needs a Z column: select a column and use Column → Set as Z.")
        plots = []
        for k, y in enumerate(ys):
            x = sel_x or v.wb.x_for(y)
            e = v.wb.err_for(y)
            xe = v.wb.err_for(y, "xErr")
            plots.append({"book": v.wb.name, "y": y.name, "x": x.name if x else None,
                          "yerr": e.name if e else None, "xerr": xe.name if xe else None,
                          "z": z.name if z else None, "kind": kind,
                          "axis": "right" if double_y and k > 0 else "left"})
        return plots

    def plot(self, kind, double_y=False, waterfall=False, **graph_opts):
        v = self.need(BookView)
        plots = self.plot_specs(v, [v.wb.columns[j] for j in v.selected_columns()], kind, double_y)
        if not plots:
            raise UserError("There is no Y column to plot.")
        if waterfall:
            ys = [graphs.plot_data(p, self.books)[1] for p in plots]
            graph_opts["offset"] = float(np.nanmax([np.nanmax(y) - np.nanmin(y) for y in ys])) * 0.6 or 1.0
        return self.new_graph(graphs.new_graph(self.unique("Graph"), plots, **graph_opts))

    def add_to_graph(self):
        v, cols = self.chosen()
        names = [x.name for x in self.views if isinstance(x, GraphView)]
        if not names:
            raise UserError("There is no graph yet.")
        name, ok = QInputDialog.getItem(self, "Add to Graph", "Graph", names, len(names) - 1, False)
        if ok:
            g = next(x for x in self.views if isinstance(x, GraphView) and x.name == name)
            self.snapshot(g)
            g.spec["plots"] += self.plot_specs(v, cols, "line+symbol")
            g.render()
            self.props.show_for(self.props.view)
            self.touch()

    def add_text(self):
        g = self.need(GraphView)
        r = ask(self, "Add Text", [("text", "Text (LaTeX in $...$ works)", ""), ("x", "X position (0-1)", 0.05),
                                   ("y", "Y position (0-1)", 0.92)])
        if r and r["text"]:
            self.snapshot(g)
            g.spec.setdefault("texts", []).append({"text": r["text"], "x": num_or_none(r["x"]) or 0.05,
                                                   "y": num_or_none(r["y"]) or 0.92})
            g.render()
            self.touch()

    def add_refline(self):
        g = self.need(GraphView)
        r = ask(self, "Add Reference Line", [("axis", "Line at", ["y", "x"]), ("value", "Value", "0")])
        if r and num_or_none(r["value"]) is not None:
            self.snapshot(g)
            g.spec.setdefault("reflines", []).append({"axis": r["axis"], "value": num_or_none(r["value"])})
            g.render()
            self.touch()

    def rescale(self, g=None):
        g = g or self.need(GraphView)
        self.snapshot(g)
        for key in ("x", "y", "y2"):
            g.spec.get(key, {}).update(min=None, max=None)
        g.render()
        self.props.show_for(self.props.view)

    def save_template(self):
        g = self.need(GraphView)
        name, ok = QInputDialog.getText(self, "Save Template", "Template name")
        if ok and name.strip():
            os.makedirs(TEMPLATE_DIR, exist_ok=True)
            safe = "".join(ch for ch in name if ch.isalnum() or ch in " -_").strip() or "template"
            with open(os.path.join(TEMPLATE_DIR, safe + ".json"), "w", encoding="utf-8") as fh:
                json.dump(graphs.style_of(g.spec), fh, indent=1)
            self.statusBar().showMessage(f"Template '{safe}' saved", 4000)

    def apply_template(self):
        g = self.need(GraphView)
        names = sorted(f[:-5] for f in os.listdir(TEMPLATE_DIR) if f.endswith(".json")) if os.path.isdir(TEMPLATE_DIR) else []
        if not names:
            raise UserError("No templates yet: style a graph, then Graph → Save Graph as Template.")
        name, ok = QInputDialog.getItem(self, "Apply Template", "Template", names, 0, False)
        if ok:
            with open(os.path.join(TEMPLATE_DIR, name + ".json"), encoding="utf-8") as fh:
                t = json.load(fh)
            self.snapshot(g)
            graphs.apply_style(g.spec, t)
            g.render()
            self.props.show_for(g)
            self.touch()

    # ---------------------------------------------------------- analysis helpers
    def targets(self):
        """Datasets to analyse: the active graph's data plots, or the selected Y columns."""
        sub = self.mdi.activeSubWindow()
        view = sub.widget() if sub else None
        if isinstance(view, GraphView) or (view is None and self.active(BookView) is None):
            g = self.need(GraphView)
            out = []
            for p in g.data_plots():
                if p["book"] in self.books:
                    wb = self.books[p["book"]]
                    out.append((wb, wb.col(p["x"]) if p.get("x") else None, wb.col(p["y"])))
            if not out:
                raise UserError("This graph has no data plots.")
            return out, g
        v = self.need(BookView)
        sel = [v.wb.columns[j] for j in v.selected_columns()]
        ys = [c for c in sel if c.role == "Y"] or [c for c in v.wb.columns if c.role == "Y"]
        if not ys:
            raise UserError("Select a Y column first.")
        return [(v.wb, v.wb.x_for(y), y) for y in ys], None

    def xy(self, wb, xc, yc):
        y = yc.numeric()
        x = xc.numeric()[:len(y)] if xc else np.arange(1, len(y) + 1, dtype=float)
        n = min(len(x), len(y))
        return x[:n], y[:n]

    def add_result(self, wb, xs, ys, long_name, units="", x_name=None, x_units=""):
        """Append an X/Y column pair with the result to a workbook."""
        bv = next((v for v in self.views if isinstance(v, BookView) and v.wb is wb), None)
        self.snapshot(bv)
        cx = wb.add_column("X")
        cx.values = [None if not np.isfinite(v) else float(v) for v in np.asarray(xs, float)]
        cx.long_name, cx.units = x_name or f"X of {long_name}", x_units
        cy = wb.add_column("Y")
        cy.values = [None if not np.isfinite(v) else float(v) for v in np.asarray(ys, float)]
        cy.long_name, cy.units = long_name, units
        if bv:
            bv.model_.refresh()
        return cy

    def add_curve(self, g, xs, ys, label, kind="fit", color="#e41a1c", linestyle="solid", **extra):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        ok = np.isfinite(xs) & np.isfinite(ys)
        g.spec["plots"].append({"xdata": xs[ok].tolist(), "ydata": ys[ok].tolist(), "kind": kind,
                                "color": color, "label": label, "linestyle": linestyle, **extra})

    def results_book(self, prefix, columns):
        """New workbook from [(long name, role, values)]."""
        rb = core.Workbook(self.unique(prefix), 0)
        for name, role, vals in columns:
            c = rb.add_column(role)
            c.long_name = name
            c.values = list(vals)
        return self.new_book(rb)

    # ---------------------------------------------------------- mathematics
    def math_op(self, op):
        targets, g = self.targets()
        opts = {}
        if op == "Smooth":
            opts = ask(self, "Smooth", [("method", "Method", ["Savitzky-Golay", "Adjacent Average", "FFT Filter"]),
                                        ("window", "Points in window", 11), ("order", "Polynomial order (S-G)", 2)])
        elif op == "Normalize":
            opts = ask(self, "Normalize", [("method", "Method", ["Max = 1", "Range 0-1", "Z-score"])])
        elif op == "Interpolate":
            opts = ask(self, "Interpolate", [("kind", "Method", ["Linear", "Cubic Spline", "Akima"]),
                                             ("n", "Number of points", 500)])
        if opts is None:
            return
        for wb, xc, yc in targets:
            x, y = self.xy(wb, xc, yc)
            name = yc.long_name or yc.name
            if op == "Integrate":
                xs, ys, total = analysis.integrate(x, y)
                self.say(f"Integral of {wb.name} {name}: area = {total:.6g}")
                self.add_result(wb, xs, ys, f"Integral of {name}")
            elif op == "Differentiate":
                xs, ys = analysis.differentiate(x, y)
                self.add_result(wb, xs, ys, f"Derivative of {name}")
            elif op == "Smooth":
                xs, ys = analysis.clean(x, y)
                sm = analysis.smooth(ys, opts["method"], opts["window"], opts["order"])
                self.add_result(wb, xs, sm, f"Smoothed {name}", yc.units)
                if g:
                    self.add_curve(g, xs, sm, f"Smoothed {name}", "line")
            elif op == "Normalize":
                self.add_result(wb, x, analysis.normalize(y, opts["method"]), f"Normalized {name}")
            elif op == "Interpolate":
                xs, _ = analysis.clean(x, y)
                xn = np.linspace(xs.min(), xs.max(), max(2, opts["n"]))
                self.add_result(wb, xn, analysis.interpolate(x, y, xn, opts["kind"]), f"Interpolated {name}", yc.units)
            elif op == "FFT":
                f, amp = analysis.fft(x, y)
                self.add_result(wb, f, amp, f"FFT amplitude of {name}", x_name="Frequency")
        if g:
            g.render()

    # ---------------------------------------------------------- fitting
    def quick_fit(self, name):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("This graph has no data to fit.")
        for i in range(len(g.data_plots())):
            self.do_fit(g, i, name)

    def fit_dialog(self, default):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("This graph has no data to fit.")
        d = FitDialog(self, g, default)
        if d.exec():
            p0, fixed, bounds = d.settings()
            self.do_fit(g, d.plot.currentIndex(), d.func.currentText(), d.order.value(),
                        p0=p0 or None, fixed=fixed, bounds=bounds,
                        expr=d.expr.text(), params=d.pnames.text().split(","),
                        xrange=g.xview() if d.in_view.isChecked() else None, band=d.band.isChecked())

    def do_fit(self, g, index, name, order=2, band=False, **opts):
        p = g.data_plots()[index]
        x, y, e, yc = graphs.plot_data(p, self.books)
        try:
            r = fitting.fit(name, x, y, e, order, **opts)
        except Exception as ex:
            QMessageBox.critical(self, "Fit failed", str(ex))
            return None
        self.snapshot(g)
        xs = np.linspace(r["xmin"], r["xmax"], 400)
        ys = r["func"](xs)
        label = f"{name} fit of {yc.long_name or yc.name}"
        if band:
            h = r["band"](xs)
            ok = np.isfinite(ys) & np.isfinite(h)
            g.spec["plots"].append({"xdata": xs[ok].tolist(), "ydata": ys[ok].tolist(), "kind": "band",
                                    "ylo": (ys - h)[ok].tolist(), "yhi": (ys + h)[ok].tolist(),
                                    "color": "#e41a1c", "label": "95% confidence band"})
        self.add_curve(g, xs, ys, label)
        g.render()
        self.say(core.fit_report(r, f"[{p['book']} {p['y']}]"))
        self.results_book("Fit", [
            ("Parameter", "Label", r["params"] + ["N", "R^2", "Adj. R^2", "Reduced Chi^2"]),
            ("Value", "Y", r["values"] + [float(r["N"]), r["R2"], r["AdjR2"], r["RedChi2"]]),
            ("Standard Error", "yErr", list(r["errors"]))])
        self.activate(g.name)
        return r

    # ---------------------------------------------------------- peaks
    def baseline_dialog(self):
        targets, g = self.targets()
        r = ask(self, "Subtract Baseline", [
            ("method", "Method", ["Asymmetric least squares", "Polynomial"]),
            ("lam", "Smoothness λ (ALS)", "1e5"), ("p", "Asymmetry p (ALS)", "0.01"),
            ("order", "Polynomial order", 2)])
        if not r:
            return
        for wb, xc, yc in targets:
            x, y = self.xy(wb, xc, yc)
            xs, ys = analysis.clean(x, y)
            if r["method"].startswith("Asym"):
                base = analysis.baseline_als(ys, num_or_none(r["lam"]) or 1e5, num_or_none(r["p"]) or 0.01)
            else:
                base = analysis.baseline_poly(xs, ys, r["order"])
            name = yc.long_name or yc.name
            self.add_result(wb, xs, base, f"Baseline of {name}", yc.units)
            self.add_result(wb, xs, ys - base, f"{name} - baseline", yc.units)
            if g:
                self.add_curve(g, xs, base, f"Baseline of {name}", "line", "#777777", "dash")
        if g:
            g.render()

    def find_peaks_dialog(self):
        targets, g = self.targets()
        r = ask(self, "Find Peaks", [("prom", "Minimum prominence (blank = 5% of range)", ""),
                                     ("dist", "Minimum distance (points)", 1)])
        if not r:
            return
        for wb, xc, yc in targets:
            x, y = self.xy(wb, xc, yc)
            peaks = analysis.find_peaks(x, y, num_or_none(r["prom"]), r["dist"])
            name = yc.long_name or yc.name
            self.say(f"Peaks in {wb.name} {name}: {len(peaks)} found\n" + "\n".join(
                f"  {k + 1}: center = {p['center']:.6g}, height = {p['height']:.6g}, FWHM = {p['fwhm']:.4g}"
                for k, p in enumerate(peaks)))
            if peaks:
                self.results_book("Peaks", [(h, "Y" if h != "Center" else "X", [p[h.lower()] for p in peaks])
                                            for h in ("Center", "Height", "FWHM", "Area", "Prominence")])
                if g:
                    self.add_curve(g, [p["center"] for p in peaks], [p["height"] for p in peaks],
                                   f"Peaks of {name}", "scatter", "#e41a1c", marker="down triangle", size=9)
        if g:
            g.render()
            self.activate(g.name)

    def multipeak_dialog(self):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("This graph has no data plots.")
        r = ask(self, "Multiple Peak Fit", [
            ("shape", "Peak shape", list(analysis.PEAK_SHAPES)),
            ("prom", "Minimum prominence for peak finding (blank = auto)", ""),
            ("centers", "Or give centers, comma separated (optional)", ""),
            ("plot", "Dataset", [f"{p['book']}  {p['y']}" for p in g.data_plots()])])
        if not r:
            return
        p = g.data_plots()[[f"{q['book']}  {q['y']}" for q in g.data_plots()].index(r["plot"])]
        x, y, _, yc = graphs.plot_data(p, self.books)
        centers = [num_or_none(c) for c in r["centers"].split(",") if num_or_none(c) is not None] or None
        res = analysis.multipeak_fit(x, y, r["shape"], centers, num_or_none(r["prom"]))
        self.snapshot(g)
        xs = np.linspace(res["xmin"], res["xmax"], 800)
        for k in range(len(res["peaks"])):
            self.add_curve(g, xs, res["component"](k, xs), f"Peak {k + 1}", "line",
                           graphs.COLORS[(k + 2) % len(graphs.COLORS)], "dash")
        self.add_curve(g, xs, res["total"](xs), f"{r['shape']} multi-peak fit")
        g.render()
        pk = res["peaks"]
        self.say(f"Multiple peak fit ({r['shape']}) of {p['book']} {yc.long_name or yc.name}: "
                 f"{len(pk)} peaks, baseline = {res['baseline']:.6g}, R² = {res['R2']:.6f}\n" + "\n".join(
                     f"  Peak {k + 1}: center = {q['center']:.6g}, height = {q['height']:.6g}, "
                     f"FWHM = {q['fwhm']:.4g}, area = {q['area']:.6g}" for k, q in enumerate(pk)))
        self.results_book("Peaks", [("Peak", "Label", [str(k + 1) for k in range(len(pk))])] +
                          [(h, "Y", [q[h.lower()] for q in pk]) for h in ("Center", "Height", "FWHM", "Area")])
        self.activate(g.name)

    # ---------------------------------------------------------- statistics
    def _stat_cols(self, minimum=1):
        v, cols = self.chosen()
        cols = [c for c in cols if c.role != "Label"]
        if len(cols) < minimum:
            raise UserError(f"Select at least {minimum} numeric column(s).")
        return v, cols

    def stats_descriptive(self):
        v, cols = self._stat_cols()
        res = [analysis.descriptive(c.numeric()) for c in cols]
        keys = list(dict.fromkeys(k for r in res for k in r))
        self.results_book("Stats", [("Statistic", "Label", keys)] +
                          [(c.label(), "Y", [r.get(k, math.nan) for k in keys]) for c, r in zip(cols, res)])

    def stats_normality(self):
        v, cols = self._stat_cols()
        for c in cols:
            r = analysis.normality(c.numeric())
            self.say(f"Shapiro-Wilk {v.wb.name} {c.label()}: W = {r['W']:.5f}, p = {r['p']:.4g} → "
                     f"{'consistent with normal' if r['normal (p > 0.05)'] else 'not normal'} at α = 0.05")

    def stats_frequency(self):
        v, cols = self._stat_cols()
        r = ask(self, "Frequency Count", [("bins", "Number of bins (blank = automatic)", "")])
        if r is None:
            return
        bins = int(num_or_none(r["bins"])) if num_or_none(r["bins"]) else "auto"
        for c in cols:
            centers, counts, _ = analysis.frequency(c.numeric(), bins)
            bv = self.results_book("Freq", [(f"Bin center of {c.label()}", "X", centers.tolist()),
                                            ("Count", "Y", counts.tolist())])
            bv.selectColumn(1)
            self.plot("column")

    def stats_t1(self):
        v, cols = self._stat_cols()
        r = ask(self, "One-Sample t-Test", [("mu", "Hypothesized mean", "0")])
        if r:
            for c in cols:
                t = analysis.ttest_one(c.numeric(), num_or_none(r["mu"]) or 0.0)
                self.say(f"One-sample t-test {c.label()} vs μ = {r['mu']}: t = {t['t']:.5g}, p = {t['p']:.4g}")

    def stats_t2(self):
        v, cols = self._stat_cols(2)
        r = ask(self, "Two-Sample t-Test", [("eq", "Assume equal variances (otherwise Welch)", False)])
        if r is not None:
            t = analysis.ttest_two(cols[0].numeric(), cols[1].numeric(), r["eq"])
            self.say(f"{'Student' if r['eq'] else 'Welch'} t-test {cols[0].label()} vs {cols[1].label()}: "
                     f"t = {t['t']:.5g}, p = {t['p']:.4g}")

    def stats_paired(self):
        v, cols = self._stat_cols(2)
        t = analysis.ttest_paired(cols[0].numeric(), cols[1].numeric())
        self.say(f"Paired t-test {cols[0].label()} vs {cols[1].label()}: t = {t['t']:.5g}, p = {t['p']:.4g}")

    def stats_anova(self):
        v, cols = self._stat_cols(2)
        r = analysis.anova_oneway([c.numeric() for c in cols])
        lines = [f"One-way ANOVA ({len(cols)} groups): F = {r['F']:.5g}, p = {r['p']:.4g}", "  Tukey HSD:"]
        lines += [f"    {cols[i].label()} vs {cols[j].label()}: diff = {d:.5g}, p = {p:.4g}"
                  for i, j, d, p in r["tukey"]]
        self.say("\n".join(lines))

    def stats_corr(self):
        v, cols = self._stat_cols(2)
        r = analysis.correlation(cols[0].numeric(), cols[1].numeric())
        self.say(f"Correlation {cols[0].label()} vs {cols[1].label()}: " +
                 ", ".join(f"{k} = {x:.5g}" for k, x in r.items()))

    # ---------------------------------------------------------- tools
    def tauc_dialog(self):
        targets, _ = self.targets()
        r = ask(self, "Tauc Plot", [("n", "Transition", ["Direct allowed (n = 2)", "Indirect allowed (n = 1/2)"])])
        if not r:
            return
        n = 2.0 if r["n"].startswith("Direct") else 0.5
        wb, xc, yc = targets[0]
        if xc is None:
            raise UserError("The absorbance column needs a wavelength X column (nm) to its left.")
        x, y = self.xy(wb, xc, yc)
        hv, t = analysis.tauc(x, y, n)
        bv = self.results_book("Tauc", [("Photon energy", "X", hv.tolist()),
                                        (f"(A·hν)^{'2' if n == 2 else '1/2'}", "Y", t.tolist())])
        bv.wb.columns[0].units = "eV"
        bv.selectColumn(1)
        self.plot("line")
        self.say("Tauc plot made. Zoom into the straight part of the absorption edge, "
                 "then use Tools → Band Gap from Visible Range.")

    def tauc_gap(self):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("Make a Tauc plot first.")
        x, y, _, _ = graphs.plot_data(g.data_plots()[0], self.books)
        lo, hi = g.xview()
        gap, a, b = analysis.tauc_gap(x, y, lo, hi)
        self.snapshot(g)
        xs = np.linspace(gap, hi, 50)
        self.add_curve(g, xs, a + b * xs, f"Edge fit: Eg = {gap:.3f} eV", "fit")
        g.spec.setdefault("reflines", []).append({"axis": "y", "value": 0.0})
        for key in ("x", "y"):
            g.spec[key] = dict(g.spec.get(key, {}), min=None, max=None)
        g.render()
        self.say(f"Band gap from the Tauc edge fitted between {lo:.4g} and {hi:.4g} eV: Eg = {gap:.4f} eV")

    def about(self):
        QMessageBox.about(self, "About Plotwise",
                          f"<h3>Plotwise {__version__}</h3><p>Free, open-source data plotting, curve fitting "
                          "and analysis for scientists.</p><p>MIT licence. Independent project, not affiliated "
                          "with any commercial software vendor.</p>")


class UserError(Exception):
    """A problem the user can fix; shown as a plain message."""


def _excepthook(kind, value, tb):
    # Last line of defence: show the error instead of letting Qt abort the app.
    traceback.print_exception(kind, value, tb)
    if QApplication.instance():
        QMessageBox.critical(None, "Plotwise", f"{kind.__name__}: {value}")


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Plotwise")
    app.setOrganizationName("Plotwise")
    sys.excepthook = _excepthook
    w = MainWindow()
    w.show()
    for a in sys.argv[1:]:
        if a.endswith(".plotwise"):
            w.open_project(a)
        elif os.path.exists(a):
            w.import_file(a)
    sys.exit(app.exec())
