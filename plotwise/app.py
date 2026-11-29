"""Plotwise desktop app: workbooks, graphs and fitting in one window."""
import math
import os
import sys

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
    QFileDialog, QFormLayout, QInputDialog, QLineEdit, QListWidget, QMainWindow,
    QMdiArea, QMdiSubWindow, QMessageBox, QPlainTextEdit, QSpinBox, QTableView,
    QTabWidget, QVBoxLayout, QWidget,
)

from . import __version__, core

META = ["Long Name", "Units", "Comments"]
NM = len(META)


def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.10g}" if isinstance(v, float) else str(v)


# ---------------------------------------------------------------- workbook

class BookModel(QAbstractTableModel):
    edited = Signal()

    def __init__(self, wb):
        super().__init__()
        self.wb = wb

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
        return None

    def setData(self, idx, value, role=Qt.EditRole):
        if role != Qt.EditRole:
            return False
        before = self.rowCount()
        self.set_cell(idx.row(), idx.column(), value)
        if self.rowCount() != before:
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
            return f"{c.name}({c.role})"
        return META[s] if s < NM else str(s - NM + 1)

    def refresh(self):
        self.beginResetModel()
        self.endResetModel()
        self.edited.emit()


class BookView(QTableView):
    kind = "Workbook"

    def __init__(self, wb):
        super().__init__()
        self.wb = wb
        self.model_ = BookModel(wb)
        self.setModel(self.model_)
        self.horizontalHeader().setDefaultSectionSize(110)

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
            for i in self.selectedIndexes():
                self.model_.set_cell(i.row(), i.column(), "")
            self.model_.refresh()
        else:
            super().keyPressEvent(e)

    def paste(self, text):
        """Paste a tab/comma separated block (e.g. from Excel) at the current cell."""
        cur = self.currentIndex()
        # no cursor yet: start at data row 1, not in the Long Name / Units rows
        r0, c0 = (cur.row(), cur.column()) if cur.isValid() else (NM, 0)
        sep = "\t" if "\t" in text else ","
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
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas)
        self.canvas.mpl_connect("button_press_event",
                                lambda ev: ev.dblclick and self.main.axes_dialog(self))
        self.render()

    @property
    def name(self):
        return self.spec["name"]

    def render(self):
        core.render_graph(self.fig, self.spec, self.main.books)
        self.canvas.draw_idle()

    def data_plots(self):
        return [p for p in self.spec["plots"] if "ydata" not in p]


class AxesDialog(QDialog):
    def __init__(self, parent, spec, has_right):
        super().__init__(parent)
        self.setWindowTitle("Axes")
        self.spec, self.fields = spec, {}
        tabs = QTabWidget()
        for key, label in [("x", "Bottom X"), ("y", "Left Y")] + ([("y2", "Right Y")] if has_right else []):
            cfg, w, f = spec.get(key, {}), QWidget(), QFormLayout()
            w.setLayout(f)
            ed = {k: QLineEdit("" if cfg.get(k) is None else str(cfg.get(k))) for k in ("title", "min", "max")}
            ed["log"] = QCheckBox("Logarithmic scale")
            ed["log"].setChecked(bool(cfg.get("log")))
            f.addRow("Title (blank = from column)", ed["title"])
            f.addRow("From (blank = auto)", ed["min"])
            f.addRow("To (blank = auto)", ed["max"])
            f.addRow(ed["log"])
            self.fields[key] = ed
            tabs.addTab(w, label)
        g, gf = QWidget(), QFormLayout()
        g.setLayout(gf)
        self.title = QLineEdit(spec.get("title", ""))
        self.legend = QCheckBox("Show legend")
        self.legend.setChecked(spec.get("legend", True))
        gf.addRow("Graph title", self.title)
        gf.addRow(self.legend)
        tabs.addTab(g, "Graph")
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(bb)

    def apply(self):
        for key, ed in self.fields.items():
            def num(s):
                s = s.text().strip()
                return float(s) if core.is_num(s) else None
            self.spec[key] = {"title": ed["title"].text().strip(), "min": num(ed["min"]),
                              "max": num(ed["max"]), "log": ed["log"].isChecked()}
        self.spec["title"] = self.title.text().strip()
        self.spec["legend"] = self.legend.isChecked()


class FitDialog(QDialog):
    def __init__(self, parent, graph, default="Gauss"):
        super().__init__(parent)
        self.setWindowTitle("Curve Fit")
        f = QFormLayout(self)
        self.plot = QComboBox()
        for p in graph.data_plots():
            self.plot.addItem(f"{p['book']}  {p['y']}")
        self.func = QComboBox()
        self.func.addItems(core.FIT_NAMES)
        self.func.setCurrentText(default)
        self.order = QSpinBox()
        self.order.setRange(1, 9)
        self.order.setValue(2)
        self.formula = QLineEdit()
        self.formula.setReadOnly(True)
        self.func.currentTextChanged.connect(self._show)
        self._show(default)
        f.addRow("Dataset", self.plot)
        f.addRow("Function", self.func)
        f.addRow("Polynomial order", self.order)
        f.addRow("Formula", self.formula)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _show(self, name):
        self.formula.setText(core.FITS[name][3] if name in core.FITS else "y = B0 + B1*x + B2*x^2 + ...")
        self.order.setEnabled(name == "Polynomial")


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
        self.books = {}
        self.views = []
        self.path = None
        self.dirty = False
        self.quiet = False
        self.mdi = QMdiArea()
        self.setCentralWidget(self.mdi)
        self.explorer = QListWidget()
        self.explorer.itemDoubleClicked.connect(lambda it: self.activate(it.text()))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        for title, w, area in [("Project Explorer", self.explorer, Qt.LeftDockWidgetArea),
                               ("Results Log", self.log, Qt.BottomDockWidgetArea)]:
            d = QDockWidget(title, self)
            d.setObjectName(title)
            d.setWidget(w)
            self.addDockWidget(area, d)
        self._menus()
        self.resize(1280, 820)
        self.new_book()
        self.dirty = False
        self._title()

    # -- helpers
    def _menus(self):
        mb = self.menuBar()

        def menu(title, items):
            m = mb.addMenu(title)
            for it in items:
                if it is None:
                    m.addSeparator()
                    continue
                text, slot, *key = it
                a = QAction(text, self)
                a.triggered.connect(lambda checked=False, s=slot: s())
                if key:
                    a.setShortcut(key[0])
                m.addAction(a)
            return m

        menu("&File", [
            ("New Project", self.new_project),
            ("New Workbook", self.new_book, QKeySequence.New),
            None,
            ("Open Project...", self.open_project, QKeySequence.Open),
            ("Save Project", self.save, QKeySequence.Save),
            ("Save Project As...", self.save_as, QKeySequence.SaveAs),
            None,
            ("Import Data (CSV, TXT, Excel)...", self.import_dialog, "Ctrl+I"),
            ("Export Graph...", self.export_dialog, "Ctrl+E"),
            None,
            ("Quit", self.close, QKeySequence.Quit),
        ])
        roles = [(f"Set as {r}", lambda r=r: self.set_role(r)) for r in core.ROLES]
        menu("&Column", roles + [
            None,
            ("Add New Column", self.add_column, "Ctrl+D"),
            ("Delete Column", self.delete_columns),
            ("Set Column Values...", self.set_values_dialog, "Ctrl+Shift+F"),
            ("Statistics on Columns", self.stats),
        ])
        menu("&Plot", [
            ("Line", lambda: self.plot("line")),
            ("Scatter", lambda: self.plot("scatter")),
            ("Line + Symbol", lambda: self.plot("line+symbol")),
            ("Column (Bar)", lambda: self.plot("column")),
            None,
            ("Double-Y Axis", lambda: self.plot("line+symbol", double_y=True)),
        ])
        menu("&Graph", [
            ("Axes...", lambda: self.axes_dialog(self.active(GraphView))),
            ("Add Selected Columns to Graph...", self.add_to_graph),
            ("Rescale", self.rescale, "Ctrl+R"),
        ])
        menu("&Analysis", [
            ("Fit Linear", lambda: self.fit_dialog("Linear")),
            ("Fit Polynomial...", lambda: self.fit_dialog("Polynomial")),
            ("Nonlinear Curve Fit...", lambda: self.fit_dialog("Gauss"), "Ctrl+Y"),
        ])
        menu("&Window", [("Tile", self.mdi.tileSubWindows), ("Cascade", self.mdi.cascadeSubWindows)])
        menu("&Help", [("About Plotwise", self.about)])

    def _title(self):
        name = os.path.basename(self.path) if self.path else "Untitled"
        self.setWindowTitle(f"{name}{' *' if self.dirty else ''} — Plotwise")

    def touch(self):
        self.dirty = True
        self._title()

    def unique(self, prefix):
        used = {v.name for v in self.views}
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
            QMessageBox.information(self, "Plotwise", f"Activate a {cls.kind.lower()} window first.")
        return v

    def add_window(self, view):
        self.views.append(view)
        sub = Sub(self, view)
        self.mdi.addSubWindow(sub)
        sub.resize(640, 460)
        sub.show()
        self.explorer.addItem(view.name)
        if isinstance(view, BookView):
            view.model_.edited.connect(lambda wb=view.wb: self.book_changed(wb))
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

    def say(self, text):
        self.log.appendPlainText(text + "\n")

    # -- project
    def new_book(self, wb=None):
        wb = wb or core.Workbook(self.unique("Book"))
        self.books[wb.name] = wb
        return self.add_window(BookView(wb))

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
            books, graphs = core.load_project(path)
        except Exception as ex:
            QMessageBox.critical(self, "Open failed", str(ex))
            return
        self.clear()
        for wb in books:
            self.new_book(wb)
        for g in graphs:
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
        graphs = [v.spec for v in self.views if isinstance(v, GraphView)]
        try:
            core.save_project(path, books, graphs)
        except Exception as ex:
            QMessageBox.critical(self, "Save failed", str(ex))
            return False
        self.path = path
        self.dirty = False
        self._title()
        return True

    def closeEvent(self, e):
        if self.ok_to_discard():
            e.accept()
        else:
            e.ignore()

    def import_dialog(self):
        paths = QFileDialog.getOpenFileNames(self, "Import Data", "",
                                             "Data (*.csv *.txt *.dat *.tsv *.xlsx);;All files (*)")[0]
        for p in paths:
            self.import_file(p)

    def import_file(self, path):
        try:
            wb = core.workbook_from_rows(self.unique(os.path.splitext(os.path.basename(path))[0][:20] + "_"),
                                         core.read_rows(path))
        except Exception as ex:
            QMessageBox.critical(self, "Import failed", f"{path}\n{ex}")
            return None
        self.say(f"Imported {path}: {len(wb.columns)} columns, {wb.nrows()} rows.")
        return self.new_book(wb)

    def export_dialog(self):
        g = self.need(GraphView)
        if not g:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Graph", g.name,
                                              "PNG (*.png);;SVG (*.svg);;PDF (*.pdf);;TIFF (*.tif)")
        if path:
            g.fig.savefig(path, dpi=300, bbox_inches="tight")
            self.say(f"Exported {g.name} to {path}")

    # -- columns
    def chosen(self):
        v = self.need(BookView)
        if not v:
            return None, []
        cols = v.selected_columns()
        if not cols:
            QMessageBox.information(self, "Plotwise", "Select one or more columns first (click a column header).")
        return v, [v.wb.columns[j] for j in cols]

    def set_role(self, role):
        v, cols = self.chosen()
        for c in cols:
            c.role = role
        if cols:
            v.model_.refresh()

    def add_column(self):
        v = self.need(BookView)
        if v:
            v.wb.add_column("Y")
            v.model_.refresh()

    def delete_columns(self):
        v, cols = self.chosen()
        for c in cols:
            v.wb.columns.remove(c)
        if cols:
            v.model_.refresh()

    def set_values_dialog(self):
        v, cols = self.chosen()
        if not cols:
            return
        expr, ok = QInputDialog.getText(
            self, "Set Column Values",
            f"{cols[0].name} =   (e.g. A*2,  col(B)^2,  sin(i/10),  (B-mean(B))/std(B))")
        if ok and expr.strip():
            try:
                for c in cols:
                    core.set_column_values(v.wb, c, expr, max(v.wb.nrows(), 1))
            except Exception as ex:
                QMessageBox.critical(self, "Formula error", str(ex))
            v.model_.refresh()

    def stats(self):
        v, cols = self.chosen()
        for c in cols:
            s = core.column_stats(c.numeric())
            self.say(f"Statistics {v.wb.name} {c.label()}: " + ", ".join(f"{k} = {x:.6g}" for k, x in s.items()))

    # -- plots
    def plot_specs(self, v, cols, kind, double_y=False):
        ys = [c for c in cols if c.role == "Y"] or [c for c in v.wb.columns if c.role == "Y"]
        sel_x = next((c for c in cols if c.role == "X"), None)
        plots = []
        for k, y in enumerate(ys):
            x = sel_x or v.wb.x_for(y)
            e = v.wb.err_for(y)
            plots.append({"book": v.wb.name, "y": y.name, "x": x.name if x else None,
                          "yerr": e.name if e else None, "kind": kind,
                          "axis": "right" if double_y and k > 0 else "left"})
        return plots

    def plot(self, kind, double_y=False):
        v = self.need(BookView)
        if not v:
            return None
        plots = self.plot_specs(v, [v.wb.columns[j] for j in v.selected_columns()], kind, double_y)
        if not plots:
            QMessageBox.information(self, "Plotwise", "There is no Y column to plot.")
            return None
        return self.new_graph(core.new_graph(self.unique("Graph"), plots))

    def add_to_graph(self):
        graphs = [x.name for x in self.views if isinstance(x, GraphView)]
        v, cols = self.chosen()
        if not cols or not graphs:
            return
        name, ok = QInputDialog.getItem(self, "Add to Graph", "Graph", graphs, len(graphs) - 1, False)
        if ok:
            g = next(x for x in self.views if isinstance(x, GraphView) and x.name == name)
            g.spec["plots"] += self.plot_specs(v, cols, "line+symbol")
            g.render()
            self.touch()

    def rescale(self):
        g = self.need(GraphView)
        if g:
            for key in ("x", "y", "y2"):
                g.spec.get(key, {}).update(min=None, max=None)
            g.render()

    def axes_dialog(self, g):
        if g is None:
            return
        d = AxesDialog(self, g.spec, any(p.get("axis") == "right" for p in g.spec["plots"]))
        if d.exec():
            d.apply()
            g.render()
            self.touch()

    # -- analysis
    def fit_dialog(self, default):
        g = self.need(GraphView)
        if not g or not g.data_plots():
            return
        d = FitDialog(self, g, default)
        if d.exec():
            self.do_fit(g, d.plot.currentIndex(), d.func.currentText(), d.order.value())

    def do_fit(self, g, index, name, order=2):
        p = g.data_plots()[index]
        x, y, e, yc = core.plot_data(p, self.books)
        try:
            r = core.fit(name, x, y, e, order)
        except Exception as ex:
            QMessageBox.critical(self, "Fit failed", str(ex))
            return None
        xs = np.linspace(r["xmin"], r["xmax"], 400)
        ys = r["func"](xs)
        ok = np.isfinite(ys)
        g.spec["plots"].append({"xdata": xs[ok].tolist(), "ydata": ys[ok].tolist(), "kind": "fit",
                                "color": "#e41a1c", "label": f"{name} fit of {yc.long_name or yc.name}"})
        g.render()
        self.say(core.fit_report(r, f"[{p['book']} {p['y']}]"))
        rb = core.Workbook(self.unique("Fit"), 0)
        cols = [rb.add_column(role) for role in ("Label", "Y", "yErr")]
        for c, ln in zip(cols, ("Parameter", "Value", "Standard Error")):
            c.long_name = ln
        cols[0].values = r["params"] + ["N", "R^2", "Adj. R^2", "Reduced Chi^2"]
        cols[1].values = r["values"] + [float(r["N"]), r["R2"], r["AdjR2"], r["RedChi2"]]
        cols[2].values = list(r["errors"])
        self.new_book(rb)
        return r

    def about(self):
        QMessageBox.about(self, "About Plotwise",
                          f"<b>Plotwise {__version__}</b><p>Free, open-source data plotting and "
                          "curve fitting for scientists.</p><p>MIT licence.</p>")


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Plotwise")
    w = MainWindow()
    w.show()
    for a in sys.argv[1:]:
        if a.endswith(".plotwise"):
            w.open_project(a)
        elif os.path.exists(a):
            w.import_file(a)
    sys.exit(app.exec())
