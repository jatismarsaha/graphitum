"""Layout Composer: several graphs on one publication page, labelled (a), (b), (c)..."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QListWidget,
                               QListWidgetItem, QPushButton, QSpinBox, QVBoxLayout, QWidget)
from PySide6.QtCore import Qt

from .. import plotting


class LayoutView(QWidget):
    kind = "Layout"

    def __init__(self, main, page):
        super().__init__()
        self.main, self.page = main, page
        self.fig = Figure(figsize=(page["width"], page["height"]), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        side = QWidget()
        side.setMaximumWidth(260)
        f = QFormLayout(side)
        self.list = QListWidget()
        self.list.setDragDropMode(QListWidget.InternalMove)
        self.list.model().rowsMoved.connect(self._reorder)
        self.list.itemChanged.connect(self._reorder)
        f.addRow(self.list)
        self.cols = QSpinBox()
        self.cols.setRange(1, 6)
        self.cols.setValue(int(page["cols"]))
        self.units = QComboBox()
        self.units.addItems(["in", "cm"])
        self.units.setCurrentText(page.get("units", "in"))
        self.width_, self.height_ = QDoubleSpinBox(), QDoubleSpinBox()
        self._show_units()
        self.labels = QCheckBox("Panel labels (a), (b), ...")
        self.labels.setChecked(page.get("labels", True))
        self.label_size = QSpinBox()
        self.label_size.setRange(5, 36)
        self.label_size.setValue(int(page.get("label_size", 13)))
        self.font_ = QDoubleSpinBox()
        self.font_.setRange(4, 24)
        self.font_.setValue(float(page.get("font", 7.5)))
        self.span_c, self.span_r = QSpinBox(), QSpinBox()
        for s in (self.span_c, self.span_r):
            s.setRange(1, 6)
        f.addRow("Columns", self.cols)
        f.addRow("Units", self.units)
        f.addRow("Page width", self.width_)
        f.addRow("Page height", self.height_)
        f.addRow(self.labels)
        f.addRow("Label size (pt)", self.label_size)
        f.addRow("Largest panel text (pt)", self.font_)
        f.addRow("Selected spans columns", self.span_c)
        f.addRow("Selected spans rows", self.span_r)
        row = QHBoxLayout()
        sync = QPushButton("Add all graphs")
        sync.clicked.connect(self.add_all)
        exp = QPushButton("Export...")
        exp.setDefault(True)
        exp.clicked.connect(lambda: main.guard(lambda: main.export_dialog(self)))
        row.addWidget(sync)
        row.addWidget(exp)
        f.addRow(row)
        for w in (self.cols, self.width_, self.height_, self.label_size, self.font_):
            w.valueChanged.connect(self._changed)
        self.labels.toggled.connect(self._changed)
        self.units.currentTextChanged.connect(self._unit_changed)
        self.list.currentItemChanged.connect(self._show_span)
        for s in (self.span_c, self.span_r):
            s.valueChanged.connect(self._span)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(side)
        self.fill_list()
        self.render()

    @property
    def name(self):
        return self.page["name"]

    def fill_list(self):
        self.list.blockSignals(True)
        self.list.clear()
        names = [v.name for v in self.main.views if v.kind == "Graph"]
        for n in self.page["cells"] + [n for n in names if n not in self.page["cells"]]:
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if n in self.page["cells"] else Qt.Unchecked)
            self.list.addItem(it)
        self.list.blockSignals(False)

    def add_all(self):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.Checked)
        self._reorder()

    def _reorder(self, *a):
        self.main.snapshot(self)
        self.page["cells"] = [self.list.item(i).text() for i in range(self.list.count())
                              if self.list.item(i).checkState() == Qt.Checked]
        self._settings()

    def _per_inch(self):
        return 2.54 if self.page.get("units", "in") == "cm" else 1.0

    def _show_units(self):
        """The page is stored in inches; the boxes show it in the chosen unit."""
        k, u = self._per_inch(), self.page.get("units", "in")
        for box, key, hi in ((self.width_, "width", 30), (self.height_, "height", 40)):
            box.blockSignals(True)
            box.setRange(1 * k, hi * k)
            box.setSuffix(f" {u}")
            box.setValue(self.page[key] * k)
            box.blockSignals(False)

    def _unit_changed(self, unit):
        self.page["units"] = unit
        self._show_units()
        self.main.touch()

    def _show_span(self, *a):
        it = self.list.currentItem()
        cs, rs = (self.page.get("span", {}).get(it.text()) if it else None) or [1, 1]
        for box, v in ((self.span_c, cs), (self.span_r, rs)):
            box.blockSignals(True)
            box.setValue(int(v))
            box.blockSignals(False)

    def _span(self, *a):
        it = self.list.currentItem()
        if it is None:
            return
        self.main.snapshot(self)
        span = self.page.setdefault("span", {})
        span[it.text()] = [self.span_c.value(), self.span_r.value()]
        if span[it.text()] == [1, 1]:
            del span[it.text()]
        self._settings()

    def _changed(self, *a):
        self.main.snapshot(self)
        self._settings()

    def _settings(self, *a):
        n = max(1, len(self.page["cells"]))
        k = self._per_inch()
        self.page.update(cols=self.cols.value(), rows=-(-n // self.cols.value()), width=self.width_.value() / k,
                         height=self.height_.value() / k, labels=self.labels.isChecked(),
                         label_size=self.label_size.value(), font=self.font_.value())
        self.main.touch()
        self.render()

    def specs(self):
        return {v.name: v.spec for v in self.main.views if v.kind == "Graph"}

    def render(self):
        # on screen the page fits the window; export uses the page's real size in inches
        plotting.render_page(self.fig, self.page, self.specs(), self.main.books, self.main.matrices)
        self.canvas.draw_idle()

    # export uses the same call as a graph window
    def savefig(self, path, dpi):
        plotting.export_page(self.page, self.specs(), self.main.books, path, dpi, self.main.matrices)
