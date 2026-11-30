"""Layout Composer: several graphs on one publication page, labelled (a), (b), (c)..."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QListWidget,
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
        self.width_ = QDoubleSpinBox()
        self.width_.setRange(1, 30)
        self.width_.setSuffix(" in")
        self.width_.setValue(page["width"])
        self.height_ = QDoubleSpinBox()
        self.height_.setRange(1, 40)
        self.height_.setSuffix(" in")
        self.height_.setValue(page["height"])
        self.labels = QCheckBox("Panel labels (a), (b), ...")
        self.labels.setChecked(page.get("labels", True))
        f.addRow("Columns", self.cols)
        f.addRow("Page width", self.width_)
        f.addRow("Page height", self.height_)
        f.addRow(self.labels)
        row = QHBoxLayout()
        sync = QPushButton("Add all graphs")
        sync.clicked.connect(self.add_all)
        exp = QPushButton("Export...")
        exp.setDefault(True)
        exp.clicked.connect(lambda: main.guard(lambda: main.export_dialog(self)))
        row.addWidget(sync)
        row.addWidget(exp)
        f.addRow(row)
        for w in (self.cols, self.width_, self.height_):
            w.valueChanged.connect(self._settings)
        self.labels.toggled.connect(self._settings)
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

    def _settings(self, *a):
        n = max(1, len(self.page["cells"]))
        self.page.update(cols=self.cols.value(), rows=-(-n // self.cols.value()), width=self.width_.value(),
                         height=self.height_.value(), labels=self.labels.isChecked())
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
