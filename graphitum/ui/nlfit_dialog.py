"""Nonlinear curve fit dialog: model, parameter table (start / fixed / limits), range, bands."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from .. import plotting
from ..analysis import fitting
from .worksheet import num_or_none


class FitDialog(QDialog):
    def __init__(self, main, graph, default="Gauss"):
        super().__init__(main)
        self.main, self.graph = main, graph
        self.setWindowTitle("Nonlinear Curve Fit")
        self.resize(600, 620)
        lay = QVBoxLayout(self)
        f = QFormLayout()
        lay.addLayout(f)
        self.plot = QComboBox()
        for p in graph.data_plots():
            self.plot.addItem(f"{p['book']}  {p['y']}")
        self.category = QComboBox()
        self.category.addItems(["All"] + sorted(set(fitting.CATEGORY.values())) + ["Polynomial / Custom"])
        self.func = QComboBox()
        self.func.addItems(fitting.FIT_NAMES)
        self.category.currentTextChanged.connect(self._filter)
        self.func.setCurrentText(default)
        self.order = QSpinBox()
        self.order.setRange(1, 9)
        self.order.setValue(2)
        self.expr = QLineEdit("a*exp(-x/t) + c")
        self.pnames = QLineEdit("a, t, c")
        self.formula = QLabel()
        self.formula.setWordWrap(True)
        f.addRow("Dataset", self.plot)
        f.addRow("Category", self.category)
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
        self.band = QCheckBox("95% confidence band")
        self.band.setChecked(True)
        self.pred = QCheckBox("95% prediction band")
        self.resid = QCheckBox("Residuals panel under the graph")
        self.resid.setChecked(True)
        self.method = QComboBox()
        self.method.addItems(["Least squares (Levenberg-Marquardt)", "Robust (ignore outliers)",
                              "Orthogonal distance (errors in X and Y)"])
        lay.addWidget(self.method)
        self.weight = QCheckBox("Weight by the error column (1/σ²), when the data has one")
        self.weight.setChecked(True)
        self.scale = QComboBox()
        self.scale.addItems(["Scale errors with sqrt(reduced χ²): only when unweighted",
                             "Scale errors with sqrt(reduced χ²): always", "Scale errors with sqrt(reduced χ²): never"])
        for w in (self.in_view, self.band, self.pred, self.resid, self.weight, self.scale):
            lay.addWidget(w)
        lay.addWidget(QLabel("The report gives standard errors, 95% intervals, t values, R², reduced χ², "
                             "AIC and BIC, and warns about poorly determined parameters."))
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

    def _filter(self, cat):
        keep = self.func.currentText()
        names = (fitting.FIT_NAMES if cat == "All" else ["Polynomial", "Custom"] if cat == "Polynomial / Custom"
                 else [n for n in fitting.FIT_NAMES if fitting.CATEGORY.get(n) == cat])
        self.func.blockSignals(True)
        self.func.clear()
        self.func.addItems(names)
        if keep in names:
            self.func.setCurrentText(keep)
        self.func.blockSignals(False)
        self.fill()

    def scale_choice(self):
        """None = automatic (scale only when unweighted), True = always, False = never."""
        return [None, True, False][self.scale.currentIndex()]

    def opts(self):
        return {"order": self.order.value(), "expr": self.expr.text(), "params": self.pnames.text().split(",")}

    def fill(self):
        name = self.func.currentText()
        self.order.setEnabled(name == "Polynomial")
        self.expr.setEnabled(name == "Custom")
        self.pnames.setEnabled(name == "Custom")
        try:
            _, _, _, formula = fitting.model(name, **self.opts())
            p = self.graph.data_plots()[max(self.plot.currentIndex(), 0)]
            x, y, _, _ = plotting.plot_data(p, self.main.books)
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
