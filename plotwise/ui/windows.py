"""Matrix and note windows."""
import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import QPlainTextEdit, QTableView

from .worksheet import fmt, num_or_none


class MatrixModel(QAbstractTableModel):
    def __init__(self, m, before):
        super().__init__()
        self.m, self.before = m, before

    def rowCount(self, parent=QModelIndex()):
        return self.m.z.shape[0]

    def columnCount(self, parent=QModelIndex()):
        return self.m.z.shape[1]

    def data(self, idx, role=Qt.DisplayRole):
        if role in (Qt.DisplayRole, Qt.EditRole):
            v = self.m.z[idx.row(), idx.column()]
            return fmt(float(v)) if np.isfinite(v) else ""
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def setData(self, idx, value, role=Qt.EditRole):
        if role != Qt.EditRole:
            return False
        self.before()
        v = num_or_none(value)
        self.m.z[idx.row(), idx.column()] = np.nan if v is None else v
        self.dataChanged.emit(idx, idx)
        return True

    def flags(self, idx):
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable

    def headerData(self, s, orient, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        xs, ys = self.m.axes()
        return f"{xs[s]:.4g}" if orient == Qt.Horizontal else f"{ys[s]:.4g}"


class MatrixView(QTableView):
    """A matrix: rows are y, columns are x; headers show the coordinates."""
    kind = "Matrix"

    def __init__(self, main, m):
        super().__init__()
        self.main, self.m = main, m
        self.model_ = MatrixModel(m, lambda: main.snapshot(self))
        self.model_.dataChanged.connect(lambda *a: main.matrix_changed(m))
        self.setModel(self.model_)
        self.horizontalHeader().setDefaultSectionSize(80)

    @property
    def name(self):
        return self.m.name

    def refresh(self):
        self.model_.beginResetModel()
        self.model_.endResetModel()


class NoteView(QPlainTextEdit):
    kind = "Notes"

    def __init__(self, main, note):
        super().__init__(note.text)
        self.main, self.note = main, note
        self.setPlaceholderText("Notes: sample details, conditions, what to try next...")
        self.textChanged.connect(self._save)

    def _save(self):
        self.note.text = self.toPlainText()
        self.main.touch()

    @property
    def name(self):
        return self.note.name
