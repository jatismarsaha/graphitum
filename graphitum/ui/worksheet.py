"""Worksheet window: a virtualized grid (only visible cells are drawn) with sheet tabs."""
import math

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QApplication, QInputDialog, QMenu, QTabBar, QTableView, QVBoxLayout, QWidget

from .. import core

NM = len(core.META_FIELDS)  # Long Name, Units, Comments, F(x)= rows above the data


def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.10g}" if isinstance(v, float) else str(v)


def sparkline(values, w=44, h=14):
    """A tiny line drawing of a column's data for its header, or None when there is nothing to draw."""
    v = np.asarray(values, float)
    v = v[:: max(1, len(v) // 200)]  # at most ~200 points, so million-row columns stay instant
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return None
    lo, hi = float(v[ok].min()), float(v[ok].max())
    t = np.linspace(1, w - 1, len(v))
    yy = h - 1 - (v - lo) / ((hi - lo) or 1) * (h - 2)
    pm = QPixmap(w, h)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor("#3b82c4"), 1.2))
    p.drawPolyline(QPolygonF([QPointF(a, b) for a, b, k in zip(t, yy, ok) if k]))
    p.end()
    return pm


def num_or_none(text):
    t = str(text).strip()
    return float(t) if core.is_num(t) else None


class BookModel(QAbstractTableModel):
    edited = Signal()

    def __init__(self, wb, before=None):
        super().__init__()
        self.wb = wb
        self.before = before or (lambda wb: None)  # undo snapshot hook

    @property
    def sheet(self):
        return self.wb.sheet

    def rowCount(self, parent=QModelIndex()):
        return NM + max(self.sheet.nrows() + 20, 50)

    def columnCount(self, parent=QModelIndex()):
        return len(self.sheet.columns)

    def data(self, idx, role=Qt.DisplayRole):
        if idx.column() >= len(self.sheet.columns):
            return None
        c, r = self.sheet.columns[idx.column()], idx.row()
        if role in (Qt.DisplayRole, Qt.EditRole):
            return getattr(c, core.META_FIELDS[r]) if r < NM else fmt(c.get(r - NM))
        if role == Qt.BackgroundRole and r < NM:
            return QApplication.palette().alternateBase()
        if r >= NM and (r - NM) in c.mask:
            if role == Qt.ForegroundRole:
                return QColor("#e41a1c")
            if role == Qt.ToolTipRole:
                return "Masked: kept, but left out of analyses and fits"
        if role == Qt.ForegroundRole and (r < NM or c.role == "Disregard"):
            return QApplication.palette().placeholderText()
        if role == Qt.ToolTipRole and r == NM - 1 and c.formula_error:
            return f"Formula error: {c.formula_error}"
        if role == Qt.TextAlignmentRole and r >= NM:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def setData(self, idx, value, role=Qt.EditRole):
        if role != Qt.EditRole:
            return False
        self.before(self.wb)
        rows = self.rowCount()
        self.set_cell(idx.row(), idx.column(), value)
        if self.recalc() or self.rowCount() != rows:
            self.refresh()  # formulas changed other cells, or the grid grew
        else:
            self.dataChanged.emit(idx, idx)  # keep the cursor where it is
            self.edited.emit()
        return True

    def set_cell(self, r, j, value):
        while j >= len(self.sheet.columns):
            self.sheet.add_column("Y")
        c = self.sheet.columns[j]
        if r < NM:
            setattr(c, core.META_FIELDS[r], str(value).strip() if r == NM - 1 else str(value))
        else:
            c.set(r - NM, value)

    def recalc(self):
        """Recompute F(x) columns. True if any exist (so the whole grid must redraw)."""
        if any(c.formula for c in self.sheet.columns):
            core.recalc(self.sheet)
            return True
        return False

    def flags(self, idx):
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable

    def headerData(self, s, orient, role=Qt.DisplayRole):
        if orient == Qt.Horizontal and s < len(self.sheet.columns):
            c = self.sheet.columns[s]
            if role == Qt.DisplayRole:
                return c.header()
            if role == Qt.ToolTipRole:
                return c.label() + (f"\nF(x) = {c.formula}" if c.formula else "")
            if role == Qt.DecorationRole and c.role != "Label":
                return sparkline(c.data)  # raw data: a copy per header paint would cost a million-row column
        elif orient == Qt.Vertical and role == Qt.DisplayRole:
            return core.META_LABELS[s] if s < NM else str(s - NM + 1)
        return None

    def refresh(self):
        self.beginResetModel()
        self.endResetModel()
        self.edited.emit()


class BookView(QWidget):
    """A workbook window: the grid plus sheet tabs underneath."""
    kind = "Workbook"

    def __init__(self, wb, before=None):
        super().__init__()
        self.wb = wb
        self.model_ = BookModel(wb, before)
        self.table = QTableView()
        self.table.setModel(self.model_)
        self.table.horizontalHeader().setDefaultSectionSize(120)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.installEventFilter(self)
        self.tabs = QTabBar()
        self.tabs.setShape(QTabBar.RoundedSouth)
        self.tabs.setDocumentMode(True)
        self.tabs.currentChanged.connect(self._switch)
        self.tabs.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tabs.customContextMenuRequested.connect(self._tab_menu)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.table)
        lay.addWidget(self.tabs)
        self.model_.modelReset.connect(self.sync_tabs)
        self.sync_tabs()
        self.table.setCurrentIndex(self.model_.index(NM, 0))  # start on data row 1, not the header rows

    @property
    def name(self):
        return self.wb.name

    # -- sheets
    def sync_tabs(self):
        self.tabs.blockSignals(True)
        while self.tabs.count():
            self.tabs.removeTab(0)
        for s in self.wb.sheets:
            self.tabs.addTab(s.name)
        self.tabs.addTab("+")
        self.tabs.setCurrentIndex(self.wb.active)
        self.tabs.blockSignals(False)

    def _switch(self, i):
        if i == len(self.wb.sheets):  # the "+" tab
            self.model_.before(self.wb)
            self.wb.add_sheet()
        else:
            self.wb.active = i
        self.model_.refresh()

    def _tab_menu(self, pos):
        i = self.tabs.tabAt(pos)
        if i < 0 or i >= len(self.wb.sheets):
            return
        m = QMenu(self)
        ren = m.addAction("Rename Sheet...")
        dele = m.addAction("Delete Sheet")
        dele.setEnabled(len(self.wb.sheets) > 1)
        from . import dialogs
        a = dialogs.popup(m, self.tabs.mapToGlobal(pos))
        if a is ren:
            name, ok = QInputDialog.getText(self, "Rename Sheet", "Sheet name", text=self.wb.sheets[i].name)
            if ok and name.strip() and name.strip() not in {s.name for s in self.wb.sheets}:
                self.model_.before(self.wb)
                self.wb.sheets[i].name = name.strip()
                self.model_.refresh()
        elif a is dele:
            self.model_.before(self.wb)
            del self.wb.sheets[i]
            self.wb.active = min(self.wb.active, len(self.wb.sheets) - 1)
            self.model_.refresh()

    # -- selection and clipboard (the grid's API, kept on the window for callers)
    def selectColumn(self, j):
        self.table.selectColumn(j)

    def selectAll(self):
        self.table.selectAll()

    def selected_ranges(self):
        """[(top, bottom, left, right)] of the selection, inclusive. Never lists cells one by one:
        a selected million-row column is one range, and selectedIndexes() would call flags() per cell."""
        return [(r.top(), r.bottom(), r.left(), r.right()) for r in self.table.selectionModel().selection()]

    def selected_columns(self):
        return sorted({j for _, _, a, b in self.selected_ranges() for j in range(a, b + 1)})

    def eventFilter(self, obj, e):
        if obj is self.table and e.type() == e.Type.KeyPress:
            if e.matches(QKeySequence.Paste):
                self.paste(QApplication.clipboard().text())
                return True
            if e.matches(QKeySequence.Copy):
                self.copy()
                return True
            if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.table.state() != QTableView.EditingState:
                self.model_.before(self.wb)
                for top, bottom, left, right in self.selected_ranges():
                    for j in range(left, min(right + 1, len(self.wb.columns))):
                        for r in range(top, min(bottom + 1, NM)):
                            self.model_.set_cell(r, j, "")
                        c, lo, hi = self.wb.columns[j], max(top - NM, 0), bottom - NM + 1
                        if hi > lo:  # data rows cleared in one slice, not cell by cell
                            c.data[lo:hi] = np.nan
                            c.text = {k: t for k, t in c.text.items() if not lo <= k < hi}
                self.model_.recalc()
                self.model_.refresh()
                return True
        return False

    def paste(self, text):
        """Paste a tab/comma separated block (e.g. from Excel) at the current cell."""
        if not text:
            return
        cur = self.table.currentIndex()
        r0, c0 = (cur.row(), cur.column()) if cur.isValid() else (NM, 0)
        sep = "\t" if "\t" in text else ","
        self.model_.before(self.wb)
        lines = text.rstrip("\r\n").splitlines()
        if r0 < NM and not (len(lines) == 1 and sep not in lines[0]):
            # A block pasted on the header rows: leading text lines (titles, units) fill the header rows
            # but never F(x); numbers always start at data row 1. A single cell pastes where it is.
            r = r0
            while lines and r < NM - 1 and not any(core.is_num(v) for v in lines[0].split(sep) if v.strip()):
                for dc, v in enumerate(lines.pop(0).split(sep)):
                    self.model_.set_cell(r, c0 + dc, v)
                r += 1
            r0 = NM
            if not lines:
                self.model_.refresh()
                return
        need = r0 - NM + len(lines)
        for dc in range(max(len(ln.split(sep)) for ln in lines)):
            if c0 + dc >= len(self.wb.columns):
                self.wb.add_column("Y")
            c = self.wb.columns[c0 + dc]
            if len(c) < need:  # grow once, not once per pasted row
                c.data = np.concatenate([c.data, np.full(need - len(c), np.nan)])
        for dr, line in enumerate(lines):
            for dc, v in enumerate(line.split(sep)):
                self.model_.set_cell(r0 + dr, c0 + dc, v)
        self.model_.recalc()
        self.model_.refresh()

    def copy(self):
        rs = self.selected_ranges()
        if not rs:
            return
        rows = range(min(r[0] for r in rs), max(r[1] for r in rs) + 1)
        cols = range(min(r[2] for r in rs), max(r[3] for r in rs) + 1)
        m = self.model_
        QApplication.clipboard().setText("\n".join(
            "\t".join(m.data(m.index(r, c)) or "" for c in cols) for r in rows))
