"""Properties inspector: live settings for the active graph (graph, axes, each plot)
or workbook (each column). Every edit is undoable and redraws immediately."""
import math

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from .. import core, plotting
from .graph_window import GraphView
from .worksheet import BookView, num_or_none


class Inspector(QScrollArea):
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
            lay.addWidget(QLabel("Select a workbook or graph to see its settings."))
        lay.addStretch()
        self.setWidget(body)

    def refresh(self):
        self.show_for(self.view)

    def _changed(self):
        self.view.render()
        self.main.touch()

    def _graph(self, lay, gv):
        g = gv.spec
        box = QGroupBox("Graph")
        f = QFormLayout(box)
        self._line(f, "Title", g, "title")
        self._combo(f, "Font", g, "font_family", plotting.FONTS)
        self._spin(f, "Font size", g, "font", 6, 32)
        self._combo(f, "Tick direction", g, "ticks", ["in", "out", "inout"])
        self._check(f, "Minor ticks", g, "minor", default=True)
        self._dspin(f, "Tick length (pt)", g, "tick_len", 3.5)
        self._dspin(f, "Tick width (pt)", g, "tick_width", 0.8)
        self._dspin(f, "Axis line width (pt)", g, "axis_width", 1.2)
        self._combo(f, "Top and right axes", g, "frame", plotting.FRAMES)
        self._check(f, "Grid lines", g, "grid")
        self._combo(f, "Legend", g, "legend_loc", plotting.LEGEND_LOCS)
        self._check(f, "Legend frame", g, "legend_frame")
        self._combo(f, "Layout", g, "layout", plotting.LAYOUTS)
        self._combo(f, "Coordinates", g, "type", ["cartesian", "polar"])
        self._dspin(f, "Waterfall offset", g, "offset")
        self._combo(f, "Color map", g, "cmap", plotting.CMAPS)
        self._combo(f, "Colours", g, "palette", list(plotting.PALETTES))
        self._combo(f, "Export size", g, "size", list(plotting.FIGURE_SIZES))
        lay.addWidget(box)
        right = any(p.get("axis") == "right" for p in g["plots"])
        for key, label in [("x", "Bottom X axis"), ("y", "Left Y axis")] + ([("y2", "Right Y axis")] if right else []):
            box = QGroupBox(label)
            f = QFormLayout(box)
            cfg = g.setdefault(key, {})
            self._line(f, "Title", cfg, "title", placeholder=r"from column; cm\+(-1), \g(m)m or $...$")
            self._num(f, "From", cfg, "min")
            self._num(f, "To", cfg, "max")
            self._combo(f, "Scale", cfg, "scale", plotting.SCALES, default=plotting.axis_scale(cfg))
            self._check(f, "Reverse", cfg, "reverse")
            self._num(f, "Major tick every", cfg, "step")
            self._num(f, "Minor ticks between", cfg, "minor_n")
            self._combo(f, "Tick labels", cfg, "format", plotting.TICK_FORMATS)
            self._num(f, "Decimal places", cfg, "decimals")
            if key == "y":
                self._break(f, cfg)
            lay.addWidget(box)
        self.plot_boxes = []
        for k, p in enumerate(g["plots"]):
            if "matrix" in p:
                name = f"matrix {p['matrix']}"
            elif "ydata" in p:
                name = p.get("label") or p.get("kind", "curve")
            else:
                name = p.get("label") or f"{p.get('book')} {p.get('y')}"
            box = QGroupBox(f"Plot {k + 1}: {name}")
            f = QFormLayout(box)
            self._line(f, "Legend text", p, "label", placeholder="from Long Name")
            if "ydata" not in p and "matrix" not in p:
                self._combo(f, "Type", p, "kind", plotting.KINDS)
                self._combo(f, "Y axis", p, "axis", ["left", "right"])
            elif "matrix" in p:
                self._combo(f, "Type", p, "kind", plotting.MATRIX_KINDS)
            self._color(f, p, k)
            self._combo(f, "Symbol", p, "marker", list(plotting.MARKERS),
                        default=plotting.MARKER_CYCLE[k % len(plotting.MARKER_CYCLE)])
            self._dspin(f, "Symbol size", p, "size", 6.0)
            self._check(f, "Hollow symbol", p, "hollow")
            self._combo(f, "Line style", p, "linestyle", list(plotting.LINESTYLES))
            self._dspin(f, "Line width", p, "linewidth", 1.5)
            if p.get("yerr") or p.get("xerr"):
                self._dspin(f, "Error bar cap size", p, "capsize", 2.0 if p.get("kind") == "grouped column" else 3.0)
                self._dspin(f, "Error bar line width", p, "errwidth", 1.0)
            if "matrix" in p or p.get("kind") in ("contour", "heatmap", "color map"):
                self._num(f, "Contour levels", p, "levels")
                self._num(f, "Colour scale from", p, "zmin")
                self._num(f, "Colour scale to", p, "zmax")
            self.plot_boxes.append(box)
            rm = QPushButton("Remove from graph")
            rm.clicked.connect(lambda checked=False, i=k: self._remove(gv, i))
            f.addRow(rm)
            lay.addWidget(box)

    def _remove(self, gv, i):
        self.main.snapshot(gv)
        del gv.spec["plots"][i]
        self._changed()
        self.refresh()

    def _book(self, lay, bv):
        for c in bv.wb.columns:
            box = QGroupBox(f"Column {c.header()}")
            f = QFormLayout(box)
            combo = QComboBox()
            combo.addItems(core.ROLES)
            combo.setCurrentText(c.role)
            combo.currentTextChanged.connect(lambda r, c=c: self._set_col(bv, c, "role", r))
            f.addRow("Plot as", combo)
            for field, label in zip(core.META_FIELDS, core.META_LABELS):
                e = QLineEdit(getattr(c, field))
                if field == "formula":
                    e.setPlaceholderText("e.g. col(A)*2 or np.sin(col(\"A\"))")
                    e.setToolTip(c.formula_error or "")
                e.editingFinished.connect(lambda c=c, field=field, e=e: self._set_col(bv, c, field, e.text()))
                f.addRow(label, e)
            lay.addWidget(box)

    def _set_col(self, bv, c, field, value):
        if getattr(c, field) != value:
            self.main.snapshot(bv)
            setattr(c, field, value)
            bv.model_.recalc()
            bv.model_.refresh()

    # -- editors bound to a dict key
    def _line(self, f, label, d, key, placeholder=""):
        e = QLineEdit(str(d.get(key) or ""))
        e.setPlaceholderText(placeholder)
        e.editingFinished.connect(lambda: self._set(d, key, e.text().strip()))
        f.addRow(label, e)

    def _num(self, f, label, d, key):
        e = QLineEdit("" if d.get(key) is None else f"{d[key]:g}")
        e.setPlaceholderText("auto")
        # inf/nan read as numbers but are not JSON-safe: treat them as empty (auto)
        e.editingFinished.connect(lambda: self._set(d, key, (lambda v: v if v is not None and math.isfinite(v)
                                                            else None)(num_or_none(e.text()))))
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

    def _check(self, f, label, d, key, default=False):
        c = QCheckBox()
        c.setChecked(bool(d.get(key, default)))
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
        cur = p.get("color") or plotting.COLORS[k % len(plotting.COLORS)]
        b.setStyleSheet(f"background:{cur}; min-height:18px; border-radius:5px;")

        def pick():
            c = QColorDialog.getColor(QColor(p.get("color") or cur), self, "Plot color")
            if c.isValid():
                b.setStyleSheet(f"background:{c.name()}; min-height:18px; border-radius:5px;")
                self._set(p, "color", c.name())
        b.clicked.connect(pick)
        f.addRow("Color", b)

    def _break(self, f, cfg):
        b = cfg.get("break")
        e = QLineEdit("" if not b else f"{b[0]:g}, {b[1]:g}")
        e.setPlaceholderText("none (e.g. 5, 90)")

        def done():
            parts = [num_or_none(t) for t in e.text().split(",")]
            val = [min(parts), max(parts)] if len(parts) == 2 and None not in parts and parts[0] != parts[1] else None
            self._set(cfg, "break", val)
        e.editingFinished.connect(done)
        f.addRow("Axis break from, to", e)

    def focus_plot(self, k):
        """Scroll to plot k's settings and outline them briefly."""
        boxes = getattr(self, "plot_boxes", [])
        if 0 <= k < len(boxes):
            self.ensureWidgetVisible(boxes[k], 0, 40)
            boxes[k].setStyleSheet("QGroupBox { border: 2px solid palette(highlight); }")
            from PySide6.QtCore import QTimer
            QTimer.singleShot(1500, lambda b=boxes[k]: b.setStyleSheet(""))

    def _set(self, d, key, value):
        if d.get(key) == value:
            return
        self.main.snapshot(self.view)
        d[key] = value
        if key == "scale":
            d.pop("log", None)  # the older flag would override the new scale
        self._changed()
