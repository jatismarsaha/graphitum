"""Python console with the project in scope."""
import contextlib
import io
import traceback

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit, QPlainTextEdit, QVBoxLayout, QWidget

from .. import core, plotting
from ..analysis import fitting, optics, peaks, signal, stats


class Console(QWidget):
    """books, matrices, np, core, plotting, fitting, signal, peaks, stats, optics and app."""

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
        self.ns = {"np": np, "core": core, "plotting": plotting, "fitting": fitting, "signal": signal,
                   "peaks": peaks, "stats": stats, "optics": optics, "app": main, "books": main.books,
                   "matrices": main.matrices}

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
