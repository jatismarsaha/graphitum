"""Small forms built from a field list."""
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLineEdit,
                               QPlainTextEdit, QSpinBox)


def ask(parent, title, fields):
    """fields: [(key, label, default)]. A bool gives a checkbox, a list a drop-down (first item
    selected), an int a spin box, a 1-tuple (text,) a read-only preview, anything else a text box.
    Returns {key: value} or None."""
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
        elif isinstance(default, tuple):
            w = QPlainTextEdit(str(default[0]))
            w.setReadOnly(True)
            w.setLineWrapMode(QPlainTextEdit.NoWrap)
            w.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
            w.setMinimumSize(560, 220)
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
        elif isinstance(w, QPlainTextEdit):
            continue
        else:
            out[key] = w.text()
    return out


def popup(menu, global_pos):
    """Show a context menu and return the chosen action. One place, so tests can replace it."""
    return menu.exec(global_pos)
