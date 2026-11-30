"""Light/dark theme and the toolbar icons (drawn here, no icon files to ship)."""
from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

LIGHT = {"bg": "#f5f6f8", "panel": "#ffffff", "alt": "#f0f2f5", "border": "#dfe3e8", "text": "#1d2129",
         "muted": "#6b7280", "accent": "#2f6fed", "accent_text": "#ffffff", "hover": "#e8edf7",
         "sel": "#dbe6fd", "grid": "#e6e9ee"}
DARK = {"bg": "#1b1d21", "panel": "#24272c", "alt": "#2b2f35", "border": "#363b42", "text": "#e6e8eb",
        "muted": "#9aa1ab", "accent": "#5b8cff", "accent_text": "#ffffff", "hover": "#30353d",
        "sel": "#2c3d63", "grid": "#33373e"}


def is_dark():
    try:
        return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:  # Qt < 6.5 has no color-scheme hint
        return QGuiApplication.palette().window().color().lightness() < 128


def tokens(dark=None):
    return DARK if (is_dark() if dark is None else dark) else LIGHT


def apply(app, dark=None):
    t = tokens(dark)
    app.setStyle("Fusion")
    pal = QPalette()
    for role, key in [(QPalette.Window, "bg"), (QPalette.Base, "panel"), (QPalette.AlternateBase, "alt"),
                      (QPalette.Text, "text"), (QPalette.WindowText, "text"), (QPalette.Button, "panel"),
                      (QPalette.ButtonText, "text"), (QPalette.Highlight, "accent"),
                      (QPalette.HighlightedText, "accent_text"), (QPalette.ToolTipBase, "panel"),
                      (QPalette.ToolTipText, "text"), (QPalette.PlaceholderText, "muted")]:
        pal.setColor(role, QColor(t[key]))
    app.setPalette(pal)
    app.setStyleSheet(QSS.format(**t))
    return t


QSS = """
QMainWindow, QDialog {{ background: {bg}; color: {text}; }}
QWidget {{ font-size: 13px; }}
QMenuBar {{ background: {bg}; border-bottom: 1px solid {border}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: 6px; background: transparent; }}
QMenuBar::item:selected {{ background: {hover}; }}
QMenu {{ background: {panel}; border: 1px solid {border}; border-radius: 8px; padding: 5px; }}
QMenu::item {{ padding: 6px 26px 6px 14px; border-radius: 5px; }}
QMenu::item:selected {{ background: {accent}; color: {accent_text}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: 5px 8px; }}
QToolBar {{ background: {bg}; border: none; border-bottom: 1px solid {border}; padding: 4px 8px; spacing: 2px; }}
QToolBar::separator {{ width: 1px; background: {border}; margin: 6px 6px; }}
QToolButton {{ border: none; border-radius: 7px; padding: 6px; background: transparent; }}
QToolButton:hover {{ background: {hover}; }}
QToolButton:checked, QToolButton:pressed {{ background: {sel}; }}
QDockWidget {{ titlebar-close-icon: none; color: {muted}; }}
QDockWidget::title {{ background: {bg}; padding: 8px 10px; font-weight: 600; text-transform: uppercase; }}
QMdiArea {{ background: {bg}; }}
QTabBar::tab {{ background: transparent; color: {muted}; padding: 7px 16px; border: none;
               border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {text}; border-bottom: 2px solid {accent}; }}
QTabBar::tab:hover {{ color: {text}; }}
QTableView {{ background: {panel}; gridline-color: {grid}; border: 1px solid {border}; border-radius: 6px;
             selection-background-color: {sel}; selection-color: {text}; }}
QHeaderView::section {{ background: {alt}; color: {muted}; border: none; border-right: 1px solid {border};
                       border-bottom: 1px solid {border}; padding: 5px 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {alt}; border: none; }}
QListWidget, QTreeWidget, QPlainTextEdit, QTextEdit {{ background: {panel}; border: 1px solid {border};
             border-radius: 8px; padding: 4px; }}
QListWidget::item {{ padding: 6px 8px; border-radius: 6px; }}
QListWidget::item:selected {{ background: {sel}; color: {text}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {panel}; border: 1px solid {border};
             border-radius: 6px; padding: 4px 8px; min-height: 20px; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {accent}; }}
QComboBox QAbstractItemView {{ background: {panel}; border: 1px solid {border}; selection-background-color: {accent}; }}
QPushButton {{ background: {panel}; border: 1px solid {border}; border-radius: 7px; padding: 6px 14px; }}
QPushButton:hover {{ background: {hover}; }}
QPushButton:default {{ background: {accent}; color: {accent_text}; border: 1px solid {accent}; }}
QGroupBox {{ border: 1px solid {border}; border-radius: 8px; margin-top: 14px; padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {muted}; font-weight: 600; }}
QStatusBar {{ background: {bg}; color: {muted}; border-top: 1px solid {border}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {border}; border-radius: 4px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {muted}; border-radius: 4px; background: {panel}; }}
QCheckBox::indicator:checked {{ background: {accent}; border: 1px solid {accent}; }}
QTabBar::close-button {{ subcontrol-position: right; margin-left: 4px; }}
QToolTip {{ background: {panel}; color: {text}; border: 1px solid {border}; border-radius: 6px; padding: 4px 8px; }}
"""

_AX = '<path d="M3 3v18h18"/>'
ICONS = {
    "book": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M9 4v16M15 4v16"/>',
    "open": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "save": '<path d="M5 3h11l4 4v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M7 3v5h8V3M7 21v-7h10v7"/>',
    "import": '<path d="M12 3v12M7 10l5 5 5-5M4 20h16"/>',
    "export": '<path d="M12 16V4M7 9l5-5 5 5M4 20h16"/>',
    "undo": '<path d="M9 14L4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/>',
    "redo": '<path d="M15 14l5-5-5-5"/><path d="M20 9H9.5a5.5 5.5 0 0 0 0 11H13"/>',
    "line": _AX + '<path d="M6 16l4-5 4 3 6-8"/>',
    "scatter": _AX + '<circle cx="8" cy="15" r="1.6"/><circle cx="12" cy="10" r="1.6"/><circle cx="15.5" cy="13" r="1.6"/><circle cx="19" cy="7" r="1.6"/>',
    "column": _AX + '<path d="M7 21v-6M11.5 21v-10M16 21v-8M20.5 21V7" stroke-width="3"/>',
    "area": _AX + '<path d="M3 21l5-7 4 3 5-8 4 4v8z" fill="currentColor" fill-opacity="0.25"/>',
    "histogram": _AX + '<path d="M5 21v-5h3v-6h3v-4h3v7h3v4h3v4"/>',
    "box": '<path d="M12 3v4M12 17v4M9 3h6M9 21h6"/><rect x="6" y="7" width="12" height="10" rx="1"/><path d="M6 12h12"/>',
    "contour": '<ellipse cx="12" cy="12" rx="9" ry="7"/><ellipse cx="12" cy="12" rx="5.5" ry="4"/><ellipse cx="12" cy="12" rx="2" ry="1.4"/>',
    "cube": '<path d="M12 2l9 5v10l-9 5-9-5V7z"/><path d="M3 7l9 5 9-5M12 12v10"/>',
    "fit": _AX + '<circle cx="7" cy="16" r="1.2"/><circle cx="11" cy="10" r="1.2"/><circle cx="15" cy="9" r="1.2"/><circle cx="19" cy="13" r="1.2"/><path d="M5 19c4-12 10-12 15-4"/>',
    "peak": '<path d="M2 20h20"/><path d="M3 19c4 0 5-15 9-15s5 15 9 15"/>',
    "stats": '<path d="M18 4H6l6 8-6 8h12"/>',
    "console": '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="M6 9l4 3-4 3M12 15h6"/>',
    "home": '<path d="M3 11l9-8 9 8"/><path d="M5 9.5V21h14V9.5"/>',
    "pan": '<path d="M12 2v20M2 12h20M12 2l-3 3M12 2l3 3M12 22l-3-3M12 22l3-3M2 12l3-3M2 12l3 3M22 12l-3-3M22 12l-3 3"/>',
    "zoom": '<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21M10.5 7.5v6M7.5 10.5h6"/>',
    "copy": '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/>',
    "axes": '<path d="M4 20V4M4 20h16M4 4l-2 3M4 4l2 3M20 20l-3-2M20 20l-3 2"/>',
    "reader": '<circle cx="12" cy="12" r="7"/><path d="M12 2v5M12 17v5M2 12h5M17 12h5"/><circle cx="12" cy="12" r="1.2" fill="currentColor"/>',
    "layout": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 12h18M12 3v18"/>',
    "note": '<path d="M6 3h9l4 4v14H6z"/><path d="M15 3v4h4M9 12h7M9 16h7"/>',
    "smooth": '<path d="M2 14l2-3 2 4 2-6 2 5 2-3" opacity="0.5"/><path d="M2 15c4-6 8 2 12-3s5-2 8-2"/>',
}


def icon(name, color, size=20):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" color="{color}">'
           f'{ICONS[name]}</svg>')
    r = QSvgRenderer(QByteArray(svg.encode()))
    ic = QIcon()
    for scale in (1, 2):  # crisp on Retina displays
        pm = QPixmap(QSize(size * scale, size * scale))
        pm.fill(Qt.transparent)
        pm.setDevicePixelRatio(scale)
        p = QPainter(pm)
        r.render(p, QRectF(0, 0, size, size))  # logical size; the pixel ratio supplies the detail
        p.end()
        ic.addPixmap(pm)
    return ic
