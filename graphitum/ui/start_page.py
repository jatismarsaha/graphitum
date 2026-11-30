"""Start page: plain first steps for people who have never used a graphing program."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

STEPS = [
    ("Import my data", "CSV, TXT, DAT, Excel or JSON. You can also drag files onto the window.", "import_dialog"),
    ("Paste from Excel", "Click a cell in Book1, then press Ctrl+V (Cmd+V on a Mac).", None),
    ("Open a sample", "Ready-made data from spectroscopy, solar cells, pharmacology, biology and more.", "sample_menu"),
    ("Which test should I use?", "Answer three questions and the Stats Advisor picks the right test.", "stats_advisor"),
    ("Analyses for my field", "J-V parameters, IC50, Michaelis-Menten, activation energy, doubling time...",
     "field_menu"),
    ("Fit a curve", "Plot your data, then Analysis > Fitting > Nonlinear Curve Fit (50 functions).", None),
]

HOW = """<h3>Three steps to a figure</h3>
<ol>
<li><b>Data:</b> import a file or paste. Give each column a <i>Long Name</i> and <i>Units</i>; they become the axis titles.</li>
<li><b>Plot:</b> select the Y column(s) and pick a plot type at the bottom of the window.
The X column is the nearest one marked X to the left; error bars come from a yErr column to the right.</li>
<li><b>Polish and export:</b> change anything in the Properties panel on the right (double-click the graph),
set <i>Export size</i> to your journal's column width, then File &gt; Export Graph.</li>
</ol>
<p>Right-click a column header or a graph for the most useful commands. Everything can be undone with Ctrl+Z.</p>"""


class StartPage(QScrollArea):
    kind = "Start"
    name = "Start"

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.setWidgetResizable(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(40, 30, 40, 30)
        title = QLabel("<h1>Welcome to Graphitum</h1><p>Free plotting, fitting and statistics for every field of research.</p>")
        title.setWordWrap(True)
        lay.addWidget(title)
        grid = QGridLayout()
        grid.setSpacing(14)
        for i, (head, text, action) in enumerate(STEPS):
            b = QPushButton(f"{head}\n{text}")
            b.setMinimumHeight(74)
            b.setStyleSheet("text-align: left; padding: 10px 14px;")
            b.clicked.connect(lambda checked=False, a=action, btn=b: self._go(a, btn))
            grid.addWidget(b, i // 2, i % 2)
        lay.addLayout(grid)
        how = QLabel(HOW)
        how.setWordWrap(True)
        how.setTextFormat(Qt.RichText)
        lay.addWidget(how)
        lay.addStretch()
        self.setWidget(body)

    def _go(self, action, button):
        m = self.main
        if action is None:
            for v in m.views:
                if v.kind == "Workbook":
                    m.activate(v.name)
                    return
            m.new_book()
        elif action in ("sample_menu", "field_menu"):
            from PySide6.QtWidgets import QMenu
            menu = QMenu(self)
            names = ([n for n in m.acts if n in __import__("graphitum.ui.main_window", fromlist=["x"]).sample_names()]
                     if action == "sample_menu"
                     else [n for n in m.acts if ":" in n and any(f in n for f in ("Solar", "Pharmacology", "Biochemistry",
                                                                                  "Chemistry", "Microbiology", "Materials:",
                                                                                  "Photophysics"))])
            for n in names:
                menu.addAction(m.acts[n])
            from . import dialogs
            dialogs.popup(menu, button.mapToGlobal(button.rect().bottomLeft()))
        else:
            m.guard(getattr(m, action))
