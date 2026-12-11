"""Main window: menus, toolbar, Project Explorer, inspector, results log, console, and
every command. Commands raise UserError for problems the user can fix."""
import copy
import json
import math
import os
import sys
import traceback

import numpy as np
from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QKeySequence
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog, QInputDialog, QMainWindow, QMdiArea,
                               QMdiSubWindow, QMenu, QMessageBox, QPlainTextEdit, QToolBar, QTreeWidget,
                               QTreeWidgetItem)

from .. import __version__, core, plotting
from ..analysis import fitting, fitting_more, multivariate, optics, peaks, recipes, signal, stats
from . import theme
from .composer import LayoutView
from .console import Console
from . import dialogs, plugins
from .dialogs import ask
from .graph_window import GraphView
from .inspector import Inspector
from .nlfit_dialog import FitDialog
from .windows import MatrixView, NoteView
from .worksheet import NM, BookView, num_or_none

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")


def sample_names():
    try:
        return sorted(f[:-4] for f in os.listdir(SAMPLES) if f.endswith(".csv"))
    except OSError:  # a build without the sample files still starts
        return []


TEMPLATE_DIR = os.path.join(os.path.expanduser("~"), ".graphitum", "templates")
FOLDERS = {"Workbook": "Workbooks", "Graph": "Graphs", "Matrix": "Matrices", "Layout": "Layouts", "Notes": "Notes"}
FOLDER_ICONS = {"Workbook": "book", "Graph": "line", "Matrix": "contour", "Layout": "layout", "Notes": "note"}


def pfmt(p):
    """'= 0.0123' or '< 1e-15': a p-value below double precision is not zero."""
    return f"< 1e-15" if p < 1e-15 else f"= {p:.4g}"


class UserError(Exception):
    """A problem the user can fix; shown as a plain message."""


class Sub(QMdiSubWindow):
    def __init__(self, main, view):
        super().__init__()
        self.main = main
        self.setWidget(view)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle(view.name)

    def closeEvent(self, e):
        if not self.main.remove_window(self.widget()):
            e.ignore()
            return
        super().closeEvent(e)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.t = theme.apply(QApplication.instance())
        self.icon_size, self.icon_size_small = QSize(20, 20), QSize(17, 17)
        self.books, self.matrices = {}, {}
        self.views = []
        self.path = None
        self.dirty = False
        self.quiet = False
        self.history = core.UndoStack()
        self.setAcceptDrops(True)
        self.setUnifiedTitleAndToolBarOnMac(True)
        self.mdi = QMdiArea()
        self.mdi.setViewMode(QMdiArea.TabbedView)
        self.mdi.setTabsClosable(True)
        self.mdi.setTabsMovable(True)
        self.mdi.setDocumentMode(True)
        self.mdi.subWindowActivated.connect(self._activated)
        self.setCentralWidget(self.mdi)
        self.explorer = QTreeWidget()
        self.explorer.setHeaderHidden(True)
        self.explorer.itemClicked.connect(lambda it: it.parent() and self.activate(it.text(0)))
        self.folders = {}
        for kind, title in FOLDERS.items():
            it = QTreeWidgetItem([title])
            it.setIcon(0, self.ic(FOLDER_ICONS[kind]))
            self.explorer.addTopLevelItem(it)
            it.setExpanded(True)
            self.folders[kind] = it
        self.props = Inspector(self)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.console = Console(self)
        self.docks = {}
        for title, w, area in [("Project", self.explorer, Qt.LeftDockWidgetArea),
                               ("Properties", self.props, Qt.RightDockWidgetArea),
                               ("Results Log", self.log, Qt.BottomDockWidgetArea),
                               ("Console", self.console, Qt.BottomDockWidgetArea)]:
            d = QDockWidget(title, self)
            d.setObjectName(title)
            d.setWidget(w)
            self.addDockWidget(area, d)
            self.docks[title] = d
        self.tabifyDockWidget(self.docks["Results Log"], self.docks["Console"])
        self.docks["Results Log"].raise_()
        self.resizeDocks([self.docks["Project"], self.docks["Properties"]], [200, 310], Qt.Horizontal)
        self.resizeDocks([self.docks["Results Log"]], [170], Qt.Vertical)
        self._menus()
        self.resize(1400, 880)
        self.statusBar().showMessage("Ready")
        self.new_book()
        self.show_start()
        self.dirty = False
        self.history.clear()
        self._title()

    def ic(self, name):
        return theme.icon(name, self.t["text"])

    # ---------------------------------------------------------- menus
    def _menus(self):
        mb = self.menuBar()
        self.acts = {}

        def add(menu, text, slot, key=None, icon=None):
            a = QAction(text, self)
            if icon:
                a.setIcon(self.ic(icon))
            a.triggered.connect(lambda checked=False, s=slot: self.guard(s))
            if key:
                a.setShortcut(key)
            menu.addAction(a)
            self.acts[text] = a
            return a

        m = mb.addMenu("&File")
        add(m, "New Project", self.new_project)
        add(m, "New Workbook", self.new_book, QKeySequence.New, "book")
        add(m, "New Matrix", self.new_matrix_dialog)
        add(m, "New Notes", self.new_note)
        add(m, "New Layout Page", self.new_layout)
        m.addSeparator()
        add(m, "Open Project...", self.open_project, QKeySequence.Open, "open")
        add(m, "Save Project", self.save, QKeySequence.Save, "save")
        add(m, "Save Project As...", self.save_as, QKeySequence.SaveAs)
        m.addSeparator()
        add(m, "Import Data...", self.import_dialog, "Ctrl+I", "import")
        add(m, "Import with Options...", lambda: self.import_dialog(options=True))
        ms = m.addMenu("Open Sample Data")
        for name in sample_names():
            add(ms, name, lambda n=name: self.open_sample(n))
        add(m, "Export Worksheet...", self.export_sheet_dialog)
        add(m, "Batch Process Files...", self.batch_dialog)
        add(m, "Batch Plot Files (active graph as template)...", self.batch_plot_dialog)
        add(m, "Export Graph...", self.export_dialog, "Ctrl+E", "export")
        add(m, "Copy Graph as Image", lambda: self.need(GraphView).copy_image(), "Ctrl+Shift+C")
        add(m, "Export Report (HTML/PDF)...", self.report_dialog)
        m.addSeparator()
        add(m, "Quit", self.close, QKeySequence.Quit if sys.platform == "darwin" else "Alt+F4")

        m = mb.addMenu("&Edit")
        add(m, "Undo", self.undo, QKeySequence.Undo, "undo")
        add(m, "Redo", self.redo, QKeySequence.Redo, "redo")

        m = mb.addMenu("&Column")
        for r in core.ROLES:
            add(m, f"Set as {r}", lambda r=r: self.set_role(r))
        m.addSeparator()
        add(m, "Add New Column", self.add_column, "Ctrl+D")
        add(m, "Delete Column", self.delete_columns)
        add(m, "Clear Column", self.clear_column)
        add(m, "Set Column Values...", self.set_values_dialog,
            "Ctrl+Shift+F" if sys.platform == "darwin" else "Ctrl+Q")
        add(m, "Set F(x) Formula...", self.set_formula_dialog)
        add(m, "Sort Worksheet by Column...", self.sort_dialog)
        add(m, "Add Sheet", self.add_sheet)

        m = mb.addMenu("&Plot")
        icons = {"line": "line", "scatter": "scatter", "column": "column", "area": "area",
                 "histogram": "histogram", "box": "box", "contour": "contour", "3D surface": "cube"}
        for k in plotting.KINDS:
            add(m, k[0].upper() + k[1:], lambda k=k: self.plot(k), icon=icons.get(k))
            if k in ("area", "pie", "heatmap"):
                m.addSeparator()
        m.addSeparator()
        add(m, "Double-Y Axis", lambda: self.plot("line+symbol", double_y=True))
        add(m, "Double-X Axis", self.plot_double_x)
        add(m, "Stacked Panels", lambda: self.plot("line", layout="stack"))
        add(m, "Waterfall (offset lines)", lambda: self.plot("line", waterfall=True))
        add(m, "Polar", lambda: self.plot("line+symbol", type="polar"))
        ms = m.addMenu("Statistical")
        add(ms, "Q-Q (Normal Probability) Plot", self.plot_qq)
        add(ms, "Empirical CDF", self.plot_ecdf)
        add(ms, "Scatter Matrix", self.plot_scatter_matrix)
        add(ms, "Correlation Heatmap", self.plot_corr_heatmap)
        add(ms, "Bland-Altman Plot", self.plot_bland_altman)
        mm = m.addMenu("From Matrix")
        for k in plotting.MATRIX_KINDS:
            add(mm, f"Matrix {k}", lambda k=k: self.plot_matrix(k))

        m = mb.addMenu("&Graph")
        add(m, "Add Selected Columns to Graph...", self.add_to_graph)
        add(m, "Add Inset from Selected Columns...", self.add_inset)
        add(m, "Add Text...", self.add_text)
        add(m, "Add Reference Line...", self.add_refline)
        add(m, "Rescale", lambda: self.rescale(), "Ctrl+R", "home")
        m.addSeparator()
        add(m, "Merge Graphs into Page...", self.merge_graphs)
        add(m, "Extract Plots to Separate Graphs", self.extract_plots)
        add(m, "Save Graph as Template...", self.save_template)
        add(m, "Apply Template...", self.apply_template)
        add(m, "Export Template File...", self.export_template)
        add(m, "Import Template File...", self.import_template)

        m = mb.addMenu("&Analysis")
        mm = m.addMenu("Mathematics")
        add(mm, "Integrate", lambda: self.math_op("Integrate"))
        add(mm, "Differentiate", lambda: self.math_op("Differentiate"))
        add(mm, "Normalize...", lambda: self.math_op("Normalize"))
        add(mm, "Interpolate...", lambda: self.math_op("Interpolate"))
        add(mm, "XYZ to Matrix (gridding)...", self.xyz_to_matrix)
        ms = m.addMenu("Signal Processing")
        add(ms, "Smooth...", lambda: self.math_op("Smooth"), icon="smooth")
        add(ms, "FFT Amplitude", lambda: self.math_op("FFT"))
        add(ms, "Power Spectrum", lambda: self.math_op("Power"))
        mf = m.addMenu("Fitting")
        add(mf, "Fit Linear", lambda: self.quick_fit("Linear"))
        add(mf, "Fit Polynomial...", lambda: self.fit_dialog("Polynomial"))
        add(mf, "Nonlinear Curve Fit...", lambda: self.fit_dialog("Gauss"), "Ctrl+Y", "fit")
        add(mf, "Global Fit (shared parameters)...", self.global_fit_dialog)
        add(mf, "Compare Two Models...", self.compare_dialog)
        add(mf, "Surface Fit (XYZ)...", self.surface_fit_dialog)
        mp = m.addMenu("Peaks and Baseline")
        add(mp, "Subtract Baseline...", self.baseline_dialog)
        add(mp, "Find Peaks...", self.find_peaks_dialog, icon="peak")
        add(mp, "Multiple Peak Fit...", self.multipeak_dialog)
        add(mp, "Peak Analyzer (guided)...", self.peak_analyzer)

        m = mb.addMenu("&Statistics")
        add(m, "Descriptive Statistics", self.stats_descriptive, icon="stats")
        add(m, "Normality Test (Shapiro-Wilk)", self.stats_normality)
        add(m, "Frequency Count / Histogram...", self.stats_frequency)
        add(m, "Correlation Matrix...", self.stats_corr_matrix)
        m.addSeparator()
        add(m, "One-Sample t-Test...", self.stats_t1)
        add(m, "Two-Sample t-Test...", self.stats_t2)
        add(m, "Paired t-Test", self.stats_paired)
        add(m, "One-Way ANOVA (with Tukey)", self.stats_anova)
        add(m, "Two-Way ANOVA...", self.stats_anova2)
        add(m, "Correlation (Pearson, Spearman)", self.stats_corr)
        m.addSeparator()
        mn = m.addMenu("Nonparametric Tests")
        add(mn, "Mann-Whitney U (2 groups)", lambda: self.stats_test2("Mann-Whitney U", multivariate.mann_whitney))
        add(mn, "Wilcoxon Signed-Rank (paired)",
            lambda: self.stats_test2("Wilcoxon signed-rank", multivariate.wilcoxon_signed))
        add(mn, "Kolmogorov-Smirnov (2 groups)", lambda: self.stats_test2("Kolmogorov-Smirnov", multivariate.ks_two))
        add(mn, "Kruskal-Wallis (2+ groups)", lambda: self.stats_testk("Kruskal-Wallis", multivariate.kruskal))
        add(mn, "Friedman (repeated measures)", lambda: self.stats_testk("Friedman", multivariate.friedman, 3))
        mo = m.addMenu("Variance and Outliers")
        add(mo, "Levene Equal-Variance Test", lambda: self.stats_testk("Levene", multivariate.levene))
        add(mo, "F-Test for Two Variances", lambda: self.stats_test2("F-test", multivariate.f_test))
        add(mo, "Grubbs Outlier Test", lambda: self.stats_outlier("Grubbs", multivariate.grubbs))
        add(mo, "Dixon Q Outlier Test", lambda: self.stats_outlier("Dixon Q", multivariate.dixon_q))
        ma = m.addMenu("ANOVA Extras")
        add(ma, "Repeated-Measures ANOVA",
            lambda: self.stats_testk("Repeated-measures ANOVA", multivariate.anova_rm))
        add(ma, "Pairwise Comparisons (corrected)...", self.stats_pairwise)
        add(ma, "Games-Howell Post-hoc", self.stats_games_howell)
        mc = m.addMenu("Counts")
        add(mc, "Chi-Square Independence (selected columns = table)", self.stats_chi2)
        add(mc, "Proportion Test...", self.stats_proportion)
        mv_ = m.addMenu("Multivariate")
        add(mv_, "Principal Component Analysis", self.stats_pca)
        add(mv_, "K-Means Clustering...", self.stats_kmeans)
        add(mv_, "Hierarchical Clustering (dendrogram)...", self.stats_hclust)

        m = mb.addMenu("&Tools")
        add(m, "Stats Advisor (which test should I use?)...", self.stats_advisor, icon="stats")
        add(m, "Start Page", self.show_start)
        mf_ = m.addMenu("Analyses by Field")
        for label, slot in [("Solar Cells: J-V Parameters (Voc, Jsc, FF, PCE)...", self.recipe_jv),
                            ("Pharmacology: Dose-Response (IC50/EC50)", self.recipe_dose),
                            ("Biochemistry: Michaelis-Menten (Vmax, Km)", self.recipe_mm),
                            ("Chemistry: Arrhenius Activation Energy", self.recipe_arrhenius),
                            ("Chemistry: First-Order Kinetics (half-life)", self.recipe_kinetics),
                            ("Microbiology: Growth Doubling Time", self.recipe_doubling),
                            ("Materials: Urbach Energy from Visible Range", self.recipe_urbach),
                            ("Photophysics: TRPL Lifetimes (bi-exponential)", self.recipe_trpl)]:
            add(mf_, label, slot)
        m.addSeparator()
        add(m, "Graph Digitizer (data from an image)...", self.digitizer_dialog)
        add(m, "Tauc Plot (UV-Vis band gap)...", self.tauc_dialog)
        add(m, "Band Gap from Visible Range", self.tauc_gap)
        m.addSeparator()
        add(m, "Python Console", lambda: (self.docks["Console"].show(), self.docks["Console"].raise_(),
                                          self.console.inp.setFocus()), "Ctrl+`", "console")

        mp = m.addMenu("Plugins")
        for text, func, err in plugins.load():
            if err:
                mp.addAction(f"{text}: failed to load ({err})").setEnabled(False)
            else:
                add(mp, text, lambda f=func: f(self))
        mp.addSeparator()
        add(mp, "Open Plugins Folder", self.open_plugins_folder)

        m = mb.addMenu("&Window")
        add(m, "Tabbed Windows", lambda: self.mdi.setViewMode(QMdiArea.TabbedView))
        add(m, "Floating Windows", lambda: self.mdi.setViewMode(QMdiArea.SubWindowView))
        add(m, "Tile", self.mdi.tileSubWindows)
        add(m, "Cascade", self.mdi.cascadeSubWindows)

        m = mb.addMenu("&View")
        for d in self.docks.values():
            m.addAction(d.toggleViewAction())

        m = mb.addMenu("&Worksheet")
        add(m, "Add Sheet", self.add_sheet)
        add(m, "Add New Column", self.add_column)
        add(m, "Sort Worksheet by Column...", self.sort_dialog)
        add(m, "Clear Worksheet", self.clear_sheet)
        m.addSeparator()
        add(m, "Mask Selected Cells", lambda: self.mask_cells(True), "Ctrl+M")
        add(m, "Unmask Selected Cells", lambda: self.mask_cells(False))
        add(m, "Unmask All", self.unmask_all)
        m.addSeparator()
        add(m, "Row Statistics (selected columns)", self.row_statistics)
        add(m, "Stack Columns (wide to long)", self.stack_columns)
        add(m, "Unstack by Group Column (long to wide)", self.unstack_columns)
        add(m, "Export Worksheet...", self.export_sheet_dialog)
        add(m, "Batch Process Files...", self.batch_dialog)
        add(m, "Batch Plot Files (active graph as template)...", self.batch_plot_dialog)

        m = mb.addMenu("&Help")
        add(m, "About Graphitum", self.about)

        tb = QToolBar("Main")
        tb.setObjectName("Main")
        tb.setIconSize(self.icon_size)
        tb.setMovable(False)
        self.addToolBar(tb)
        for name in ["New Workbook", "Open Project...", "Save Project", "Import Data...", None, "Undo", "Redo",
                     None, "Nonlinear Curve Fit...", "Smooth...", "Find Peaks...", "Descriptive Statistics", None,
                     "Export Graph...", "Python Console"]:
            if name is None:
                tb.addSeparator()
            else:
                tb.addAction(self.acts[name])
        pb = QToolBar("Plot types")
        pb.setObjectName("Plot types")
        pb.setIconSize(self.icon_size)
        self.addToolBar(Qt.BottomToolBarArea, pb)
        for name in ["Line", "Scatter", "Line+symbol", "Column", "Grouped column", "Area", "Histogram", "Box",
                     "Contour", "Heatmap", "3D surface"]:
            a = self.acts[name]
            if a.icon().isNull():
                a.setIcon(self.ic({"Line+symbol": "line", "Grouped column": "column", "Heatmap": "contour"}[name]))
            pb.addAction(a)
        order = ["&File", "&Edit", "&View", "&Plot", "&Column", "&Worksheet", "&Graph", "&Analysis",
                 "&Statistics", "&Tools", "&Window", "&Help"]
        menus = {a.text(): a for a in mb.actions()}
        for a in mb.actions():
            mb.removeAction(a)
        for t in order:
            mb.addAction(menus.pop(t))
        for a in menus.values():  # anything not listed keeps its place at the end
            mb.addAction(a)

    def guard(self, slot):
        """Run a command; a UserError becomes a message, anything else is shown, never fatal."""
        try:
            return slot()
        except UserError as ex:
            QMessageBox.information(self, "Graphitum", str(ex))
        except Exception as ex:
            traceback.print_exc()
            QMessageBox.critical(self, "Graphitum", f"{type(ex).__name__}: {ex}")

    # ---------------------------------------------------------- window bookkeeping
    def _title(self):
        name = os.path.basename(self.path) if self.path else "Untitled"
        self.setWindowTitle(f"{name}{' •' if self.dirty else ''} — Graphitum")

    def touch(self):
        self.dirty = True
        self._title()

    def unique(self, prefix):
        used = {v.name for v in self.views} | set(self.books) | set(self.matrices)
        k = 1
        while f"{prefix}{k}" in used:
            k += 1
        return f"{prefix}{k}"

    def active(self, cls):
        sub = self.mdi.activeSubWindow()
        if sub and isinstance(sub.widget(), cls):
            return sub.widget()
        # graphs: menus act on the latest graph even when a workbook has focus;
        # anything: with no active window (focus in a dock, or hidden), use the latest one
        if cls is GraphView or sub is None or sub.widget().kind == "Start":
            for v in reversed(self.views):
                if isinstance(v, cls):
                    return v
        return None

    def need(self, cls):
        v = self.active(cls)
        if v is None:
            raise UserError(f"Open or activate a {cls.kind.lower()} first.")
        return v

    def _activated(self, sub):
        view = sub.widget() if sub else None
        self.props.show_for(view)
        if isinstance(view, BookView):
            self.statusBar().showMessage(f"{view.name}: {len(view.wb.columns)} columns, {view.wb.nrows()} rows")

    def focus_properties(self):
        self.docks["Properties"].show()
        self.docks["Properties"].raise_()

    def add_window(self, view):
        self.views.append(view)
        sub = Sub(self, view)
        self.mdi.addSubWindow(sub)
        sub.resize(720, 520)
        sub.show()
        it = QTreeWidgetItem([view.name])
        it.setIcon(0, self.ic(FOLDER_ICONS[view.kind]))
        self.folders[view.kind].addChild(it)
        if isinstance(view, BookView):
            view.model_.edited.connect(lambda wb=view.wb: self.book_changed(wb))
        self.mdi.setActiveSubWindow(sub)
        self.touch()
        return view

    def remove_window(self, view):
        if view.kind == "Start":  # not part of the project: close without asking
            self.views.remove(view)
            return True
        if not self.quiet:
            q = QMessageBox.question(self, "Graphitum", f"Delete {view.name} from the project?")
            if q != QMessageBox.Yes:
                return False
        self.views.remove(view)
        if isinstance(view, BookView):
            self.books.pop(view.name, None)
        elif isinstance(view, MatrixView):
            self.matrices.pop(view.name, None)
        if not self.quiet and view.kind in ("Workbook", "Matrix"):  # closing the whole project: no redraw
            self.refresh_graphs(view.name)
        folder = self.folders[view.kind]
        for i in range(folder.childCount()):
            if folder.child(i).text(0) == view.name:
                folder.takeChild(i)
                break
        if self.props.view is view:
            self.props.show_for(None)
        self.touch()
        return True

    def activate(self, name):
        for sub in self.mdi.subWindowList():
            if sub.widget().name == name:
                self.mdi.setActiveSubWindow(sub)

    def book_changed(self, wb):
        self.touch()
        self.rerun_live(wb.name)
        if isinstance(self.props.view, BookView) and self.props.view.wb is wb:
            self.statusBar().showMessage(f"{wb.name}: {len(wb.columns)} columns, {wb.nrows()} rows")
        self.refresh_graphs(wb.name)

    def matrix_changed(self, m):
        self.touch()
        self.refresh_graphs(m.name)

    def refresh_graphs(self, source=None):
        for v in self.views:
            if isinstance(v, GraphView) and (source is None or any(
                    source in (p.get("book"), p.get("matrix")) for p in v.spec["plots"])):
                v.render()
            elif isinstance(v, LayoutView):
                v.render()

    def refresh_all(self):
        for v in self.views:
            if isinstance(v, BookView):
                v.model_.refresh()
            elif isinstance(v, MatrixView):
                v.refresh()
        self.refresh_graphs()

    def say(self, text):
        self.log.appendPlainText(text + "\n")
        self.docks["Results Log"].raise_()

    # ---------------------------------------------------------- undo / redo
    def _state(self, view):
        if isinstance(view, BookView):
            return core.book_state(view.wb)
        if isinstance(view, MatrixView):
            return view.m.z.copy()
        if isinstance(view, GraphView):
            return copy.deepcopy(view.spec)
        if isinstance(view, LayoutView):
            return copy.deepcopy(view.page)
        return None

    def snapshot(self, view):
        """Remember a window's state before a change (called by every editing path)."""
        state = self._state(view) if view is not None else None
        if state is not None:
            self.history.push((view.kind, view.name, state))

    def _book_snapshot(self, wb):
        self.snapshot(next((v for v in self.views if isinstance(v, BookView) and v.wb is wb), None))

    def _step(self, back):
        def current(kind, name):
            v = next((x for x in self.views if x.name == name and x.kind == kind), None)
            return self._state(v) if v else None
        r = self.history.step(back, current)
        if r is None:
            return
        kind, name, state = r
        view = next(v for v in self.views if v.name == name and v.kind == kind)
        if isinstance(view, BookView):
            core.restore_book(view.wb, state)
            view.model_.refresh()
        elif isinstance(view, MatrixView):
            view.m.z = state
            view.refresh()
            self.refresh_graphs(view.name)
        elif isinstance(view, GraphView):
            view.spec.clear()
            view.spec.update(state)
            view.render()
        else:
            view.page.clear()
            view.page.update(state)
            view.render()
        self.props.refresh()
        self.touch()

    def undo(self):
        self._step(True)

    def redo(self):
        self._step(False)

    # ---------------------------------------------------------- project
    def new_book(self, wb=None):
        wb = wb or core.Workbook(self.unique("Book"))
        if wb.name in self.books:
            wb.name = self.unique(wb.name + "_")
        self.books[wb.name] = wb
        v = self.add_window(BookView(wb, self._book_snapshot))
        for w in (v.table, v.table.horizontalHeader()):
            w.setContextMenuPolicy(Qt.CustomContextMenu)
        v.table.customContextMenuRequested.connect(lambda pos, v=v: self._column_menu(v, v.table.viewport(), pos))
        hdr = v.table.horizontalHeader()
        hdr.customContextMenuRequested.connect(lambda pos, v=v: self._column_menu(v, hdr, pos, header=True))
        hdr.sectionDoubleClicked.connect(lambda j, v=v: (v.selectColumn(j), self.focus_properties()))
        return v

    def new_graph(self, spec):
        g = self.add_window(GraphView(self, spec))
        g.canvas.setContextMenuPolicy(Qt.CustomContextMenu)
        g.canvas.customContextMenuRequested.connect(lambda pos, g=g: self._graph_menu(g, pos))
        return g

    def _menu_from(self, entries):
        m = QMenu(self)
        for e in entries:
            if e is None:
                m.addSeparator()
            elif isinstance(e, tuple):
                sub = m.addMenu(e[0])
                for name in e[1]:
                    sub.addAction(self.acts[name])
            else:
                m.addAction(self.acts[e])
        return m

    def _column_menu(self, v, widget, pos, header=False):
        """Right-click on a column: the column commands, acting on that column."""
        j = v.table.horizontalHeader().logicalIndexAt(pos) if header else v.table.indexAt(pos).column()
        if j >= 0 and j not in v.selected_columns():
            v.selectColumn(j)
        self.activate(v.name)
        m = self._menu_from([("Set As", [f"Set as {r}" for r in core.ROLES]), "Set Column Values...",
                             "Set F(x) Formula...", None,
                             ("Plot", ["Line", "Scatter", "Line+symbol", "Column", "Grouped column",
                                       "Stacked column", "Area", "Histogram", "Box", "Violin", "Double-Y Axis"]),
                             None, "Descriptive Statistics", "Sort Worksheet by Column...", None,
                             "Add New Column", "Delete Column", "Clear Column"])
        dialogs.popup(m, widget.mapToGlobal(pos))

    def _graph_menu(self, g, pos):
        self.activate(g.name)
        m = self._menu_from(["Rescale", None, "Add Text...", "Add Reference Line...",
                             "Add Selected Columns to Graph...", None, "Nonlinear Curve Fit...", "Fit Linear",
                             "Find Peaks...", None, "Copy Graph as Image", "Export Graph...", None,
                             "Save Graph as Template...", "Apply Template..."])
        m.addSeparator()
        m.addAction("Properties...", self.focus_properties)
        dialogs.popup(m, g.canvas.mapToGlobal(pos))

    def new_matrix(self, m):
        self.matrices[m.name] = m
        return self.add_window(MatrixView(self, m))

    def new_note(self, note=None):
        return self.add_window(NoteView(self, note or core.Note(self.unique("Notes"))))

    def new_layout(self, page=None):
        if page is None:
            graphs_ = [v.name for v in self.views if isinstance(v, GraphView)]
            page = plotting.new_page(self.unique("Layout"), graphs_)
        return self.add_window(LayoutView(self, page))

    def ok_to_discard(self):
        if not self.dirty:
            return True
        q = QMessageBox.question(self, "Graphitum", "Save changes to the current project?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return q == QMessageBox.Discard or (q == QMessageBox.Save and self.save())

    def clear(self):
        self.quiet = True
        self.mdi.closeAllSubWindows()
        self.quiet = False
        self.books.clear()
        self.matrices.clear()
        self.history.clear()

    def new_project(self):
        if self.ok_to_discard():
            self.clear()
            self.path = None
            self.new_book()
            self.dirty = False
            self._title()

    def open_project(self, path=None):
        if not self.ok_to_discard():
            return
        path = path or QFileDialog.getOpenFileName(self, "Open Project", "", "Graphitum project (*.graphitum *.plotwise)")[0]
        if not path:
            return
        try:
            proj = core.load_project(path)
        except Exception as ex:
            QMessageBox.critical(self, "Open failed", f"{os.path.basename(path)}: {ex}")
            return
        self.clear()
        for wb in proj["books"]:
            self.new_book(wb)
        for m in proj["matrices"]:
            self.new_matrix(m)
        for g in proj["graphs"]:
            self.new_graph(g)
        for n in proj["notes"]:
            self.new_note(n)
        for page in proj["layouts"]:
            self.new_layout(page)
        self.path = path
        self.dirty = False
        self._title()

    def save(self):
        return self.save_as(self.path) if self.path else self.save_as()

    def save_as(self, path=None):
        path = path or QFileDialog.getSaveFileName(self, "Save Project", "", "Graphitum project (*.graphitum)")[0]
        if not path:
            return False
        if not path.endswith(".graphitum"):
            path += ".graphitum"
        of = lambda cls: [v for v in self.views if isinstance(v, cls)]
        try:
            core.save_project(path, [v.wb for v in of(BookView)], [v.spec for v in of(GraphView)],
                              [v.m for v in of(MatrixView)], [v.note for v in of(NoteView)],
                              [v.page for v in of(LayoutView)])
        except Exception as ex:
            QMessageBox.critical(self, "Save failed", str(ex))
            return False
        self.path = path
        self.dirty = False
        self._title()
        self.statusBar().showMessage(f"Saved {path}", 4000)
        return True

    def closeEvent(self, e):
        if self.ok_to_discard():
            e.accept()
        else:
            e.ignore()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.endswith((".graphitum", ".plotwise")):
                self.open_project(p)
            elif p:
                self.import_file(p)

    def import_dialog(self, options=False):
        paths = QFileDialog.getOpenFileNames(self, "Import Data", "", core.IMPORT_FILTER)[0]
        opts = {}
        if paths and options:
            r = ask(self, "Import Options", [
                ("preview", f"First lines of {os.path.basename(paths[0])}", (core.io.preview(paths[0]),)),
                ("delimiter", "Delimiter", ["auto", "comma", "tab", "semicolon", "space / whitespace", "pipe"]),
                ("decimal", "Decimal separator", ["auto", ".", ","]),
                ("encoding", "Encoding", list(core.io.ENCODINGS)),
                ("widths", "Fixed column widths (e.g. 3,5,5; blank = none)", ""),
                ("skip", "Skip lines at the top", 0),
                ("header_rows", "Header rows (names, units, comments)", ["auto", "0", "1", "2", "3"])])
            if r is None:
                return
            opts = {k: v for k, v in r.items() if k != "preview"}
        for p in paths:
            self.import_file(p, **opts)

    def import_file(self, path, dialog=True, **opts):
        try:
            stem = os.path.splitext(os.path.basename(path))[0][:24] or "Data"
            wb = core.import_file(path, self.unique(stem + "_"), **opts)
        except Exception as ex:
            if not dialog:  # batch work: one bad file must not stop the run with a modal box
                self.say(f"Could not import {path}: {ex}")
                return None
            QMessageBox.critical(self, "Import failed", f"{path}\n{ex}")
            return None
        self.say(f"Imported {path}: {len(wb.columns)} columns, {wb.nrows()} rows.")
        return self.new_book(wb)

    def export_sheet_dialog(self):
        v = self.need(BookView)
        path, _ = QFileDialog.getSaveFileName(self, "Export Worksheet", v.name, core.EXPORT_FILTER)
        if path:
            core.export_sheet(v.wb.sheet, path)
            self.say(f"Exported {v.name} / {v.wb.sheet.name} to {path}")

    def export_dialog(self, view=None):
        if view is None:
            sub = self.mdi.activeSubWindow()
            cur = sub.widget() if sub else None
            view = cur if isinstance(cur, LayoutView) else self.need(GraphView)
        path, flt = QFileDialog.getSaveFileName(self, "Export", view.name, plotting.EXPORT_FILTER)
        if not path:
            return
        fields = [("dpi", "Resolution (dpi)", 600 if "600" in flt else 300)]
        if not isinstance(view, LayoutView):  # a page's size is set in the composer
            preset = plotting.FIGURE_SIZES.get(view.spec.get("size") or "")
            fields.append(("size", "Size, e.g. 8.9 x 6.5 cm, 1050 x 780 px (blank: as on screen)",
                           f"{preset[0]:g} x {preset[1]:g} in" if preset else ""))
        r = ask(self, "Export", fields)
        if r is None:
            return
        if not 50 <= r["dpi"] <= 2400:
            raise UserError("Choose a resolution between 50 and 2400 dpi.")
        try:
            size = plotting.size_inches(r["size"], r["dpi"]) if r.get("size", "").strip() else None
        except ValueError as ex:
            raise UserError(str(ex)) from None
        self.export_view(view, path, r["dpi"], size)

    def export_view(self, view, path, dpi=300, size=None):
        """size: (width, height) in inches; default the graph's export size preset. Those exports are exactly that
        size. 'Screen (fit window)' saves the window as drawn, cropped to its content, so its size follows the window."""
        if isinstance(view, LayoutView):
            view.savefig(path, dpi)
        elif size or plotting.FIGURE_SIZES.get(view.spec.get("size") or ""):
            plotting.export_graph(view.spec, self.books, path, dpi,
                                  size or plotting.FIGURE_SIZES[view.spec["size"]], self.matrices)
        else:
            plotting.save_figure(view.fig, path, dpi, bbox_inches="tight")
        self.say(f"Exported {view.name} to {path}" + ("" if path.lower().endswith((".svg", ".pdf", ".eps"))
                                                      else f" at {dpi} dpi"))

    def open_plugins_folder(self):
        os.makedirs(plugins.FOLDER, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(plugins.FOLDER))
        self.say(f"Put plugin .py files in {plugins.FOLDER}, then restart Graphitum. See SCRIPTING.md.")

    def report_dialog(self):
        if not self.views:
            raise UserError("Nothing to report yet: open or make a workbook or graph first.")
        name = os.path.splitext(os.path.basename(self.path))[0] if self.path else "Graphitum report"
        path, _ = QFileDialog.getSaveFileName(self, "Export Report", name, "Web page (*.html);;PDF (*.pdf)")
        if path:
            from . import report
            report.write(self.views, name, path)
            self.say(f"Report saved to {path}")

    # ---------------------------------------------------------- columns and sheets
    def chosen(self):
        v = self.need(BookView)
        cols = v.selected_columns()
        if not cols:
            raise UserError("Select one or more columns first (click a column header).")
        return v, [v.wb.columns[j] for j in cols]

    def set_role(self, role):
        v, cols = self.chosen()
        self.snapshot(v)
        for c in cols:
            c.role = role
        v.model_.refresh()
        self.props.refresh()

    def add_column(self):
        v = self.need(BookView)
        self.snapshot(v)
        v.wb.add_column("Y")
        v.model_.refresh()
        self.props.refresh()

    def row_statistics(self):
        v, cols = self.chosen()
        cols = [c for c in cols if c.role not in ("Label", "Disregard")]
        if len(cols) < 2:
            raise UserError("Select two or more numeric columns (for example replicate measurements).")
        r = core.reshape.row_stats([c.numeric() for c in cols])
        self.snapshot(v)
        for key in ("Mean", "SD", "SE", "N"):
            c = v.wb.add_column("yErr" if key in ("SD", "SE") else "Y")
            c.values, c.long_name = r[key], f"Row {key}"
        v.model_.refresh()
        self.say(f"Row statistics of {len(cols)} columns added: Row Mean, Row SD (as yErr), Row SE, Row N.")

    def stack_columns(self):
        v, cols = self.chosen()
        vals, groups = core.reshape.stack([c.numeric() for c in cols], [c.long_name or c.name for c in cols])
        return self.results_book("Stacked", [("Group", "Label", groups), ("Value", "Y", vals.tolist())])

    def unstack_columns(self):
        v, cols = self.chosen()
        if len(cols) != 2:
            raise UserError("Select 2 columns: the values first, then the group column.")
        vals, gcol = cols
        out = core.reshape.unstack(vals.numeric(), [gcol.get(i) for i in range(len(vals))])
        if not out:
            raise UserError("No groups found: the second column should hold group names or numbers.")
        return self.results_book("Unstacked", [(g, "Y", a.tolist()) for g, a in out.items()])

    def batch_dialog(self):
        from ..analysis import batch
        paths = QFileDialog.getOpenFileNames(self, "Choose files to process", "", core.IMPORT_FILTER)[0]
        if not paths:
            return
        g = self.active(GraphView)
        last = (g.spec.get("live") or [None])[-1] if g else None
        r = ask(self, "Batch Process", [
            ("analysis", "Analysis", batch.ANALYSES),
            ("fit", "Fit function (for Curve fit)", fitting.FIT_NAMES),
            ("order", "Polynomial order", 2),
            ("expr", "Custom y =", "a*exp(-x/t) + c"), ("params", "Custom parameters", "a, t, c"),
            ("fixed", "Fixed parameters, e.g. c=0, t=5", ""),
            ("limits", "Limits, e.g. t=0:100, a=0:", ""),
            ("last", "Use the function and settings of the last fit on the active graph"
                     + ("" if last else " (none)"), False),
            ("x", "X column number", 1), ("y", "Y column number", 2)])
        if not r:
            return
        if r["last"]:
            if not last:
                raise UserError("The active graph has no fit to copy: fit one curve first, then run the batch.")
            a = last["args"]
            if a.get("method", "least") != "least":
                raise UserError("Batch fitting repeats least-squares fits only; the last fit used another method.")
            opts = {k: a[k] for k in self.FIT_KEYS if k in a}
            return self.run_batch(paths, r["analysis"], a["name"], r["x"] - 1, r["y"] - 1, opts)
        opts = {"order": r["order"], "expr": r["expr"], "params": r["params"].split(","),
                "fixed": self._name_values(r["fixed"], "fixed parameter"),
                "bounds": self._name_values(r["limits"], "limit", pair=True)}
        return self.run_batch(paths, r["analysis"], r["fit"], r["x"] - 1, r["y"] - 1, opts)

    FIT_KEYS = ("order", "p0", "fixed", "bounds", "expr", "params", "xrange", "weighted", "scale_errors")

    @staticmethod
    def _name_values(text, what, pair=False):
        """'a=1, b=2' -> {a: 1.0, b: 2.0}; with pair, 'a=0:10, b=:5' -> {a: (0, 10), b: (None, 5)}."""
        out = {}
        for part in filter(str.strip, text.split(",")):
            name, _, val = part.partition("=")
            if not name.strip() or not val.strip():
                raise UserError(f"Write each {what} as name=value, e.g. t=5 (got {part.strip()!r}).")
            if pair:
                lo, _, hi = val.partition(":")
                v = (num_or_none(lo) if lo.strip() else None, num_or_none(hi) if hi.strip() else None)
                ok = (v[0] is not None or not lo.strip()) and (v[1] is not None or not hi.strip())
            else:
                v = num_or_none(val)
                ok = v is not None
            if not ok:
                raise UserError(f"Could not read the number in {part.strip()!r}.")
            out[name.strip()] = v
        return out

    def batch_plot_dialog(self):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("Make the graph you want first: it is the template for every file.")
        paths = QFileDialog.getOpenFileNames(self, "Choose files to plot", "", core.IMPORT_FILTER)[0]
        if paths:
            folder = QFileDialog.getExistingDirectory(self, "Also save each graph as PNG and PDF here (Cancel = don't)")
            dpi = 300
            if folder:
                dpi, ok = QInputDialog.getInt(self, "Batch Plot", "Resolution of the saved PNG files (dpi)", 300, 50, 2400)
                if not ok:
                    return
            self.batch_plot(g, paths, folder or None, dpi)

    def batch_plot(self, g, paths, folder=None, dpi=300):
        """One new graph per file, styled like graph g and plotting the same columns. Fits on g
        are repeated on every graph (each one live, with its own results sheet)."""
        made, failed = [], []
        for path in paths:
            v = self.import_file(path, dialog=False)
            if v is None:
                failed.append(os.path.basename(path))
                continue
            spec = copy.deepcopy(g.spec)
            spec["name"] = self.unique("Graph")
            spec["plots"] = [dict(q, book=v.wb.name) if "book" in q else q
                             for q in spec["plots"] if "ydata" not in q]  # computed curves are redone below
            spec["live"] = [dict(rec, source=dict(rec["source"], book=v.wb.name), results=None, results_made=False)
                            for rec in spec.get("live", [])]
            ng = self.new_graph(spec)
            self.rerun_live(v.wb.name)
            ng.render()
            if folder:
                stem = os.path.join(folder, os.path.splitext(os.path.basename(path))[0])
                for ext in ("png", "pdf"):
                    ng.fig.savefig(f"{stem}.{ext}", dpi=dpi)
            made.append(ng)
        self.say(f"Batch plot: {len(made)} graph(s) made" + (f"; could not read {', '.join(failed)}" if failed else ""))
        return made

    def run_batch(self, paths, analysis, fit_name="Gauss", xcol=0, ycol=1, fit_opts=None):
        from ..analysis import batch
        names, rows = batch.run(paths, analysis, fit_name, xcol, ycol, fit_opts)
        cols = [(n, "Label" if n in ("File", "Note") else "Y", [row.get(n) for row in rows]) for n in names]
        failed = sum(1 for row in rows if row["Note"].startswith("failed"))
        warned = sum(1 for row in rows if row["Note"].startswith("warning"))
        self.say(f"Batch {analysis}: {len(rows)} files, {len(rows) - failed} succeeded"
                 + (f", {failed} failed" if failed else "") + (f", {warned} with warnings" if warned else "")
                 + (" (see the Note column)" if failed or warned else ""))
        return self.results_book("Batch", cols)

    def mask_cells(self, on=True):
        """Mask (or unmask) the selected data cells: values stay, analyses skip them."""
        v = self.need(BookView)
        # ranges, not cells: a selected million-row column must not be listed cell by cell
        cells = [(j, range(max(top, NM) - NM, min(bottom - NM + 1, len(v.wb.columns[j])))) for top, bottom, left, right in v.selected_ranges()
                 for j in range(left, min(right + 1, len(v.wb.columns)))]
        cells = [(j, rows) for j, rows in cells if len(rows)]
        if not cells:
            raise UserError("Select the data cells to mask (not the Long Name / Units rows).")
        self.snapshot(v)
        for j, rows in cells:
            m = v.wb.columns[j].mask
            m.update(rows) if on else m.difference_update(rows)
        n = sum(len(rows) for _, rows in cells)
        v.model_.refresh()
        self.statusBar().showMessage(f"{'Masked' if on else 'Unmasked'} {n} cell(s)", 4000)

    def unmask_all(self):
        v = self.need(BookView)
        self.snapshot(v)
        for c in v.wb.columns:
            c.mask.clear()
        v.model_.refresh()

    def clear_column(self):
        v, cols = self.chosen()
        self.snapshot(v)
        for c in cols:
            c.values = []
        v.model_.recalc()
        v.model_.refresh()

    def clear_sheet(self):
        v = self.need(BookView)
        self.snapshot(v)
        for c in v.wb.columns:
            c.values = []
            c.formula = ""
        v.model_.refresh()

    def add_sheet(self):
        v = self.need(BookView)
        self.snapshot(v)
        v.wb.add_sheet()
        v.model_.refresh()
        self.props.refresh()

    def delete_columns(self):
        v, cols = self.chosen()
        self.snapshot(v)
        for c in cols:
            v.wb.columns.remove(c)
        v.model_.refresh()
        self.props.refresh()

    def set_values_dialog(self):
        v, cols = self.chosen()
        r = ask(self, "Set Column Values", [
            ("expr", f"{cols[0].name} =   e.g.  A*2   col(Voltage)^2   if(B>0, B, 0)   A[i-1]   lg(A)", ""),
            ("row_from", "From row", 1), ("row_to", "To row (0 = last)", 0)])
        expr = (r or {}).get("expr", "")
        if expr.strip():
            self.snapshot(v)
            try:
                for c in cols:
                    core.set_column_values(v.wb, c, expr, max(v.wb.nrows(), 1), r["row_from"], r["row_to"] or None)
            except Exception as ex:
                self.history.undo.pop()
                raise UserError(f"Formula error: {ex}") from ex
            v.model_.recalc()
            v.model_.refresh()

    def set_formula_dialog(self):
        v, cols = self.chosen()
        expr, ok = QInputDialog.getText(self, "F(x) Formula", "Live formula (recomputed when data changes); "
                                        "blank to remove", text=cols[0].formula)
        if ok:
            self.snapshot(v)
            for c in cols:
                c.formula = expr.strip()
            failed = core.recalc(v.wb.sheet)
            v.model_.refresh()
            if failed:
                raise UserError(f"Formula error in column {failed[0]}: {v.wb.col(failed[0]).formula_error}")

    def sort_dialog(self):
        v, cols = self.chosen()
        r = ask(self, "Sort Worksheet", [("order", "Order", ["Ascending", "Descending"])])
        if r:
            self.snapshot(v)
            n = v.wb.nrows()
            key = np.full(n, np.nan)
            key[:len(cols[0])] = cols[0].data
            o = np.argsort(np.where(np.isnan(key), np.inf, key if r["order"] == "Ascending" else -key), kind="stable")
            for c in v.wb.columns:
                vals = c.values + [None] * (n - len(c))
                c.values = [vals[i] for i in o]
            v.model_.refresh()

    # ---------------------------------------------------------- plotting
    def plot_specs(self, v, cols, kind, double_y=False):
        """Plot entries for the selected columns. double_y: the first Y goes on the left axis and every other Y on
        the right axis (change any plot's axis in the Properties panel); the right axis takes the colour of its
        first curve and its legend entries end in (R)."""
        if kind in plotting.DISTRIBUTION_KINDS:  # distributions: every selected numeric column is a group
            ys = [c for c in cols if c.role not in ("Label", "Disregard", "yErr", "xErr")] or                  [c for c in v.wb.columns if c.role == "Y"]
            return [{"book": v.wb.name, "sheet": v.wb.sheet.name, "y": y.name, "x": None, "kind": kind}
                    for y in ys]
        ys = [c for c in cols if c.role == "Y"] or [c for c in v.wb.columns if c.role == "Y"]
        sel_x = next((c for c in cols if c.role == "X"), None)
        z = next((c for c in cols if c.role == "Z"), None) or next((c for c in v.wb.columns if c.role == "Z"), None)
        zs = [c for c in (cols or v.wb.columns) if c.role == "Z"] or [c for c in v.wb.columns if c.role == "Z"]
        m = zs[1] if len(zs) > 1 else None  # vector plots: second Z column = magnitude
        if kind in plotting.NEEDS_Z and z is None:
            raise UserError(f"A {kind} plot needs a Z column: select a column and use Column → Set as Z.")
        plots = []
        for k, y in enumerate(ys):
            x = sel_x or v.wb.x_for(y)
            e, xe = v.wb.err_for(y), v.wb.err_for(y, "xErr")
            plots.append({"book": v.wb.name, "sheet": v.wb.sheet.name, "y": y.name, "x": x.name if x else None,
                          "yerr": e.name if e else None, "xerr": xe.name if xe else None,
                          "z": z.name if z else None, "m": m.name if m else None, "kind": kind,
                          "axis": "right" if double_y and k > 0 else "left"})
        return plots

    def plot(self, kind, double_y=False, waterfall=False, **graph_opts):
        v = self.need(BookView)
        plots = self.plot_specs(v, [v.wb.columns[j] for j in v.selected_columns()], kind, double_y)
        if not plots:
            raise UserError("There is no Y column to plot.")
        if waterfall:
            ys = [plotting.plot_data(p, self.books)[1] for p in plots]
            graph_opts["offset"] = float(np.nanmax([np.nanmax(y) - np.nanmin(y) for y in ys])) * 0.6 or 1.0
        return self.new_graph(plotting.new_graph(self.unique("Graph"), plots, **graph_opts))

    def plot_double_x(self):
        g = self.plot("line+symbol")
        plots = g.data_plots()
        if len(plots) < 2:
            raise UserError("Select two Y columns: the second one is drawn against a top X axis.")
        self.snapshot(g)
        for p in plots[1:]:
            p["axis"] = "top"
        g.render()
        return g

    def plot_matrix(self, kind):
        mv = self.need(MatrixView)
        return self.new_graph(plotting.new_graph(self.unique("Graph"), [{"matrix": mv.name, "kind": kind}]))

    def _pick_graph(self, title):
        names = [x.name for x in self.views if isinstance(x, GraphView)]
        if not names:
            raise UserError("There is no graph yet.")
        name, ok = QInputDialog.getItem(self, title, "Graph", names, len(names) - 1, False)
        return next(x for x in self.views if isinstance(x, GraphView) and x.name == name) if ok else None

    def add_to_graph(self):
        v, cols = self.chosen()
        g = self._pick_graph("Add to Graph")
        if g:
            self.snapshot(g)
            g.spec["plots"] += self.plot_specs(v, cols, "line+symbol")
            g.render()
            self.props.refresh()
            self.touch()

    def add_inset(self):
        v, cols = self.chosen()
        g = self._pick_graph("Add Inset to Graph")
        if g:
            self.snapshot(g)
            g.spec.setdefault("insets", []).append({"plots": self.plot_specs(v, cols, "line"),
                                                    "bounds": [0.58, 0.55, 0.38, 0.38]})
            g.render()
            self.touch()

    def add_text(self):
        g = self.need(GraphView)
        r = ask(self, "Add Text", [("text", "Text (LaTeX in $...$ works)", ""), ("x", "X position (0-1)", 0.05),
                                   ("y", "Y position (0-1)", 0.92)])
        if r and r["text"]:
            self.snapshot(g)
            g.spec.setdefault("texts", []).append({"text": r["text"], "x": num_or_none(r["x"]) or 0.05,
                                                   "y": num_or_none(r["y"]) or 0.92})
            g.render()
            self.touch()

    def add_refline(self):
        g = self.need(GraphView)
        r = ask(self, "Add Reference Line", [("axis", "Line at", ["y", "x"]), ("value", "Value", "0")])
        if r and num_or_none(r["value"]) is not None:
            self.snapshot(g)
            g.spec.setdefault("reflines", []).append({"axis": r["axis"], "value": num_or_none(r["value"])})
            g.render()
            self.touch()

    def rescale(self, g=None):
        g = g or self.need(GraphView)
        self.snapshot(g)
        for key in ("x", "y", "y2"):
            g.spec.get(key, {}).update(min=None, max=None)
        g.render()
        self.props.refresh()

    def merge_graphs(self):
        names = [v.name for v in self.views if isinstance(v, GraphView)]
        if len(names) < 2:
            raise UserError("There need to be at least two graphs to merge.")
        r = ask(self, "Merge Graphs", [(n, n, True) for n in names] + [("cols", "Columns", 2)])
        if r:
            chosen = [n for n in names if r[n]]
            if not chosen:
                raise UserError("Tick at least one graph.")
            return self.new_layout(plotting.new_page(self.unique("Layout"), chosen, cols=max(1, r["cols"])))

    def extract_plots(self):
        g = self.need(GraphView)
        plots = g.data_plots()
        if len(plots) < 2:
            raise UserError("This graph has only one data plot.")
        out = []
        keep = {k: copy.deepcopy(g.spec[k]) for k in plotting.graph.TEMPLATE_KEYS if k in g.spec}
        keep["layout"] = "single"
        for p in plots:
            q = dict(p, axis="left", panel=0)
            q.pop("panel")
            out.append(self.new_graph(plotting.new_graph(self.unique("Graph"), [q], **keep)))
        return out

    def save_template(self):
        g = self.need(GraphView)
        name, ok = QInputDialog.getText(self, "Save Template", "Template name")
        if ok and name.strip():
            os.makedirs(TEMPLATE_DIR, exist_ok=True)
            safe = "".join(ch for ch in name if ch.isalnum() or ch in " -_").strip() or "template"
            with open(os.path.join(TEMPLATE_DIR, safe + ".json"), "w", encoding="utf-8") as fh:
                json.dump(plotting.style_of(g.spec), fh, indent=1)
            self.statusBar().showMessage(f"Template '{safe}' saved", 4000)

    def apply_template(self):
        g = self.need(GraphView)
        names = sorted(f[:-5] for f in os.listdir(TEMPLATE_DIR) if f.endswith(".json")) \
            if os.path.isdir(TEMPLATE_DIR) else []
        if not names:
            raise UserError("No templates yet: style a graph, then Graph → Save Graph as Template.")
        name, ok = QInputDialog.getItem(self, "Apply Template", "Template", names, 0, False)
        if ok:
            with open(os.path.join(TEMPLATE_DIR, name + ".json"), encoding="utf-8") as fh:
                t = json.load(fh)
            self.snapshot(g)
            plotting.apply_style(g.spec, t)
            g.render()
            self.props.refresh()
            self.touch()

    def export_template(self):
        g = self.need(GraphView)
        path, _ = QFileDialog.getSaveFileName(self, "Export Template", g.name, "Graph template (*.json)")
        if path:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(plotting.style_of(g.spec), fh, indent=1)
            os.replace(tmp, path)
            self.say(f"Template from {g.name} saved to {path}")

    def import_template(self):
        """Copy a template file (e.g. from a colleague) into the templates folder, ready for Apply Template."""
        path, _ = QFileDialog.getOpenFileName(self, "Import Template", "", "Graph template (*.json)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                t = json.load(fh)
            plotting.apply_style(plotting.new_graph("check", []), t)  # raises on anything but a style object
        except (OSError, ValueError, TypeError, AttributeError) as ex:
            raise UserError(f"{os.path.basename(path)} is not a Graphitum graph template: {ex}") from None
        os.makedirs(TEMPLATE_DIR, exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0]
        dest = os.path.join(TEMPLATE_DIR, name + ".json")
        with open(dest + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(t, fh, indent=1)
        os.replace(dest + ".tmp", dest)
        self.say(f"Template '{name}' imported: use Graph → Apply Template.")

    # ---------------------------------------------------------- matrices
    def new_matrix_dialog(self):
        r = ask(self, "New Matrix", [("rows", "Rows (y)", 20), ("cols", "Columns (x)", 20),
                                     ("xmin", "X from", "0"), ("xmax", "X to", "1"),
                                     ("ymin", "Y from", "0"), ("ymax", "Y to", "1"),
                                     ("formula", "Fill with z(x, y) = (optional)", "")])
        if not r:
            return
        m = core.Matrix(self.unique("MBook"), np.zeros((max(1, r["rows"]), max(1, r["cols"]))),
                        num_or_none(r["xmin"]) or 0, num_or_none(r["xmax"]) or 1,
                        num_or_none(r["ymin"]) or 0, num_or_none(r["ymax"]) or 1)
        if r["formula"].strip():
            xs, ys = m.axes()
            X, Y = np.meshgrid(xs, ys)
            try:
                with np.errstate(all="ignore"):
                    z = eval(r["formula"].replace("^", "**"), {"__builtins__": {}}, dict(core.SAFE, x=X, y=Y))
                m.z = np.broadcast_to(np.asarray(z, float), X.shape).copy()
            except Exception as ex:
                raise UserError(f"Formula error: {ex}") from ex
        return self.new_matrix(m)

    def xyz_to_matrix(self):
        v = self.need(BookView)
        x = next((c for c in v.wb.columns if c.role == "X"), None)
        y = next((c for c in v.wb.columns if c.role == "Y"), None)
        z = next((c for c in v.wb.columns if c.role == "Z"), None)
        if not (x and y and z):
            raise UserError("Set one column each as X, Y and Z first.")
        r = ask(self, "XYZ to Matrix", [("n", "Grid points per side", 100)])
        if not r:
            return
        n = len(z)
        gx, gy, Z = plotting.grid_xyz(x.data[:n], y.data[:n], z.data, max(4, r["n"]))
        return self.new_matrix(core.Matrix(self.unique("MBook"), Z, gx[0], gx[-1], gy[0], gy[-1],
                                           z.long_name, z.units))

    # ---------------------------------------------------------- analysis helpers
    def targets(self):
        """Datasets to analyse: the active graph's data plots, or the selected Y columns."""
        sub = self.mdi.activeSubWindow()
        view = sub.widget() if sub else None
        if isinstance(view, GraphView) or (view is None and self.active(BookView) is None):
            g = self.need(GraphView)
            out = []
            for p in g.data_plots():
                if p["book"] in self.books:
                    try:
                        out.append((self.books[p["book"]], plotting.column(self.books, p, "x") if p.get("x") else None,
                                    plotting.column(self.books, p, "y")))
                    except KeyError:
                        continue
            if not out:
                raise UserError("This graph has no data plots.")
            return out, g
        v = self.need(BookView)
        sel = [v.wb.columns[j] for j in v.selected_columns()]
        ys = [c for c in sel if c.role == "Y"] or [c for c in v.wb.columns if c.role == "Y"]
        if not ys:
            raise UserError("Select a Y column first.")
        return [(v.wb, v.wb.x_for(y), y) for y in ys], None

    @staticmethod
    def xy(wb, xc, yc):
        y = yc.numeric()
        x = xc.numeric()[:len(y)] if xc else np.arange(1, len(y) + 1, dtype=float)
        n = min(len(x), len(y))
        return x[:n], y[:n]

    def add_result(self, wb, xs, ys, long_name, units="", x_name=None, x_units="", near=None):
        """Append an X/Y column pair with a result to the sheet that holds `near` (or the active one)."""
        bv = next((v for v in self.views if isinstance(v, BookView) and v.wb is wb), None)
        self.snapshot(bv)
        sheet = next((s for s in wb.sheets if near in s.columns), wb.sheet) if near is not None else wb.sheet
        cx, cy = sheet.add_column("X"), sheet.add_column("Y")
        cx.values = np.asarray(xs, float)
        cy.values = np.asarray(ys, float)
        cx.long_name, cx.units = x_name or f"X of {long_name}", x_units
        cy.long_name, cy.units = long_name, units
        if bv:
            bv.model_.refresh()
        return cy

    def add_curve(self, g, xs, ys, label, kind="fit", color="#e41a1c", linestyle="solid", **extra):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        ok = np.isfinite(xs) & np.isfinite(ys)
        g.spec["plots"].append({"xdata": xs[ok].tolist(), "ydata": ys[ok].tolist(), "kind": kind,
                                "color": color, "label": label, "linestyle": linestyle, **extra})

    def results_book(self, prefix, columns):
        """New workbook from [(long name, role, values)]."""
        rb = core.Workbook(self.unique(prefix), 0)
        for name, role, vals in columns:
            c = rb.add_column(role)
            c.long_name = name
            c.values = list(vals)
        return self.new_book(rb)

    # ---------------------------------------------------------- mathematics
    def math_op(self, op):
        targets, g = self.targets()
        opts = {}
        if op == "Smooth":
            opts = ask(self, "Smooth", [("method", "Method", ["Savitzky-Golay", "Adjacent Average", "FFT Filter"]),
                                        ("window", "Points in window", 11), ("order", "Polynomial order (S-G)", 2)])
        elif op == "Normalize":
            opts = ask(self, "Normalize", [("method", "Method", ["Max = 1", "Range 0-1", "Z-score"])])
        elif op == "Interpolate":
            opts = ask(self, "Interpolate", [("kind", "Method", ["Linear", "Cubic Spline", "Akima"]),
                                             ("n", "Number of points", 500)])
        if opts is None:
            return
        if g:
            self.snapshot(g)
        for wb, xc, yc in targets:
            x, y = self.xy(wb, xc, yc)
            name = yc.long_name or yc.name
            put = lambda xs, ys, ln, **kw: self.add_result(wb, xs, ys, ln, near=yc, **kw)
            if op == "Integrate":
                xs, ys, total = signal.integrate(x, y)
                self.say(f"Integral of {wb.name} {name}: area = {total:.6g}")
                put(xs, ys, f"Integral of {name}")
            elif op == "Differentiate":
                put(*signal.differentiate(x, y), f"Derivative of {name}")
            elif op == "Smooth":
                xs, ys = signal.clean(x, y)
                sm = signal.smooth(ys, opts["method"], opts["window"], opts["order"])
                put(xs, sm, f"Smoothed {name}", units=yc.units)
                if g:
                    self.add_curve(g, xs, sm, f"Smoothed {name}", "line")
            elif op == "Normalize":
                put(x, signal.normalize(y, opts["method"]), f"Normalized {name}")
            elif op == "Interpolate":
                xs, _ = signal.clean(x, y)
                xn = np.linspace(xs.min(), xs.max(), max(2, opts["n"]))
                put(xn, signal.interpolate(x, y, xn, opts["kind"]), f"Interpolated {name}", units=yc.units)
            elif op == "FFT":
                put(*signal.fft(x, y), f"FFT amplitude of {name}", x_name="Frequency")
            elif op == "Power":
                put(*signal.power_spectrum(x, y), f"Power spectral density of {name}", x_name="Frequency")
        if g:
            g.render()

    # ---------------------------------------------------------- fitting
    def quick_fit(self, name):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("This graph has no data to fit.")
        for i in range(len(g.data_plots())):
            self.do_fit(g, i, name)

    def fit_dialog(self, default):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("This graph has no data to fit.")
        d = FitDialog(self, g, default)
        if d.exec():
            p0, fixed, bounds = d.settings()
            self.do_fit(g, d.plot.currentIndex(), d.func.currentText(), d.order.value(),
                        p0=p0 or None, fixed=fixed, bounds=bounds, expr=d.expr.text(),
                        params=d.pnames.text().split(","), weighted=d.weight.isChecked(),
                        scale_errors=d.scale_choice(),
                        xrange=g.xview() if d.in_view.isChecked() else None, band=d.band.isChecked(),
                        prediction=d.pred.isChecked(), residuals=d.resid.isChecked(),
                        method=d.method.currentText().split(" ")[0].lower())

    def do_fit(self, g, index, name, order=2, band=False, prediction=False, residuals=False, method="least",
               live=None, **opts):
        """Fit one plot of graph g. The fit is live: it runs again when its source data changes.
        live = the stored recipe when this is such a re-run (no undo entry, no dialogs)."""
        p = g.data_plots()[index]
        x, y, e, yc = plotting.plot_data(p, self.books)
        try:
            if method == "robust":
                r = fitting_more.fit_robust(name, x, y, order, **opts)
            elif method == "orthogonal":
                xe = plotting.render._extra(p, self.books, "xerr", len(y))
                r = fitting_more.fit_odr(name, x, y, xe, e if opts.get("weighted", True) else None, order,
                                         opts.get("expr"), opts.get("params"))
                band = prediction = False  # bands come from the least-squares covariance
            else:
                r = fitting.fit(name, x, y, e, order, **opts)
        except Exception as ex:
            if live:  # data being typed in is often half-finished: keep the last good curve
                self.statusBar().showMessage(f"Live fit not updated: {ex}", 6000)
            else:
                QMessageBox.critical(self, "Fit failed", str(ex))
            return None
        if live:
            g.spec["plots"] = [q for q in g.spec["plots"] if q.get("live") != live["id"]]
        else:
            self.snapshot(g)
            live = self.live_recipe(g, p, dict(name=name, order=order, band=band, prediction=prediction,
                                               residuals=residuals, method=method, **opts))
        n0 = len(g.spec["plots"])
        xs = np.linspace(r["xmin"], r["xmax"], 400)
        ys = r["func"](xs)
        label = f"{name} fit of {yc.long_name or yc.name}"
        for on, fn, text, color in [(prediction, r.get("prediction"), "95% prediction band", "#1f4fd8"),
                                    (band, r.get("band"), "95% confidence band", "#e41a1c")]:
            if on and fn is not None:
                h = fn(xs)
                ok = np.isfinite(ys) & np.isfinite(h)
                g.spec["plots"].append({"xdata": xs[ok].tolist(), "ydata": ys[ok].tolist(), "kind": "band",
                                        "ylo": (ys - h)[ok].tolist(), "yhi": (ys + h)[ok].tolist(),
                                        "color": color, "label": text})
        self.add_curve(g, xs, ys, label)
        if residuals:
            self.add_curve(g, r["x"], r["residuals"], f"Residuals of {name}", "scatter", "#555555",
                           residual=True, size=4, marker="circle")
            g.spec["layout"] = "residuals"
        if live:
            for q in g.spec["plots"][n0:]:
                q["live"] = live["id"]
        g.render()
        table = self.fit_table(r)
        rb = self.books.get(live.get("results")) if live else None
        if rb is not None and live.get("results_made"):  # re-run: update the same results sheet in place
            for c, (_, _, vals) in zip(rb.columns, table):
                c.values = list(vals)
            for v in self.views:
                if isinstance(v, BookView) and v.wb is rb:
                    v.model_.beginResetModel()
                    v.model_.endResetModel()
            self.statusBar().showMessage(f"Live fit updated: {name}, R^2 = {r['R2']:.6g}", 4000)
            return r
        self.say(fitting.fit_report(r, f"[{p['book']} {p['y']}]")
                 + (f"\n  points more than 3 sigma off the robust fit: {r['outliers']}" if "outliers" in r else ""))
        view = self.results_book("Fit", table)
        if live:
            live["results"], live["results_made"] = view.wb.name, True
        self.activate(g.name)
        return r

    @staticmethod
    def fit_table(r):
        """Results-sheet columns of a fit: per-parameter statistics, then goodness of fit and a
        Converged row; warnings go in the Note column. A missing number is NaN, shown blank."""
        nan, k = math.nan, len(r["params"])
        stat = ["N", "R^2", "Adj. R^2", "Reduced Chi^2", "AIC", "BIC", "Converged"]
        conv = "yes" if r.get("converged", True) else "no"
        warn = [w for w in r.get("warnings", []) if "converge" not in w]
        pad = [nan] * len(stat)
        return [("Parameter", "Label", r["params"] + stat),
                ("Value", "Y", r["values"] + [float(r["N"]), r["R2"], r["AdjR2"], r["RedChi2"], r["AIC"], r["BIC"], conv]),
                ("Standard Error", "yErr", list(r["errors"]) + pad),
                ("95% CI low", "Y", list(r.get("ci_low", [nan] * k)) + pad),
                ("95% CI high", "Y", list(r.get("ci_high", [nan] * k)) + pad),
                ("t value", "Y", list(r.get("tvalue", [nan] * k)) + pad),
                ("Prob>|t|", "Y", list(r.get("prob", [nan] * k)) + pad),
                ("Note", "Label", list(r.get("notes", [""] * k)) + [""] * (len(stat) - 1)
                 + ["; ".join(([] if conv == "yes" else [r.get("message", "")]) + warn)])]

    def live_recipe(self, g, p, args):
        """Store how a fit was made in the graph spec, so it can run again. None if the settings
        can't be saved in a project (then the fit simply stays as it is)."""
        try:
            args = json.loads(json.dumps(args, allow_nan=False))
        except (TypeError, ValueError):
            return None
        src = {k: p[k] for k in ("book", "sheet", "x", "y") if k in p}
        lv = g.spec.setdefault("live", [])
        rec = {"id": 1 + max([q["id"] for q in lv] or [0]), "source": src, "args": args}
        lv.append(rec)
        return rec

    def rerun_live(self, book):
        """Re-run every live fit that reads from workbook `book`."""
        if getattr(self, "_rerunning", False):
            return
        self._rerunning = True
        try:
            for g in [v for v in self.views if isinstance(v, GraphView)]:
                for rec in list(g.spec.get("live", [])):
                    if rec["source"].get("book") != book:
                        continue
                    idx = next((i for i, q in enumerate(g.data_plots())
                                if all(q.get(k) == v for k, v in rec["source"].items())), None)
                    if idx is None:  # its data plot was removed: the fit stops being live
                        g.spec["live"].remove(rec)
                        continue
                    self.do_fit(g, idx, live=rec, **rec["args"])
        finally:
            self._rerunning = False

    def global_fit_dialog(self):
        g = self.need(GraphView)
        plots = g.data_plots()
        if len(plots) < 2:
            raise UserError("Put two or more datasets on one graph first (Graph > Add Selected Columns to Graph).")
        r = ask(self, "Global Fit", [("func", "Function", [n for n in fitting.FIT_NAMES if n != "Custom"]),
                                     ("shared", "Shared parameters (comma separated)", "t1")])
        if not r:
            return
        data = [plotting.plot_data(p, self.books)[:3] for p in plots]
        res = fitting_more.global_fit(r["func"], data, [s.strip() for s in r["shared"].split(",") if s.strip()])
        self.snapshot(g)
        for i, (lo, hi) in enumerate(res["ranges"]):
            xs = np.linspace(lo, hi, 400)
            self.add_curve(g, xs, res["func"](xs, i), f"Global fit {i + 1}",
                           color=plotting.COLORS[(i + 1) % len(plotting.COLORS)])
        g.render()
        def pm(v, e):
            return f"{v:.6g} ± {e:.3g}" if math.isfinite(e) else f"{v:.6g} (no standard error)"
        lines = [f"Global {r['func']} fit of {len(data)} datasets ({res['formula']})",
                 "  shared: " + ", ".join(f"{k} = {pm(v, e)}" for k, (v, e) in res["shared"].items())]
        for i, per in enumerate(res["per"]):
            lines.append(f"  dataset {i + 1} ({plots[i]['book']} {plots[i]['y']}): " +
                         ", ".join(f"{k} = {pm(v, e)}" for k, (v, e) in per.items()) + f", R² = {res['R2'][i]:.5f}")
        lines.append(f"  reduced χ² = {res['RedChi2']:.4g}, AIC = {res['AIC']:.5g}")
        self.say("\n".join(lines))
        return res

    def compare_dialog(self):
        g = self.need(GraphView)
        plots = g.data_plots()
        if not plots:
            raise UserError("This graph has no data to fit.")
        names = [n for n in fitting.FIT_NAMES if n != "Custom"]
        r = ask(self, "Compare Two Models", [("a", "Model 1", names), ("b", "Model 2", names[1:] + names[:1]),
                                             ("order", "Polynomial order (if used)", 3)])
        if not r:
            return
        x, y, e, _ = plotting.plot_data(plots[0], self.books)
        f1, f2 = fitting.fit(r["a"], x, y, e, r["order"]), fitting.fit(r["b"], x, y, e, r["order"])
        c = fitting_more.compare_models(f1, f2)
        self.say(f"Model comparison on {plots[0]['book']} {plots[0]['y']}:\n"
                 f"  {r['a']}: AIC = {c['AIC'][0]:.5g}, BIC = {c['BIC'][0]:.5g}, Akaike weight = {c['Akaike weight'][0]:.3f}\n"
                 f"  {r['b']}: AIC = {c['AIC'][1]:.5g}, BIC = {c['BIC'][1]:.5g}, Akaike weight = {c['Akaike weight'][1]:.3f}\n"
                 f"  preferred by AIC: {c['preferred (AIC)']}" + (f"\n  F-test: {c['F-test']}" if "F-test" in c else ""))
        return c

    def surface_fit_dialog(self):
        v = self.need(BookView)
        cols = {r: next((c for c in v.wb.columns if c.role == r), None) for r in ("X", "Y", "Z")}
        if None in cols.values():
            raise UserError("Set one column each as X, Y and Z first.")
        r = ask(self, "Surface Fit", [("model", "Surface", list(fitting_more.SURFACES))])
        if not r:
            return
        n = min(len(c) for c in cols.values())
        res = fitting_more.fit_surface(r["model"], *(cols[k].data[:n] for k in ("X", "Y", "Z")))
        self.say(f"{r['model']} surface fit: " + ", ".join(
            f"{p} = {val:.6g} ± {err:.3g}" for p, val, err in zip(res["params"], res["values"], res["errors"]))
            + f", R² = {res['R2']:.6f}, N = {res['N']}")
        xs = np.linspace(np.nanmin(cols["X"].data), np.nanmax(cols["X"].data), 60)
        ys = np.linspace(np.nanmin(cols["Y"].data), np.nanmax(cols["Y"].data), 60)
        X, Y = np.meshgrid(xs, ys)
        mv = self.new_matrix(core.Matrix(self.unique("MFit"), res["func"](X, Y), xs[0], xs[-1], ys[0], ys[-1],
                                         f"{r['model']} fit"))
        self.activate(mv.name)
        self.plot_matrix("contour")
        return res

    def peak_analyzer(self):
        """Guided peak analysis: baseline, then find, then fit all peaks, then a report."""
        g = self.need(GraphView)
        plots = g.data_plots()
        if not plots:
            raise UserError("This graph has no data plots.")
        labels = [f"{q['book']}  {q['y']}" for q in plots]
        r = ask(self, "Peak Analyzer", [
            ("plot", "1. Dataset", labels),
            ("baseline", "2. Baseline", ["Asymmetric least squares", "Polynomial", "None"]),
            ("lam", "   ALS smoothness λ", "1e5"), ("order", "   Polynomial order", 1),
            ("prom", "3. Peak finding: minimum prominence (blank = auto)", ""),
            ("centers", "   Or give centers, comma separated (optional)", ""),
            ("shape", "4. Peak shape", list(peaks.PEAK_SHAPES))])
        if not r:
            return
        p = plots[labels.index(r["plot"])]
        x, y, _, yc = plotting.plot_data(p, self.books)
        xs, ys = signal.clean(x, y)
        if r["baseline"].startswith("Asym"):
            base = signal.baseline_als(ys, num_or_none(r["lam"]) or 1e5, 0.01)
        elif r["baseline"] == "Polynomial":
            base = signal.baseline_poly(xs, ys, r["order"])
        else:
            base = np.zeros_like(ys)
        res = peaks.multipeak_fit(xs, ys - base, r["shape"], self._centers(r.get("centers", "")), num_or_none(r["prom"]))
        self.snapshot(g)
        grid = np.linspace(res["xmin"], res["xmax"], 800)
        b_on_grid = np.interp(grid, xs, base)
        if r["baseline"] != "None":
            self.add_curve(g, xs, base, "Baseline", "line", "#777777", "dash")
        for k in range(len(res["peaks"])):
            self.add_curve(g, grid, res["component"](k, grid) + b_on_grid, f"Peak {k + 1}", "line",
                           plotting.COLORS[(k + 2) % len(plotting.COLORS)], "dash")
        self.add_curve(g, grid, res["total"](grid) + b_on_grid, f"{r['shape']} peak fit")
        resid = ys - base - res["total"](xs)
        self.add_curve(g, xs, resid, "Residuals", "scatter", "#555555", residual=True, size=3, marker="circle")
        g.spec["layout"] = "residuals"
        g.render()
        pk = res["peaks"]
        total_area = sum(q["area"] for q in pk) or 1.0
        self.say(f"Peak Analyzer ({r['baseline']} baseline, {r['shape']} peaks) on {p['book']} "
                 f"{yc.long_name or yc.name}: {len(pk)} peaks, R² = {res['R2']:.6f}\n" + self._peak_lines(res))
        self._peak_table(res, [("Area %", "Y", [100 * q["area"] / total_area for q in pk])])
        self.activate(g.name)
        return res

    # ---------------------------------------------------------- peaks
    def baseline_dialog(self):
        targets, g = self.targets()
        r = ask(self, "Subtract Baseline", [
            ("method", "Method", ["Asymmetric least squares", "Polynomial", "Anchor points"]),
            ("lam", "Smoothness λ (ALS)", "1e5"), ("p", "Asymmetry p (ALS)", "0.01"),
            ("order", "Polynomial order", 2), ("anchors", "Anchor x values, comma separated", ""),
            ("interp", "Between anchors", ["Linear", "Cubic Spline"])])
        if not r:
            return
        if g:
            self.snapshot(g)
        for wb, xc, yc in targets:
            x, y = self.xy(wb, xc, yc)
            xs, ys = signal.clean(x, y)
            if r["method"].startswith("Asym"):
                base = signal.baseline_als(ys, num_or_none(r["lam"]) or 1e5, num_or_none(r["p"]) or 0.01)
            elif r["method"] == "Polynomial":
                base = signal.baseline_poly(xs, ys, r["order"])
            else:
                anchors = [num_or_none(a) for a in r["anchors"].split(",") if num_or_none(a) is not None]
                base = signal.baseline_anchors(xs, ys, anchors, r["interp"])
            name = yc.long_name or yc.name
            self.add_result(wb, xs, base, f"Baseline of {name}", yc.units, near=yc)
            self.add_result(wb, xs, ys - base, f"{name} - baseline", yc.units, near=yc)
            if g:
                self.add_curve(g, xs, base, f"Baseline of {name}", "line", "#777777", "dash")
        if g:
            g.render()

    def find_peaks_dialog(self):
        targets, g = self.targets()
        r = ask(self, "Find Peaks", [("prom", "Minimum prominence (blank = 5% of range)", ""),
                                     ("dist", "Minimum distance (points)", 1)])
        if not r:
            return
        if g:
            self.snapshot(g)
        for wb, xc, yc in targets:
            x, y = self.xy(wb, xc, yc)
            found = peaks.find_peaks(x, y, num_or_none(r["prom"]), r["dist"])
            name = yc.long_name or yc.name
            self.say(f"Peaks in {wb.name} {name}: {len(found)} found\n" + "\n".join(
                f"  {k + 1}: center = {p['center']:.6g}, height = {p['height']:.6g}, FWHM = {p['fwhm']:.4g}"
                for k, p in enumerate(found)))
            if found:
                self.results_book("Peaks", [(h, "X" if h == "Center" else "Y", [p[h.lower()] for p in found])
                                            for h in ("Center", "Height", "FWHM", "Area", "Prominence")])
                if g:
                    self.add_curve(g, [p["center"] for p in found], [p["height"] for p in found],
                                   f"Peaks of {name}", "scatter", "#e41a1c", marker="down triangle", size=9)
        if g:
            g.render()
            self.activate(g.name)

    def multipeak_dialog(self):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("This graph has no data plots.")
        labels = [f"{q['book']}  {q['y']}" for q in g.data_plots()]
        r = ask(self, "Multiple Peak Fit", [
            ("shape", "Peak shape", list(peaks.PEAK_SHAPES)),
            ("baseline", "Baseline, fitted with the peaks", ["Linear", "Constant", "Quadratic"]),
            ("prom", "Minimum prominence for peak finding (blank = auto)", ""),
            ("centers", "Or give centers, comma separated (optional)", ""), ("plot", "Dataset", labels)])
        if not r:
            return
        p = g.data_plots()[labels.index(r["plot"])]
        x, y, _, yc = plotting.plot_data(p, self.books)
        res = peaks.multipeak_fit(x, y, r["shape"], self._centers(r["centers"]), num_or_none(r["prom"]),
                                  r["baseline"].lower())
        self.snapshot(g)
        xs = np.linspace(res["xmin"], res["xmax"], 800)
        for k in range(len(res["peaks"])):
            self.add_curve(g, xs, res["component"](k, xs), f"Peak {k + 1}", "line",
                           plotting.COLORS[(k + 2) % len(plotting.COLORS)], "dash")
        self.add_curve(g, xs, res["total"](xs), f"{r['shape']} multi-peak fit")
        if res["baseline_kind"] != "constant":
            self.add_curve(g, xs, res["base"](xs), "Baseline", "line", "#777777", "dash")
        g.render()
        pk = res["peaks"]
        base = " + ".join(f"{c:.6g}" + ("" if i == 0 else "*x" if i == 1 else f"*x^{i}")
                          for i, c in enumerate(res["baseline_coefs"]))
        self.say(f"Multiple peak fit ({r['shape']}) of {p['book']} {yc.long_name or yc.name}: "
                 f"{len(pk)} peaks, baseline = {base}, R² = {res['R2']:.6f}\n" + self._peak_lines(res))
        self._peak_table(res)
        self.activate(g.name)
        return res

    @staticmethod
    def _centers(text):
        """Comma-separated starting centres, or None to find the peaks automatically."""
        vals = [num_or_none(c) for c in text.split(",") if c.strip()]
        if None in vals:
            raise UserError("Write the peak centers as numbers separated by commas, e.g. 30, 31.2, 50.")
        return vals or None

    @staticmethod
    def _peak_lines(res):
        def pm(q, key, f):
            e = q.get(key + "_err", math.nan)
            return f"{q[key]:{f}}" + (f" ± {e:.2g}" if math.isfinite(e) else "")
        return "\n".join(
            f"  Peak {k + 1}: center = {pm(q, 'center', '.6g')}, height = {pm(q, 'height', '.6g')}, "
            f"FWHM = {pm(q, 'fwhm', '.4g')}, area = {pm(q, 'area', '.6g')}" for k, q in enumerate(res["peaks"])) + \
            "".join(f"\n  ⚠ {w}" for w in res.get("warnings", []))

    def _peak_table(self, res, extra=()):
        pk = res["peaks"]
        cols = [("Peak", "Label", [str(k + 1) for k in range(len(pk))])]
        for h in ("Center", "Height", "FWHM", "Area"):
            cols += [(h, "Y", [q[h.lower()] for q in pk]),
                     (f"{h} error", "yErr", [q.get(h.lower() + "_err", math.nan) for q in pk])]
        return self.results_book("Peaks", cols + list(extra))

    # ---------------------------------------------------------- statistics
    def _stat_cols(self, minimum=1):
        v, cols = self.chosen()
        cols = [c for c in cols if c.role not in ("Label", "Disregard")]
        if len(cols) < minimum:
            raise UserError(f"Select at least {minimum} numeric column(s).")
        return v, cols

    def stats_descriptive(self):
        v, cols = self._stat_cols()
        res = [stats.descriptive(c.numeric()) for c in cols]
        keys = list(dict.fromkeys(k for r in res for k in r))
        self.results_book("Stats", [("Statistic", "Label", keys)] +
                          [(c.label(), "Y", [r.get(k, math.nan) for k in keys]) for c, r in zip(cols, res)])

    def stats_normality(self):
        v, cols = self._stat_cols()
        for c in cols:
            r = stats.normality(c.numeric())
            self.say(f"Shapiro-Wilk {v.wb.name} {c.label()}: W = {r['W']:.5f}, p {pfmt(r['p'])}\n  In words: "
                     + recipes.interpret_p(r["p"], what="the data departs from a normal distribution"))

    def stats_frequency(self):
        v, cols = self._stat_cols()
        r = ask(self, "Frequency Count", [("bins", "Number of bins (blank = automatic)", "")])
        if r is None:
            return
        bins = int(num_or_none(r["bins"])) if num_or_none(r["bins"]) else "auto"
        for c in cols:
            centers, counts, _ = stats.frequency(c.numeric(), bins)
            bv = self.results_book("Freq", [(f"Bin center of {c.label()}", "X", centers.tolist()),
                                            ("Count", "Y", counts.tolist())])
            bv.selectColumn(1)
            self.plot("column")

    def stats_corr_matrix(self):
        v, cols = self._stat_cols(2)
        r = ask(self, "Correlation Matrix", [("method", "Method", ["pearson", "spearman", "kendall"])])
        if r:
            mat = stats.correlation_matrix([c.numeric() for c in cols], r["method"])
            self.results_book("Corr", [("Column", "Label", [c.label() for c in cols])] +
                              [(c.label(), "Y", mat[:, j].tolist()) for j, c in enumerate(cols)])

    def stats_t1(self):
        v, cols = self._stat_cols()
        r = ask(self, "One-Sample t-Test", [("mu", "Hypothesized mean", "0")])
        if r:
            for c in cols:
                t = stats.ttest_one(c.numeric(), num_or_none(r["mu"]) or 0.0)
                self.say(f"One-sample t-test {c.label()} vs μ = {r['mu']}: t = {t['t']:.5g}, p {pfmt(t['p'])}\n"
                         f"  In words: " + recipes.interpret_p(t["p"], what=f"the mean differs from {r['mu']}"))

    def stats_t2(self):
        v, cols = self._stat_cols(2)
        r = ask(self, "Two-Sample t-Test", [("eq", "Assume equal variances (otherwise Welch)", False)])
        if r is not None:
            t = stats.ttest_two(cols[0].numeric(), cols[1].numeric(), r["eq"])
            self.say(f"{'Student' if r['eq'] else 'Welch'} t-test {cols[0].label()} vs {cols[1].label()}: "
                     f"t = {t['t']:.5g}, p {pfmt(t['p'])}\n  In words: " + recipes.interpret_p(t["p"], what="the two means differ"))

    def stats_paired(self):
        v, cols = self._stat_cols(2)
        t = stats.ttest_paired(cols[0].numeric(), cols[1].numeric())
        self.say(f"Paired t-test {cols[0].label()} vs {cols[1].label()}: t = {t['t']:.5g}, p {pfmt(t['p'])}\n"
                 "  In words: " + recipes.interpret_p(t["p"], what="the paired values changed"))

    def stats_anova(self):
        v, cols = self._stat_cols(2)
        r = stats.anova_oneway([c.numeric() for c in cols])
        lines = [f"One-way ANOVA ({len(cols)} groups): F = {r['F']:.5g}, p {pfmt(r['p'])}", "  Tukey HSD:"]
        lines += [f"    {cols[i].label()} vs {cols[j].label()}: diff = {d:.5g}, p {pfmt(p)}"
                  for i, j, d, p in r["tukey"]]
        lines.append("  In words: " + recipes.interpret_p(r["p"], what="at least one group mean differs"))
        sig = [f"{cols[i].label()} vs {cols[j].label()}" for i, j, d, p in r["tukey"] if p < 0.05]
        if r["p"] < 0.05:
            lines.append("  Pairs that differ (Tukey, p < 0.05): " + (", ".join(sig) or "none individually"))
        self.say("\n".join(lines))

    def stats_anova2(self):
        v, cols = self.chosen()
        if len(cols) != 3:
            raise UserError("Select 3 columns: the values, then factor A, then factor B (one row per measurement).")
        r = ask(self, "Two-Way ANOVA", [("inter", "Include the A × B interaction", True)])
        if r is None:
            return
        n = len(cols[0])
        fa = [cols[1].get(i) for i in range(n)]
        fb = [cols[2].get(i) for i in range(n)]
        rows = stats.anova_twoway(cols[0].data, fa, fb, r["inter"])
        self.say(f"Two-way ANOVA of {cols[0].label()} by {cols[1].label()} and {cols[2].label()}\n" + "\n".join(
            f"  {row['source']:<9} df = {row['df']:.0f}  SS = {row['SS']:.5g}" +
            ("" if math.isnan(row["F"]) else f"  F = {row['F']:.5g}  p {pfmt(row['p'])}") for row in rows))

    def stats_corr(self):
        v, cols = self._stat_cols(2)
        r = stats.correlation(cols[0].numeric(), cols[1].numeric())
        self.say(f"Correlation {cols[0].label()} vs {cols[1].label()}: " +
                 ", ".join(f"{k} = {x:.5g}" for k, x in r.items()) + "\n  In words: " +
                 recipes.interpret_r(r["Pearson r"]) + " " + recipes.interpret_p(r["Pearson p"], what="the correlation is real"))

    # ---------------------------------------------------------- more statistics
    def _say_test(self, name, cols, r):
        parts = [f"{k} = {v:.5g}" for k, v in r.items() if k != "p" and isinstance(v, (int, float))]
        self.say(f"{name}: {', '.join(c.label() for c in cols)}\n  " + ", ".join(parts)
                 + (f", p {pfmt(r['p'])}\n  In words: " + recipes.interpret_p(r["p"]) if "p" in r else ""))

    def stats_test2(self, name, fn):
        v, cols = self._stat_cols(2)
        self._say_test(name, cols[:2], fn(cols[0].numeric(), cols[1].numeric()))

    def stats_testk(self, name, fn, minimum=2):
        v, cols = self._stat_cols(minimum)
        self._say_test(name, cols, fn([c.numeric() for c in cols]))

    def stats_outlier(self, name, fn):
        v, cols = self._stat_cols()
        for c in cols:
            r = fn(c.numeric())
            stat = next(k for k in ("G", "Q") if k in r)
            self.say(f"{name} test on {c.label()}: most extreme value {r['value']:.6g}, {stat} = {r[stat]:.4g}, "
                     f"critical = {r['critical']:.4g} -> {'OUTLIER' if r['outlier'] else 'not an outlier'} (alpha = 0.05)")

    def stats_pairwise(self):
        v, cols = self._stat_cols(2)
        r = ask(self, "Pairwise Comparisons", [("method", "Correction", ["holm", "bonferroni", "sidak", "fdr_bh"])])
        if r:
            rows = multivariate.pairwise([c.numeric() for c in cols], r["method"])
            self.say(f"Pairwise Welch t-tests, {r['method']} correction:\n" + "\n".join(
                f"  {cols[i].label()} vs {cols[j].label()}: diff = {d:.5g}, p {pfmt(p)}, adjusted p {pfmt(q)}"
                for i, j, d, p, q in rows))

    def stats_games_howell(self):
        v, cols = self._stat_cols(2)
        rows = multivariate.games_howell([c.numeric() for c in cols])
        self.say("Games-Howell post-hoc:\n" + "\n".join(
            f"  {cols[i].label()} vs {cols[j].label()}: diff = {d:.5g}, p {pfmt(p)}" for i, j, d, p in rows))

    def stats_chi2(self):
        v, cols = self._stat_cols(2)
        n = min(len(c) for c in cols)
        r = multivariate.chi2_independence(np.column_stack([c.data[:n] for c in cols]))
        self._say_test("Chi-square independence", cols, r)

    def stats_proportion(self):
        r = ask(self, "Proportion Test", [("k", "Successes", 0), ("n", "Trials", 10),
                                          ("p0", "Expected proportion", "0.5")])
        if r:
            if r["n"] < 1 or not 0 <= r["k"] <= r["n"]:
                raise UserError("Successes must be between 0 and the number of trials.")
            t = multivariate.proportion_test(r["k"], r["n"], num_or_none(r["p0"]) or 0.5)
            self.say(f"Proportion test: {r['k']}/{r['n']} = {t['proportion']:.4g} vs {r['p0']}, p {pfmt(t['p'])}, "
                     f"95% CI [{t['CI low']:.4g}, {t['CI high']:.4g}]")

    def stats_pca(self):
        v, cols = self._stat_cols(2)
        r = multivariate.pca([c.numeric() for c in cols])
        k = len(cols)
        self.say("PCA (standardized): explained variance " +
                 ", ".join(f"PC{i + 1} {e:.1f}%" for i, e in enumerate(r["explained"])))
        self.results_book("PCA", [("Variable", "Label", [c.label() for c in cols])] +
                          [(f"PC{i + 1} loading", "Y", r["loadings"][:, i].tolist()) for i in range(k)])
        sb = self.results_book("Scores", [("Row", "Label", [str(i + 1) for i in r["rows"]])] +
                               [(f"PC{i + 1} ({r['explained'][i]:.1f}%)", "X" if i == 0 else "Y",
                                 r["scores"][:, i].tolist()) for i in range(k)])
        sb.selectColumn(2)
        g = self.plot("scatter")
        self.snapshot(g)
        scale = float(np.abs(r["scores"][:, :2]).max() / max(np.abs(r["loadings"][:, :2]).max(), 1e-12)) * 0.8
        g.spec["plots"].append({"xdata": (r["loadings"][:, 0] * scale).tolist(),
                                "ydata": (r["loadings"][:, 1] * scale).tolist(), "kind": "vectors",
                                "labels": [c.long_name or c.name for c in cols], "color": "#e41a1c",
                                "label": "Loadings"})
        g.spec["reflines"] = [{"axis": "x", "value": 0}, {"axis": "y", "value": 0}]
        g.spec["title"] = "PCA biplot"
        g.render()
        return r

    def _cluster_result(self, v, labels, rows, name):
        out = [None] * v.wb.nrows()
        for r_, lab in zip(rows, labels):
            out[r_] = float(lab)
        self.snapshot(v)
        c = v.wb.add_column("Label")
        c.long_name, c.values = name, out
        v.model_.refresh()
        self.say(f"{name}: " + ", ".join(f"cluster {k}: {int(np.sum(labels == k))} rows" for k in np.unique(labels)))

    def stats_kmeans(self):
        v, cols = self._stat_cols(2)
        r = ask(self, "K-Means Clustering", [("k", "Number of clusters", 3)])
        if r:
            res = multivariate.kmeans([c.numeric() for c in cols], max(2, r["k"]))
            self._cluster_result(v, res["labels"], res["rows"], f"K-means cluster (k={r['k']})")

    def stats_hclust(self):
        v, cols = self._stat_cols(2)
        r = ask(self, "Hierarchical Clustering", [("k", "Number of clusters", 3),
                                                  ("method", "Linkage", ["ward", "average", "complete", "single"])])
        if r:
            res = multivariate.hierarchical([c.numeric() for c in cols], max(2, r["k"]), r["method"])
            self._cluster_result(v, res["labels"], res["rows"], f"Hierarchical cluster (k={r['k']})")
            return self.new_graph(plotting.new_graph(self.unique("Graph"), [], legend=False, special={
                "kind": "dendrogram", "linkage": res["linkage"].tolist(),
                "labels": [str(i + 1) for i in res["rows"]]}))

    # ---------------------------------------------------------- statistical plots
    def plot_qq(self):
        v, cols = self._stat_cols()
        plots = []
        for k, c in enumerate(cols):
            th, ob, slope, inter, rr = multivariate.qq_points(c.numeric())
            color = plotting.COLORS[k % len(plotting.COLORS)]
            plots += [{"xdata": th.tolist(), "ydata": ob.tolist(), "kind": "scatter", "color": color,
                       "label": c.label()},
                      {"xdata": [float(th[0]), float(th[-1])],
                       "ydata": [inter + slope * float(th[0]), inter + slope * float(th[-1])],
                       "kind": "fit", "color": color, "linestyle": "dash",
                       "label": f"Normal reference (r = {rr:.4f})"}]
        return self.new_graph(plotting.new_graph(self.unique("Graph"), plots,
                                                 x={"title": "Theoretical normal quantile"},
                                                 y={"title": "Ordered value"}, title="Normal probability (Q-Q) plot"))

    def plot_ecdf(self):
        v, cols = self._stat_cols()
        plots = []
        for k, c in enumerate(cols):
            xs, ys = multivariate.ecdf(c.numeric())
            plots.append({"xdata": xs.tolist(), "ydata": ys.tolist(), "kind": "line", "step": True,
                          "color": plotting.COLORS[k % len(plotting.COLORS)], "label": c.label()})
        return self.new_graph(plotting.new_graph(self.unique("Graph"), plots, x={"title": "Value"},
                                                 y={"title": "Cumulative probability"}))

    def plot_scatter_matrix(self):
        v, cols = self._stat_cols(2)
        plots = [{"book": v.wb.name, "sheet": v.wb.sheet.name, "y": c.name} for c in cols]
        return self.new_graph(plotting.new_graph(self.unique("Graph"), plots, special={"kind": "scatter matrix"}))

    def plot_corr_heatmap(self):
        v, cols = self._stat_cols(2)
        mat = np.asarray(stats.correlation_matrix([c.numeric() for c in cols]))
        k = len(cols)
        self.new_matrix(core.Matrix(self.unique("Corr"), mat, 1, k, 1, k, "Pearson r"))
        g = self.plot_matrix("heatmap")
        g.spec["cmap"] = "RdBu_r"
        g.spec["x"] = {"title": "Variable"}
        g.spec["y"] = {"title": "Variable"}
        g.spec["texts"] = [{"text": f"{i + 1} = {c.label()}", "x": 0.01, "y": 0.97 - 0.05 * i, "size": 8}
                           for i, c in enumerate(cols)]
        g.render()
        return g

    def plot_bland_altman(self):
        v, cols = self._stat_cols(2)
        mean, diff, bias, lo, hi = multivariate.bland_altman(cols[0].numeric(), cols[1].numeric())
        self.say(f"Bland-Altman {cols[0].label()} vs {cols[1].label()}: bias = {bias:.5g}, "
                 f"limits of agreement = {lo:.5g} to {hi:.5g}")
        return self.new_graph(plotting.new_graph(
            self.unique("Graph"), [{"xdata": mean.tolist(), "ydata": diff.tolist(), "kind": "scatter",
                                    "label": "Measurements"}],
            x={"title": f"Mean of {cols[0].label()} and {cols[1].label()}"},
            y={"title": f"{cols[0].label()} - {cols[1].label()}"},
            reflines=[{"axis": "y", "value": bias, "color": "#1f4fd8"},
                      {"axis": "y", "value": lo, "color": "#e41a1c"},
                      {"axis": "y", "value": hi, "color": "#e41a1c"}],
            texts=[{"text": f"bias {bias:.4g}; 95% limits {lo:.4g} to {hi:.4g}", "x": 0.02, "y": 0.95, "size": 9}]))

    # ---------------------------------------------------------- tools
    def tauc_dialog(self):
        targets, _ = self.targets()
        r = ask(self, "Tauc Plot", [("n", "Transition", ["Direct allowed (n = 2)", "Indirect allowed (n = 1/2)"])])
        if not r:
            return
        n = 2.0 if r["n"].startswith("Direct") else 0.5
        wb, xc, yc = targets[0]
        if xc is None:
            raise UserError("The absorbance column needs a wavelength X column (nm) to its left.")
        hv, t = optics.tauc(*self.xy(wb, xc, yc), n)
        bv = self.results_book("Tauc", [("Photon energy", "X", hv.tolist()),
                                        (f"(A·hν)^{'2' if n == 2 else '1/2'}", "Y", t.tolist())])
        bv.wb.columns[0].units = "eV"
        bv.selectColumn(1)
        self.plot("line")
        self.say("Tauc plot made. Zoom into the straight part of the absorption edge, "
                 "then use Tools → Band Gap from Visible Range.")

    def tauc_gap(self):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("Make a Tauc plot first.")
        x, y, _, _ = plotting.plot_data(g.data_plots()[0], self.books)
        lo, hi = g.xview()
        gap, a, b = optics.tauc_gap(x, y, lo, hi)
        self.snapshot(g)
        xs = np.linspace(gap, hi, 50)
        self.add_curve(g, xs, a + b * xs, f"Edge fit: Eg = {gap:.3f} eV", "fit")
        g.spec.setdefault("reflines", []).append({"axis": "y", "value": 0.0})
        for key in ("x", "y"):
            g.spec[key] = dict(g.spec.get(key, {}), min=None, max=None)
        g.render()
        self.say(f"Band gap from the Tauc edge fitted between {lo:.4g} and {hi:.4g} eV: Eg = {gap:.4f} eV")

    # ---------------------------------------------------------- researcher-friendly tools
    def show_start(self):
        from .start_page import StartPage
        for v in self.views:
            if isinstance(v, StartPage):
                self.activate(v.name)
                return v
        page = StartPage(self)
        self.views.append(page)
        sub = Sub(self, page)
        self.mdi.addSubWindow(sub)
        sub.show()
        self.mdi.setActiveSubWindow(sub)
        return page

    def open_sample(self, name):
        v = self.import_file(os.path.join(SAMPLES, name + ".csv"))
        if v is None:
            return None
        v.wb.name = v.wb.name  # keep the imported name
        cols = [c for c in v.wb.columns if c.role == "Y"]
        v.selectColumn(1 if len(v.wb.columns) > 1 else 0)
        kind = "box" if name.startswith("Statistics") else "scatter" if len(cols) == 1 and v.wb.nrows() < 60 else "line"
        if name.startswith("Statistics"):
            v.selectAll()
        return self.plot(kind)

    def _xy_for_recipe(self):
        targets, _ = self.targets()
        wb, xc, yc = targets[0]
        if xc is None:
            raise UserError("This analysis needs an X column to the left of the Y column.")
        return wb, xc, yc, *self.xy(wb, xc, yc)

    def _say_recipe(self, title, res, notes=""):
        def show(v):
            if isinstance(v, float):
                return "too high to resolve from this data" if v == math.inf else f"{v:.5g}"
            return str(v)
        lines = [title] + [f"  {k} = {show(v)}" for k, v in res.items() if k != "fit"]
        self.say("\n".join(lines) + (f"\n  {notes}" if notes else ""))
        self.results_book("Result", [("Quantity", "Label", [k for k in res if k != "fit"]),
                                     ("Value", "Y", [float(v) if isinstance(v, (int, float)) else math.nan
                                                     for k, v in res.items() if k != "fit"])])
        return res

    def recipe_jv(self):
        wb, xc, yc, v, j = self._xy_for_recipe()
        r = ask(self, "Solar Cell J-V", [("pin", "Light intensity (mW/cm²); 100 = one sun", "100"),
                                         ("area", "Cell area (cm²), optional", "")])
        if r is None:
            return
        res = recipes.solar_cell_jv(v, j, num_or_none(r["pin"]) or 100.0, num_or_none(r["area"]))
        return self._say_recipe(f"Solar cell parameters ({wb.name} {yc.label()} vs {xc.label()})", res,
                                "Current density must be in mA/cm² and voltage in V. Rs and Rsh are slope estimates.")

    def _fit_recipe(self, title, fn, *, note=""):
        wb, xc, yc, x, y = self._xy_for_recipe()
        res = fn(x, y)
        if "fit" in res:
            g = self.active(GraphView)
            if g is not None and g.data_plots():
                f = res["fit"]
                xs = np.linspace(f["xmin"], f["xmax"], 400)
                self.snapshot(g)
                self.add_curve(g, xs, f["func"](xs), f"{title} fit")
                g.render()
        return self._say_recipe(f"{title} ({wb.name} {yc.label()})", res, note)

    def recipe_dose(self):
        return self._fit_recipe("Dose-response", recipes.dose_response,
                                note="X = concentration (not log). Four-parameter logistic fit on log10(concentration).")

    def recipe_mm(self):
        return self._fit_recipe("Michaelis-Menten", recipes.michaelis_menten)

    def recipe_arrhenius(self):
        return self._fit_recipe("Arrhenius", recipes.arrhenius, note="X must be temperature in kelvin.")

    def recipe_kinetics(self):
        return self._fit_recipe("First-order kinetics", recipes.first_order_kinetics)

    def recipe_doubling(self):
        return self._fit_recipe("Growth", recipes.doubling_time,
                                note="Uses the steepest stretch of log(OD) as the exponential phase.")

    def recipe_urbach(self):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("Plot absorbance against photon energy (eV) first, then zoom to the tail.")
        x, y, _, yc = plotting.plot_data(g.data_plots()[0], self.books)
        lo, hi = g.xview()
        return self._say_recipe(f"Urbach energy from {lo:.4g} to {hi:.4g} eV", recipes.urbach_energy(x, y, lo, hi),
                                "X must be photon energy in eV; zoom to the straight part of ln(absorbance) first.")

    def recipe_trpl(self):
        g = self.need(GraphView)
        if not g.data_plots():
            raise UserError("Plot the TRPL decay first.")
        r = self.do_fit(g, 0, "ExpDecay2")
        if r:
            y0, a1, t1, a2, t2 = r["values"]
            avg = (a1 * t1 ** 2 + a2 * t2 ** 2) / (a1 * t1 + a2 * t2) if (a1 * t1 + a2 * t2) else math.nan
            self.say(f"TRPL: tau1 = {t1:.4g}, tau2 = {t2:.4g}, amplitude-weighted average lifetime "
                     f"= {avg:.4g} (same time unit as X)")
        return r

    def digitizer_dialog(self, path=None):
        from .digitizer import Digitizer
        path = path or QFileDialog.getOpenFileName(self, "Picture of a graph", "",
                                                   "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")[0]
        if not path:
            return None
        d = Digitizer(self, path)
        d.show()
        return d

    def stats_advisor(self):
        from .advisor import AdvisorDialog
        d = AdvisorDialog(self)
        d.exec()
        return d

    def about(self):
        QMessageBox.about(self, "About Graphitum",
                          f"<h3>Graphitum {__version__}</h3><p>Free, open-source data plotting, curve fitting "
                          "and analysis for scientists.</p><p>MIT licence. Independent project, not affiliated "
                          "with any commercial software vendor.</p>")


ICON = os.path.join(os.path.dirname(__file__), "icon.png")


def _excepthook(kind, value, tb):
    # Last line of defence: show the error instead of letting Qt abort the app.
    traceback.print_exception(kind, value, tb)
    if QApplication.instance():
        QMessageBox.critical(None, "Graphitum", f"{kind.__name__}: {value}")


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Graphitum")
    app.setOrganizationName("Graphitum")
    app.setWindowIcon(QIcon(ICON))
    sys.excepthook = _excepthook
    w = MainWindow()
    w.show()
    for a in sys.argv[1:]:
        if a.endswith((".graphitum", ".plotwise")):
            w.open_project(a)
        elif os.path.exists(a):
            w.import_file(a)
    sys.exit(app.exec())
