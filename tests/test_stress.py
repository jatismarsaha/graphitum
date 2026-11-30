"""Stress and bad-input tests: none of these may crash the app."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.figure import Figure
from PySide6.QtWidgets import QApplication, QMessageBox

from graphitum.ui import main_window as pw
from graphitum.ui.graph_window import GraphView
from graphitum import core, plotting
from graphitum.analysis import fitting

ROUNDS = int(os.environ.get("GRAPHITUM_STRESS_ROUNDS", "30"))


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, monkeypatch):
    # Dialogs would block a headless run: record them instead and answer "Yes".
    seen = []
    for kind in ("critical", "information", "warning"):
        monkeypatch.setattr(QMessageBox, kind, lambda *a, k=kind: seen.append((k, a[-1])))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w = pw.MainWindow()
    w.seen = seen
    yield w
    w.dirty = False
    w.close()


def test_large_dataset(win, tmp_path):
    n = 200_000
    p = tmp_path / "big.csv"
    x = np.linspace(0, 100, n)
    np.savetxt(p, np.c_[x, np.sin(x), np.cos(x)], delimiter=",", header="t,s,c", comments="")
    v = win.import_file(str(p))
    assert v.wb.nrows() == n
    v.selectAll()
    g = win.plot("line")
    assert len(g.spec["plots"]) == 2
    r = win.do_fit(g, 0, "Polynomial", 3)
    assert r is not None
    proj = str(tmp_path / "big.graphitum")
    assert win.save_as(proj)
    books = core.load_project(proj)["books"]
    assert books[1].nrows() == n


def test_garbage_inputs_never_crash(win):
    v = win.views[0]
    v.paste("a\tb\n1\tx\n\t\nnan\tinf\n-1e308\t1e308\n3\t")
    v.selectColumn(1)
    g = win.plot("scatter")
    for name in fitting.FIT_NAMES:  # may fail with a message, must not raise
        win.do_fit(g, 0, name)
    win.do_fit(g, 0, "Polynomial", 9)
    g.spec["x"] = {"log": True, "min": -5.0, "max": None}
    g.spec["y"] = {"log": True}
    g.render()
    for expr in ("1/0", "A +", "__import__('os')", "open('x')", "B[", "col(Z)", "''", "A*" * 50 + "1"):
        try:
            core.set_column_values(v.wb, v.wb.columns[1], expr)
        except Exception:
            pass  # the GUI shows the error; what matters is no crash and no code escape
    assert any(k == "critical" for k, _ in win.seen)


def test_empty_and_all_nan(win):
    wb = core.Workbook("E", 2)
    wb.columns[1].values = [None, None, "text"]
    g = plotting.new_graph("G", [{"book": "E", "y": "B", "x": "A"}])
    plotting.render_graph(Figure(), g, {"E": wb})
    with pytest.raises(Exception):
        fitting.fit("Linear", wb.columns[0].numeric(), wb.columns[1].numeric())
    assert core.column_stats(np.array([np.nan])) == {"N": 0}
    assert core.column_stats(np.array([5.0]))["N"] == 1


def test_delete_column_and_book_under_live_graph(win):
    v = win.views[0]
    v.paste("1\t2\t3\n2\t4\t6\n3\t6\t9")
    v.selectAll()
    g = win.plot("line+symbol")
    win.activate(v.name)  # plotting switches to the graph; go back to the workbook like a user would
    v.selectColumn(1)
    win.delete_columns()
    g.render()
    win.quiet = True
    win.mdi.subWindowList()[0].close()  # the workbook goes; the graph stays and draws empty
    win.quiet = False
    assert "Book1" not in win.books
    g.render()


def test_repeated_workflow_stability(win, tmp_path):
    """Many plot / fit / save / reopen cycles: no crash, no runaway growth."""
    rng = np.random.default_rng(1)
    proj = str(tmp_path / "loop.graphitum")
    for k in range(ROUNDS):
        v = win.new_book()
        x = np.linspace(-5, 5, 300)
        y = 2 + 7 * np.exp(-2 * ((x - rng.uniform(-1, 1)) / 1.5) ** 2) + rng.normal(0, 0.1, x.size)
        v.paste("\n".join(f"{a}\t{b}\t0.1" for a, b in zip(x, y)))
        v.wb.columns[2].role = "yErr"
        v.selectColumn(1)
        g = win.plot(["line", "scatter", "line+symbol", "column"][k % 4], double_y=k % 5 == 0)
        assert win.do_fit(g, 0, ["Gauss", "Lorentz", "Polynomial", "Linear"][k % 4]) is not None
        g.fig.savefig(tmp_path / f"g{k % 3}.png", dpi=60)
        if k % 10 == 9:
            assert win.save_as(proj)
            win.dirty = False
            win.open_project(proj)
            assert not [m for kind, m in win.seen if kind == "critical"], win.seen
    assert win.save_as(proj)
    books = core.load_project(proj)["books"]
    assert len(books) >= ROUNDS // 10


def test_corrupt_project_is_refused(win, tmp_path):
    bad = tmp_path / "bad.graphitum"
    bad.write_text("{not json")
    win.dirty = False
    win.open_project(str(bad))
    assert win.seen and win.seen[-1][0] == "critical"
    assert win.views  # the open project survives a failed load


def test_save_is_atomic(tmp_path, monkeypatch):
    from graphitum.core import project
    wb = core.Workbook("B", 2)
    path = str(tmp_path / "p.graphitum")
    wb.columns[0].values = [math.inf, -math.inf, math.nan]
    core.save_project(path, [wb], [])  # inf must not make a project unsavable
    assert core.load_project(path)["books"][0].columns[0].numeric()[:2].tolist() == [math.inf, -math.inf]
    before = open(path, "rb").read()
    monkeypatch.setattr(project.np, "savez_compressed", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        core.save_project(path, [wb], [])
    assert open(path, "rb").read() == before and not os.path.exists(path + ".tmp")


def test_every_new_window_and_command(win, tmp_path, monkeypatch):
    """Sheets, F(x), matrices, notes, layouts, inset, reader, undo/redo, exports, imports."""
    from graphitum.ui import main_window as mw
    v = win.views[0]
    x = np.linspace(0, 10, 200)
    v.paste("\n".join(f"{a}\t{np.sin(a) + 2}" for a in x))
    v.wb.columns[1].formula = ""
    c = v.wb.add_column("Y")
    c.formula = "B * 2"
    v.model_.recalc()
    v.model_.refresh()
    assert c.values[0] == pytest.approx(4.0)
    v.paste("")  # nothing pasted, nothing broken
    win.add_sheet()
    assert len(v.wb.sheets) == 2
    v._switch(0)
    v.selectColumn(1)
    g = win.plot("line+symbol")
    assert g.spec["plots"][0]["sheet"] == "Sheet1"
    win.activate(v.name)
    v.selectColumn(1)
    monkeypatch.setattr(mw.QInputDialog, "getItem", lambda *a, **k: (g.name, True))
    win.add_inset()
    assert g.spec["insets"]
    g.tools["reader"].setChecked(True)
    g.canvas.draw()
    ax = g.fig.axes[0]
    px, py = ax.transData.transform((x[50], np.sin(x[50]) + 2))
    got = g.read_point(px, py, ax)
    assert got and abs(got[0] - x[50]) < 1e-9
    n_plots = len(g.spec["plots"])
    win.do_fit(g, 0, "Sine", band=True, prediction=True, residuals=True)
    assert g.spec["layout"] == "residuals" and len(g.spec["plots"]) == n_plots + 4
    win.activate(g.name)
    win.undo()
    assert len(g.spec["plots"]) == n_plots
    win.redo()
    assert len(g.spec["plots"]) == n_plots + 4
    monkeypatch.setattr(mw, "ask", lambda *a, **k: {"rows": 30, "cols": 40, "xmin": "0", "xmax": "2",
                                                    "ymin": "0", "ymax": "1", "formula": "sin(3*x)*y"})
    mv = win.new_matrix_dialog()
    assert mv.m.z.shape == (30, 40)
    for kind in plotting.MATRIX_KINDS:
        win.activate(mv.name)
        win.plot_matrix(kind)
    win.new_note().setPlainText("sample 3, annealed 100 C")
    lay = win.new_layout()
    assert len(lay.page["cells"]) >= 4
    for ext in ("png", "tif", "svg", "pdf", "eps"):
        win.export_view(g, str(tmp_path / f"g.{ext}"), 600 if ext in ("png", "tif") else 300)
        win.export_view(lay, str(tmp_path / f"page.{ext}"), 150)
        assert (tmp_path / f"page.{ext}").stat().st_size > 1000
    win.activate(v.name)
    core.export_sheet(v.wb.sheet, str(tmp_path / "s.xlsx"))
    assert win.import_file(str(tmp_path / "s.xlsx"), delimiter="auto").wb.nrows() == 200
    proj = str(tmp_path / "all.graphitum")
    assert win.save_as(proj)
    win.dirty = False
    win.open_project(proj)
    kinds = sorted({w.kind for w in win.views})
    assert kinds == ["Graph", "Layout", "Matrix", "Notes", "Workbook"], kinds
    assert not [m for k, m in win.seen if k == "critical"], win.seen


def test_milestone6_statistics_and_plots(win, monkeypatch):
    """Every Milestone 6 menu command runs on real data without an error dialog."""
    from graphitum.ui import main_window as mw
    rng = np.random.default_rng(4)
    v = win.views[0]
    v.paste("\n".join("\t".join(f"{x:.5g}" for x in row) for row in rng.normal([5, 6, 7, 5.5], 1, (30, 4))))
    for c in v.wb.columns:
        c.role = "Y"
    v.model_.refresh()
    answers = {"Pairwise Comparisons": {"method": "holm"}, "K-Means Clustering": {"k": 2},
               "Hierarchical Clustering": {"k": 2, "method": "ward"},
               "Proportion Test": {"k": 7, "n": 10, "p0": "0.5"}}
    monkeypatch.setattr(mw, "ask", lambda parent, title, fields: answers.get(title))
    commands = [win.stats_pairwise, win.stats_games_howell, win.stats_chi2, win.stats_proportion,
                win.stats_pca, win.stats_kmeans, win.stats_hclust, win.plot_qq, win.plot_ecdf,
                win.plot_scatter_matrix, win.plot_corr_heatmap, win.plot_bland_altman,
                lambda: win.stats_test2("Mann-Whitney U", mw.multivariate.mann_whitney),
                lambda: win.stats_test2("Wilcoxon", mw.multivariate.wilcoxon_signed),
                lambda: win.stats_testk("Kruskal-Wallis", mw.multivariate.kruskal),
                lambda: win.stats_testk("Friedman", mw.multivariate.friedman, 3),
                lambda: win.stats_testk("Levene", mw.multivariate.levene),
                lambda: win.stats_testk("RM ANOVA", mw.multivariate.anova_rm),
                lambda: win.stats_outlier("Grubbs", mw.multivariate.grubbs)]
    for cmd in commands:
        win.activate(v.name)
        v.selectAll()
        cmd()
    for kind in ("grouped column", "stacked column", "stacked area", "ridgeline"):
        win.activate(v.name)
        v.selectAll()
        g = win.plot(kind)
        g.canvas.draw()
        assert not any("Not drawn" in t.get_text() for t in g.fig.texts), kind
    for view in win.views:
        if hasattr(view, "canvas"):
            view.canvas.draw()
            assert not any("Not drawn" in t.get_text() for t in view.fig.texts), view.name
    assert not [m for k, m in win.seen if k == "critical"], win.seen
    log = win.log.toPlainText()
    for word in ("Games-Howell", "PCA", "K-means", "Kruskal-Wallis", "Grubbs", "Proportion"):
        assert word in log, word


def test_drag_legend_and_text_are_saved(win):
    from types import SimpleNamespace
    v = win.views[0]
    v.paste("1\t2\n2\t4\n3\t9")
    v.selectColumn(1)
    g = win.plot("line")
    g.spec["texts"] = [{"text": "Sample A", "x": 0.1, "y": 0.9}]
    g.render()
    g.canvas.draw()
    ax = g.fig.axes[0]
    art = next(t for t in ax.texts if hasattr(t, "_pw_text"))
    g._picked(SimpleNamespace(artist=art))
    px, py = ax.transAxes.transform((0.6, 0.3))
    g._dropped(SimpleNamespace(inaxes=ax, x=px, y=py))
    assert g.spec["texts"][0]["x"] == pytest.approx(0.6, abs=1e-3)
    leg = g.fig.axes[0].get_legend()
    leg._pw_moved = True
    g._dropped(SimpleNamespace(inaxes=None, x=None, y=None))
    assert g.spec.get("legend_xy") is not None
    win.undo()
    assert g.spec.get("legend_xy") is None


def test_click_curve_extract_and_merge(win, monkeypatch):
    from types import SimpleNamespace
    from graphitum.ui import main_window as mw
    v = win.views[0]
    v.paste("1\t2\t5\n2\t4\t6\n3\t9\t7")
    v.selectAll()
    g = win.plot("line+symbol")
    g.render()
    g.canvas.draw()
    ln = next(l for l in g.fig.axes[0].get_lines() if hasattr(l, "_pw_plot"))
    win.props.show_for(g)
    g._picked(SimpleNamespace(artist=ln))
    assert len(win.props.plot_boxes) == 2
    parts = win.extract_plots()
    assert len(parts) == 2 and all(len(p.spec["plots"]) == 1 for p in parts)
    names = [x.name for x in win.views if x.kind == "Graph"]
    monkeypatch.setattr(mw, "ask", lambda *a, **k: {**{n: True for n in names}, "cols": 3})
    page = win.merge_graphs()
    assert page.page["cells"] == names and page.page["cols"] == 3
