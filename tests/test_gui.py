"""Smoke test of the real window, run headless."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from graphitum.ui import main_window as pw
from graphitum.ui.graph_window import GraphView


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_workflow(qapp, tmp_path):
    w = pw.MainWindow()
    v = w.views[0]
    x = np.linspace(0, 10, 50)
    v.paste("\n".join(f"{a}\t{3 * np.exp(-(a - 5) ** 2)}" for a in x))
    assert v.wb.nrows() == 50
    v.selectColumn(1)
    g = w.plot("scatter")
    assert g and g.spec["plots"][0]["x"] == "A"
    r = w.do_fit(g, 0, "Gauss")
    assert abs(r["values"][1] - 5) < 1e-6
    w.quiet = True  # no confirmation dialogs below
    png = tmp_path / "g.png"
    g.fig.savefig(png)
    assert png.stat().st_size > 1000
    proj = str(tmp_path / "p.graphitum")
    assert w.save_as(proj)
    w.dirty = False
    w.open_project(proj)
    assert len(w.books) == 2 and any(isinstance(x, GraphView) for x in w.views)
    w.dirty = False
    w.close()


def test_paste_on_header_rows_never_eats_data(qapp):
    """Qt puts the cursor on the Long Name row when a window gets focus; a pasted block must
    still land in data rows, with leading text lines used as Long Name / Units."""
    w = pw.MainWindow()
    v = w.views[0]
    v.table.setCurrentIndex(v.model_.index(0, 0))
    v.paste("1\t10\n2\t20\n3\t30")
    assert v.wb.columns[0].values == [1.0, 2.0, 3.0] and v.wb.columns[0].formula == ""
    w2 = pw.MainWindow()
    v2 = w2.views[0]
    v2.table.setCurrentIndex(v2.model_.index(0, 0))
    v2.paste("Voltage\tCurrent\nV\tmA\n0.1\t5\n0.2\t6")
    a, b = v2.wb.columns[:2]
    assert (a.long_name, a.units, b.long_name, b.units) == ("Voltage", "V", "Current", "mA")
    assert a.values == [0.1, 0.2] and b.values == [5.0, 6.0]
    v2.table.setCurrentIndex(v2.model_.index(3, 1))  # a single cell on F(x) is a deliberate formula
    v2.paste("A*2")
    assert b.formula == "A*2"
    for x in (w, w2):
        x.dirty = False
        x.close()


def test_box_plot_uses_every_selected_column(qapp):
    w = pw.MainWindow()
    v = w.views[0]
    v.paste("1\t2\t3\n2\t3\t4\n3\t4\t5")
    v.selectAll()
    g = w.plot("box")
    assert [p["y"] for p in g.spec["plots"]] == ["A", "B", "C"]
    assert pw.pfmt(0.0) == "< 1e-15" and pw.pfmt(0.03) == "= 0.03"
    w.dirty = False
    w.close()


def test_right_click_menus_and_familiar_menu_order(qapp, monkeypatch):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QMenu
    shown = []
    from graphitum.ui import dialogs
    monkeypatch.setattr(dialogs, "popup", lambda menu, pos: shown.append([x.text() for x in menu.actions()]))
    w = pw.MainWindow()
    assert [a.text() for a in w.menuBar().actions()][:6] == ["&File", "&Edit", "&View", "&Plot", "&Column",
                                                             "&Worksheet"]
    v = w.views[0]
    v.paste("1\t2\n2\t3\n3\t5")
    hdr = v.table.horizontalHeader()
    w._column_menu(v, hdr, QPoint(hdr.sectionViewportPosition(1) + 5, 5), header=True)
    assert v.selected_columns() == [1] and "Set Column Values..." in shown[-1]
    g = w.plot("scatter")
    w._graph_menu(g, QPoint(10, 10))
    assert "Rescale" in shown[-1] and "Properties..." in shown[-1]
    w.activate(v.name)
    v.selectColumn(1)
    w.clear_column()
    assert v.wb.columns[1].values == []
    w.undo()
    assert v.wb.columns[1].values == [2.0, 3.0, 5.0]
    w.dirty = False
    w.close()


def test_header_sparkline(qtbot=None):
    import numpy as np
    from graphitum.ui import worksheet
    assert worksheet.sparkline(np.sin(np.linspace(0, 6, 1_000_000))).width() == 44
    assert worksheet.sparkline([np.nan, 1.0]) is None


def test_live_fit_follows_data(qapp, tmp_path):
    """A fit runs again when its source data is edited: curve and results sheet both follow."""
    w = pw.MainWindow()
    w.quiet = True
    v = w.views[0]
    x = np.linspace(0, 10, 40)
    v.paste("\n".join(f"{a}\t{2 * a + 1}" for a in x))
    v.selectColumn(1)
    g = w.plot("scatter")
    r = w.do_fit(g, 0, "Polynomial", order=1, band=True)
    assert abs(r["values"][1] - 2) < 1e-9
    n_plots = len(g.spec["plots"])
    fit_book = g.spec["live"][0]["results"]
    for i in range(len(x)):  # y = 5x + 1 now, typed in cell by cell
        v.model_.setData(v.model_.index(pw.NM + i, 1), str(5 * x[i] + 1))
    curve = next(p for p in g.spec["plots"] if p.get("kind") == "fit")
    assert abs(curve["ydata"][-1] - 51) < 1e-6
    assert len(g.spec["plots"]) == n_plots  # old curves replaced, not piled up
    assert abs(w.books[fit_book].columns[1].numeric()[1] - 5) < 1e-9
    proj = str(tmp_path / "live.graphitum")
    assert w.save_as(proj)  # the recipe is plain JSON
    w.open_project(proj)
    g2 = next(x for x in w.views if isinstance(x, GraphView))
    assert g2.spec["live"][0]["args"]["name"] == "Polynomial"
    w.dirty = False
    w.close()


def test_batch_plot(qapp, tmp_path, monkeypatch):
    """The active graph is the template: same columns, same fit, one graph per file, images saved."""
    from PySide6.QtWidgets import QMessageBox
    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, kind, lambda *a, k=kind: pytest.fail(f"{k} dialog during batch: {a[-1]}"))
    w = pw.MainWindow()
    w.quiet = True
    x = np.linspace(0, 10, 30)
    files = []
    for k, slope in enumerate((2.0, 3.0)):
        f = tmp_path / f"run{k}.csv"
        f.write_text("x,y\n" + "\n".join(f"{a},{slope * a + 1}" for a in x))
        files.append(str(f))
    v = w.import_file(files[0])
    v.selectColumn(1)
    g = w.plot("line+symbol")
    w.do_fit(g, 0, "Polynomial", order=1)
    made = w.batch_plot(g, files + [str(tmp_path / "missing.csv")], str(tmp_path))
    assert len(made) == 2
    slopes = [w.books[m.spec["live"][0]["results"]].columns[1].numeric()[1] for m in made]
    assert np.allclose(slopes, [2.0, 3.0])
    assert all(m.spec["plots"][0]["kind"] == g.spec["plots"][0]["kind"] for m in made)
    assert (tmp_path / "run1.png").stat().st_size > 1000 and (tmp_path / "run1.pdf").exists()
    w.dirty = False
    w.close()
