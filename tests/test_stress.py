"""Stress and bad-input tests: none of these may crash the app."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.figure import Figure
from PySide6.QtWidgets import QApplication, QMessageBox

from plotwise import app as pw
from plotwise import core

ROUNDS = int(os.environ.get("PLOTWISE_STRESS_ROUNDS", "30"))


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
    proj = str(tmp_path / "big.plotwise")
    assert win.save_as(proj)
    books, _ = core.load_project(proj)
    assert books[1].nrows() == n


def test_garbage_inputs_never_crash(win):
    v = win.views[0]
    v.paste("a\tb\n1\tx\n\t\nnan\tinf\n-1e308\t1e308\n3\t")
    v.selectColumn(1)
    g = win.plot("scatter")
    for name in core.FIT_NAMES:  # may fail with a message, must not raise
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
    g = core.new_graph("G", [{"book": "E", "y": "B", "x": "A"}])
    core.render_graph(Figure(), g, {"E": wb})
    with pytest.raises(Exception):
        core.fit("Linear", wb.columns[0].numeric(), wb.columns[1].numeric())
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
    proj = str(tmp_path / "loop.plotwise")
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
    books, graphs = core.load_project(proj)
    assert len(books) >= ROUNDS // 10


def test_corrupt_project_is_refused(win, tmp_path):
    bad = tmp_path / "bad.plotwise"
    bad.write_text("{not json")
    win.dirty = False
    win.open_project(str(bad))
    assert win.seen and win.seen[-1][0] == "critical"
    assert win.views  # the open project survives a failed load


def test_save_is_atomic(tmp_path, monkeypatch):
    wb = core.Workbook("B", 2)
    path = str(tmp_path / "p.plotwise")
    core.save_project(path, [wb], [])
    before = open(path).read()
    wb.columns[0].values = [math.inf, -math.inf, math.nan]
    core.save_project(path, [wb], [])  # inf must not make a project unsavable
    assert core.load_project(path)[0][0].columns[0].numeric()[:2].tolist() == [math.inf, -math.inf]
    before = open(path).read()
    monkeypatch.setattr(core.json, "dump", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        core.save_project(path, [wb], [])
    assert open(path).read() == before and not os.path.exists(path + ".tmp")
