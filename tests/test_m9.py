"""Milestone 9: masking, row statistics, stack/unstack, scientific imports, batch processing."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.figure import Figure
from PySide6.QtWidgets import QApplication, QMessageBox

from graphitum import core, plotting
from graphitum.analysis import fitting
from graphitum.ui import main_window as mw
from graphitum.ui.worksheet import NM


@pytest.fixture
def win(monkeypatch):
    QApplication.instance() or QApplication([])
    seen = []
    for kind in ("critical", "information", "warning"):
        monkeypatch.setattr(QMessageBox, kind, lambda *a, k=kind: seen.append((k, a[-1])))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w = mw.MainWindow()
    w.seen = seen
    yield w
    w.dirty = False
    w.close()


def test_mask_excludes_from_fit_keeps_value_and_round_trips(tmp_path):
    x = np.linspace(0, 10, 50)
    y = 1 + 2 * x
    y[[10, 30]] = 500.0  # two bad points
    wb = core.Workbook("B", 0)
    wb.add_column("X").values = x
    c = wb.add_column("Y")
    c.values = y
    assert fitting.fit("Linear", x, c.numeric())["R2"] < 0.5  # the bad points ruin the fit
    c.mask = {10, 30}
    assert c.data[10] == 500 and np.isnan(c.numeric()[10])  # value kept, analysis skips it
    r = fitting.fit("Linear", x, c.numeric())
    assert np.allclose(r["values"], [1, 2]) and r["N"] == 48
    fig = Figure()
    plotting.render_graph(fig, plotting.new_graph("G", [{"book": "B", "x": "A", "y": "B", "kind": "scatter"}]), {"B": wb})
    crosses = [ln for ln in fig.axes[0].get_lines() if ln.get_label() == "_masked"]
    assert crosses and list(crosses[0].get_ydata()) == [500.0, 500.0]
    path = str(tmp_path / "m.graphitum")
    core.save_project(path, [wb], [])
    assert core.load_project(path)["books"][0].columns[1].mask == {10, 30}
    state = core.book_state(wb)
    c.mask.add(5)
    core.restore_book(wb, state)
    assert wb.columns[1].mask == {10, 30}  # undo restores the mask too


def test_mask_cells_from_the_window(win):
    v = win.views[0]
    v.paste("1\t2\n2\t4\n3\t99\n4\t8")
    win.activate(v.name)
    v.table.setCurrentIndex(v.model_.index(NM + 2, 1))
    v.table.selectionModel().select(v.model_.index(NM + 2, 1), v.table.selectionModel().SelectionFlag.ClearAndSelect)
    win.mask_cells(True)
    assert v.wb.columns[1].mask == {2}
    win.undo()
    assert v.wb.columns[1].mask == set()
    win.redo()
    win.unmask_all()
    assert v.wb.columns[1].mask == set()


def test_row_stats_stack_unstack():
    from graphitum.core import reshape
    r = reshape.row_stats([[1, 2, 3], [3, 4, np.nan], [5, 6, 9]])
    assert r["Mean"].tolist() == [3, 4, 6] and r["N"].tolist() == [3, 3, 2]
    assert r["SD"][0] == pytest.approx(2.0) and r["SE"][2] == pytest.approx(np.std([3, 9], ddof=1) / np.sqrt(2))
    vals, groups = reshape.stack([[1, 2], [3, np.nan, 5]], ["A", "B"])
    assert vals.tolist() == [1, 2, 3, 5] and groups == ["A", "A", "B", "B"]
    back = reshape.unstack(vals, groups)
    assert list(back) == ["A", "B"] and back["B"].tolist() == [3, 5]


def test_scientific_formats_round_trip(tmp_path):
    from scipy import io as sio
    from graphitum.core import io_formats
    x = np.linspace(0, 1, 50)
    sio.savemat(tmp_path / "d.mat", {"wavelength": x, "spectrum": np.sin(x), "img": np.ones((3, 4)),
                                     "label": "text is skipped"})
    wb = core.import_file(str(tmp_path / "d.mat"))
    names = {c.long_name: c for s in wb.sheets for c in s.columns}
    assert np.allclose(names["spectrum"].data, np.sin(x)) and "img[1]" in names
    from scipy.io import netcdf_file
    with netcdf_file(tmp_path / "d.nc", "w") as f:
        f.createDimension("t", 20)
        v = f.createVariable("temp", "d", ("t",))
        v[:] = np.arange(20.0)
    assert core.import_file(str(tmp_path / "d.nc")).columns[0].data.tolist() == list(range(20))
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "d.h5", "w") as f:
        f["run1/time"] = np.arange(10.0)
        f["run1/signal"] = np.arange(10.0) ** 2
    wb = core.import_file(str(tmp_path / "d.h5"))
    assert sorted(c.long_name for c in wb.columns) == ["run1.signal", "run1.time"]
    jdx = tmp_path / "s.jdx"
    jdx.write_text("##TITLE=test\n##JCAMP-DX=4.24\n##XUNITS=1/CM\n##YUNITS=ABSORBANCE\n##XFACTOR=1\n##YFACTOR=0.5\n"
                   "##FIRSTX=400\n##LASTX=409\n##NPOINTS=10\n##XYDATA=(X++(Y..Y))\n400 0 2 4 6 8\n405 10 12 14 16 18\n##END=\n")
    d = io_formats.read_jcamp(str(jdx))
    assert d["1/Cm"].tolist() == list(range(400, 410)) and d["Absorbance"].tolist() == list(range(10))
    peaks = tmp_path / "p.jdx"
    peaks.write_text("##TITLE=p\n##PEAK TABLE=(XY..XY)\n100, 5; 200, 7\n300, 9\n##END=\n")
    assert list(io_formats.read_jcamp(str(peaks)).values())[1].tolist() == [5, 7, 9]
    bad = tmp_path / "c.jdx"
    bad.write_text("##XYDATA=(X++(Y..Y))\n400@A1B2\n##END=\n")
    with pytest.raises(ValueError, match="compressed"):
        io_formats.read_jcamp(str(bad))


def test_batch_processing(tmp_path, win):
    rng = np.random.default_rng(3)
    x = np.linspace(0, 10, 200)
    for k, xc in enumerate((3.0, 5.0, 7.0)):
        y = 1 + 5 * np.exp(-((x - xc) / 0.8) ** 2) + rng.normal(0, 0.02, x.size)
        np.savetxt(tmp_path / f"s{k}.csv", np.c_[x, y], delimiter=",", header="x,y", comments="")
    (tmp_path / "broken.csv").write_text("only one column\n1\n2\n")
    paths = sorted(str(p) for p in tmp_path.glob("*.csv"))
    bv = win.run_batch(paths, "Curve fit", "GaussAmp")
    names = [c.long_name for c in bv.wb.columns]
    assert names[0] == "File" and names[-1] == "Note" and "xc" in names
    xc = bv.wb.col("xc") if False else next(c for c in bv.wb.columns if c.long_name == "xc")
    notes = next(c for c in bv.wb.columns if c.long_name == "Note").values
    assert notes[0].startswith("failed")  # broken.csv sorts first and is reported, not fatal
    assert np.allclose(xc.data[1:], [3, 5, 7], atol=0.01)
    assert "1 failed" in win.log.toPlainText()


def test_digitizer_calibration_linear_log_and_rotated():
    from graphitum.analysis.digitize import Axis, to_data
    # image pixel y grows downward: x axis along the bottom, y axis up the left side
    xa = Axis((100, 500), 0, (600, 500), 10)
    ya = Axis((100, 500), 0, (100, 100), 50)
    xs, ys = to_data([(350, 300), (600, 100)], xa, ya)
    assert np.allclose(xs, [5, 10]) and np.allclose(ys, [25, 50])
    ylog = Axis((100, 500), 1, (100, 100), 1e4, log=True)
    _, yl = to_data([(100, 300)], xa, ylog)
    assert np.allclose(yl, [100])  # halfway on a 4-decade axis = 10^2
    th = np.deg2rad(7)  # a scanned page rotated by 7 degrees
    rot = lambda p: (np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ (np.asarray(p, float) - 300)) + 300
    xr = Axis(rot((100, 500)), 0, rot((600, 500)), 10)
    yr = Axis(rot((100, 500)), 0, rot((100, 100)), 50)
    xs, ys = to_data([rot((350, 300)), rot((475, 180))], xr, yr)
    assert np.allclose(xs, [5, 7.5]) and np.allclose(ys, [25, 40])
    with pytest.raises(ValueError):
        Axis((1, 1), 0, (1, 1), 5)
    with pytest.raises(ValueError):
        to_data([(1, 1)], Axis((0, 0), 0, (10, 0), 1), Axis((0, 0), 0, (20, 0), 1))


def test_digitizer_window_end_to_end(win, tmp_path):
    """Draw a known graph to an image, digitise it by simulated clicks, compare the numbers."""
    from types import SimpleNamespace
    fig = Figure(figsize=(6, 4), dpi=100)
    ax = fig.add_axes([0.15, 0.15, 0.8, 0.8])
    xs = np.array([1.0, 2.0, 3.0, 4.0])
    ax.plot(xs, xs ** 2, "o")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 20)
    path = tmp_path / "g.png"
    fig.savefig(path, dpi=100)
    h = fig.get_figheight() * 100

    def px(x, y):  # data -> image pixel (image y grows downward)
        X, Y = ax.transData.transform((x, y))
        return X, h - Y
    d = win.digitizer_dialog(str(path))
    click = lambda X, Y, b=1: d.click(SimpleNamespace(inaxes=d.ax, xdata=X, ydata=Y, button=b))
    import graphitum.ui.digitizer as dg
    answers = iter([{"v1": "0", "v2": "5", "log": False}, {"v1": "0", "v2": "20", "log": False}])
    orig = dg.ask
    dg.ask = lambda *a, **k: next(answers)
    try:
        for p in (px(0, 0), px(5, 0), px(0, 0), px(0, 20)):
            click(*p)
        for x in xs:
            click(*px(x, x ** 2))
        click(0, 0, b=3)  # right-click removes the last point
        click(*px(4, 16))
    finally:
        dg.ask = orig
    bv = d.done_points()
    assert np.allclose(bv.wb.columns[0].data, xs, atol=1e-6) and np.allclose(bv.wb.columns[1].data, xs ** 2, atol=1e-6)


def test_app_icon_ships_and_loads():
    from PySide6.QtGui import QIcon
    QApplication.instance() or QApplication([])
    assert os.path.exists(mw.ICON)
    assert not QIcon(mw.ICON).isNull()


def test_report_html_and_pdf(win, tmp_path):
    from graphitum.ui import report
    win.open_sample(mw.sample_names()[0])
    page = tmp_path / "r.html"
    report.write(win.views, "Test <report>", str(page))
    text = page.read_text(encoding="utf-8")
    assert "Test &lt;report&gt;" in text and "data:image/png;base64," in text and "<table" in text
    pdf = tmp_path / "r.pdf"
    report.write(win.views, "Test", str(pdf))
    assert pdf.read_bytes()[:5] == b"%PDF-" and pdf.stat().st_size > 20_000  # a page with a picture
    assert not list(tmp_path.glob("*.tmp"))


def test_plugins_menu_runs_good_and_reports_broken(tmp_path, monkeypatch):
    from graphitum.ui import plugins
    (tmp_path / "hello.py").write_text('def make(app):\n    app.plugin_ran = True\nCOMMANDS = {"Say Hello": make}\n')
    (tmp_path / "broken.py").write_text("this is not python\n")
    (tmp_path / "nocmds.py").write_text("x = 1\n")
    monkeypatch.setattr(plugins, "FOLDER", str(tmp_path))
    QApplication.instance() or QApplication([])
    w = mw.MainWindow()
    acts = {}

    def walk(menu):
        for a in menu.actions():
            if a.menu():
                walk(a.menu())
            elif a.text():
                acts[a.text()] = a
    for a in w.menuBar().actions():
        walk(a.menu())
    acts["Say Hello"].trigger()
    assert w.plugin_ran
    bad = [t for t in acts if "failed to load" in t]
    assert len(bad) == 2 and not any(acts[t].isEnabled() for t in bad)
    w.dirty = False
    w.close()


def test_example_plugin_works(win):
    from graphitum.ui import plugins
    folder = os.path.join(os.path.dirname(__file__), "..", "examples", "plugins")
    cmds = {t: f for t, f, err in plugins.load(folder)}
    cmds["Example: Sine Table"](win)
    v = win.views[-1]
    assert v.wb.columns[1].long_name == "sin(x)"
    v.selectColumn(1)
    cmds["Example: log10 of Selected Column"](win)
    assert len(v.wb.columns) == 3 and v.wb.columns[2].long_name.startswith("log10(")
    win.undo()
    assert len(v.wb.columns) == 2
