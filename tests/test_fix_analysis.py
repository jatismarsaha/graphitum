"""Fixes from the field report: big-sheet selection speed, honest fit errors, multi-peak, batch."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from graphitum import core
from graphitum.ui import main_window as pw


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    for n in ("critical", "warning", "information"):
        setattr(QMessageBox, n, staticmethod(lambda *a, **k: QMessageBox.Ok))
    w = pw.MainWindow()
    w.quiet = True
    yield w
    w.dirty = False
    w.close()
    app.processEvents()


def _big_book(w, n=1_000_000):
    wb = core.Workbook(w.unique("Big"), 0)
    x = wb.add_column("X")
    x.data = np.arange(n, dtype=float)
    y = wb.add_column("Y")
    y.data = np.sin(x.data / 1000)
    return w.new_book(wb)


def test_select_column_and_plot_million_rows_is_fast(win):
    v = _big_book(win)
    t = time.perf_counter()
    v.selectColumn(1)
    assert v.selected_columns() == [1]
    g = win.plot("line")
    assert g is not None and time.perf_counter() - t < 2.0


def test_mask_and_delete_use_ranges_on_million_rows(win):
    v = _big_book(win)
    v.selectColumn(1)
    t = time.perf_counter()
    win.mask_cells(True)
    assert len(v.wb.columns[1].mask) == 1_000_000
    v.selectColumn(1)  # a model reset clears the selection
    win.mask_cells(False)
    assert not v.wb.columns[1].mask
    assert time.perf_counter() - t < 5.0


def test_delete_key_clears_selected_column_by_range(win, tmp_path):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    p = tmp_path / "d.csv"
    p.write_text("x,y\n" + "\n".join(f"{i},{i * 2}" for i in range(50)))
    v = win.import_file(str(p), dialog=False)
    v.wb.columns[1].text[3] = "note"
    v.selectColumn(1)
    v.eventFilter(v.table, QKeyEvent(QEvent.KeyPress, Qt.Key_Delete, Qt.NoModifier))
    c = v.wb.columns[1]
    assert np.all(np.isnan(c.data)) and not c.text and c.long_name == ""
    assert np.allclose(v.wb.columns[0].data, np.arange(50))


# ---------------------------------------------------------------- #8 fit results
from graphitum.analysis import batch, fitting, fitting_more  # noqa: E402


def test_fit_statistics_match_linregress():
    from scipy import stats
    rng = np.random.default_rng(1)
    x = np.linspace(0, 10, 40)
    y = 1.5 + 0.7 * x + rng.normal(0, 0.3, x.size)
    r = fitting.fit("Linear", x, y)
    lr = stats.linregress(x, y)
    assert np.isclose(r["values"][1], lr.slope) and np.isclose(r["errors"][1], lr.stderr, rtol=1e-6)
    assert np.isclose(r["tvalue"][1], lr.slope / lr.stderr, rtol=1e-6)
    assert np.isclose(r["prob"][1], lr.pvalue, rtol=1e-4)
    tc = stats.t.ppf(0.975, 38)
    assert np.isclose(r["ci_low"][1], lr.slope - tc * lr.stderr) and np.isclose(r["ci_high"][1], lr.slope + tc * lr.stderr)
    assert r["warnings"] == [] and r["notes"] == ["", ""]


def test_missing_standard_error_is_nan_and_warned():
    x = np.linspace(0, 5, 30)
    r = fitting.fit("Custom", x, 2 * x + 0.01 * np.sin(7 * x), expr="a*x + 0*b", params=["a", "b"], p0=[1, 1])
    assert all(np.isnan(r["errors"])) and all(np.isnan(r["tvalue"]))
    assert any("no standard error" in w for w in r["warnings"])
    assert "no standard error" in fitting.fit_report(r)


def test_fixed_parameter_keeps_zero_error_and_blank_interval():
    x = np.linspace(0, 10, 50)
    r = fitting.fit("Linear", x, 3 + 2 * x, fixed={"a": 3})
    assert r["errors"][0] == 0 and np.isnan(r["ci_low"][0]) and r["notes"][0] == "fixed"


def test_absurd_error_is_flagged_in_batch_note(tmp_path):
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 60)
    y = 5 - 0.5 * x + rng.normal(0, 0.01, x.size)  # nearly linear: an exponential is not determined
    np.savetxt(tmp_path / "a.csv", np.c_[x, y], delimiter=",", header="x,y", comments="")
    r = fitting.fit("ExpDecay1", x, y)
    assert any("poorly determined" in w or "converge" in w or "no standard" in w for w in r["warnings"])
    names, rows = batch.run([str(tmp_path / "a.csv")], "Curve fit", "ExpDecay1")
    assert rows[0]["Note"].startswith("warning")


@pytest.mark.parametrize("span, a1, t1, a2, t2, c", [
    (60, 3, 2, 1.5, 15, 0.2),  # seconds
    (1e-6, 1, 2e-8, 0.3, 2e-7, 0.01),  # a TRPL decay in seconds: all-ones starts fail here
])
def test_custom_biexponential_start_values_found_automatically(span, a1, t1, a2, t2, c):
    x = np.linspace(0, span, 300)
    y = a1 * np.exp(-x / t1) + a2 * np.exp(-x / t2) + c
    y = y + np.random.default_rng(1).normal(0, 1e-3 * np.abs(y).max(), x.size)
    kw = dict(expr="a1*exp(-x/t1) + a2*exp(-x/t2) + c", params=["a1", "t1", "a2", "t2", "c"])
    t = time.perf_counter()
    r = fitting.fit("Custom", x, y, **kw)
    assert time.perf_counter() - t < 5
    v = dict(zip(r["params"], r["values"]))
    pairs = sorted([(v["t1"], v["a1"]), (v["t2"], v["a2"])])  # the two terms may come back swapped
    assert np.allclose(pairs, [(t1, a1), (t2, a2)], rtol=0.05) and abs(v["c"] - c) < 0.02 * a1
    assert r["converged"] and r["R2"] > 0.999
    if span < 1:
        assert fitting.fit("Custom", x, y, p0=[1] * 5, **kw)["R2"] < 0.9  # what the old all-ones start gave


def test_weighting_options():
    rng = np.random.default_rng(2)
    x = np.linspace(0, 10, 50)
    e = np.full(x.size, 0.1)
    y = 1 + 2 * x + rng.normal(0, 0.1, x.size)
    w = fitting.fit("Linear", x, y, e)
    u = fitting.fit("Linear", x, y, e, weighted=False)
    plain = fitting.fit("Linear", x, y)
    assert np.isclose(u["errors"][1], plain["errors"][1])
    ws = fitting.fit("Linear", x, y, e, scale_errors=True)
    assert np.isclose(ws["errors"][1], w["errors"][1] * np.sqrt(w["RedChi2"]), rtol=1e-6)
    assert np.isclose(fitting.fit("Linear", x, y, scale_errors=False)["errors"][1],
                      plain["errors"][1] / np.sqrt(plain["RedChi2"]), rtol=1e-6)


def test_robust_and_odr_results_carry_statistics():
    x = np.linspace(0, 10, 40)
    y = 1 + 2 * x + np.random.default_rng(5).normal(0, 0.2, x.size)
    for r in (fitting_more.fit_robust("Linear", x, y), fitting_more.fit_odr("Linear", x, y)):
        assert len(r["ci_low"]) == 2 and r["prob"][1] < 1e-6


def test_fit_results_sheet_and_live_recipe(win):
    import json
    x = np.linspace(0, 10, 60)
    wb = core.Workbook(win.unique("Fitdata"), 0)
    wb.add_column("X").data = x
    wb.add_column("Y").data = 2 + 5 * np.exp(-((x - 4) / 1.2) ** 2) + np.random.default_rng(1).normal(0, 0.05, x.size)
    v = win.new_book(wb)
    v.selectColumn(1)
    g = win.plot("scatter")
    win.do_fit(g, 0, "Gauss", weighted=False, scale_errors=None)
    rec = g.spec["live"][-1]
    json.dumps(rec, allow_nan=False)
    assert rec["args"]["weighted"] is False
    rb = win.books[rec["results"]]
    heads = [c.long_name for c in rb.columns]
    assert heads == ["Parameter", "Value", "Standard Error", "95% CI low", "95% CI high", "t value", "Prob>|t|", "Note"]
    assert rb.columns[0].values[-1] == "Converged" and rb.columns[1].values[-1] == "yes"
    wb.columns[1].data = wb.columns[1].data + 1  # live re-run updates the sheet in place
    win.rerun_live(wb.name)
    assert abs(rb.columns[1].values[0] - 3) < 0.1


# ---------------------------------------------------------------- #14 batch
def test_batch_custom_formula_with_fixed_and_limits(tmp_path):
    x = np.linspace(0, 20, 100)
    for k, t in enumerate((2.0, 4.0)):
        np.savetxt(tmp_path / f"f{k}.csv", np.c_[x, 3 * np.exp(-x / t) + 0.5], delimiter=",", header="x,y", comments="")
    paths = sorted(str(p) for p in tmp_path.glob("*.csv"))
    names, rows = batch.run(paths, "Curve fit", "Custom", fit_opts={
        "expr": "a*exp(-x/t) + c", "params": ["a", "t", "c"], "fixed": {"c": 0.5}, "bounds": {"t": (0, 50)}})
    assert [round(r["t"], 4) for r in rows] == [2, 4] and all(r["c"] == 0.5 for r in rows)


def test_batch_dialog_reuses_last_fit_settings(win, tmp_path, monkeypatch):
    x = np.linspace(0, 20, 100)
    np.savetxt(tmp_path / "b.csv", np.c_[x, 3 * np.exp(-x / 5) + 1], delimiter=",", header="x,y", comments="")
    wb = core.Workbook(win.unique("Src"), 0)
    wb.add_column("X").data = x
    wb.add_column("Y").data = 2 * np.exp(-x / 3) + 1
    v = win.new_book(wb)
    v.selectColumn(1)
    g = win.plot("scatter")
    win.do_fit(g, 0, "Custom", expr="a*exp(-x/t) + c", params=["a", "t", "c"], fixed={"c": 1.0})
    monkeypatch.setattr(pw.QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([str(tmp_path / "b.csv")], "")))
    monkeypatch.setattr(pw, "ask", lambda parent, title, fields: dict(
        {k: (d[0] if isinstance(d, list) else d) for k, _, d in fields}, analysis="Curve fit", last=True))
    win.activate(g.name)
    bv = win.batch_dialog()
    col = {c.long_name: c.values for c in bv.wb.columns}
    assert abs(col["t"][0] - 5) < 1e-4 and col["c"][0] == 1.0


def test_batch_plot_dpi(win, tmp_path):
    from PIL import Image
    x = np.linspace(0, 1, 20)
    np.savetxt(tmp_path / "p.csv", np.c_[x, x ** 2], delimiter=",", header="x,y", comments="")
    wb = core.Workbook(win.unique("Tpl"), 0)
    wb.add_column("X").data = x
    wb.add_column("Y").data = x
    v = win.new_book(wb)
    v.selectColumn(1)
    g = win.plot("line")
    out = tmp_path / "out"
    out.mkdir()
    win.batch_plot(g, [str(tmp_path / "p.csv")], str(out), dpi=100)
    w100 = Image.open(out / "p.png").size[0]
    win.batch_plot(g, [str(tmp_path / "p.csv")], str(out), dpi=200)
    assert abs(Image.open(out / "p.png").size[0] / w100 - 2) < 0.05


# ---------------------------------------------------------------- #9 multi-peak
from graphitum.analysis import peaks  # noqa: E402


def _report_case():
    """The field report's spectrum: 4 Lorentzians (two close doublets) on a sloped baseline."""
    rng = np.random.default_rng(2)
    x = np.linspace(10, 80, 700)

    def L(c, h, w):
        return h / (1 + ((x - c) / w) ** 2)
    y = L(30, 100, 0.6) + L(31.2, 60, 0.8) + L(50, 40, 0.5) + L(52, 25, 0.9) + 0.8 * (80 - x) + 20 + rng.normal(0, 1, x.size)
    return x, y


def test_multipeak_given_centres_linear_baseline_recovers_report_case():
    x, y = _report_case()
    r = peaks.multipeak_fit(x, y, "Lorentz", [30, 31.2, 50, 52], baseline="linear")
    assert np.allclose([q["center"] for q in r["peaks"]], [30, 31.2, 50, 52], atol=0.05)
    assert np.allclose([q["fwhm"] for q in r["peaks"]], [1.2, 1.6, 1.0, 1.8], rtol=0.1)
    assert np.allclose([q["height"] for q in r["peaks"]], [100, 60, 40, 25], rtol=0.1)
    assert np.allclose(r["baseline_coefs"], [84, -0.8], rtol=0.02) and r["R2"] > 0.998 and not r["warnings"]
    for q in r["peaks"]:  # standard errors are finite, positive and of a sensible size
        for k in ("center", "height", "fwhm", "area"):
            assert 0 < q[k + "_err"] < 0.1 * abs(q[k]) + 0.05
    # the centre error agrees with the scatter seen over repeated noise draws (delta method check)
    cs = []
    for seed in range(15):
        rng = np.random.default_rng(100 + seed)
        yy = y + rng.normal(0, 1, x.size)  # doubles the noise variance: sd scales by sqrt(2)
        cs.append(peaks.multipeak_fit(x, yy, "Lorentz", [30, 31.2, 50, 52], baseline="linear")["peaks"][1]["center"])
    sd = np.std(cs, ddof=1)
    assert 0.4 < sd / (np.sqrt(2) * r["peaks"][1]["center_err"]) < 2.5


def test_multipeak_quadratic_baseline_and_auto_finding_has_no_edge_artefact():
    x, y = _report_case()
    r = peaks.multipeak_fit(x, y, "Lorentz", baseline="quadratic")
    cs = [q["center"] for q in r["peaks"]]
    assert all(15 < c < 75 for c in cs) and any(abs(c - 50) < 0.1 for c in cs) and any(abs(c - 52) < 0.1 for c in cs)
    for found in (peaks.find_peaks(x, y), peaks.find_peaks(x, 100 - y)):  # a falling edge or a rising one
        assert all(15 < p["center"] < 75 for p in found)


def test_multipeak_and_peak_analyzer_dialogs_take_centres(win, monkeypatch):
    x, y = _report_case()
    wb = core.Workbook(win.unique("Spec"), 0)
    wb.add_column("X").data = x
    wb.add_column("Y").data = y
    v = win.new_book(wb)
    v.selectColumn(1)
    g = win.plot("line")
    answers = {"Multiple Peak Fit": {"shape": "Lorentz", "baseline": "Linear", "prom": "", "centers": "30, 31.2, 50, 52",
                                     "plot": f"{wb.name}  B"},
               "Peak Analyzer": {"plot": f"{wb.name}  B", "baseline": "Polynomial", "lam": "1e5", "order": 1,
                                 "prom": "", "centers": "30, 31.2, 50, 52", "shape": "Lorentz"}}
    monkeypatch.setattr(pw, "ask", lambda parent, title, fields: answers[title])
    res = win.multipeak_dialog()
    assert np.allclose([q["center"] for q in res["peaks"]], [30, 31.2, 50, 52], atol=0.05)
    sheet = next(b for b in reversed(list(win.books.values())) if b.name.startswith("Peaks"))
    assert [c.long_name for c in sheet.columns][:3] == ["Peak", "Center", "Center error"]
    win.activate(g.name)
    pa = win.peak_analyzer()
    assert np.allclose([q["center"] for q in pa["peaks"]], [30, 31.2, 50, 52], atol=0.1)
    answers["Multiple Peak Fit"]["centers"] = "30, abc"
    with pytest.raises(pw.UserError):
        win.multipeak_dialog()
    with pytest.raises(ValueError, match="same"):
        peaks.multipeak_fit(x, y, "Lorentz", [30, 30])


def test_fit_dialog_passes_weighting_choices(win, monkeypatch):
    from graphitum.ui.nlfit_dialog import FitDialog
    x = np.linspace(0, 10, 50)
    wb = core.Workbook(win.unique("W"), 0)
    wb.add_column("X").data = x
    wb.add_column("Y").data = 1 + 2 * x
    wb.add_column("yErr").data = np.full(50, 0.1)
    v = win.new_book(wb)
    v.selectColumn(1)
    g = win.plot("scatter")

    def run(self):
        self.func.setCurrentText("Linear")
        self.weight.setChecked(False)
        self.scale.setCurrentIndex(2)
        return True
    monkeypatch.setattr(FitDialog, "exec", run)
    win.fit_dialog("Linear")
    args = g.spec["live"][-1]["args"]
    assert args["weighted"] is False and args["scale_errors"] is False
