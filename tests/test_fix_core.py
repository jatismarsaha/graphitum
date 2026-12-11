"""Field-report fixes: formula habits (#4, #15), messy text import (#5), units in labels (#13)."""
import os
import shutil

import numpy as np
import pytest

from graphitum import core
from graphitum.core.formula import evaluate, recalc, set_column_values

DATA = os.path.join(os.path.dirname(__file__), "data")


def sheet():
    wb = core.Workbook("Book1", 0)
    wb.add_column("X").values = [1.0, 2.0, 3.0, 4.0]
    b = wb.add_column("Y")
    b.values = [10.0, 100.0, 1000.0, 1e4]
    b.long_name = "Voltage"
    c = wb.add_column("Y")
    c.values = [-1.0, 5.0, 2.0, 0.5]
    c.long_name = "Dark Current"
    return wb.sheet


# -- #4 formula habits
def test_names_ignore_case_and_col_forms():
    s = sheet()
    a = np.array([1.0, 2, 3, 4])
    for expr in ("Col(A)*2", "COL(a)*2", "col(1)*2", "Col(1)*2", "col(\"A\")*2", "a*2"):
        assert np.allclose(evaluate(s, expr), a * 2), expr
    assert np.allclose(evaluate(s, "Sin(A)"), np.sin(a))
    assert np.allclose(evaluate(s, "col(Voltage)"), [10, 100, 1000, 1e4])
    assert np.allclose(evaluate(s, "col(voltage)"), [10, 100, 1000, 1e4])
    assert np.allclose(evaluate(s, "col(Dark Current)"), [-1, 5, 2, 0.5])
    with pytest.raises(KeyError):
        evaluate(s, "col(9)")
    with pytest.raises(NameError):
        evaluate(s, "E * 1")  # constants do not fold case: no column E, no Euler's number
    s.columns[2].long_name = "voltage"  # now ambiguous ignoring case, exact match still wins
    assert np.allclose(evaluate(s, "col(Voltage)"), [10, 100, 1000, 1e4])
    s.columns[1].long_name = "VOLTAGE"
    with pytest.raises(KeyError, match="matches columns"):
        evaluate(s, "col(Voltage)")


def test_logs_and_new_functions():
    s = sheet()
    assert np.allclose(evaluate(s, "lg(B)"), [1, 2, 3, 4])
    assert np.allclose(evaluate(s, "LOG10(B)"), [1, 2, 3, 4])
    assert np.allclose(evaluate(s, "ln(B)"), np.log([10, 100, 1000, 1e4]))
    with pytest.raises(ValueError, match="ln.*log10"):
        evaluate(s, "log(B)")
    assert np.allclose(evaluate(s, "max(C, 2)"), [2, 5, 2, 2])
    assert np.allclose(evaluate(s, "min(C, 0, A)"), [-1, 0, 0, 0])
    assert np.allclose(evaluate(s, "max(C)"), 5)
    assert np.allclose(evaluate(s, "mod(A, 3)"), [1, 2, 0, 1])
    assert np.allclose(evaluate(s, "atan2(A, 1)"), np.arctan2([1, 2, 3, 4], 1))
    assert np.allclose(evaluate(s, "arctan2(1, 1)"), np.pi / 4)
    assert np.allclose(evaluate(s, "degrees(radians(A))"), [1, 2, 3, 4])
    assert np.allclose(evaluate(s, "erf(0) + gamma(A)"), [1, 1, 2, 6])
    assert np.allclose(evaluate(s, "sinc(pi/2)"), 2 / np.pi)
    r = evaluate(s, "rand()")
    assert len(r) == 4 and np.all((r >= 0) & (r < 1)) and len(set(r)) == 4
    assert np.allclose(evaluate(s, "if(C > 1, A, -A)"), [-1, 2, 3, -4])
    assert np.allclose(evaluate(s, "IF(C > 1, 1, 0)"), [0, 1, 1, 0])


def test_row_offsets():
    s = sheet()
    prev = evaluate(s, "A[i-1]")
    assert np.isnan(prev[0]) and np.allclose(prev[1:], [1, 2, 3])
    nxt = evaluate(s, "col(B)[i+1] - B")
    assert np.allclose(nxt[:3], [90, 900, 9000]) and np.isnan(nxt[3])
    assert np.allclose(evaluate(s, "(A*2)[i]"), [2, 4, 6, 8])
    assert np.allclose(evaluate(s, "A[0] + 0*i"), 1)  # plain indexing still 0-based


# -- #15 recalc order and Set Column Values rows
def test_recalc_follows_dependencies_and_reports_cycles():
    s = sheet()
    s.columns[1].formula = "C*2"   # B reads C, which is to its right
    s.columns[2].formula = "A+1"
    assert recalc(s) == []
    assert np.allclose(s.columns[1].data, [4, 6, 8, 10])
    s.columns[2].formula = "B+1"
    failed = recalc(s)
    assert failed == ["B", "C"] and "circular" in s.columns[1].formula_error
    s.columns[1].formula = "B*2"   # a column reading itself
    s.columns[2].formula = ""
    assert recalc(s) == ["B"] and "B -> B" in s.columns[1].formula_error


def test_column_named_i_is_not_a_false_cycle():
    s = sheet()
    s.columns[2].name = "I"
    s.columns[2].formula = "sin(i/10)"
    assert recalc(s) == []
    assert np.allclose(s.columns[2].data, np.sin(np.arange(1, 5) / 10))


def test_old_log_formula_keeps_data_and_explains():
    s = sheet()
    s.columns[2].formula = "log(B)"
    assert recalc(s) == ["C"]
    assert np.allclose(s.columns[2].data, [-1, 5, 2, 0.5])
    assert "ln" in s.columns[2].formula_error and "log10" in s.columns[2].formula_error


def test_set_column_values_row_range():
    s = sheet()
    c = s.columns[2]
    c.set(1, "note")
    set_column_values(s, c, "A*100", row_from=2, row_to=3)
    assert c.values == [-1.0, 200.0, 300.0, 0.5]
    set_column_values(s, c, "A", row_from=3)
    assert c.values == [-1.0, 200.0, 3.0, 4.0]
    with pytest.raises(ValueError):
        set_column_values(s, c, "A", row_from=4, row_to=2)


# -- #5 messy text import
def imp(name, **kw):
    return core.import_file(os.path.join(DATA, name), **kw)


def meta(wb):
    return [(c.long_name, c.units) for c in wb.columns]


def test_comment_lines_skipped_and_cp1252_decoded():
    wb = imp("messy_comments.txt")
    assert meta(wb) == [("Angle (deg)", ""), ("Counts (cps)", ""), ("Temp (°C)", "")]
    assert wb.nrows() == 8 and wb.columns[0].values[:2] == [10.0, 10.5]


def test_metadata_block_and_blank_line_skipped():
    wb = imp("messy_metadata.txt")
    assert meta(wb) == [("Wavelength (nm)", ""), ("Abs", "")]
    assert wb.columns[0].values == [400.0, 410.0, 420.0, 430.0, 440.0, 450.0]


def test_semicolon_and_decimal_comma():
    wb = imp("messy_decimal_comma.csv")
    assert meta(wb)[1:] == [("Voltage (V)", ""), ("Current (A)", "")]
    assert wb.columns[0].values == ["A", "A", "B", "B"]
    assert wb.columns[1].values == [0.1, 0.2, 0.3, 0.4]
    assert wb.columns[2].values == [1.5e-3, 2.5e-3, 3.5e-3, "n.a."]  # mixed column still converts
    assert imp("messy_decimal_comma.csv", decimal=".").columns[1].values[0] == "0,1"


def test_names_and_units_rows_with_missing_values():
    wb = imp("messy_units_missing.txt")
    assert meta(wb) == [("Time", "s"), ("Temp", "C")]
    assert wb.columns[1].values == [25.1, None, 26.0, "--", 27.1]  # pandas reads N/A as missing


def test_fixed_width_columns():
    wb = imp("fixed_width.dat", widths="2,4,6")
    assert [c.values for c in wb.columns] == [[1.0, 2, 3, 4, 5], [1.5, 3.0, 4.5, 6.0, 7.5],
                                              [-100.0, -200, -300, -400, -500]]
    with pytest.raises(ValueError, match="whole numbers"):
        imp("fixed_width.dat", widths="2,x")


def test_date_time_column_becomes_day_numbers():
    wb = imp("datetime.txt")
    d = wb.columns[0]
    assert "1970" in d.comments and not d.text
    t0 = (np.datetime64("2024-02-01T10:00:00.500") - np.datetime64("1970-01-01")) / np.timedelta64(1, "D")
    assert d.data[0] == pytest.approx(t0) and d.data[1] - d.data[0] == pytest.approx(1 + 10 / 86400)
    assert wb.columns[1].values == [0.0, 1.5, 3.0, 4.5]


def test_encoding_option_and_preview(tmp_path):
    p = tmp_path / "u.txt"
    p.write_bytes("T (°C)\tV\n1\t2\n3\t4\n".encode("utf-8"))
    assert core.import_file(str(p)).columns[0].long_name == "T (°C)"
    assert core.import_file(str(p), encoding="latin-1").columns[0].long_name == "T (Â°C)"
    with pytest.raises(ValueError, match="cannot be read"):
        core.import_file(str(p), encoding="ascii")
    text = core.io.preview(os.path.join(DATA, "messy_comments.txt"), lines=3)
    assert text.splitlines() == ["# Instrument: diffractometer", "# Date: 2025-03-04 08:15", "# Operator: test"]


# -- dialogs
@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_import_options_dialog_passes_new_options(qapp, monkeypatch):
    from graphitum.ui import main_window as pw
    w = pw.MainWindow()
    path = os.path.join(DATA, "messy_decimal_comma.csv")
    seen = {}

    def fake_ask(parent, title, fields):
        seen.update({k: d for k, _, d in fields})
        out = {k: (d[0] if isinstance(d, list) else d) for k, _, d in fields}
        return dict(out, decimal=",", delimiter="semicolon")
    monkeypatch.setattr(pw, "ask", fake_ask)
    monkeypatch.setattr(pw.QFileDialog, "getOpenFileNames", lambda *a, **k: ([path], ""))
    monkeypatch.setattr(pw.QMessageBox, "critical", lambda *a, **k: pytest.fail(str(a)))
    w.import_dialog(options=True)
    assert "Sample;Voltage" in seen["preview"][0]
    v = [x for x in w.views if isinstance(x, pw.BookView)][-1]
    assert v.wb.columns[1].values == [0.1, 0.2, 0.3, 0.4]
    w.dirty = False
    w.close()


def test_set_column_values_dialog_row_range(qapp, monkeypatch):
    from graphitum.ui import main_window as pw
    w = pw.MainWindow()
    v = w.views[0]
    v.paste("1\t0\n2\t0\n3\t0\n4\t0")
    v.selectColumn(1)
    monkeypatch.setattr(pw, "ask", lambda p, t, f: {"expr": "Col(A)*10", "row_from": 2, "row_to": 3})
    w.set_values_dialog()
    assert v.wb.columns[1].values == [0.0, 20.0, 30.0, 0.0]
    w.dirty = False
    w.close()


# -- #13 units already in brackets
def test_label_keeps_existing_brackets():
    c = core.Column("A", long_name="Time", units="(sec)")
    assert c.label() == "Time (sec)"
    c.units = "[a.u.]"
    assert c.label() == "Time [a.u.]"
    c.units = "mA"
    assert c.label() == "Time (mA)"


def test_import_edge_cases(tmp_path):
    def load(text, name="e.csv"):
        p = tmp_path / name
        p.write_text(text, encoding="utf-8")
        return core.import_file(str(p))
    assert load("Sample,Y\n1-1,2\n1-2,3\n").columns[0].values == ["1-1", "1-2"]  # labels, not dates
    assert load("t,y\n10:00:00,1\n10:00:05,2\n").columns[0].values == ["10:00:00", "10:00:05"]  # no today's date
    wb = load("x,y\n1,2,\n3,4,\n")  # trailing delimiter keeps the header
    assert [c.long_name for c in wb.columns[:2]] == ["x", "y"]
    wb = load("Gain\t2\nT\tV\n1\t2\n3\t4\n5\t6\n", "g.txt")  # key-value line is not a header
    assert meta(wb) == [("T", ""), ("V", "")]
    wb = load("When;V\n25.01.2004 09:38;85,55\n25.01.2004 09:39;85,60\n")  # dotted dates, decimal comma
    assert wb.columns[1].values == [85.55, 85.6] and "1970" in wb.columns[0].comments
