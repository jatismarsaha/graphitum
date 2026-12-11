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
