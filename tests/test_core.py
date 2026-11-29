import math

import numpy as np
import pytest
from matplotlib.figure import Figure

from plotwise import core


def book(x, *ys):
    wb = core.Workbook("Book1", 0)
    wb.add_column("X").values = list(x)
    for y in ys:
        wb.add_column("Y").values = list(y)
    return wb


def test_letters():
    assert [core.letter(i) for i in (0, 25, 26, 27, 701, 702)] == ["A", "Z", "AA", "AB", "ZZ", "AAA"]


def test_x_and_error_columns_follow_position():
    wb = book([1, 2], [3, 4], [5, 6])
    wb.columns[2].role = "yErr"
    assert wb.x_for(wb.columns[1]) is wb.columns[0]
    assert wb.err_for(wb.columns[1]) is wb.columns[2]


def test_formula_forms():
    wb = book([1, 2, 3], [0, 0, 0])
    b = wb.columns[1]
    core.set_column_values(wb, b, "A^2 + col(A) + col('A') + i")
    assert b.values == [4.0, 10.0, 18.0]
    core.set_column_values(wb, b, "sqrt(-A)")  # NaN becomes an empty cell
    assert b.values == [None, None, None]


@pytest.mark.parametrize("name,true", [
    ("Gauss", [1.0, 5.0, 1.2, 8.0]),
    ("Lorentz", [0.5, 4.0, 0.8, 3.0]),
    ("ExpDecay1", [2.0, 10.0, 3.0]),
    ("Boltzmann", [1.0, 9.0, 5.0, 0.7]),
    ("Power", [2.0, 1.5]),
    ("Linear", [1.0, 2.0]),
])
def test_fits_recover_parameters(name, true):
    x = np.linspace(0.1, 10, 200)
    f = core.FITS[name][0]
    y = f(x, *true) + np.random.default_rng(0).normal(0, 0.01, x.size)
    r = core.fit(name, x, y)
    assert np.allclose(r["values"], true, rtol=0.02, atol=0.02), r["values"]
    assert r["R2"] > 0.999


def test_polynomial_and_weights_and_nan():
    x = np.arange(10.0)
    y = 1 + 2 * x + 3 * x ** 2
    y[3] = np.nan
    r = core.fit("Polynomial", x, y, yerr=np.ones(10), order=2)
    assert np.allclose(r["values"], [1, 2, 3])
    assert r["N"] == 9
    with pytest.raises(ValueError):
        core.fit("Gauss", [1, 2], [1, 2])


def test_import_headers_and_whitespace(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("Voltage,Current\nV,mA\n0,1.5\n0.1,2.5\n")
    wb = core.workbook_from_rows("d", core.read_rows(str(p)))
    assert [c.long_name for c in wb.columns] == ["Voltage", "Current"]
    assert wb.columns[1].units == "mA" and wb.columns[1].values == [1.5, 2.5]
    q = tmp_path / "d.txt"
    q.write_text("1   2\n3   4\n")
    assert core.workbook_from_rows("q", core.read_rows(str(q))).columns[1].values == [2.0, 4.0]


def test_project_round_trip_and_render(tmp_path):
    wb = book([1, 2, 3], [2, 4, math.nan], [1, 1, 1])
    wb.columns[2].role = "yErr"
    g = core.new_graph("Graph1", [{"book": "Book1", "y": "B", "x": "A", "yerr": "C", "kind": "line+symbol"},
                                  {"book": "Gone", "y": "B"}])
    path = str(tmp_path / "p.plotwise")
    core.save_project(path, [wb], [g])
    books, graphs = core.load_project(path)
    assert books[0].columns[1].values == [2.0, 4.0, None]
    ax, _ = core.render_graph(Figure(), graphs[0], {b.name: b for b in books})
    assert ax.get_xlabel() == "A" and len(ax.lines) >= 1  # the missing book is skipped, not a crash
