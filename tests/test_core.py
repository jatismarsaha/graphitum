import json
import math

import numpy as np
import pytest

from graphitum import core


def book(x, *ys):
    wb = core.Workbook("Book1", 0)
    wb.add_column("X").values = list(x)
    for y in ys:
        wb.add_column("Y").values = list(y)
    return wb


def test_letters_and_headers():
    assert [core.letter(i) for i in (0, 25, 26, 27, 701, 702)] == ["A", "Z", "AA", "AB", "ZZ", "AAA"]
    c = core.Column("C", "yErr")
    assert c.header() == "C(yEr±)"
    assert core.Column("A", "X").header() == "A(X)"
    assert "Disregard" in core.ROLES


def test_cells_text_and_numbers():
    c = core.Column("A", values=[1, "x", None, "2.5", float("inf")])
    assert c.values == [1.0, "x", None, 2.5, math.inf]
    assert np.isnan(c.numeric()[1])
    c.set(7, "9")
    assert len(c) == 8 and c.get(7) == 9.0 and c.get(5) is None
    c.set(1, 3)
    assert c.get(1) == 3.0 and 1 not in c.text


def test_x_and_error_columns_follow_position():
    wb = book([1, 2], [3, 4], [5, 6])
    wb.columns[2].role = "yErr"
    assert wb.x_for(wb.columns[1]) is wb.columns[0]
    assert wb.err_for(wb.columns[1]) is wb.columns[2]


def test_sheets():
    wb = book([1, 2], [3, 4])
    s2 = wb.add_sheet()
    assert wb.active == 1 and wb.columns is s2.columns and s2.name == "Sheet2"
    assert wb.sheet_named("Sheet1").col("B").values == [3.0, 4.0]
    with pytest.raises(KeyError):
        wb.sheet_named("nope")


def test_formula_forms_and_live_fx():
    wb = book([1, 2, 3], [0, 0, 0])
    b = wb.columns[1]
    core.set_column_values(wb, b, "A^2 + col(A) + col('A') + i")
    assert b.values == [4.0, 10.0, 18.0]
    core.set_column_values(wb, b, 'np.sqrt(col("A")) * 0 + 1')
    assert b.values == [1.0, 1.0, 1.0]
    c = wb.add_column("Y")
    c.formula = "B * 10"
    assert core.recalc(wb.sheet) == [] and c.values == [10.0, 10.0, 10.0]
    wb.columns[1].values = [2, 3, 4]
    core.recalc(wb.sheet)
    assert c.values == [20.0, 30.0, 40.0]
    c.formula = "B +"
    assert core.recalc(wb.sheet) == ["C"] and c.formula_error and c.values == [20.0, 30.0, 40.0]
    with pytest.raises(Exception):
        core.evaluate(wb.sheet, "__import__('os')")


def test_import_csv_headers_whitespace_skip_delimiters(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("Voltage,Current,Sample\nV,mA,\n0,1.5,a\n0.1,2.5,b\n\n")
    wb = core.import_file(str(p))
    assert [c.long_name for c in wb.columns] == ["Voltage", "Current", "Sample"]
    assert wb.columns[1].units == "mA" and wb.columns[1].values == [1.5, 2.5]
    assert wb.columns[2].values == ["a", "b"]
    q = tmp_path / "d.txt"
    q.write_text("instrument header line\n\n1   2\n3   4\n")
    wb = core.import_file(str(q), skip=1)
    assert wb.columns[1].values == [2.0, 4.0]
    r = tmp_path / "semi.csv"
    r.write_text("a;b\n1;2\n3;4\n")
    assert core.import_file(str(r), delimiter="semicolon", header_rows="1").columns[1].values == [2.0, 4.0]


def test_export_roundtrip_all_formats(tmp_path):
    wb = book([1, 2, 3], [4, 5, 6])
    wb.columns[1].long_name, wb.columns[1].units = "Signal", "V"
    for ext in ("csv", "tsv", "txt", "xlsx", "json"):
        path = str(tmp_path / f"out.{ext}")
        core.export_sheet(wb.sheet, path)
        back = core.import_file(path)
        assert back.columns[1].values == [4.0, 5.0, 6.0], ext
        assert back.columns[1].long_name == "Signal (V)", ext


def test_large_import_is_fast(tmp_path):
    import time
    n = 1_000_000
    p = tmp_path / "big.csv"
    np.savetxt(p, np.c_[np.arange(n), np.random.default_rng(0).random(n)], delimiter=",",
               header="t,v", comments="", fmt="%.6g")
    t0 = time.perf_counter()
    wb = core.import_file(str(p))
    assert wb.nrows() == n and wb.columns[1].data.dtype == float
    assert time.perf_counter() - t0 < 15


def test_project_v2_roundtrip_and_v1_compat(tmp_path):
    wb = book([1, 2, 3], [2, 4, math.nan], [1, 1, 1])
    wb.columns[2].role = "yErr"
    wb.columns[1].formula = "A*2"
    wb.add_sheet("Raw", 0).add_column("X").values = ["t1", 5]
    m = core.Matrix("M1", np.arange(6.0).reshape(2, 3), 0, 2, 10, 20)
    g = {"name": "Graph1", "plots": [{"book": "Book1", "y": "B", "x": "A"}]}
    path = str(tmp_path / "p.graphitum")
    core.save_project(path, [wb], [g], [m], [core.Note("N", "hello")], [{"name": "L1", "cells": ["Graph1"]}])
    pr = core.load_project(path)
    b = pr["books"][0]
    assert [s.name for s in b.sheets] == ["Sheet1", "Raw"] and b.active == 1
    assert b.sheets[0].columns[1].values == [2.0, 4.0, None] and b.sheets[0].columns[1].formula == "A*2"
    assert b.sheets[1].columns[0].values == ["t1", 5.0]
    assert pr["matrices"][0].z.tolist() == [[0, 1, 2], [3, 4, 5]] and pr["matrices"][0].ymax == 20
    assert pr["notes"][0].text == "hello" and pr["layouts"][0]["cells"] == ["Graph1"] and pr["graphs"] == [g]
    old = tmp_path / "old.graphitum"
    old.write_text(json.dumps({"format": "graphitum-project", "version": 1, "graphs": [],
                               "workbooks": [{"name": "B", "columns": [
                                   {"name": "A", "role": "X", "values": [1, None, "inf"], "long_name": "t",
                                    "units": "", "comments": ""}]}]}))
    ob = core.load_project(str(old))["books"][0]
    assert ob.columns[0].values == [1.0, None, math.inf]


def test_save_is_atomic_and_refuses_nan_in_specs(tmp_path, monkeypatch):
    wb = book([1, 2], [3, 4])
    path = str(tmp_path / "p.graphitum")
    core.save_project(path, [wb], [])
    before = open(path, "rb").read()
    with pytest.raises(ValueError):
        core.save_project(path, [wb], [{"bad": math.nan}])
    assert open(path, "rb").read() == before
    with pytest.raises(ValueError):
        core.load_project(str(tmp_path / "x.graphitum") if (tmp_path / "x.graphitum").write_text('{"format":"x"}') else "")


def test_undo_stack_caps_memory():
    wb = book(range(1000), range(1000))
    u = core.UndoStack(limit=50, max_bytes=40_000)
    for _ in range(20):
        u.push(("Workbook", "Book1", core.book_state(wb)))
    assert 1 <= len(u.undo) <= 3  # each state is ~16 kB
    state = core.book_state(wb)
    wb.columns[0].values = [0]
    core.restore_book(wb, state)
    assert len(wb.columns[0]) == 1000


def test_projects_saved_under_the_old_name_still_open(tmp_path):
    import zipfile
    path = str(tmp_path / "old.plotwise")
    core.save_project(path, [book([1, 2], [3, 4])], [])
    with zipfile.ZipFile(path) as z:
        man, arr = json.loads(z.read("project.json")), z.read("arrays.npz")
    man["format"] = "plotwise-project"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("project.json", json.dumps(man))
        z.writestr("arrays.npz", arr)
    assert core.load_project(path)["books"][0].columns[1].values == [3.0, 4.0]


def test_imported_cells_are_editable(tmp_path):
    """pandas 3 hands out read-only arrays; an imported column must still accept edits."""
    f = tmp_path / "d.csv"
    f.write_text("x,y\n1,2\n3,4\n")
    wb = core.import_file(str(f))
    for c in wb.columns:
        c.set(0, 9)
        assert c.numeric()[0] == 9
