"""Origin project import. Sample projects are read from a local Origin install and never copied
into the repository; tests that need them skip when Origin is absent (as on CI)."""

import os
import time

import numpy as np
import pytest

from graphitum import core
from graphitum.core.opju import read_origin

SAMPLES = os.environ.get("ORIGIN_SAMPLES", r"C:\Program Files\OriginLab\Origin2024\Samples")


def sample(rel):
    path = os.path.join(SAMPLES, rel)
    if not os.path.exists(path):
        pytest.skip("Origin sample projects not installed")
    return path


def cols(sheet):
    return {c.name: c for c in sheet.columns}


def test_simple_xy_values_exact():
    (book,) = read_origin(sample(r"COM Server and Client\Simple XY.opj"))
    assert book.name == "Book1" and [s.name for s in book.sheets] == ["Sheet1"]
    a, b = book.sheets[0].columns
    assert (a.name, a.role, b.name, b.role) == ("A", "X", "B", "Y")
    assert len(a.data) == len(b.data) == 1100
    assert a.data[1] == 1.0 and a.data[-1] == 1099.0
    assert b.data[1] == 0.25869083404541016 and b.data[-1] == -0.9932866096496582


def test_books_sheets_and_labels():
    books = {b.name: b for b in read_origin(sample(r"Data Manipulation\Setting Column Values.opj"))}
    assert set(books) == {"Book1", "Book3", "Book4"}
    assert [s.name for s in books["Book1"].sheets] == ["Reference", "Sample"]
    ref = cols(books["Book1"].sheets[0])
    assert (ref["A"].long_name, ref["A"].units, ref["A"].role) == ("Time", "sec", "X")
    assert (ref["B"].long_name, ref["B"].units) == ("Transducer 1", "mV")
    assert len(ref["C"].data) == 1001 and ref["C"].data[0] == 8.23 and ref["C"].data[-1] == 1.35
    b3 = cols(books["Book3"].sheets[0])
    assert len(b3) == 11 and b3["A"].data[-1] == 10.24 and b3["B"].data[0] == -0.08277
    assert b3["C"].comments.startswith('1st derivative of "S')
    assert np.isnan(b3["C"].data[0])  # an empty cell reads as missing, not as a tiny number


def test_comments_and_several_books():
    books = read_origin(sample(r"Clone and Batch Plotting\Batch_Plotting.opj"))
    assert [b.name for b in books][:3] == ["Book1", "Book2", "Book3"]
    run2 = cols(books[1].sheets[0])
    assert books[1].sheets[0].name == "Trial Run 2"
    d = run2["B"]
    assert (d.long_name, d.units, d.comments) == ("Delta Temperature", "(K)", "S21-235-07.dat")
    assert len(d.data) == 700 and d.data[0] == 40.0 and d.data[-1] == 11.5


def test_text_columns():
    (book,) = read_origin(sample(r"Graphing\Home Price Index Changes & Unemployment Rate.opj"))
    c = cols(book.sheets[0])
    assert c["A"].values[1] == "East North Central" and len(c["A"]) == 36
    assert c["B"].values[0] == "2000"
    assert c["E"].data[0] == 154.8225 and c["E"].long_name == "Seasonally-Adjusted Index"


def test_import_file_merges_books():
    wb = core.import_file(sample(r"Clone and Batch Plotting\Batch_Plotting.opj"))
    assert wb.name == "Batch_Plotting"
    names = [s.name for s in wb.sheets]
    assert names[:3] == ["Book1/Trial Run 1", "Book2/Trial Run 2", "Book3/Trial Run 3"]
    assert len(set(names)) == len(names)


def test_imported_project_survives_save_and_load(tmp_path):
    wb = core.import_file(sample(r"Graphing\Home Price Index Changes & Unemployment Rate.opj"))
    path = str(tmp_path / "p.graphitum")
    core.save_project(path, [wb], [])
    back = core.load_project(path)["books"][0]
    assert [s.name for s in back.sheets] == [s.name for s in wb.sheets]
    a, b = cols(wb.sheets[0]), cols(back.sheets[0])
    assert a["E"].data.tolist() == b["E"].data.tolist() and b["A"].values[1] == "East North Central"
    assert (b["E"].long_name, b["A"].role) == ("Seasonally-Adjusted Index", "X")


def test_compressed_opju_is_refused_plainly():
    with pytest.raises(ValueError, match="opju"):
        read_origin(sample(r"Graphing\Column and Bar.opju"))


def test_garbage_raises_value_error_quickly(tmp_path):
    rng = np.random.default_rng(0)
    cases = [b"", b"hello", rng.bytes(200_000), b"CPYA 4.2673 1\n" + rng.bytes(200_000),
             b"CPYA 4.2673 1\n" + b"\xff\xff\xff\x7f\n" * 1000, b"CPYUA 4.3 1\n" + rng.bytes(1000)]
    for i, data in enumerate(cases):
        p = tmp_path / f"g{i}.opj"
        p.write_bytes(data)
        t = time.time()
        with pytest.raises(ValueError):
            read_origin(str(p))
        assert time.time() - t < 2


def test_truncated_project_raises(tmp_path):
    data = open(sample(r"Data Manipulation\Setting Column Values.opj"), "rb").read()
    for cut in (20, 500, 5_000, len(data) // 3, len(data) // 2, len(data) * 4 // 5):
        p = tmp_path / "cut.opj"
        p.write_bytes(data[:cut])
        t = time.time()
        with pytest.raises(ValueError):
            read_origin(str(p))
        assert time.time() - t < 2
