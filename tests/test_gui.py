"""Smoke test of the real window, run headless."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from plotwise import app as pw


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
    proj = str(tmp_path / "p.plotwise")
    assert w.save_as(proj)
    w.dirty = False
    w.open_project(proj)
    assert len(w.books) == 2 and any(isinstance(x, pw.GraphView) for x in w.views)
    w.dirty = False
    w.close()
