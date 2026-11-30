"""Milestone 8 commands through the real window code (headless)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from graphitum.ui import main_window as mw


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


def test_milestone8_commands(win, monkeypatch):
    rng = np.random.default_rng(1)
    v = win.views[0]
    x = np.linspace(0, 10, 120)
    a = 0.1 + 5 * np.exp(-x / 2.5) + rng.normal(0, 0.02, x.size)
    b = 0.3 + 9 * np.exp(-x / 2.5) + rng.normal(0, 0.02, x.size)
    v.paste("\n".join(f"{p}\t{q}\t{s}" for p, q, s in zip(x, a, b)))
    v.selectAll()
    g = win.plot("scatter")
    answers = {"Global Fit": {"func": "ExpDecay1", "shared": "t1"},
               "Compare Two Models": {"a": "ExpDecay1", "b": "ExpDecay2", "order": 3}}
    monkeypatch.setattr(mw, "ask", lambda parent, title, fields: answers.get(title))
    res = win.global_fit_dialog()
    assert abs(res["shared"]["t1"][0] - 2.5) < 0.05
    c = win.compare_dialog()
    assert "preferred (AIC)" in c
    for method in ("robust", "orthogonal", "least"):
        assert win.do_fit(g, 0, "ExpDecay1", method=method) is not None, method
    # peak analyzer on a two-peak spectrum on a sloping baseline
    win.activate(v.name)
    xs = np.linspace(0, 100, 800)
    ys = 2 + 0.02 * xs + 8 * np.exp(-((xs - 30) / 2) ** 2) + 5 * np.exp(-((xs - 65) / 3) ** 2)
    v2 = win.new_book()
    v2.paste("\n".join(f"{p}\t{q}" for p, q in zip(xs, ys)))
    v2.selectColumn(1)
    g2 = win.plot("line")
    answers["Peak Analyzer"] = {"plot": f"{v2.name}  B", "baseline": "Asymmetric least squares", "lam": "1e6",
                                "order": 1, "prom": "", "shape": "Gauss"}
    pa = win.peak_analyzer()
    assert [round(q["center"]) for q in pa["peaks"]] == [30, 65] and g2.spec["layout"] == "residuals"
    # surface fit from XYZ columns
    v3 = win.new_book()
    gx, gy = np.meshgrid(np.linspace(-2, 2, 15), np.linspace(-2, 2, 15))
    gz = 1 + 3 * np.exp(-0.5 * (gx ** 2 + gy ** 2))
    v3.paste("\n".join(f"{p}\t{q}\t{s}" for p, q, s in zip(gx.ravel(), gy.ravel(), gz.ravel())))
    v3.wb.columns[2].role = "Z"
    answers["Surface Fit"] = {"model": "Gauss2D"}
    win.activate(v3.name)
    s = win.surface_fit_dialog()
    assert s["R2"] > 0.999
    assert not [m for k, m in win.seen if k == "critical"], win.seen
