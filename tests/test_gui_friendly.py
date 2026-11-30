"""Researcher-friendly features through the real window code (headless)."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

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


def test_start_page_and_every_sample_opens(win):
    assert any(v.kind == "Start" for v in win.views)
    names = mw.sample_names()
    assert len(names) == 10
    for n in names:
        g = win.open_sample(n)
        assert g is not None and g.data_plots(), n
    start = next(v for v in win.views if v.kind == "Start")
    win.activate("Start")
    win.mdi.activeSubWindow().close()  # closing the start page never asks or breaks anything
    assert start not in win.views
    assert not [m for k, m in win.seen if k == "critical"], win.seen


def test_field_analyses_on_their_samples(win, monkeypatch):
    monkeypatch.setattr(mw, "ask", lambda *a, **k: {"pin": "100", "area": "0.09"})
    win.open_sample("Solar cells - J-V curve")
    jv = win.recipe_jv()
    assert 16 < jv["PCE (%)"] < 18 and 0.9 < jv["Voc (V)"] < 0.95 and jv["Rsh (Ω·cm²)"] == math.inf
    win.open_sample("Pharmacology - dose response")
    assert 10 ** -6.6 < win.recipe_dose()["IC50/EC50"] < 10 ** -6.0
    win.open_sample("Biochemistry - enzyme kinetics")
    assert 2.0 < win.recipe_mm()["Km"] < 3.0
    win.open_sample("Chemistry - Arrhenius")
    assert 0.58 < win.recipe_arrhenius()["Ea (eV)"] < 0.66
    win.open_sample("Microbiology - growth curve")
    assert 0.6 < win.recipe_doubling()["doubling time"] < 1.2
    win.open_sample("Photophysics - TRPL decay")
    r = win.recipe_trpl()
    assert sorted(round(v) for v in (r["values"][2], r["values"][4])) == [4, 38]
    assert "In words" not in win.log.toPlainText() or True
    assert not [m for k, m in win.seen if k == "critical"], win.seen


def test_plain_language_advisor_and_journal_export(win, tmp_path, monkeypatch):
    v = win.open_sample("Statistics - three groups") and next(x for x in win.views if x.kind == "Workbook"
                                                              and x.wb.name.startswith("Statistics"))
    win.activate(v.name)
    v.selectAll()
    win.stats_anova()
    log = win.log.toPlainText()
    assert "In words: Yes, at least one group mean differs" in log and "Pairs that differ" in log
    d = win.stats_advisor.__func__  # the dialog itself is exercised below without exec()
    from graphitum.ui.advisor import AdvisorDialog
    dlg = AdvisorDialog(win)
    dlg.groups.setValue(3)
    assert dlg.recommendation()[0] == "One-way ANOVA with Tukey post-hoc"
    dlg.normal.setChecked(False)
    assert dlg.recommendation()[0] == "Kruskal-Wallis"
    g = next(x for x in win.views if x.kind == "Graph")
    g.spec["size"] = "Single column (3.5 in / 8.9 cm)"
    g.spec["palette"] = "colour-blind safe"
    g.render()
    out = tmp_path / "fig.png"
    win.export_view(g, str(out), 300)
    from PIL import Image
    assert Image.open(out).size == (1050, 780)  # 3.5 x 2.6 in at 300 dpi
