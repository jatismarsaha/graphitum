"""Field-report fixes: journal-ready export, style-only templates, axis/tick controls, title markup,
double-Y colouring and layout spans."""
import json
import os
import re

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from graphitum import core, plotting
from graphitum.plotting import render as R


def book():
    wb = core.Workbook("B", 0)
    wb.add_column("X").values = list(np.linspace(1, 100, 30))
    wb.add_column("Y").values = list(np.linspace(1, 100, 30) ** 2)
    wb.add_column("yErr").values = [50.0] * 30
    wb.add_column("Y").values = list(np.sqrt(np.linspace(1, 100, 30)))
    wb.columns[3].long_name = "Root"
    return wb


def graph(**kw):
    p = {"book": "B", "x": "A", "y": "B", "yerr": "C", "kind": "line+symbol"}
    return plotting.new_graph("G", [p], **kw)


def draw(g, wb=None):
    fig = Figure(figsize=(6, 4))
    ax, ax2 = plotting.render_graph(fig, g, {"B": wb or book()})
    FigureCanvasAgg(fig).draw()
    assert not any("Not drawn" in t.get_text() for t in fig.texts)
    return fig, ax, ax2


# ---------------------------------------------------------------- #2 vector export
@pytest.mark.parametrize("ext", ["pdf", "eps", "svg"])
def test_vector_export_keeps_real_text(tmp_path, ext):
    out = str(tmp_path / f"a.{ext}")
    plotting.export_graph(graph(font_family="Times New Roman", x={"title": r"\g(l) (nm)"}), {"B": book()},
                          out, 300, (3.5, 2.6))
    b = open(out, "rb").read()
    if ext == "pdf":
        assert b"/FontFile2" in b and b"/Type3" not in b
    elif ext == "eps":
        assert b"/FontType 42" in b or b"Type 42" in b
    else:
        assert b"<text" in b and "λ".encode() in b


def test_layout_export_keeps_real_text(tmp_path):
    out = str(tmp_path / "page.pdf")
    plotting.export_page(plotting.new_page("L", ["G"]), {"G": graph()}, {"B": book()}, out, 150)
    assert b"/FontFile2" in open(out, "rb").read()


# ---------------------------------------------------------------- #10 TIFF and sizes
def test_tiff_is_compressed_rgb_and_exact_size(tmp_path):
    out = str(tmp_path / "a.tif")
    plotting.export_graph(graph(), {"B": book()}, out, 600, (7.2, 5.0))
    with Image.open(out) as im:
        assert im.mode == "RGB" and im.size == (4320, 3000)
        assert im.info["compression"] == "tiff_lzw"
        assert round(im.info["dpi"][0]) == 600
    assert os.path.getsize(out) < 5e6  # was ~60 MB uncompressed RGBA


def test_size_text_in_cm_px_and_inches():
    assert plotting.size_inches("8.89 x 6.604 cm") == pytest.approx((3.5, 2.6))
    assert plotting.size_inches("8.89 x 6.604") == pytest.approx((3.5, 2.6))
    assert plotting.size_inches("1050 x 780 px", 300) == pytest.approx((3.5, 2.6))
    assert plotting.size_inches("3.5x2.6 in") == pytest.approx((3.5, 2.6))
    for bad in ("big", "0.1 x 0.1 in", "1000 x 2 in"):
        with pytest.raises(ValueError):
            plotting.size_inches(bad)


def test_narrow_export_scales_marks_and_keeps_labels_inside(tmp_path):
    wb = book()
    g = graph(y={"scale": "log10"})
    fig = Figure(figsize=(3.5, 2.6))
    s = R.export_scale(3.5)
    assert s == pytest.approx(0.6) and R.export_scale(7.2) == 1
    ax, _ = plotting.render_graph(fig, dict(g, font=7, _scale=s), {"B": wb})
    FigureCanvasAgg(fig).draw()
    ln = next(a for a in ax.lines if a.get_label() != "_masked")
    assert ln.get_linewidth() == pytest.approx(1.5 * s) and ln.get_markersize() == pytest.approx(6 * s)
    assert ax.spines["left"].get_linewidth() == pytest.approx(1.2 * s)
    bb = ax.get_tightbbox(fig._get_renderer())  # everything drawn for the axes, tick labels included
    assert bb.x0 >= 0 and bb.x1 <= fig.bbox.width and bb.y0 >= 0 and bb.y1 <= fig.bbox.height


def test_journal_preset_export_size_is_exact(tmp_path):
    out = str(tmp_path / "a.png")
    plotting.export_graph(graph(), {"B": book()}, out, 300, (3.5, 2.6))
    with Image.open(out) as im:
        assert im.size == (1050, 780)


# ---------------------------------------------------------------- #3 templates
def test_template_is_style_only_and_old_templates_are_safe():
    g = graph(grid=True, font=14, tick_len=5.0, x={"title": "Voltage (V)", "min": 0, "max": 1, "step": 0.2,
                                                   "scale": "log10", "format": "scientific"},
              y={"title": "J", "break": [1, 2], "reverse": True})
    t = plotting.style_of(g)
    assert t["x"] == {"scale": "log10", "format": "scientific"} and t["y"] == {"reverse": True}
    assert "Voltage" not in json.dumps(t) and "offset" not in t
    h = plotting.new_graph("H", [{"book": "B", "y": "B"}], x={"title": "Wavelength (nm)", "min": 300})
    plotting.apply_style(h, t)
    assert h["x"] == {"title": "Wavelength (nm)", "min": 300, "scale": "log10", "format": "scientific"}
    assert h["grid"] and h["font"] == 14 and h["tick_len"] == 5.0 and h["y"] == {"reverse": True}
    # a template file saved by an older version carries titles and ranges: they are ignored
    old = {"font": 9, "x": {"title": "Voltage (V)", "min": 0, "scale": "linear"}, "y": {"title": "J"}}
    h = plotting.new_graph("H", [], x={"title": "Abs"})
    plotting.apply_style(h, old)
    assert h["x"] == {"title": "Abs", "scale": "linear"} and h["y"] == {} and h["font"] == 9
    with pytest.raises(ValueError):
        plotting.apply_style(h, ["not", "a", "template"])


# ---------------------------------------------------------------- #6 / #15c axis and tick controls
def test_tick_controls_render():
    g = graph(tick_len=6, tick_width=1.5, axis_width=2, frame="open",
              x={"step": 25, "minor_n": 4, "format": "decimal", "decimals": 2, "reverse": True},
              y={"format": "scientific", "decimals": 1})
    g["plots"][0].update(capsize=7, errwidth=2.5)
    fig, ax, _ = draw(g)
    assert np.allclose(np.diff(ax.get_xticks()), 25)
    assert ax.xaxis.get_inverted()
    minor = ax.xaxis.get_minorticklocs()
    assert np.allclose(minor[(minor > 25) & (minor < 50)], [30, 35, 40, 45])
    labels = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
    assert all(re.fullmatch(r"-?\d+\.\d\d", s) for s in labels), labels
    assert any(r"\times10^" in t.get_text() for t in ax.get_yticklabels())
    assert ax.xaxis.get_major_ticks()[0].tick1line.get_markersize() == 6
    assert ax.spines["left"].get_linewidth() == 2 and not ax.spines["top"].get_visible()
    caps = [ln for ln in ax.lines if ln.get_marker() == "_"]
    assert caps and caps[0].get_markersize() == pytest.approx(14)  # capsize is half the marker size
    eng = draw(graph(y={"format": "engineering"}))[1]
    assert any(t.get_text().endswith("k") for t in eng.get_yticklabels())


def test_tiny_major_step_is_ignored_not_hung():
    fig, ax, _ = draw(graph(x={"step": 1e-6, "minor_n": 1e9, "format": "decimal", "decimals": -3}))
    assert len(ax.get_xticks()) < 50 and len(ax.xaxis.get_minorticklocs()) < 500


def test_contour_levels_and_colour_range():
    wb = core.Workbook("B", 0)
    xs, ys = np.meshgrid(np.arange(10.0), np.arange(8.0))
    for c, v in zip("XYZ", (xs, ys, xs * ys)):
        wb.add_column(c).values = list(v.ravel())
    g = plotting.new_graph("C", [{"book": "B", "x": "A", "y": "B", "z": "C", "kind": "contour", "levels": 5,
                                   "zmin": 10, "zmax": 40}])
    fig, ax, _ = draw(g, wb)
    cs = next(c for c in ax.collections if hasattr(c, "levels"))
    assert np.allclose(cs.levels, np.linspace(10, 40, 6))
    g["plots"][0]["kind"] = "heatmap"
    fig, ax, _ = draw(g, wb)
    assert ax.collections[0].get_clim() == (10, 40)
    m = core.Matrix("M", np.outer(np.arange(5), np.arange(6)), 0, 5, 0, 4)
    fig = Figure()
    ax, _ = plotting.render_graph(fig, plotting.new_graph("M", [{"matrix": "M", "kind": "contour", "levels": 3,
                                                                  "zmin": 0, "zmax": 9}]), {}, {"M": m})
    assert np.allclose(next(c for c in ax.collections if hasattr(c, "levels")).levels, [0, 3, 6, 9])


def test_old_spec_renders_as_before():
    fig, ax, _ = draw(graph())
    assert ax.spines["left"].get_linewidth() == 1.2 and ax.spines["top"].get_visible()
    assert ax.xaxis.get_major_ticks()[0].tick1line.get_markersize() == 3.5
    assert not ax.xaxis.get_inverted() and ax.get_legend().get_frame_on() is False


# ---------------------------------------------------------------- #7 markup and math font
def test_origin_style_escapes_become_mathtext():
    assert R.markup(r"J (mA cm\-(2)\+(-1))") == r"J (mA cm$_{\mathregular{2}}$$^{\mathregular{-1}}$)"
    assert R.markup(r"\g(l) (nm), \g(Dm)") == "λ (nm), Δμ"
    assert R.markup(r"$\alpha$ \+(2)") == r"$\alpha$ $^{\mathregular{2}}$"
    assert R.markup("plain") == "plain" and R.markup(r"$a\+(b)$") == r"$a\+(b)$"
    fig, ax, _ = draw(graph(x={"title": r"k (cm\+(-1))"}, y={"title": r"\g(a)"}))
    assert ax.get_xlabel() == r"k (cm$^{\mathregular{-1}}$)" and ax.get_ylabel() == "α"


@pytest.mark.parametrize("family, fontset", [("Times New Roman", "stix"), ("Arial", "stixsans"),
                                             ("DejaVu Sans", "dejavusans")])
def test_math_follows_chosen_font(family, fontset):
    fig, ax, _ = draw(graph(font_family=family, x={"title": r"$\mu$m"}))
    assert ax.xaxis.label.get_fontproperties().get_math_fontfamily() == fontset


# ---------------------------------------------------------------- #11 double-Y
def test_double_y_right_axis_is_coloured_and_legend_marked():
    p = {"book": "B", "x": "A", "kind": "line"}
    g = plotting.new_graph("D", [dict(p, y="B"), dict(p, y="D", axis="right", color="#e41a1c")])
    fig, ax, ax2 = draw(g)
    assert ax2.spines["right"].get_edgecolor()[:3] == pytest.approx((0xe4 / 255, 0x1a / 255, 0x1c / 255))
    assert ax2.yaxis.label.get_color() == "#e41a1c"
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels[1] == "Root (R)" and not labels[0].endswith("(R)")
    assert not ax.yaxis.get_major_ticks()[0].tick2line.get_visible()  # no black ticks under the coloured axis


# ---------------------------------------------------------------- #12 layout
def test_layout_spans_label_size_and_units():
    assert R and plotting.layout.place(["a", "b", "c"], 2) == [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1)]
    assert plotting.layout.place(["a", "b", "c"], 2, {"a": [2, 1]}) == [(0, 0, 1, 2), (1, 0, 1, 1), (1, 1, 1, 1)]
    assert plotting.layout.place(["a", "b", "c"], 2, {"a": [1, 2]}) == [(0, 0, 2, 1), (0, 1, 1, 1), (1, 1, 1, 1)]
    page = plotting.new_page("L", ["G", "G2", "G3"], cols=2)
    page.update(span={"G": [2, 1]}, label_size=9, font=6)
    fig = Figure(figsize=(7, 6))
    plotting.render_page(fig, page, {"G": graph(legend_frame=True), "G2": graph(), "G3": graph()}, {"B": book()})
    FigureCanvasAgg(fig).draw()
    subs = fig.subfigs
    assert subs[0].bbox.width == pytest.approx(fig.bbox.width) and subs[1].bbox.width == pytest.approx(fig.bbox.width / 2)
    assert subs[0].texts[-1].get_fontsize() == 9
    assert subs[0].axes[0].get_legend().get_frame_on()
    json.dumps(page)


# ---------------------------------------------------------------- UI: export dialog, template files, inspector
@pytest.fixture
def win(monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox
    from graphitum.ui import main_window as mw
    QApplication.instance() or QApplication([])
    seen = []
    for kind in ("critical", "information", "warning"):
        monkeypatch.setattr(QMessageBox, kind, lambda *a, k=kind: seen.append((k, a[-1])))
    w = mw.MainWindow()
    w.seen = seen
    yield w
    w.dirty = False
    w.close()


def make_graph(win):
    bv = win.new_book(book())
    win.activate(bv.name)
    return win.plot("line+symbol")


def test_export_dialog_custom_size_and_dpi(win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from graphitum.ui import main_window as mw
    g = make_graph(win)
    out = str(tmp_path / "fig.tif")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (out, "TIFF 600 dpi, LZW compressed (*.tif)"))
    monkeypatch.setattr(mw, "ask", lambda *a, **k: {"dpi": 400, "size": "8 x 6 cm"})
    win.export_dialog(g)
    with Image.open(out) as im:
        assert im.size == (int(8 / 2.54 * 400), int(6 / 2.54 * 400)) and im.mode == "RGB"
    monkeypatch.setattr(mw, "ask", lambda *a, **k: {"dpi": 300, "size": "huge"})
    win.guard(lambda: win.export_dialog(g))
    assert any("Type a size" in str(m) for _, m in win.seen)


def test_template_file_export_import(win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from graphitum.ui import main_window as mw
    monkeypatch.setattr(mw, "TEMPLATE_DIR", str(tmp_path / "templates"))
    g = make_graph(win)
    g.spec.update(font=15, x={"title": "Voltage (V)", "min": 0, "format": "decimal"})
    out = str(tmp_path / "jv.json")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (out, ""))
    win.export_template()
    t = json.load(open(out, encoding="utf-8"))
    assert t["font"] == 15 and t["x"] == {"format": "decimal"}
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (out, ""))
    win.import_template()
    assert os.path.exists(tmp_path / "templates" / "jv.json")
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), ""))
    win.guard(win.import_template)
    assert any("not a Graphitum graph template" in str(m) for _, m in win.seen)


def test_inspector_has_axis_controls_and_layout_composer_units(win):
    from PySide6.QtWidgets import QLabel
    g = make_graph(win)
    win.props.show_for(g)
    texts = {w.text() for w in win.props.widget().findChildren(QLabel)}
    for label in ("Major tick every", "Minor ticks between", "Tick labels", "Reverse", "Tick length (pt)",
                  "Axis line width (pt)", "Top and right axes", "Legend frame", "Error bar cap size"):
        assert label in texts, label
    lay = win.new_layout()
    lay.units.setCurrentText("cm")
    assert lay.width_.suffix() == " cm" and lay.width_.value() == pytest.approx(lay.page["width"] * 2.54)
    lay.width_.setValue(17.8)
    assert lay.page["width"] == pytest.approx(17.8 / 2.54)
    lay.list.setCurrentRow(0)
    lay.span_c.setValue(2)
    assert lay.page["span"][lay.list.item(0).text()] == [2, 1]
    json.dumps(lay.page)
