import numpy as np
import pytest
from matplotlib.figure import Figure

from graphitum import core
from graphitum import plotting as graphs
from graphitum.analysis import fitting, optics, peaks, signal, stats


class _NS:  # one name for the analysis functions the tests below use
    def __getattr__(self, k):
        for mod in (signal, peaks, stats, optics):
            if hasattr(mod, k):
                return getattr(mod, k)
        raise AttributeError(k)


an = _NS()

RNG = np.random.default_rng(3)


def test_math_tools():
    x = np.linspace(0, np.pi, 400)
    _, cum, total = an.integrate(x, np.sin(x))
    assert abs(total - 2) < 1e-4
    xs, d = an.differentiate(x, np.sin(x))
    assert np.allclose(d[5:-5], np.cos(xs[5:-5]), atol=1e-3)
    noisy = np.sin(x) + RNG.normal(0, 0.05, x.size)
    for m in ("Savitzky-Golay", "Adjacent Average", "FFT Filter"):
        assert np.std(an.smooth(noisy, m, 21) - np.sin(x)) < 0.04, m
    assert an.smooth([1.0, np.nan, 3.0, 4.0, 5.0], window=3)[1] == pytest.approx(2.0, abs=0.5)
    assert np.nanmax(an.normalize([1, 2, 4])) == 1
    assert an.normalize([1, 2, 3], "Range 0-1").tolist() == [0, 0.5, 1]
    assert np.allclose(an.interpolate([0, 1, 2], [0, 10, 20], [0.5, 1.5]), [5, 15])
    f, amp = an.fft(np.arange(1000) * 0.01, np.sin(2 * np.pi * 5 * np.arange(1000) * 0.01))
    assert abs(f[np.argmax(amp)] - 5) < 0.2


def test_baselines_and_peaks():
    x = np.linspace(0, 100, 1000)
    base = 2 + 0.03 * x
    peaks = 10 * np.exp(-((x - 30) ** 2) / (2 * 2 ** 2)) + 6 * np.exp(-((x - 70) ** 2) / (2 * 3 ** 2))
    y = base + peaks + RNG.normal(0, 0.05, x.size)
    for b in (an.baseline_als(y, 1e6, 0.001), an.baseline_poly(x, y, 1)):
        assert np.median(np.abs(b - base)) < 0.3
    found = an.find_peaks(x, y - an.baseline_als(y, 1e6, 0.001))
    assert [round(p["center"]) for p in found] == [30, 70]
    assert abs(found[0]["fwhm"] - 2.3548 * 2) < 0.4
    for shape in ("Gauss", "Lorentz", "Voigt"):
        r = an.multipeak_fit(x, y - base, shape)
        assert [round(p["center"]) for p in r["peaks"]] == [30, 70], shape
        assert r["R2"] > 0.97, shape
    r = an.multipeak_fit(x, y - base, "Gauss")
    assert abs(r["peaks"][0]["area"] - 10 * 2 * np.sqrt(2 * np.pi)) / 50 < 0.05
    assert abs(r["peaks"][0]["fwhm"] - 4.71) < 0.1
    with pytest.raises(ValueError):
        an.multipeak_fit(x, np.zeros_like(x))


def test_tauc_band_gap():
    eg = 1.55  # direct gap: (A hv)^2 is linear in hv above Eg
    wl = np.linspace(500, 1000, 600)
    hv = 1239.84193 / wl
    A = np.sqrt(np.clip(hv - eg, 0, None)) / hv
    h, t = an.tauc(wl, A, 2)
    gap, _, _ = an.tauc_gap(h, t, 1.7, 2.2)
    assert abs(gap - eg) < 0.01


def test_statistics():
    a = RNG.normal(10, 1, 200)
    b = RNG.normal(10.5, 1, 200)
    d = an.descriptive(a)
    assert d["N"] == 200 and abs(d["Mean"] - 10) < 0.3 and "Kurtosis" in d
    assert an.normality(a)["p"] > 0.01
    assert an.ttest_two(a, b)["p"] < 0.01
    assert an.ttest_paired(a, a + 0.1 + RNG.normal(0, 0.01, 200))["p"] < 1e-6
    assert an.ttest_one(a, 10)["p"] > 0.001
    r = an.anova_oneway([a, b, a + 2])
    assert r["p"] < 1e-10 and len(r["tukey"]) == 3
    assert an.correlation(a, 2 * a + 1)["Pearson r"] == pytest.approx(1)
    c, n, _ = an.frequency(a, 10)
    assert n.sum() == 200 and len(c) == 10
    with pytest.raises(ValueError):
        an.anova_oneway([[1.0], [2.0]])


@pytest.mark.parametrize("name", ["Linear", "Gauss", "GaussAmp", "Lorentz", "Voigt", "ExpDecay1", "ExpDecay2",
                                  "ExpGrow1", "Boltzmann", "Logistic", "Hill", "Sine", "LogNormal", "Power"])
def test_every_builtin_model_fits_its_own_curve(name):
    f, names, guess, _ = fitting.FITS[name]
    x = np.linspace(0.5, 10, 300)
    true = {"Linear": [1, 2], "Gauss": [1, 5, 1.2, 8], "GaussAmp": [1, 5, 0.6, 4], "Lorentz": [0.5, 4, 0.8, 3],
            "Voigt": [0.2, 5, 3, 0.8, 0.6], "ExpDecay1": [2, 10, 3], "ExpDecay2": [1, 6, 0.8, 4, 5],
            "ExpGrow1": [1, 0.5, 3], "Boltzmann": [1, 9, 5, 0.7], "Logistic": [1, 9, 4, 3],
            "Hill": [1, 9, 4, 3], "Sine": [1, 2, 0.5, 1.7], "LogNormal": [0.1, 5, 3, 0.4],
            "Power": [2, 1.5]}[name]
    y = f(x, *true) + RNG.normal(0, 0.005, x.size)
    r = fitting.fit(name, x, y)
    assert r["R2"] > 0.999, (name, r["values"])


def test_fixed_bounds_range_custom_and_band():
    x = np.linspace(0, 10, 200)
    y = 3 + 7 * np.exp(-x / 2) + RNG.normal(0, 0.02, x.size)
    r = fitting.fit("ExpDecay1", x, y, fixed={"y0": 3})
    assert r["values"][0] == 3 and r["errors"][0] == 0 and abs(r["values"][2] - 2) < 0.05
    r = fitting.fit("ExpDecay1", x, y, bounds={"t1": (2.5, 5)})
    assert 2.5 <= r["values"][2] <= 5
    r = fitting.fit("Custom", x, y, expr="c + a*exp(-x/t)", params=["c", "a", "t"], p0=[1, 5, 1])
    assert abs(r["values"][2] - 2) < 0.05
    r = fitting.fit("Linear", x, np.where(x < 5, 2 * x, 100.0), xrange=(0, 4.9))
    assert abs(r["values"][1] - 2) < 1e-9
    r = fitting.fit("Linear", x, 1 + 2 * x + RNG.normal(0, 0.1, x.size))
    band = r["band"](x)
    assert np.all(band > 0) and band.mean() < 0.05
    with pytest.raises(ValueError):
        fitting.fit("Custom", x, y, expr="a*x", params=["x"])
    with pytest.raises(ValueError):
        fitting.fit("Linear", x, y, fixed={"a": 1, "b": 2})
    with pytest.raises(SyntaxError):
        fitting.custom_model("a*(x", ["a"])


@pytest.mark.parametrize("kind", graphs.KINDS)
def test_every_plot_type_renders(kind):
    wb = core.Workbook("B", 0)
    n = 64
    gx, gy = np.meshgrid(np.arange(8.0), np.arange(8.0))
    wb.add_column("X").values = list(gx.ravel())
    wb.add_column("Y").values = list(gy.ravel() + RNG.normal(0, 0.1, n) + 1)
    wb.add_column("Z").values = list(np.sin(gx.ravel()) * np.cos(gy.ravel()))
    g = graphs.new_graph("G", [{"book": "B", "x": "A", "y": "B", "z": "C", "kind": kind}],
                         grid=True, texts=[{"text": "hi", "x": 0.1, "y": 0.9}],
                         reflines=[{"axis": "y", "value": 2}])
    fig = Figure()
    graphs.render_graph(fig, g, {"B": wb})
    fig.canvas.draw()
    assert not any("Not drawn" in t.get_text() for t in fig.texts), kind


def test_layouts_offsets_polar_and_templates():
    wb = core.Workbook("B", 0)
    wb.add_column("X").values = list(np.linspace(0, 6, 50))
    for k in range(3):
        wb.add_column("Y").values = list(np.sin(np.linspace(0, 6, 50) + k))
    plots = [{"book": "B", "x": "A", "y": c, "kind": "line"} for c in "BCD"]
    for kw in ({"layout": "stack"}, {"offset": 1.5}, {"type": "polar"}):
        fig = Figure()
        graphs.render_graph(fig, graphs.new_graph("G", [dict(p) for p in plots], **kw), {"B": wb})
        fig.canvas.draw()
    g = graphs.new_graph("G", [dict(p) for p in plots], grid=True, font=14)
    g["plots"][0]["color"] = "#123456"
    t = graphs.style_of(g)
    h = graphs.new_graph("H", [dict(p) for p in plots])
    graphs.apply_style(h, t)
    assert h["grid"] and h["font"] == 14 and h["plots"][0]["color"] == "#123456"


def test_bad_plot_is_reported_not_fatal():
    wb = core.Workbook("B", 2)
    wb.columns[0].values, wb.columns[1].values = [1, 2], [3, 4]
    g = graphs.new_graph("G", [{"book": "B", "x": "A", "y": "B", "kind": "contour"},
                               {"book": "B", "x": "A", "y": "B", "kind": "line"}])
    fig = Figure()
    graphs.render_graph(fig, g, {"B": wb})
    assert any("Not drawn" in t.get_text() for t in fig.texts)


def test_aic_bic_prediction_and_residuals():
    x = np.linspace(0, 10, 400)  # own seed and many points: BIC's verdict must not depend on test order
    y = 1 + 2 * x + np.random.default_rng(42).normal(0, 0.3, x.size)
    r1 = fitting.fit("Linear", x, y)
    r3 = fitting.fit("Polynomial", x, y, order=5)
    assert r1["BIC"] < r3["BIC"]  # the simpler true model wins on BIC
    assert np.all(r1["prediction"](x) > r1["band"](x))
    assert len(r1["residuals"]) == 400 and abs(np.mean(r1["residuals"])) < 0.1
    assert "AIC" in fitting.fit_report(r1)


def test_new_stats_and_signal():
    rng = np.random.default_rng(5)
    a = np.repeat(["lo", "hi"], 40)
    b = np.tile(np.repeat(["p", "q"], 20), 2)
    v = (a == "hi") * 3.0 + rng.normal(0, 0.5, 80)
    rows = {r["source"]: r for r in stats.anova_twoway(v, a, b)}
    assert rows["Factor A"]["p"] < 1e-10 and rows["Factor B"]["p"] > 0.001
    m = stats.correlation_matrix([v, 2 * v, -v])
    assert np.allclose(m[0], [1, 1, -1])
    x = np.linspace(0, 10, 500)
    base = signal.baseline_anchors(x, 0.5 * x + np.exp(-((x - 5) ** 2) * 4), [0, 2, 8, 10])
    assert abs(base[250] - 2.5) < 0.05
    f, pxx = signal.power_spectrum(np.arange(2000) * 0.001, np.sin(2 * np.pi * 50 * np.arange(2000) * 0.001))
    assert abs(f[np.argmax(pxx)] - 50) < 1


def test_scales_fonts_insets_residuals_matrix_and_layout_page(tmp_path):
    wb = core.Workbook("B", 0)
    wb.add_column("X").values = list(np.linspace(1, 10, 50))
    wb.add_column("Y").values = list(np.exp(np.linspace(1, 10, 50) / 3))
    p = {"book": "B", "sheet": "Sheet1", "x": "A", "y": "B", "kind": "line"}
    for scale in graphs.SCALES:
        g = graphs.new_graph("G", [dict(p)], font_family="DejaVu Serif", ticks="out", minor=False,
                             x={"scale": scale}, y={"scale": scale},
                             insets=[{"plots": [dict(p)], "x": {"min": 2, "max": 4}}])
        fig = Figure()
        graphs.render_graph(fig, g, {"B": wb})
        fig.canvas.draw()
        assert not any("Not drawn" in t.get_text() for t in fig.texts), scale
    g = graphs.new_graph("R", [dict(p), {"xdata": [1, 2], "ydata": [0.1, -0.1], "kind": "scatter",
                                         "residual": True}], layout="residuals")
    fig = Figure()
    graphs.render_graph(fig, g, {"B": wb})
    assert len(fig.axes) == 2 and fig.axes[1].get_ylabel() == "Residual"
    m = core.Matrix("M", np.outer(np.arange(5), np.arange(6)), 0, 5, 0, 4)
    for kind in graphs.MATRIX_KINDS:
        fig = Figure()
        graphs.render_graph(fig, graphs.new_graph("M", [{"matrix": "M", "kind": kind}]), {}, {"M": m})
        fig.canvas.draw()
    page = graphs.new_page("L", ["G", "R", "gone"], cols=2)
    for ext in ("png", "svg", "pdf", "eps"):
        out = tmp_path / f"page.{ext}"
        graphs.export_page(page, {"G": g, "R": g}, {"B": wb}, str(out), dpi=150)
        assert out.stat().st_size > 1000, ext


@pytest.mark.parametrize("size", [(4.5, 3.2), (9, 6)])
def test_panel_layouts_never_clip_axis_titles(size):
    """Found on a real Mac: small windows cut off the x title under a residuals panel."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    wb = core.Workbook("B", 0)
    wb.add_column("X").values = list(np.linspace(400, 800, 50))
    wb.add_column("Y").values = list(np.sin(np.linspace(0, 6, 50)))
    for layout, extra in (("residuals", [{"xdata": [400, 800], "ydata": [0.1, -0.1], "kind": "scatter",
                                         "residual": True}]), ("stack", [])):
        plots = [{"book": "B", "x": "A", "y": "B", "kind": "line"}, {"book": "B", "x": "A", "y": "B"}] + extra
        fig = Figure(figsize=size, dpi=100)
        FigureCanvasAgg(fig)
        graphs.render_graph(fig, graphs.new_graph("G", plots, layout=layout), {"B": wb})
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        assert fig.axes[-1].xaxis.label.get_window_extent(r).y0 >= 0, layout
        assert fig.axes[0].yaxis.label.get_window_extent(r).x0 >= 0, layout


def test_milestone7_geometry_is_correct():
    """Ternary points land where the fractions say; wind-rose sectors add up to 100%."""
    wb = core.Workbook("T", 0)
    wb.add_column("X").values = [1, 0, 0, 1]
    wb.add_column("Y").values = [0, 1, 0, 1]
    wb.add_column("Z").values = [0, 0, 1, 2]
    fig = Figure()
    graphs.render_graph(fig, graphs.new_graph("G", [{"book": "T", "x": "A", "y": "B", "z": "C", "kind": "ternary"}]),
                        {"T": wb})
    xs, ys = next(ln for ln in fig.axes[0].get_lines() if ln.get_marker() not in ("None", "")).get_data()
    h = np.sqrt(3) / 2
    assert np.allclose(xs, [0, 1, 0.5, 0.25 + 0.5 / 2]) and np.allclose(ys, [0, 0, h, 0.5 * h])
    rng = np.random.default_rng(2)
    wb2 = core.Workbook("W", 0)
    wb2.add_column("X").values = list(rng.uniform(0, 360, 500))
    wb2.add_column("Y").values = list(rng.gamma(2, 2, 500))
    fig = Figure()
    graphs.render_graph(fig, graphs.new_graph("G", [{"book": "W", "x": "A", "y": "B", "kind": "wind rose"}]),
                        {"W": wb2})
    heights = sum(p.get_height() for p in fig.axes[0].patches)
    assert abs(heights - 100) < 1e-6
    g = graphs.new_graph("G", [{"book": "W", "x": "A", "y": "B", "kind": "line"},
                               {"book": "W", "x": "A", "y": "B", "kind": "scatter", "axis": "top"}],
                         legend_xy=[0.1, 0.9])
    fig = Figure()
    graphs.render_graph(fig, g, {"W": wb2})
    assert len(fig.axes) == 2 and fig.axes[0].get_legend() is not None


def test_y_axis_break_splits_the_range():
    wb = core.Workbook("B", 0)
    wb.add_column("X").values = [1, 2, 3, 4, 5]
    wb.add_column("Y").values = [1, 2, 3, 95, 100]
    g = graphs.new_graph("G", [{"book": "B", "x": "A", "y": "B", "kind": "line+symbol"}], y={"break": [5, 90]})
    fig = Figure()
    graphs.render_graph(fig, g, {"B": wb})
    top, bot = fig.axes[:2]
    assert top.get_ylim()[0] == 90 and top.get_ylim()[1] >= 100
    assert bot.get_ylim()[1] == 5 and bot.get_ylim()[0] <= 1
    assert top.get_legend() is not None and len(top.get_legend().get_texts()) == 1  # no duplicate entry
    g["y"]["break"] = [9, 3]  # invalid (reversed) breaks are ignored, not fatal
    fig = Figure()
    graphs.render_graph(fig, g, {"B": wb})
    assert len(fig.axes) == 1


@pytest.mark.parametrize("name", sorted(__import__("graphitum.analysis.fitlib", fromlist=["LIB"]).LIB))
def test_library_model_recovers_its_example(name):
    from graphitum.analysis.fitlib import LIB
    cat, f, names, g, form, ex, xr = LIB[name]
    x = np.geomspace(*xr, 300) if name == "DebyeRelax" else np.linspace(*xr, 300)
    y = f(x, *ex)
    rng = np.random.default_rng(__import__('zlib').crc32(name.encode()))  # same seed every run, on every machine
    y = y + rng.normal(0, 1e-3 * np.ptp(y), x.size)
    r = fitting.fit(name, x, y)
    assert r["R2"] > 0.995, (name, r["values"])
    assert len(ex) == len(names) and cat in __import__("graphitum.analysis.fitlib", fromlist=["CATEGORIES"]).CATEGORIES
