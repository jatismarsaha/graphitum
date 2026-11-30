"""Graph specs: plain JSON-serialisable dicts saved inside projects, plus templates."""
import json

COLORS = ["#000000", "#e41a1c", "#1f4fd8", "#1a9850", "#984ea3", "#ff7f00", "#a65628", "#00a0b0"]
# Okabe & Ito (2008): distinguishable with every common form of colour blindness
PALETTES = {"classic": COLORS,
            "colour-blind safe": ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"],
            "greyscale": ["#000000", "#555555", "#888888", "#aaaaaa", "#333333", "#777777", "#999999", "#bbbbbb"]}
# Common journal figure widths (inches); height keeps a 4:3 shape
FIGURE_SIZES = {"Screen (fit window)": None, "Single column (3.5 in / 8.9 cm)": (3.5, 2.6),
                "1.5 column (5.5 in / 14 cm)": (5.5, 4.1), "Double column (7.2 in / 18.3 cm)": (7.2, 5.0),
                "Slide 16:9 (10 x 5.6 in)": (10.0, 5.6)}
MARKERS = {"square": "s", "circle": "o", "up triangle": "^", "down triangle": "v", "diamond": "D",
           "star": "*", "hexagon": "h", "plus": "+", "cross": "x", "none": ""}
MARKER_CYCLE = ["square", "circle", "up triangle", "down triangle", "diamond", "star", "hexagon", "plus"]
LINESTYLES = {"solid": "-", "dash": "--", "dot": ":", "dash-dot": "-.", "none": ""}
KINDS = ["line", "scatter", "line+symbol", "column", "bar", "area", "grouped column", "stacked column",
         "stacked area", "error band", "lollipop", "histogram", "box", "violin", "ridgeline", "pie", "bubble",
         "color map", "contour", "heatmap", "vector", "radar", "wind rose", "ternary", "3D scatter", "3D surface",
         "3D bars", "3D waterfall"]
DISTRIBUTION_KINDS = ("box", "violin", "histogram", "ridgeline")
NEEDS_Z = {"bubble", "color map", "contour", "heatmap", "3D scatter", "3D surface", "3D bars", "vector", "ternary"}
MATRIX_KINDS = ["heatmap", "contour", "3D surface"]
CMAPS = ["viridis", "plasma", "inferno", "magma", "cividis", "turbo", "coolwarm", "RdBu_r", "jet", "gray"]
LEGEND_LOCS = ["best", "upper right", "upper left", "lower left", "lower right", "center right",
               "upper center", "lower center", "center", "none"]
SCALES = ["linear", "log10", "ln", "reciprocal"]
FONTS = ["DejaVu Sans", "Arial", "Helvetica", "Times New Roman", "Courier New"]
LAYOUTS = ["single", "stack", "residuals"]


def new_graph(name, plots, **kw):
    g = {"name": name, "title": "", "plots": plots, "legend": True, "legend_loc": "best",
         "grid": False, "font": 11, "font_family": "DejaVu Sans", "ticks": "in", "minor": True,
         "offset": 0.0, "layout": "single", "type": "cartesian", "cmap": "viridis",
         "x": {}, "y": {}, "y2": {}, "texts": [], "reflines": [], "insets": []}
    g.update(kw)
    return g


def axis_scale(cfg):
    """The axis scale, reading the older `log: true` flag too."""
    return cfg.get("scale") or ("log10" if cfg.get("log") else "linear")


TEMPLATE_KEYS = ("palette", "size", "legend", "legend_loc", "legend_xy", "grid", "font", "font_family", "ticks", "minor", "offset",
                 "layout", "type", "cmap", "x", "y", "y2")
PLOT_STYLE_KEYS = ("color", "marker", "linestyle", "linewidth", "size", "kind", "hollow")


def style_of(g):
    """A graph's look without its data: what a template stores."""
    t = {k: g[k] for k in TEMPLATE_KEYS if k in g}
    t["plot_styles"] = [{k: p[k] for k in PLOT_STYLE_KEYS if k in p} for p in g["plots"] if "ydata" not in p]
    return json.loads(json.dumps(t))


def apply_style(g, t):
    for k in TEMPLATE_KEYS:
        if k in t:
            g[k] = json.loads(json.dumps(t[k]))
    for p, s in zip([p for p in g["plots"] if "ydata" not in p], t.get("plot_styles", [])):
        p.update({k: v for k, v in s.items() if k in PLOT_STYLE_KEYS})
