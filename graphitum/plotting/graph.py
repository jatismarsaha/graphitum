"""Graph specs: plain JSON-serialisable dicts saved inside projects, plus templates."""
import json
import re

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


TEMPLATE_KEYS = ("palette", "size", "legend", "legend_loc", "legend_xy", "legend_frame", "grid", "font", "font_family",
                 "ticks", "minor", "tick_len", "tick_width", "axis_width", "frame", "layout", "type", "cmap", "x", "y", "y2")
AXES = ("x", "y", "y2", "x2")
# Only the look of an axis goes into a template. Titles, ranges, tick steps and breaks are in data units
# and belong to the data, so a template made on one graph never mislabels another.
AXIS_STYLE_KEYS = ("scale", "log", "minor_n", "format", "decimals", "reverse")
PLOT_STYLE_KEYS = ("color", "marker", "linestyle", "linewidth", "size", "kind", "hollow", "capsize", "errwidth")


def style_of(g):
    """A graph's look without its data: what a template stores."""
    t = {k: g[k] for k in TEMPLATE_KEYS if k in g}
    for a in AXES:
        if isinstance(g.get(a), dict):
            t[a] = {k: v for k, v in g[a].items() if k in AXIS_STYLE_KEYS}
    t["plot_styles"] = [{k: p[k] for k in PLOT_STYLE_KEYS if k in p} for p in g["plots"] if "ydata" not in p]
    return json.loads(json.dumps(t))


def apply_style(g, t):
    """Apply a template. Older template files carry axis titles and ranges: those are ignored."""
    if not isinstance(t, dict):
        raise ValueError("a template is a JSON object of style settings")
    for k in TEMPLATE_KEYS:
        if k in t and k not in AXES:
            g[k] = json.loads(json.dumps(t[k]))
    for a in AXES:
        if isinstance(t.get(a), dict):
            keep = {k: v for k, v in (g.get(a) or {}).items() if k not in AXIS_STYLE_KEYS}
            g[a] = dict(keep, **{k: json.loads(json.dumps(v)) for k, v in t[a].items() if k in AXIS_STYLE_KEYS})
    for p, s in zip([p for p in g["plots"] if "ydata" not in p], t.get("plot_styles", [])):
        p.update({k: v for k, v in s.items() if k in PLOT_STYLE_KEYS})


def size_inches(text, dpi=300):
    """'8.9 x 6.5 cm', '1050 x 780 px' or '3.5 x 2.6 in' (cm when no unit) -> (width, height) in inches.
    Raises ValueError for text that is not a size, or sizes no export can use."""
    m = re.fullmatch(r"\s*([\d.]+)\s*[x×*,]\s*([\d.]+)\s*(cm|in|px)?\s*", str(text).lower())
    try:
        w, h = float(m.group(1)), float(m.group(2))
    except (AttributeError, ValueError):
        raise ValueError(f"Type a size like 8.9 x 6.5 cm, 1050 x 780 px or 3.5 x 2.6 in (got '{text}').") from None
    per_inch = {"in": 1.0, "cm": 2.54, "px": float(dpi)}[m.group(3) or "cm"]
    w, h = w / per_inch, h / per_inch
    if not (0.5 <= w <= 60 and 0.5 <= h <= 60):
        raise ValueError(f"A figure must be between 0.5 and 60 inches on each side (got {w:.2f} x {h:.2f} in).")
    return w, h
