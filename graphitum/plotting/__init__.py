"""Graph specs and Matplotlib rendering. No Qt."""
import matplotlib

# Journals and editors want real text in vector files: TrueType (Type 42) fonts in PDF/EPS,
# <text> elements in SVG. Set once here, so every export path (graphs, layouts, batch, reports) gets it.
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})

from .graph import (CMAPS, COLORS, DISTRIBUTION_KINDS, FIGURE_SIZES, PALETTES, FONTS, KINDS, LAYOUTS, LEGEND_LOCS, LINESTYLES, MARKER_CYCLE, MARKERS,
                    MATRIX_KINDS, NEEDS_Z, SCALES, apply_style, axis_scale, new_graph, size_inches, style_of)
from .layout import export_page, new_page, render_page
from .render import (FRAMES, TICK_FORMATS, column, export_graph, fmt_value, grid_xyz, markup, plot_data, render_graph,
                     save_figure)

EXPORT_FILTER = ("PNG 300 dpi (*.png);;PNG 600 dpi (*.png);;TIFF 600 dpi, LZW compressed (*.tif);;SVG vector (*.svg);;"
                 "PDF vector (*.pdf);;EPS vector (*.eps)")

__all__ = ["CMAPS", "COLORS", "DISTRIBUTION_KINDS", "FONTS", "KINDS", "LAYOUTS", "LEGEND_LOCS", "LINESTYLES", "MARKER_CYCLE",
           "MARKERS", "MATRIX_KINDS", "NEEDS_Z", "SCALES", "apply_style", "axis_scale", "new_graph",
           "style_of", "export_page", "new_page", "render_page", "column", "fmt_value", "grid_xyz",
           "plot_data", "render_graph", "EXPORT_FILTER", "FRAMES", "TICK_FORMATS", "export_graph", "markup",
           "save_figure", "size_inches"]
