"""Graph specs and Matplotlib rendering. No Qt."""
from .graph import (CMAPS, COLORS, DISTRIBUTION_KINDS, FIGURE_SIZES, PALETTES, FONTS, KINDS, LAYOUTS, LEGEND_LOCS, LINESTYLES, MARKER_CYCLE, MARKERS,
                    MATRIX_KINDS, NEEDS_Z, SCALES, apply_style, axis_scale, new_graph, style_of)
from .layout import export_page, new_page, render_page
from .render import column, fmt_value, grid_xyz, plot_data, render_graph

EXPORT_FILTER = ("PNG 300 dpi (*.png);;PNG 600 dpi (*.png);;TIFF 600 dpi (*.tif);;SVG vector (*.svg);;"
                 "PDF vector (*.pdf);;EPS vector (*.eps)")

__all__ = ["CMAPS", "COLORS", "DISTRIBUTION_KINDS", "FONTS", "KINDS", "LAYOUTS", "LEGEND_LOCS", "LINESTYLES", "MARKER_CYCLE",
           "MARKERS", "MATRIX_KINDS", "NEEDS_Z", "SCALES", "apply_style", "axis_scale", "new_graph",
           "style_of", "export_page", "new_page", "render_page", "column", "fmt_value", "grid_xyz",
           "plot_data", "render_graph", "EXPORT_FILTER"]
