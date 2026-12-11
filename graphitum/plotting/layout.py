"""Layout pages: several graphs on one publication figure, labelled (a), (b), (c)...

A page is a plain dict. Sizes are stored in inches ("units" only says how the composer shows them).
Optional keys: "span" {graph name: [columns, rows]}, "label_size" (pt, default 13),
"font" (largest panel text size, default 7.5)."""
import math
import string

from matplotlib.figure import Figure

from .render import render_graph, save_figure


def new_page(name, graph_names, cols=None, width=7.0, height=None, labels=True):
    n = max(1, len(graph_names))
    cols = cols or (1 if n == 1 else 2)
    rows = math.ceil(n / cols)
    return {"name": name, "rows": rows, "cols": cols, "width": float(width),
            "height": float(height or width * 0.78 * rows / cols), "cells": list(graph_names),
            "labels": labels}


def place(cells, cols, span=None):
    """Grid slots, row by row: [(row, col, rows, cols)] per cell. A panel spanning several columns or rows
    takes the first free block that fits; without spans this is the plain row-major grid."""
    span = span or {}
    used, out = set(), []
    for name in cells:
        cs, rs = (span.get(name) or [1, 1])[:2]
        cs, rs = min(cols, max(1, int(cs))), max(1, int(rs))
        i = 0
        while True:
            r, c = divmod(i, cols)
            block = {(r + a, c + b) for a in range(rs) for b in range(cs)}
            if c + cs <= cols and not block & used:
                break
            i += 1
        used |= block
        out.append((r, c, rs, cs))
    return out


def render_page(fig, page, specs, books, matrices=None):
    """Draw every graph of a page into one figure. specs: {graph name: spec}."""
    fig.clear()
    cols = max(1, int(page["cols"]))
    cells = page["cells"]
    slots = place(cells, cols, page.get("span"))
    rows = max([max(1, int(page["rows"]))] + [r + rs for r, _, rs, _ in slots])
    gs = fig.add_gridspec(rows, cols, left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)  # tiles, as subfigures()
    font = float(page.get("font", 7.5))
    for i, (name, (r, c, rs, cs)) in enumerate(zip(cells, slots)):
        sf = fig.add_subfigure(gs[r:r + rs, c:c + cs])
        spec = specs.get(name)
        if spec is None:
            sf.text(0.5, 0.5, f"{name} was deleted", ha="center", color="#c00000")
            continue
        # panels are small: scale the text down so labels and legends keep clear of the data
        render_graph(sf, dict(spec, font=min(float(spec.get("font", 11)), font)), books, matrices)
        # fixed margins per panel: matplotlib's constrained layout divides by zero on gap-free panels
        sf.subplots_adjust(left=0.17, right=0.95, bottom=0.16, top=0.9)
        if page.get("labels", True):
            sf.text(0.01, 0.99, f"({string.ascii_lowercase[i % 26]})", fontsize=float(page.get("label_size", 13)),
                    fontweight="bold", va="top")


def export_page(page, specs, books, path, dpi=600, matrices=None):
    fig = Figure(figsize=(page["width"], page["height"]))
    render_page(fig, page, specs, books, matrices)
    save_figure(fig, path, dpi)
