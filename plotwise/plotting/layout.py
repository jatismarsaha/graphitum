"""Layout pages: several graphs on one publication figure, labelled (a), (b), (c)..."""
import math
import string

from matplotlib.figure import Figure

from .render import render_graph


def new_page(name, graph_names, cols=None, width=7.0, height=None, labels=True):
    n = max(1, len(graph_names))
    cols = cols or (1 if n == 1 else 2)
    rows = math.ceil(n / cols)
    return {"name": name, "rows": rows, "cols": cols, "width": float(width),
            "height": float(height or width * 0.78 * rows / cols), "cells": list(graph_names),
            "labels": labels}


def render_page(fig, page, specs, books, matrices=None):
    """Draw every graph of a page into one figure. specs: {graph name: spec}."""
    fig.clear()
    rows, cols = max(1, int(page["rows"])), max(1, int(page["cols"]))
    subs = fig.subfigures(rows, cols, squeeze=False)
    for i, name in enumerate(page["cells"][:rows * cols]):
        sf = subs[i // cols][i % cols]
        spec = specs.get(name)
        if spec is None:
            sf.text(0.5, 0.5, f"{name} was deleted", ha="center", color="#c00000")
            continue
        # panels are small: scale the text down so labels and legends keep clear of the data
        render_graph(sf, dict(spec, font=min(float(spec.get("font", 11)), 7.5)), books, matrices)
        # fixed margins per panel: matplotlib's constrained layout divides by zero on gap-free panels
        sf.subplots_adjust(left=0.17, right=0.95, bottom=0.16, top=0.9)
        if page.get("labels", True):
            sf.text(0.01, 0.99, f"({string.ascii_lowercase[i % 26]})", fontsize=13, fontweight="bold", va="top")


def export_page(page, specs, books, path, dpi=600, matrices=None):
    fig = Figure(figsize=(page["width"], page["height"]))
    render_page(fig, page, specs, books, matrices)
    fig.savefig(path, dpi=dpi)
