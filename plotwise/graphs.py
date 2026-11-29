"""Graph specs (plain dicts, saved in projects) and their matplotlib rendering."""
import json
import math

import numpy as np

COLORS = ["#000000", "#e41a1c", "#1f4fd8", "#1a9850", "#984ea3", "#ff7f00", "#a65628", "#00a0b0"]
MARKERS = {"square": "s", "circle": "o", "up triangle": "^", "down triangle": "v", "diamond": "D",
           "star": "*", "hexagon": "h", "plus": "+", "cross": "x", "none": ""}
MARKER_CYCLE = ["square", "circle", "up triangle", "down triangle", "diamond", "star", "hexagon", "plus"]
LINESTYLES = {"solid": "-", "dash": "--", "dot": ":", "dash-dot": "-.", "none": ""}
KINDS = ["line", "scatter", "line+symbol", "column", "bar", "area", "histogram", "box", "violin",
         "pie", "bubble", "color map", "contour", "heatmap", "3D scatter", "3D surface"]
NEEDS_Z = {"bubble", "color map", "contour", "heatmap", "3D scatter", "3D surface"}
CMAPS = ["viridis", "plasma", "inferno", "magma", "cividis", "turbo", "coolwarm", "RdBu_r", "jet", "gray"]
LEGEND_LOCS = ["best", "upper right", "upper left", "lower left", "lower right", "center right",
               "upper center", "lower center", "center", "none"]


def new_graph(name, plots, **kw):
    g = {"name": name, "title": "", "plots": plots, "legend": True, "legend_loc": "best",
         "grid": False, "font": 11, "offset": 0.0, "layout": "single", "type": "cartesian",
         "cmap": "viridis", "x": {}, "y": {}, "y2": {}, "texts": [], "reflines": []}
    g.update(kw)
    return g


def _pad(a, n):
    return np.concatenate([a, np.full(max(0, n - len(a)), np.nan)])[:n]


def plot_data(p, books):
    """(x, y, yerr or None, y Column or None) for one plot entry."""
    if "ydata" in p:
        return np.asarray(p["xdata"], float), np.asarray(p["ydata"], float), None, None
    wb = books[p["book"]]
    yc = wb.col(p["y"])
    y = yc.numeric()
    x = wb.col(p["x"]).numeric() if p.get("x") else np.arange(1, len(y) + 1, dtype=float)
    n = min(len(x), len(y))
    e = _pad(wb.col(p["yerr"]).numeric(), n) if p.get("yerr") else None
    return x[:n], y[:n], e, yc


def _extra(p, books, key, n):
    return _pad(books[p["book"]].col(p[key]).numeric(), n) if p.get(key) and "ydata" not in p else None


def fmt_value(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def _labels(p, books, n):
    if "ydata" in p or not p.get("x"):
        return None
    c = books[p["book"]].col(p["x"])
    return [fmt_value(v) for v in c.values[:n]] if c.role == "Label" else None


def grid_xyz(x, y, z, n=200):
    """XYZ columns -> regular grid. Exact reshape when the data already is a grid."""
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[m], y[m], z[m]
    ux, uy = np.unique(x), np.unique(y)
    if len(ux) * len(uy) == len(z) and len(ux) > 1 and len(uy) > 1:
        Z = np.full((len(uy), len(ux)), np.nan)
        Z[np.searchsorted(uy, y), np.searchsorted(ux, x)] = z
        return ux, uy, Z
    if len(z) < 4:
        raise ValueError("needs at least 4 XYZ points")
    from scipy.interpolate import griddata
    gx = np.linspace(x.min(), x.max(), n)
    gy = np.linspace(y.min(), y.max(), n)
    GX, GY = np.meshgrid(gx, gy)
    return gx, gy, griddata((x, y), z, (GX, GY), method="linear")


def _axis_style(ax, fs):
    ax.tick_params(direction="in", top=True, right=True, which="both", labelsize=fs)
    ax.minorticks_on()
    for s in ax.spines.values():
        s.set_linewidth(1.2)


def _apply_axis(ax, cfg, which, default_title, fs):
    getattr(ax, f"set_{which}label")(cfg.get("title") or default_title, fontsize=fs + 1)
    if cfg.get("log"):
        getattr(ax, f"set_{which}scale")("log")
    lo, hi = cfg.get("min"), cfg.get("max")
    if lo is not None or hi is not None:
        getattr(ax, f"set_{which}lim")(lo, hi)


def _draw(ax, p, k, books, g, fig, slot):
    """Draw one plot entry. Returns its y Column (for axis titles) or None."""
    x, y, e, yc = plot_data(p, books)
    n = len(y)
    kind = p.get("kind", "line+symbol")
    color = p.get("color") or COLORS[k % len(COLORS)]
    label = p.get("label") or ((yc.long_name or f"{p['book']} {yc.name}") if yc else "")
    marker = MARKERS.get(p.get("marker") or MARKER_CYCLE[k % len(MARKER_CYCLE)], "s")
    ls = LINESTYLES.get(p.get("linestyle", "solid"), "-")
    lw = float(p.get("linewidth", 2 if kind == "fit" else 1.5))
    ms = float(p.get("size", 6))
    alpha = float(p.get("alpha", 1.0))
    cmap = g.get("cmap", "viridis")
    if g.get("offset") and kind in ("line", "scatter", "line+symbol", "area") and "ydata" not in p:
        y = y + k * float(g["offset"])  # waterfall / stacked offset

    def need_z():
        z = _extra(p, books, "z", n)
        if z is None:
            raise ValueError(f"{kind} needs a Z column")
        return z

    if kind == "band":
        ax.fill_between(x, p["ylo"], p["yhi"], color=color, alpha=0.18, linewidth=0, label=label)
    elif kind in ("line", "scatter", "line+symbol", "fit"):
        ax.plot(x, y, linestyle="" if kind == "scatter" else ls,
                marker="" if kind in ("line", "fit") else marker, color=color, markersize=ms,
                linewidth=lw, alpha=alpha, label=label,
                markerfacecolor="none" if p.get("hollow") else color)
        xe = _extra(p, books, "xerr", n)
        if e is not None or xe is not None:
            ax.errorbar(x, y, yerr=e, xerr=xe, fmt="none", ecolor=color, capsize=3, elinewidth=1)
    elif kind == "area":
        ax.fill_between(x, y, color=color, alpha=0.35 if alpha == 1 else alpha, label=label)
        ax.plot(x, y, color=color, linewidth=lw)
    elif kind in ("column", "bar"):
        labels = _labels(p, books, n)
        pos = np.arange(n, dtype=float) if labels else x
        xs = np.sort(pos[np.isfinite(pos)])
        d = np.diff(xs)
        width = 0.7 * (np.min(d[d > 0]) if (d > 0).any() else 1)
        if kind == "column":
            ax.bar(pos, y, width=width, color=color, edgecolor="black", label=label, alpha=alpha,
                   yerr=e, capsize=3)
            if labels:
                ax.set_xticks(pos, labels)
        else:
            ax.barh(pos, y, height=width, color=color, edgecolor="black", label=label, alpha=alpha,
                    xerr=e, capsize=3)
            if labels:
                ax.set_yticks(pos, labels)
    elif kind == "histogram":
        ax.hist(y[np.isfinite(y)], bins=p.get("bins", "auto"), color=color, edgecolor="black",
                alpha=alpha, label=label)
    elif kind in ("box", "violin"):
        v = y[np.isfinite(y)]
        pos = slot()
        if kind == "box":
            ax.boxplot([v], positions=[pos], widths=0.5, patch_artist=True,
                       boxprops={"facecolor": color, "alpha": 0.5}, medianprops={"color": "black"})
        elif len(v) > 1:
            for b in ax.violinplot([v], positions=[pos], showmedians=True)["bodies"]:
                b.set_facecolor(color)
        ticks = getattr(ax, "_pw_ticks", []) + [(pos, label)]
        ax._pw_ticks = ticks
        ax.set_xticks([t for t, _ in ticks], [lab for _, lab in ticks])
    elif kind == "pie":
        m = np.isfinite(y) & (y > 0)
        labels = _labels(p, books, n) or [fmt_value(v) for v in x]
        ax.pie(y[m], labels=[lab for lab, ok in zip(labels, m) if ok], autopct="%1.1f%%",
               colors=[COLORS[(k + i) % len(COLORS)] for i in range(int(m.sum()))],
               wedgeprops={"edgecolor": "white"})
        ax.set_aspect("equal")
    elif kind == "bubble":
        zs = np.abs(need_z())
        ax.scatter(x, y, s=20 + 600 * zs / (np.nanmax(zs) or 1), color=color, alpha=0.5,
                   edgecolors="black", label=label)
    elif kind == "color map":
        sc = ax.scatter(x, y, c=need_z(), cmap=cmap, s=ms * 6, label=label)
        fig.colorbar(sc, ax=ax, label=books[p["book"]].col(p["z"]).label())
    elif kind in ("contour", "heatmap"):
        gx, gy, Z = grid_xyz(x, y, need_z())
        if kind == "contour":
            lv = int(p.get("levels", 12))
            cs = ax.contourf(gx, gy, Z, levels=lv, cmap=cmap)
            ax.contour(gx, gy, Z, levels=lv, colors="black", linewidths=0.4)
        else:
            cs = ax.pcolormesh(gx, gy, Z, cmap=cmap, shading="auto")
        fig.colorbar(cs, ax=ax, label=books[p["book"]].col(p["z"]).label())
    elif kind == "3D scatter":
        ax.scatter(x, y, need_z(), color=color, s=ms * 4, label=label, depthshade=True)
    elif kind == "3D surface":
        gx, gy, Z = grid_xyz(x, y, need_z(), 80)
        GX, GY = np.meshgrid(gx, gy)
        surf = ax.plot_surface(GX, GY, Z, cmap=cmap, linewidth=0, antialiased=True)
        fig.colorbar(surf, ax=ax, shrink=0.6)
    else:
        raise ValueError(f"unknown plot type {kind}")
    return yc


def render_graph(fig, g, books):
    """Draw a graph spec into a matplotlib figure. A bad plot is reported, never fatal."""
    fig.clear()
    fs = float(g.get("font", 11))
    plots = g["plots"]
    kinds = {p.get("kind", "line+symbol") for p in plots}
    is3d = any(k.startswith("3D") for k in kinds)
    polar = g.get("type") == "polar" and not is3d
    data_idx = [i for i, p in enumerate(plots) if "ydata" not in p]
    stack = g.get("layout") == "stack" and not is3d and not polar and len(data_idx) > 1
    if stack:
        axes = list(fig.subplots(len(data_idx), 1, sharex=True, squeeze=False)[:, 0])
        fig.subplots_adjust(hspace=0)
    else:
        axes = [fig.add_subplot(111, projection="3d" if is3d else ("polar" if polar else None))]
    if not (is3d or polar):
        for a in axes:
            _axis_style(a, fs)
    ax, ax2 = axes[0], None
    titles, errors = {}, []
    slots = iter(range(1, 10 ** 6))
    for k, p in enumerate(plots):
        if stack:
            panel = p.get("panel", data_idx.index(k) if k in data_idx else 0)
            target = axes[min(panel, len(axes) - 1)]
        elif p.get("axis") == "right" and not (is3d or polar):
            if ax2 is None:
                ax2 = ax.twinx()
                ax2.tick_params(direction="in", which="both", labelsize=fs)
            target = ax2
        else:
            target = ax
        try:
            yc = _draw(target, p, k, books, g, fig, lambda: next(slots))
        except KeyError:
            continue  # its workbook or column was deleted
        except Exception as ex:  # one bad plot must not blank the graph
            errors.append(f"{p.get('label') or p.get('y', '?')}: {ex}")
            continue
        if yc is not None:
            wb = books[p["book"]]
            if stack:
                target.set_ylabel(yc.label(), fontsize=fs + 1)
            titles.setdefault("y2" if target is ax2 else "y", yc.label())
            for key in ("x", "z"):
                if p.get(key):
                    titles.setdefault(key, wb.col(p[key]).label())
    if "pie" not in kinds and not polar:
        _apply_axis(axes[-1], g.get("x", {}), "x", titles.get("x", "X"), fs)
        if not stack:
            _apply_axis(ax, g.get("y", {}), "y", titles.get("y", "Y"), fs)
        if ax2 is not None:
            _apply_axis(ax2, g.get("y2", {}), "y", titles.get("y2", "Y2"), fs)
        if is3d:
            ax.set_zlabel(titles.get("z", "Z"), fontsize=fs + 1)
    if g.get("grid"):
        for a in axes:
            a.grid(True, which="major", alpha=0.35)
    for r in g.get("reflines", []):
        try:
            v = float(r["value"])
        except (KeyError, TypeError, ValueError):
            continue
        (ax.axvline if r.get("axis") == "x" else ax.axhline)(
            v, color=r.get("color", "#777777"), linestyle="--", linewidth=1)
    for t in g.get("texts", []):
        try:
            ax.text(float(t["x"]), float(t["y"]), t["text"], transform=ax.transAxes,
                    fontsize=float(t.get("size", fs)), color=t.get("color", "black"))
        except (KeyError, TypeError, ValueError):
            continue
    if g.get("title"):
        axes[0].set_title(g["title"], fontsize=fs + 2)
    loc = g.get("legend_loc", "best")
    if g.get("legend", True) and loc != "none" and "pie" not in kinds:
        for a in (axes if stack else [ax]):
            h, lab = a.get_legend_handles_labels()
            if a is ax and ax2 is not None:
                h2, l2 = ax2.get_legend_handles_labels()
                h, lab = h + h2, lab + l2
            if h:
                a.legend(h, lab, frameon=False, loc=loc, fontsize=fs)
    if errors:
        fig.text(0.01, 0.01, "Not drawn: " + "; ".join(errors), color="#c00000", fontsize=8)
    # tight layout re-runs on every draw so resizing never clips labels; stacked panels keep zero gap
    fig.set_layout_engine(None if stack else "tight")
    return ax, ax2


TEMPLATE_KEYS = ("legend", "legend_loc", "grid", "font", "offset", "layout", "type", "cmap", "x", "y", "y2")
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
