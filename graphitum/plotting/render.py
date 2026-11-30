"""Draw a graph spec into a Matplotlib figure (or a sub-figure of a layout page)."""
import math

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.layout_engine import LayoutEngine

from .graph import COLORS, PALETTES, LINESTYLES, MARKER_CYCLE, MARKERS, axis_scale


class PanelLayout(LayoutEngine):
    """Stacked panels: zero gap between panels, outer margins sized in inches from the font,
    re-applied on every draw so small windows never clip the axis titles."""
    _adjust_compatible = True
    _colorbar_gridspec = True

    def __init__(self, fontsize=11, **kw):
        super().__init__(**kw)
        self.fs = float(fontsize) / 72  # points -> inches

    def execute(self, fig):
        w, h = fig.get_size_inches()
        fig.subplots_adjust(left=min(0.4, 5.6 * self.fs / w), right=1 - min(0.2, 1.4 * self.fs / w),
                            bottom=min(0.4, 3.9 * self.fs / h), top=1 - min(0.2, 1.6 * self.fs / h), hspace=0)


def _pad(a, n):
    a = np.asarray(a, float)
    return np.concatenate([a, np.full(max(0, n - len(a)), np.nan)])[:n]


def column(books, p, key):
    """The Column a plot entry refers to (book, optional sheet, column name)."""
    return books[p["book"]].sheet_named(p.get("sheet")).col(p[key])


def plot_data(p, books):
    """(x, y, yerr or None, y Column or None) for one plot entry."""
    if "ydata" in p:
        return np.asarray(p["xdata"], float), np.asarray(p["ydata"], float), None, None
    yc = column(books, p, "y")
    y = yc.numeric()
    x = column(books, p, "x").numeric() if p.get("x") else np.arange(1, len(y) + 1, dtype=float)
    n = min(len(x), len(y))
    e = _pad(column(books, p, "yerr").data, n) if p.get("yerr") else None
    return x[:n], y[:n], e, yc


def _extra(p, books, key, n):
    return _pad(column(books, p, key).data, n) if p.get(key) and "ydata" not in p else None


def fmt_value(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def _labels(p, books, n):
    if "ydata" in p or not p.get("x"):
        return None
    c = column(books, p, "x")
    return [fmt_value(c.get(i)) for i in range(n)] if c.role == "Label" else None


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


def _recip(v):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / np.asarray(v, float)


def _set_scale(ax, which, scale):
    setter = getattr(ax, f"set_{which}scale")
    if scale == "log10":
        setter("log")
    elif scale == "ln":
        setter("log", base=np.e)
    elif scale == "reciprocal":
        setter("function", functions=(_recip, _recip))


def _style_axes(ax, g, fs):
    ax.tick_params(direction=g.get("ticks", "in"), top=True, right=True, which="both", labelsize=fs,
                   labelfontfamily=g.get("font_family", "DejaVu Sans"))
    if g.get("minor", True):
        ax.minorticks_on()
    else:
        ax.minorticks_off()
    for s in ax.spines.values():
        s.set_linewidth(1.2)


def _apply_axis(ax, cfg, which, default_title, fs):
    getattr(ax, f"set_{which}label")(cfg.get("title") or default_title, fontsize=fs + 1)
    _set_scale(ax, which, axis_scale(cfg))
    lo, hi = cfg.get("min"), cfg.get("max")
    if lo is not None or hi is not None:
        getattr(ax, f"set_{which}lim")(lo, hi)


def _draw_matrix(ax, p, matrices, g, fig):
    m = matrices[p["matrix"]]
    gx, gy = m.axes()
    kind, cmap = p.get("kind", "heatmap"), g.get("cmap", "viridis")
    if kind == "3D surface":
        GX, GY = np.meshgrid(gx, gy)
        cs = ax.plot_surface(GX, GY, m.z, cmap=cmap, linewidth=0, antialiased=True)
        fig.colorbar(cs, ax=ax, shrink=0.6)
        return
    if kind == "contour":
        lv = int(p.get("levels", 12))
        cs = ax.contourf(gx, gy, m.z, levels=lv, cmap=cmap)
        ax.contour(gx, gy, m.z, levels=lv, colors="black", linewidths=0.4)
    else:
        cs = ax.pcolormesh(gx, gy, m.z, cmap=cmap, shading="auto")
    fig.colorbar(cs, ax=ax, label=m.long_name or m.name)


def _draw(ax, p, k, books, g, fig, slot, matrices):
    """Draw one plot entry. Returns its y Column (for axis titles) or None."""
    if "matrix" in p:
        _draw_matrix(ax, p, matrices, g, fig)
        return None
    x, y, e, yc = plot_data(p, books)
    n = len(y)
    kind = p.get("kind", "line+symbol")
    pal = PALETTES.get(g.get("palette", "classic"), COLORS)
    color = p.get("color") or pal[k % len(pal)]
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
        ln, = ax.plot(x, y, linestyle="" if kind == "scatter" else ls,
                marker="" if kind in ("line", "fit") else marker, color=color, markersize=ms,
                linewidth=lw, alpha=alpha, label=label, drawstyle="steps-post" if p.get("step") else "default",
                markerfacecolor="none" if p.get("hollow") else color)
        ln._pw_plot = k
        if yc is not None and yc.mask and "ydata" not in p:  # masked points: shown, not used
            rows = sorted(i for i in yc.mask if i < n)
            xr = column(books, p, "x").data[:n] if p.get("x") else np.arange(1, n + 1, dtype=float)
            ax.plot(np.asarray(xr, float)[rows], yc.data[rows], linestyle="", marker="x", color="#e41a1c",
                    markersize=ms + 1, label="_masked")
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
    elif kind in ("grouped column", "stacked column"):
        labels = _labels(p, books, n)
        pos = np.arange(n, dtype=float) if labels else np.asarray(x, float)
        xs = np.sort(pos[np.isfinite(pos)])
        d = np.diff(xs)
        step = np.min(d[d > 0]) if (d > 0).any() else 1.0
        members = [q for q in g["plots"] if q.get("kind") == kind]
        idx, total = members.index(p), len(members)
        yv = np.nan_to_num(y)
        if kind == "grouped column":
            w = 0.8 * step / total
            ax.bar(pos - 0.4 * step + w * (idx + 0.5), yv, width=w, color=color, edgecolor="black",
                   label=label, yerr=e, capsize=2)
        else:
            base = getattr(ax, "_pw_base", {}).get(n, np.zeros(n))
            ax.bar(pos, yv, width=0.7 * step, bottom=base, color=color, edgecolor="black", label=label)
            ax._pw_base = {n: base + yv}
        if labels:
            ax.set_xticks(pos, labels)
    elif kind == "stacked area":
        o = np.argsort(x)
        base = getattr(ax, "_pw_area", {}).get(n, np.zeros(n))
        top = base + np.nan_to_num(y)
        ax.fill_between(x[o], base[o], top[o], color=color, alpha=0.7, label=label, linewidth=0)
        ax._pw_area = {n: top}
    elif kind == "ridgeline":
        from scipy.stats import gaussian_kde
        v = y[np.isfinite(y)]
        pos = slot()
        if len(v) > 1 and np.ptp(v) > 0:
            grid = np.linspace(v.min() - 0.1 * np.ptp(v), v.max() + 0.1 * np.ptp(v), 300)
            dens = gaussian_kde(v)(grid)
            dens = 0.9 * dens / dens.max()
            ax.fill_between(grid, pos, pos + dens, color=color, alpha=0.6, label=label)
            ax.plot(grid, pos + dens, color="black", linewidth=0.8)
        ticks = getattr(ax, "_pw_ticks", []) + [(pos, label)]
        ax._pw_ticks = ticks
        ax.set_yticks([t for t, _ in ticks], [lab for _, lab in ticks])
    elif kind == "vectors":  # arrows from the origin, e.g. PCA loadings
        for xv, yv, lab in zip(x, y, p.get("labels", [""] * n)):
            ax.annotate("", (xv, yv), (0, 0), arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5})
            ax.text(xv * 1.08, yv * 1.08, lab, color=color, fontsize=9, ha="center", va="center")
        ax.plot([], [], color=color, label=label)
    elif kind == "error band":
        o = np.argsort(x)
        ax.plot(x[o], y[o], color=color, linewidth=lw, label=label)
        if e is not None:
            ax.fill_between(x[o], (y - e)[o], (y + e)[o], color=color, alpha=0.2, linewidth=0)
    elif kind == "lollipop":
        ax.vlines(x, 0, y, color=color, linewidth=lw)
        ax.plot(x, y, linestyle="", marker=marker or "o", color=color, markersize=ms, label=label)
    elif kind == "vector":  # X, Y, angle (degrees, Z column), magnitude (second Z column)
        ang = np.deg2rad(need_z())
        mag = _extra(p, books, "m", n)
        mag = np.ones(n) if mag is None else mag
        ax.quiver(x, y, mag * np.cos(ang), mag * np.sin(ang), angles="xy", scale_units="xy", scale=1,
                  color=color, label=label, width=0.004)
    elif kind == "3D bars":
        z = need_z()
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        ux, uy = np.unique(x[ok]), np.unique(y[ok])
        dx = 0.7 * (np.min(np.diff(ux)) if len(ux) > 1 else 1)
        dy = 0.7 * (np.min(np.diff(uy)) if len(uy) > 1 else 1)
        cm = matplotlib.colormaps[cmap]
        zr = np.ptp(z[ok]) or 1
        ax.bar3d(x[ok] - dx / 2, y[ok] - dy / 2, np.zeros(ok.sum()), dx, dy, z[ok],
                 color=cm((z[ok] - z[ok].min()) / zr), shade=True)
    elif kind == "3D waterfall":
        ax.plot(x, np.full(n, float(k)), y, color=color, linewidth=lw, label=label)
        ax.fill_between(x, float(k), y, x, float(k), np.nanmin(y), color=color, alpha=0.15)  # 3D fill (mpl >= 3.10)
    elif kind == "radar":
        labels = _labels(p, books, n) or [fmt_value(v) for v in x]
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ax.plot(np.r_[ang, ang[:1]], np.r_[y, y[:1]], color=color, linewidth=lw, label=label, marker="o")
        ax.fill(np.r_[ang, ang[:1]], np.r_[y, y[:1]], color=color, alpha=0.15)
        ax.set_xticks(ang, labels)
    elif kind == "wind rose":  # X = direction (degrees), Y = speed
        ok = np.isfinite(x) & np.isfinite(y)
        d, v = np.mod(x[ok], 360), y[ok]
        sectors = 16
        width = 2 * np.pi / sectors
        sec = np.floor(((d + 360 / sectors / 2) % 360) / (360 / sectors)).astype(int)
        edges = np.unique(np.quantile(v, [0, 0.25, 0.5, 0.75, 1.0])) if len(v) else np.array([0, 1])
        base = np.zeros(sectors)
        cm = matplotlib.colormaps[cmap]
        for i in range(len(edges) - 1):
            sel = (v >= edges[i]) & ((v < edges[i + 1]) | (i == len(edges) - 2))
            cnt = np.bincount(sec[sel], minlength=sectors) / max(len(v), 1) * 100
            ax.bar(np.arange(sectors) * width, cnt, width=width * 0.95, bottom=base,
                   color=cm(i / max(len(edges) - 2, 1)), edgecolor="white",
                   label=f"{edges[i]:.3g}-{edges[i + 1]:.3g}")
            base += cnt
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
    elif kind == "ternary":  # X, Y, Z = three components; normalised to fractions
        z = need_z()
        tot = x + y + z
        with np.errstate(all="ignore"):
            b, c = y / tot, z / tot
        ax.plot(b + c / 2, c * np.sqrt(3) / 2, linestyle="", marker=marker or "o", color=color,
                markersize=ms, label=label)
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
        fig.colorbar(sc, ax=ax, label=column(books, p, "z").label())
    elif kind in ("contour", "heatmap"):
        gx, gy, Z = grid_xyz(x, y, need_z())
        if kind == "contour":
            lv = int(p.get("levels", 12))
            cs = ax.contourf(gx, gy, Z, levels=lv, cmap=cmap)
            ax.contour(gx, gy, Z, levels=lv, colors="black", linewidths=0.4)
        else:
            cs = ax.pcolormesh(gx, gy, Z, cmap=cmap, shading="auto")
        fig.colorbar(cs, ax=ax, label=column(books, p, "z").label())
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


def _ycols(plots, books):
    out = []
    for p in plots:
        try:
            out.append(column(books, p, "y"))
        except KeyError:
            pass
    return out


def _valid_break(b):
    try:
        lo, hi = (float(v) for v in b)
        return lo < hi
    except (TypeError, ValueError):
        return False


def _finish_break(axes, brk, ytitle, fs):
    """Y-axis break: the upper panel shows values above the gap, the lower one values below it."""
    top, bot = axes
    lo, hi = (float(v) for v in brk)
    tmin, tmax = top.get_ylim()
    top.set_ylim(hi, max(tmax, hi + 1e-12 + abs(hi) * 1e-9))
    bot.set_ylim(min(tmin, lo - 1e-12 - abs(lo) * 1e-9), lo)
    top.spines["bottom"].set_visible(False)
    bot.spines["top"].set_visible(False)
    top.tick_params(bottom=False, which="both")
    bot.tick_params(top=False, which="both")
    kw = {"marker": [(-1, -0.5), (1, 0.5)], "markersize": 10, "linestyle": "none", "color": "k",
          "mec": "k", "mew": 1, "clip_on": False}
    top.plot([0, 1], [0, 0], transform=top.transAxes, **kw)
    bot.plot([0, 1], [1, 1], transform=bot.transAxes, **kw)
    top.set_ylabel("")
    bot.set_ylabel(ytitle, fontsize=fs + 1)
    bot.yaxis.set_label_coords(-0.09, 1.0)


def _ternary_frame(ax, plots, books, fs):
    """Triangle, 10% grid lines and corner labels for a ternary plot (A left, B right, C top)."""
    h = np.sqrt(3) / 2
    ax.plot([0, 1, 0.5, 0], [0, 0, h, 0], color="black", linewidth=1.2)
    for f in np.arange(0.1, 1.0, 0.1):
        for p0, p1 in (((f / 2, f * h), (1 - f / 2, f * h)),               # constant C
                       ((f, 0), (f + (1 - f) / 2, (1 - f) * h)),            # constant B
                       ((1 - f, 0), ((1 - f) / 2, (1 - f) * h))):           # constant A
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#cccccc", linewidth=0.6, zorder=0)
    names = ["A", "B", "C"]
    p = next((q for q in plots if "ydata" not in q), None)
    if p is not None:
        for i, key in enumerate(("x", "y", "z")):
            try:
                names[i] = column(books, p, key).label()
            except KeyError:
                pass
    ax.text(-0.03, -0.05, names[0], ha="right", fontsize=fs)
    ax.text(1.03, -0.05, names[1], ha="left", fontsize=fs)
    ax.text(0.5, h + 0.04, names[2], ha="center", fontsize=fs)
    ax.set_aspect("equal")
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.1, h + 0.12)
    ax.axis("off")


def render_graph(fig, g, books, matrices=None):
    """Draw a graph spec. A bad plot is reported on the canvas, never fatal."""
    with matplotlib.rc_context({"font.family": g.get("font_family", "DejaVu Sans")}):
        return _render(fig, g, books, matrices or {})


def _special(fig, g, books):
    sp = g["special"]
    fs = float(g.get("font", 11))
    if sp["kind"] == "scatter matrix":
        cols = [column(books, p, "y") for p in g["plots"]]
        k = len(cols)
        axes = fig.subplots(k, k, squeeze=False)
        for i in range(k):
            for j in range(k):
                ax = axes[i][j]
                a, b = cols[j].numeric(), cols[i].numeric()
                n = min(len(a), len(b))
                if i == j:
                    v = a[np.isfinite(a)]
                    ax.hist(v, bins="auto", color=COLORS[2], edgecolor="black")
                else:
                    ax.plot(a[:n], b[:n], "o", markersize=3, color=COLORS[(i + j) % len(COLORS)], alpha=0.7)
                ax.tick_params(labelsize=fs - 3, direction="in")
                if i == k - 1:
                    ax.set_xlabel(cols[j].label(), fontsize=fs - 1)
                if j == 0:
                    ax.set_ylabel(cols[i].label(), fontsize=fs - 1)
        fig.set_layout_engine("tight")
        return axes[0][0], None
    if sp["kind"] == "dendrogram":
        from scipy.cluster.hierarchy import dendrogram
        ax = fig.add_subplot(111)
        dendrogram(np.asarray(sp["linkage"], float), labels=sp.get("labels"), ax=ax,
                   color_threshold=sp.get("threshold"))
        ax.set_ylabel("Distance", fontsize=fs + 1)
        ax.tick_params(labelsize=fs - 1)
        fig.set_layout_engine("tight")
        return ax, None
    raise ValueError(f"unknown special graph {sp['kind']}")


def _render(fig, g, books, matrices):
    fig.clear()
    if g.get("special"):
        try:
            return _special(fig, g, books)
        except Exception as ex:  # same rule as plots: report, never crash
            fig.clear()
            fig.text(0.01, 0.01, f"Not drawn: {ex}", color="#c00000", fontsize=8)
            return fig.add_subplot(111), None
    fs = float(g.get("font", 11))
    plots = g["plots"]
    kinds = {p.get("kind", "line+symbol") for p in plots}
    is3d = any(k.startswith("3D") for k in kinds)
    polar = (g.get("type") == "polar" or bool(kinds & {"radar", "wind rose"})) and not is3d
    ternary = kinds == {"ternary"}
    flat = not (is3d or polar)
    data_idx = [i for i, p in enumerate(plots) if "ydata" not in p]
    layout = g.get("layout", "single") if flat else "single"
    if layout == "stack" and len(data_idx) < 2:
        layout = "single"
    if layout == "single" and flat and _valid_break(g.get("y", {}).get("break")):
        layout = "ybreak"
    if layout == "stack":
        axes = list(fig.subplots(len(data_idx), 1, sharex=True, squeeze=False)[:, 0])
        fig.subplots_adjust(hspace=0)
    elif layout == "ybreak":
        gs = fig.add_gridspec(2, 1, hspace=0)
        top = fig.add_subplot(gs[0])
        axes = [top, fig.add_subplot(gs[1], sharex=top)]
        top.tick_params(labelbottom=False)
    elif layout == "residuals":
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0)
        top = fig.add_subplot(gs[0])
        axes = [top, fig.add_subplot(gs[1], sharex=top)]
        top.tick_params(labelbottom=False)
    else:
        axes = [fig.add_subplot(111, projection="3d" if is3d else ("polar" if polar else None))]
    if flat:
        for a in axes:
            _style_axes(a, g, fs)
    ax, ax2 = axes[0], None
    titles, errors = {}, []
    slots = iter(range(1, 10 ** 6))
    for k, p in enumerate(plots):
        if layout == "stack":
            panel = p.get("panel", data_idx.index(k) if k in data_idx else 0)
            target = axes[min(panel, len(axes) - 1)]
        elif layout == "residuals" and p.get("residual"):
            target = axes[1]
        elif p.get("axis") == "top" and flat:  # double-X: a second x axis along the top
            if getattr(ax, "_pw_top", None) is None:
                ax._pw_top = ax.twiny()
                ax._pw_top.tick_params(direction=g.get("ticks", "in"), which="both", labelsize=fs)
            target = ax._pw_top
        elif p.get("axis") == "right" and flat:
            if ax2 is None:
                ax2 = ax.twinx()
                ax2.tick_params(direction=g.get("ticks", "in"), which="both", labelsize=fs)
            target = ax2
        else:
            target = ax
        try:
            yc = _draw(target, p, k, books, g, fig, lambda: next(slots), matrices)
            if layout == "ybreak" and target is ax:  # the same data in the lower panel
                _draw(axes[1], dict(p, label="_nolegend_"), k, books, g, fig, lambda: next(slots), matrices)
        except KeyError:
            continue  # its workbook, sheet, column or matrix was deleted
        except Exception as ex:  # one bad plot must not blank the graph
            errors.append(f"{p.get('label') or p.get('y', '?')}: {ex}")
            continue
        if yc is not None:
            if layout == "stack":
                target.set_ylabel(yc.label(), fontsize=fs + 1)
            titles.setdefault("y2" if target is ax2 else "y", yc.label())
            for key in ("x", "z"):
                if p.get(key):
                    try:
                        titles.setdefault(key, column(books, p, key).label())
                    except KeyError:
                        pass
    if kinds == {"ridgeline"}:
        units = {c.units for c in _ycols(plots, books)}
        titles = {"x": f"Value ({units.pop()})" if len(units) == 1 and "" not in units else "Value", "y": " "}
    elif kinds and kinds <= {"box", "violin"}:  # groups on x, values on y
        units = {c.units for c in _ycols(plots, books)}
        titles = {"x": " ", "y": f"Value ({units.pop()})" if len(units) == 1 and "" not in units else "Value"}
    elif kinds == {"histogram"}:
        cols = _ycols(plots, books)
        titles = {"x": cols[0].label() if len(cols) == 1 else "Value", "y": "Count"}
    if ternary:
        _ternary_frame(ax, plots, books, fs)
    elif "pie" not in kinds and not polar:
        _apply_axis(axes[-1], g.get("x", {}), "x", titles.get("x", "X"), fs)
        if layout != "stack":
            _apply_axis(ax, g.get("y", {}), "y", titles.get("y", "Y"), fs)
        if layout == "ybreak":
            _finish_break(axes, g["y"]["break"], g.get("y", {}).get("title") or titles.get("y", "Y"), fs)
        if layout == "residuals":
            axes[1].set_ylabel("Residual", fontsize=fs)
            axes[1].axhline(0, color="#777777", linewidth=1)
            ax.set_xlabel("")
        if ax2 is not None:
            _apply_axis(ax2, g.get("y2", {}), "y", titles.get("y2", "Y2"), fs)
        if is3d:
            ax.set_zlabel(titles.get("z", "Z"), fontsize=fs + 1)
        top = getattr(ax, "_pw_top", None)
        if top is not None:
            _apply_axis(top, g.get("x2", {}), "x", titles.get("x2", "X2"), fs)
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
            art = ax.text(float(t["x"]), float(t["y"]), t["text"], transform=ax.transAxes,
                          fontsize=float(t.get("size", fs)), color=t.get("color", "black"))
            art._pw_text = g["texts"].index(t)
        except (KeyError, TypeError, ValueError):
            continue
    for ins in g.get("insets", []) if flat else []:
        try:
            iax = ax.inset_axes(ins.get("bounds", [0.58, 0.55, 0.38, 0.38]))
            _style_axes(iax, g, fs - 2)
            for k, p in enumerate(ins.get("plots", [])):
                _draw(iax, p, k, books, g, fig, lambda: next(slots), matrices)
            for which in ("x", "y"):
                cfg = ins.get(which, {})
                _set_scale(iax, which, axis_scale(cfg))
                if cfg.get("min") is not None or cfg.get("max") is not None:
                    getattr(iax, f"set_{which}lim")(cfg.get("min"), cfg.get("max"))
        except Exception as ex:
            errors.append(f"inset: {ex}")
    if g.get("title"):
        axes[0].set_title(g["title"], fontsize=fs + 2)
    loc = g.get("legend_loc", "best")
    if g.get("legend", True) and loc != "none" and "pie" not in kinds:
        for a in (axes if layout == "stack" else [ax]):
            h, lab = a.get_legend_handles_labels()
            if a is ax and ax2 is not None:
                h2, l2 = ax2.get_legend_handles_labels()
                h, lab = h + h2, lab + l2
            if h:
                xy = g.get("legend_xy")
                a.legend(h, lab, frameon=False, fontsize=fs,
                         loc="upper left" if xy else loc, bbox_to_anchor=tuple(xy) if xy else None)
    if errors:
        fig.text(0.01, 0.01, "Not drawn: " + "; ".join(errors), color="#c00000", fontsize=8)
    if isinstance(fig, Figure):
        # tight layout re-runs on every draw so resizing never clips labels; panels keep zero gap
        fig.set_layout_engine(PanelLayout(fs) if layout in ("stack", "residuals", "ybreak") else "tight")
    return ax, ax2
