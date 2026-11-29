"""Data model, formulas, fitting, graph rendering and file I/O.

No Qt in this module, so all of it runs (and is tested) headless.
"""
import csv
import io
import json
import math
import os

import numpy as np
from scipy.optimize import curve_fit

ROLES = ["X", "Y", "Z", "yErr", "xErr", "Label"]
META_FIELDS = ("long_name", "units", "comments")


def letter(i):
    """0 -> A, 25 -> Z, 26 -> AA."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def is_num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return True
    try:
        float(str(v).strip())
        return str(v).strip() != ""
    except ValueError:
        return False


def parse_cell(v):
    """Cell text -> float, text, or None for empty."""
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return None if math.isnan(v) else float(v)
    s = str(v).strip()
    if s == "":
        return None
    return float(s) if is_num(s) else s


def _num(v):
    return float(v) if is_num(v) else math.nan


class Column:
    def __init__(self, name, role="Y", values=None, long_name="", units="", comments=""):
        self.name, self.role = name, role
        self.values = list(values or [])
        self.long_name, self.units, self.comments = long_name, units, comments

    def numeric(self):
        return np.array([_num(v) for v in self.values], dtype=float)

    def label(self):
        t = self.long_name or self.name
        return f"{t} ({self.units})" if self.units else t

    def to_dict(self):
        d = dict(vars(self))
        # NaN -> None and inf -> "inf" keep the file standard JSON; numeric() reads "inf" back
        d["values"] = [str(v) if isinstance(v, float) and math.isinf(v) else parse_cell(v)
                       for v in self.values]
        return d


class Workbook:
    def __init__(self, name, ncols=2):
        self.name = name
        self.columns = []
        for i in range(ncols):
            self.add_column("X" if i == 0 else "Y")

    def add_column(self, role="Y"):
        used = {c.name for c in self.columns}
        i = 0
        while letter(i) in used:
            i += 1
        c = Column(letter(i), role)
        self.columns.append(c)
        return c

    def col(self, name):
        for c in self.columns:
            if c.name == name:
                return c
        for c in self.columns:
            if c.long_name and c.long_name == name:
                return c
        raise KeyError(f"no column {name!r} in {self.name}")

    def nrows(self):
        return max((len(c.values) for c in self.columns), default=0)

    def x_for(self, c):
        """The X column for a Y column: the nearest X to its left."""
        i = self.columns.index(c)
        for j in range(i - 1, -1, -1):
            if self.columns[j].role == "X":
                return self.columns[j]
        return None

    def err_for(self, c, role="yErr"):
        """The error column for a Y column: the first one to its right, before the next X/Y/Z."""
        i = self.columns.index(c)
        for cj in self.columns[i + 1:]:
            if cj.role == role:
                return cj
            if cj.role in ("X", "Y", "Z"):
                return None
        return None

    def to_dict(self):
        return {"name": self.name, "columns": [c.to_dict() for c in self.columns]}

    @classmethod
    def from_dict(cls, d):
        wb = cls(d["name"], 0)
        wb.columns = [Column(**c) for c in d["columns"]]
        return wb


# ---------------------------------------------------------------- formulas

_NP = ("sin cos tan arcsin arccos arctan sinh cosh tanh exp log log10 log2 sqrt abs "
       "floor ceil round sign pi e nan isnan where minimum maximum cumsum mean std "
       "min max sum").split()
SAFE = {k: getattr(np, k) for k in _NP}
SAFE.update(ln=np.log, asin=np.arcsin, acos=np.arccos, atan=np.arctan, pow=np.power,
            diff=lambda a: np.concatenate([[np.nan], np.diff(a)]))


def set_column_values(wb, target, expr, nrows=None):
    """Fill `target` from an expression such as `col(A)*2`, `B^2`, `sin(i/10)`.

    Columns are bare names (A) or col(A) / col("A"); `i` is the 1-based row number.
    """
    n = nrows or max(wb.nrows(), 1)

    def pad(a):
        out = np.full(n, np.nan)
        out[:min(n, len(a))] = a[:n]
        return out

    def col(c):
        return pad(c) if isinstance(c, np.ndarray) else pad(wb.col(c).numeric())

    ns = dict(SAFE, col=col, i=np.arange(1, n + 1, dtype=float), n=n)
    for c in wb.columns:
        if c.name.isidentifier() and c.name not in ns:
            ns[c.name] = pad(c.numeric())
    # Formulas are the local user's own input, same trust as typing them into Python.
    r = eval(expr.replace("^", "**"), {"__builtins__": {}}, ns)
    r = np.broadcast_to(np.asarray(r, dtype=float), (n,))
    target.values = [None if math.isnan(v) else float(v) for v in r]


def column_stats(a):
    a = a[~np.isnan(a)]
    n = len(a)
    if not n:
        return {"N": 0}
    sd = float(np.std(a, ddof=1)) if n > 1 else math.nan
    return {"N": n, "Mean": float(a.mean()), "SD": sd, "SE": sd / math.sqrt(n),
            "Min": float(a.min()), "Max": float(a.max()), "Sum": float(a.sum())}


# ---------------------------------------------------------------- fitting

def _linear(x, a, b): return a + b * x
def _gauss(x, y0, xc, w, A): return y0 + A / (w * np.sqrt(np.pi / 2)) * np.exp(-2 * ((x - xc) / w) ** 2)
def _lorentz(x, y0, xc, w, A): return y0 + 2 * A / np.pi * w / (4 * (x - xc) ** 2 + w ** 2)
def _expdec1(x, y0, A1, t1): return y0 + A1 * np.exp(-x / t1)
def _expdec2(x, y0, A1, t1, A2, t2): return y0 + A1 * np.exp(-x / t1) + A2 * np.exp(-x / t2)
def _boltzmann(x, A1, A2, x0, dx): return A2 + (A1 - A2) / (1 + np.exp((x - x0) / dx))
def _allometric(x, a, b): return a * np.power(x, b)


def _peak(x, y):
    y0 = float(np.min(y))
    i = int(np.argmax(y))
    h = float(y[i]) - y0
    above = x[y > y0 + h / 2]
    fwhm = float(above.max() - above.min()) if len(above) > 1 else float(np.ptp(x)) / 10 or 1.0
    return y0, float(x[i]), h, fwhm


def _g_gauss(x, y):
    y0, xc, h, fwhm = _peak(x, y)
    w = fwhm / 1.1774  # w = 2 sigma
    return [y0, xc, w, h * w * np.sqrt(np.pi / 2)]


def _g_lorentz(x, y):
    y0, xc, h, fwhm = _peak(x, y)
    return [y0, xc, fwhm, h * np.pi * fwhm / 2]


def _g_exp1(x, y):
    t = float(np.ptp(x)) / 3 or 1.0
    o = np.argsort(x)
    y0 = float(y[o[-1]])
    return [y0, (float(y[o[0]]) - y0) * np.exp(float(x[o[0]]) / t), t]


def _g_exp2(x, y):
    y0, A, t = _g_exp1(x, y)
    return [y0, A / 2, t / 4, A / 2, t * 2]


def _g_boltz(x, y):
    o = np.argsort(x)
    return [float(y[o[0]]), float(y[o[-1]]), float(np.median(x)), float(np.ptp(x)) / 10 or 1.0]


def _g_allo(x, y):
    m = (x > 0) & (y > 0)
    if m.sum() < 2:
        return [1.0, 1.0]
    b, la = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    return [float(np.exp(la)), float(b)]


FITS = {
    "Linear": (_linear, ["a", "b"], lambda x, y: np.polyfit(x, y, 1)[::-1], "y = a + b*x"),
    "Gauss": (_gauss, ["y0", "xc", "w", "A"], _g_gauss, "y = y0 + A/(w*sqrt(pi/2))*exp(-2*((x-xc)/w)^2)"),
    "Lorentz": (_lorentz, ["y0", "xc", "w", "A"], _g_lorentz, "y = y0 + (2A/pi)*w/(4(x-xc)^2 + w^2)"),
    "ExpDecay1": (_expdec1, ["y0", "A1", "t1"], _g_exp1, "y = y0 + A1*exp(-x/t1)"),
    "ExpDecay2": (_expdec2, ["y0", "A1", "t1", "A2", "t2"], _g_exp2, "y = y0 + A1*exp(-x/t1) + A2*exp(-x/t2)"),
    "Boltzmann": (_boltzmann, ["A1", "A2", "x0", "dx"], _g_boltz, "y = A2 + (A1-A2)/(1+exp((x-x0)/dx))"),
    "Power": (_allometric, ["a", "b"], _g_allo, "y = a*x^b"),
}
FIT_NAMES = list(FITS) + ["Polynomial"]


def fit(name, x, y, yerr=None, order=2):
    """Least-squares fit; weighted by 1/yerr^2 when yerr is given. Returns a dict."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    if yerr is not None:
        yerr = np.asarray(yerr, float)
        m &= ~np.isnan(yerr) & (yerr > 0)
    x, y = x[m], y[m]
    s = yerr[m] if yerr is not None else None
    if name == "Polynomial":
        def f(xx, *p):
            return np.polyval(p[::-1], xx)
        names = [f"B{k}" for k in range(order + 1)]
        p0 = np.polyfit(x, y, order)[::-1] if len(x) > order else np.ones(order + 1)
        formula = "y = " + " + ".join(f"B{k}*x^{k}" for k in range(order + 1))
    else:
        f, names, guess, formula = FITS[name]
        p0 = guess(x, y) if len(x) > 1 else np.ones(len(names))
    k = len(names)
    if len(x) <= k:
        raise ValueError(f"{name} needs more than {k} valid points, got {len(x)}")
    p, cov = curve_fit(f, x, y, p0=p0, sigma=s, absolute_sigma=s is not None, maxfev=20000)
    resid = y - f(x, *p)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    dof = len(x) - k
    r2 = 1 - ss_res / ss_tot if ss_tot else math.nan
    chi2 = float(np.sum((resid / s) ** 2)) if s is not None else ss_res
    return {
        "name": name, "formula": formula, "params": names,
        "values": [float(v) for v in p], "errors": [float(v) for v in np.sqrt(np.abs(np.diag(cov)))],
        "N": len(x), "R2": r2, "AdjR2": 1 - (1 - r2) * (len(x) - 1) / dof,
        "RedChi2": chi2 / dof, "func": lambda xx: f(np.asarray(xx, float), *p),
        "xmin": float(x.min()), "xmax": float(x.max()),
    }


def fit_report(r, dataset=""):
    lines = [f"{r['name']} fit  {dataset}".rstrip(), f"  {r['formula']}"]
    lines += [f"  {n:>4} = {v:.6g} ± {e:.3g}" for n, v, e in zip(r["params"], r["values"], r["errors"])]
    lines.append(f"  N = {r['N']}   R² = {r['R2']:.6f}   Adj. R² = {r['AdjR2']:.6f}   Reduced χ² = {r['RedChi2']:.4g}")
    return "\n".join(lines)


# ---------------------------------------------------------------- import

def read_rows(path):
    if path.lower().endswith((".xlsx", ".xlsm")):
        import openpyxl
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True).active
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
    else:
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            text = fh.read()
        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters=",\t;|")
            rows = list(csv.reader(io.StringIO(text), dialect, skipinitialspace=True))
        except csv.Error:  # whitespace-aligned instrument output
            rows = [ln.split() for ln in text.splitlines()]
    return [r for r in rows if any(v not in (None, "") for v in r)]


def workbook_from_rows(name, rows):
    """Leading non-numeric rows become Long Name / Units / Comments."""
    rows = list(rows)
    hdr = []
    while rows and len(hdr) < 3 and not any(is_num(v) for v in rows[0] if v not in (None, "")):
        hdr.append(rows.pop(0))
    ncol = max((len(r) for r in rows + hdr), default=2)
    wb = Workbook(name, 0)
    for j in range(ncol):
        c = wb.add_column("X" if j == 0 else "Y")
        c.values = [parse_cell(r[j]) if j < len(r) else None for r in rows]
        for field, h in zip(META_FIELDS, hdr):
            if j < len(h) and h[j] not in (None, ""):
                setattr(c, field, str(h[j]).strip())
    return wb


# ---------------------------------------------------------------- graphs

COLORS = ["#000000", "#e41a1c", "#1f4fd8", "#1a9850", "#984ea3", "#ff7f00", "#a65628", "#00a0b0"]
MARKERS = ["s", "o", "^", "v", "D", "<", ">", "p"]


def new_graph(name, plots):
    return {"name": name, "title": "", "plots": plots, "legend": True,
            "x": {}, "y": {}, "y2": {}}


def plot_data(p, books):
    """(x, y, yerr or None, y Column or None) for one plot entry."""
    if "ydata" in p:
        return np.asarray(p["xdata"], float), np.asarray(p["ydata"], float), None, None
    wb = books[p["book"]]
    yc = wb.col(p["y"])
    y = yc.numeric()
    x = wb.col(p["x"]).numeric() if p.get("x") else np.arange(1, len(y) + 1, dtype=float)
    n = min(len(x), len(y))
    e = wb.col(p["yerr"]).numeric() if p.get("yerr") else None
    if e is not None:
        e = np.concatenate([e, np.full(max(0, n - len(e)), np.nan)])[:n]
    return x[:n], y[:n], e, yc


def _axis_style(ax):
    ax.tick_params(direction="in", top=True, right=True, which="both")
    ax.minorticks_on()
    for s in ax.spines.values():
        s.set_linewidth(1.2)


def _apply_axis(ax, cfg, which, default_title):
    title = cfg.get("title") or default_title
    getattr(ax, f"set_{which}label")(title)
    if cfg.get("log"):
        getattr(ax, f"set_{which}scale")("log")
    lo, hi = cfg.get("min"), cfg.get("max")
    if lo is not None or hi is not None:
        getattr(ax, f"set_{which}lim")(lo, hi)


def render_graph(fig, g, books):
    fig.clear()
    ax = fig.add_subplot(111)
    _axis_style(ax)
    ax2 = None
    titles = {}
    for k, p in enumerate(g["plots"]):
        try:
            x, y, e, yc = plot_data(p, books)
        except KeyError:
            continue  # its workbook or column was deleted
        if p.get("axis") == "right":
            if ax2 is None:
                ax2 = ax.twinx()
                ax2.tick_params(direction="in", which="both")
            target = ax2
        else:
            target = ax
        color = p.get("color") or COLORS[k % len(COLORS)]
        label = p.get("label") or (yc.long_name or f"{p['book']} {yc.name}" if yc else "")
        kind = p.get("kind", "line+symbol")
        if kind == "column":
            xs = np.sort(x[~np.isnan(x)])
            width = 0.7 * (np.min(np.diff(xs)) if len(xs) > 1 and np.min(np.diff(xs)) > 0 else 1)
            target.bar(x, y, width=width, color=color, edgecolor="black", label=label)
        else:
            ls = {"scatter": "", "fit": "-"}.get(kind, "-")
            mk = "" if kind in ("line", "fit") else MARKERS[k % len(MARKERS)]
            target.plot(x, y, linestyle=ls, marker=mk, color=color, markersize=6,
                        linewidth=2 if kind == "fit" else 1.5, label=label)
        if e is not None:
            target.errorbar(x, y, yerr=e, fmt="none", ecolor=color, capsize=3, elinewidth=1)
        if yc is not None:
            wb = books[p["book"]]
            side = "y2" if target is ax2 else "y"
            titles.setdefault(side, yc.label())
            if p.get("x"):
                titles.setdefault("x", wb.col(p["x"]).label())
    _apply_axis(ax, g.get("x", {}), "x", titles.get("x", "X"))
    _apply_axis(ax, g.get("y", {}), "y", titles.get("y", "Y"))
    if ax2 is not None:
        _apply_axis(ax2, g.get("y2", {}), "y", titles.get("y2", "Y2"))
    if g.get("title"):
        ax.set_title(g["title"])
    if g.get("legend", True):
        h, lab = ax.get_legend_handles_labels()
        if ax2 is not None:
            h2, l2 = ax2.get_legend_handles_labels()
            h, lab = h + h2, lab + l2
        if h:
            ax.legend(h, lab, frameon=False)
    fig.set_layout_engine("tight")  # re-run on every draw, so resizing never clips the labels
    return ax, ax2


# ---------------------------------------------------------------- project files

FORMAT = "plotwise-project"


def save_project(path, books, graphs):
    data = {"format": FORMAT, "version": 1,
            "workbooks": [b.to_dict() for b in books],
            "graphs": graphs}
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, allow_nan=False)
        os.replace(tmp, path)  # never leave a half-written project behind
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_project(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a Plotwise project")
    return [Workbook.from_dict(d) for d in data["workbooks"]], data["graphs"]
