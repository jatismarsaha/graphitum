"""Data model, formulas, fitting, graph rendering and file I/O.

No Qt in this module, so all of it runs (and is tested) headless.
"""
import csv
import io
import json
import math
import os

import numpy as np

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


# Re-exported so `core` stays the one import for the model, fitting and graphs.
from .fitting import FIT_NAMES, FITS, fit, fit_report, initial_guess, model  # noqa: E402,F401
from .graphs import new_graph, plot_data, render_graph  # noqa: E402,F401
