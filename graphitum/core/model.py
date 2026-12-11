"""Columns, sheets, workbooks, matrices and notes.

Cells live in a float64 numpy array plus a sparse {row: text} map, so million-row
columns plot and analyse without per-cell conversion.
"""
import math

import numpy as np

ROLES = ["X", "Y", "Z", "yErr", "xErr", "Label", "Disregard"]
ROLE_TAGS = {"yErr": "yEr±", "xErr": "xEr±", "Disregard": "—"}
META_FIELDS = ("long_name", "units", "comments", "formula")
META_LABELS = ("Long Name", "Units", "Comments", "F(x)=")


def letter(i):
    """0 -> A, 25 -> Z, 26 -> AA."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def is_num(v):
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return True
    s = str(v).strip()
    if not s:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def parse_cell(v):
    """Cell input -> float, text, or None for empty."""
    if v is None:
        return None
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        v = float(v)
        return None if math.isnan(v) else v
    s = str(v).strip()
    if s == "":
        return None
    return float(s) if is_num(s) else s


class Column:
    def __init__(self, name, role="Y", values=None, long_name="", units="", comments="", formula=""):
        self.name, self.role = name, role
        self.long_name, self.units, self.comments, self.formula = long_name, units, comments, formula
        self.formula_error = ""
        self.data = np.empty(0)
        self.text = {}
        self.mask = set()  # row indices left out of analysis (the values are kept)
        if values is not None:
            self.values = values

    def __len__(self):
        return len(self.data)

    # -- cells
    @property
    def values(self):
        """Cells as a list (float, str or None). Convenient, not fast: use numeric() for numbers."""
        out = [None if math.isnan(v) else float(v) for v in self.data]
        for i, t in self.text.items():
            if i < len(out):
                out[i] = t
        return out

    @values.setter
    def values(self, vals):
        if isinstance(vals, np.ndarray) and vals.dtype.kind in "fiub":
            self.data = vals.astype(float).ravel().copy()
            self.text = {}
            return
        vals = list(vals)
        data = np.full(len(vals), np.nan)
        text = {}
        for i, v in enumerate(vals):
            v = parse_cell(v)
            if isinstance(v, str):
                text[i] = v
            elif v is not None:
                data[i] = v
        self.data, self.text = data, text

    def get(self, i):
        if i in self.text:
            return self.text[i]
        if i >= len(self.data):
            return None
        v = self.data[i]
        return None if math.isnan(v) else float(v)

    def set(self, i, value):
        v = parse_cell(value)
        if i >= len(self.data):
            if v is None:
                return
            self.data = np.concatenate([self.data, np.full(i + 1 - len(self.data), np.nan)])
        self.text.pop(i, None)
        if isinstance(v, str):
            self.text[i] = v
            self.data[i] = np.nan
        else:
            self.data[i] = np.nan if v is None else v

    def numeric(self):
        """Values for analysis: masked rows read as NaN."""
        d = self.data.copy()
        if self.mask:
            idx = [i for i in self.mask if i < len(d)]
            d[idx] = np.nan
        return d

    def label(self):
        t = self.long_name or self.name
        u = self.units.strip()
        if not u:
            return t
        return f"{t} {u}" if u[0] + u[-1] in ("()", "[]") else f"{t} ({u})"  # units already bracketed

    def header(self):
        return f"{self.name}({ROLE_TAGS.get(self.role, self.role)})"

    # -- persistence (arrays are stored separately, see core.project)
    def meta(self):
        return {"name": self.name, "role": self.role, "long_name": self.long_name, "units": self.units,
                "comments": self.comments, "formula": self.formula,
                "text": {str(k): v for k, v in self.text.items()}, "mask": sorted(self.mask)}

    @classmethod
    def from_meta(cls, m, data):
        c = cls(m["name"], m.get("role", "Y"), long_name=m.get("long_name", ""), units=m.get("units", ""),
                comments=m.get("comments", ""), formula=m.get("formula", ""))
        c.data = np.asarray(data, float).copy()
        c.text = {int(k): v for k, v in m.get("text", {}).items()}
        c.mask = {int(i) for i in m.get("mask", [])}
        return c


class Sheet:
    def __init__(self, name="Sheet1", ncols=0):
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
        raise KeyError(f"no column {name!r} in sheet {self.name}")

    def nrows(self):
        return max((len(c) for c in self.columns), default=0)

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


class Workbook:
    """One or more sheets. Column helpers act on the active sheet."""

    def __init__(self, name, ncols=2):
        self.name = name
        self.sheets = [Sheet("Sheet1", ncols)]
        self.active = 0

    @property
    def sheet(self):
        return self.sheets[self.active]

    @property
    def columns(self):
        return self.sheet.columns

    @columns.setter
    def columns(self, cols):
        self.sheet.columns = cols

    def sheet_named(self, name):
        if name is None:
            return self.sheets[0]
        for s in self.sheets:
            if s.name == name:
                return s
        raise KeyError(f"no sheet {name!r} in {self.name}")

    def add_sheet(self, name=None, ncols=2):
        used = {s.name for s in self.sheets}
        k = len(self.sheets) + 1
        while name is None or name in used:
            name, k = f"Sheet{k}", k + 1
        self.sheets.append(Sheet(name, ncols))
        self.active = len(self.sheets) - 1
        return self.sheet

    def add_column(self, role="Y"):
        return self.sheet.add_column(role)

    def col(self, name):
        return self.sheet.col(name)

    def nrows(self):
        return self.sheet.nrows()

    def x_for(self, c):
        return self.sheet.x_for(c)

    def err_for(self, c, role="yErr"):
        return self.sheet.err_for(c, role)


class Matrix:
    """A regular 2D grid of Z values over an x/y range (for heatmaps, contours, surfaces)."""

    def __init__(self, name, z=None, xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0, long_name="", units=""):
        self.name = name
        self.z = np.zeros((10, 10)) if z is None else np.asarray(z, float)
        self.xmin, self.xmax, self.ymin, self.ymax = float(xmin), float(xmax), float(ymin), float(ymax)
        self.long_name, self.units = long_name, units

    def axes(self):
        ny, nx = self.z.shape
        return np.linspace(self.xmin, self.xmax, nx), np.linspace(self.ymin, self.ymax, ny)

    def meta(self):
        return {"name": self.name, "xmin": self.xmin, "xmax": self.xmax, "ymin": self.ymin,
                "ymax": self.ymax, "long_name": self.long_name, "units": self.units}


class Note:
    def __init__(self, name, text=""):
        self.name, self.text = name, text
