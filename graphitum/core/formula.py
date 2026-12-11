"""Column formulas: `Set Column Values` and the live F(x)= row.

Syntax: columns by bare name (A), col(A), col("A"), col(2) (the 2nd column) or by long name,
col(Voltage) or col("Long Name"). `i` is the 1-based row number, `n` the row count.
Function and column names ignore case (Sin, COL, Col(a)). Row offsets: A[i-1] is the previous
row of A, A[i+1] the next one (NaN past either end). if(cond, a, b) picks row by row;
max(A, B) and min(A, B) work row by row, max(A) gives the column maximum.
`ln` is the natural log and `log10` (or `lg`) base 10. Plain `log` is refused with a message,
because Python users read it as ln and spreadsheet users as log10. numpy is available as np.
"""
import functools
import re

import numpy as np
from scipy import special

_NP = ("sin cos tan arcsin arccos arctan arctan2 sinh cosh tanh exp log10 log2 sqrt abs "
       "floor ceil round sign pi e nan isnan where minimum maximum cumsum mean std "
       "sum median radians degrees deg2rad rad2deg").split()
SAFE = {k: getattr(np, k) for k in _NP}


def _log(*a):
    raise ValueError("log() is ambiguous: write ln(x) for the natural log or log10(x) for base 10")


def _max(a, *more):
    return np.max(a) if not more else functools.reduce(np.maximum, more, np.asarray(a))


def _min(a, *more):
    return np.min(a) if not more else functools.reduce(np.minimum, more, np.asarray(a))


SAFE.update(np=np, ln=np.log, lg=np.log10, log=_log, asin=np.arcsin, acos=np.arccos, atan=np.arctan,
            atan2=np.arctan2, pow=np.power, mod=np.fmod, erf=special.erf, gamma=special.gamma,
            sinc=lambda x: np.sinc(np.asarray(x) / np.pi),  # sin(x)/x, unnormalised
            max=_max, min=_min, _if=lambda c, a, b: np.where(np.asarray(c, bool), a, b),
            diff=lambda a: np.concatenate([[np.nan], np.diff(a)]))


class _Rows(np.ndarray):
    """A column inside a formula: indexing with row numbers (A[i-1]) reads other rows."""

    def __getitem__(self, k):
        if isinstance(k, np.ndarray) and k.dtype.kind == "f":  # `i`-based, 1-based rows
            base = self.view(np.ndarray)
            idx = np.where(np.isfinite(k), np.round(k), 0).astype(np.int64) - 1
            ok = (idx >= 0) & (idx < len(base))
            out = np.full(k.shape, np.nan)
            out[ok] = base[idx[ok]]
            return out.view(_Rows)
        return super().__getitem__(k)


def find_column(sheet, key):
    """col() lookup: 1-based index, name, long name; exact first, then ignoring case."""
    cols = sheet.columns
    if isinstance(key, (int, float, np.integer, np.floating)) and not isinstance(key, bool):
        if float(key).is_integer() and 1 <= key <= len(cols):
            return cols[int(key) - 1]
        raise KeyError(f"no column number {key} (the sheet has {len(cols)})")
    key = str(key).strip()
    for match in (lambda c: c.name == key, lambda c: c.long_name == key,
                  lambda c: c.name.lower() == key.lower(), lambda c: c.long_name.lower() == key.lower()):
        hits = [c for c in cols if match(c)]
        if len(hits) > 1:
            raise KeyError(f"{key!r} matches columns {', '.join(c.name for c in hits)}; use the short name")
        if hits:
            return hits[0]
    raise KeyError(f"no column {key!r} in sheet {sheet.name}")


class _Names(dict):
    """Formula namespace: exact names first, then functions and columns ignoring case.
    Records the columns a formula reads, for dependency-ordered recalculation."""

    def __init__(self, ns, columns, used):
        super().__init__(ns)
        self.columns, self.used = columns, used  # {name: Column}
        self.folded = {k.lower(): k for k, v in ns.items() if callable(v) or k in columns}

    def __getitem__(self, k):
        if not dict.__contains__(self, k):
            k = self.folded.get(k.lower())
            if k is None:
                raise KeyError(k)  # eval then reports a NameError
        if k in self.columns:
            self.used.add(self.columns[k])
        return dict.__getitem__(self, k)


_IF = re.compile(r"\bif\s*\(", re.I)
_COL = re.compile(r"\bcol\s*\(\s*(?![\d\"'\s])([^\"'()]+?)\s*\)", re.I)  # col(Name) -> col("Name")


def _prep(expr):
    return _COL.sub(r'col("\1")', _IF.sub("_if(", expr.replace("^", "**")))


def evaluate(sheet, expr, n=None, used=None):
    """Evaluate a column formula on a sheet; returns a float array of length n.
    `used`, if given, is a set that collects the Columns the formula reads."""
    n = n or max(sheet.nrows(), 1)
    used = set() if used is None else used

    def pad(a):
        out = np.full(n, np.nan)
        out[:min(n, len(a))] = a[:n]
        return out.view(_Rows)

    def col(c):
        if isinstance(c, np.ndarray):
            return pad(np.asarray(c, float))
        c = find_column(sheet, c)
        used.add(c)
        return pad(c.data)

    ns = dict(SAFE, col=col, i=np.arange(1, n + 1, dtype=float), n=n, rand=lambda: np.random.random(n))
    columns = {}
    for c in sheet.columns:
        if c.name.isidentifier() and c.name not in ns:
            ns[c.name], columns[c.name] = pad(c.data), c
    # Formulas are the local user's own input: same trust as typing them into Python.
    with np.errstate(all="ignore"):
        r = eval(_prep(expr), {"__builtins__": {}}, _Names(ns, columns, used))
    return np.broadcast_to(np.asarray(r, dtype=float), (n,)).copy()


def set_column_values(book_or_sheet, target, expr, nrows=None, row_from=1, row_to=None):
    """Fill `target` from a formula; only rows row_from..row_to (1-based, inclusive) change."""
    sheet = getattr(book_or_sheet, "sheet", book_or_sheet)
    new = evaluate(sheet, expr, nrows)
    lo, hi = max(int(row_from or 1), 1) - 1, min(int(row_to or len(new)), len(new))
    if lo == 0 and hi == len(new):
        target.values = new
        return
    if lo >= hi:
        raise ValueError(f"row range {lo + 1} to {hi} is empty")
    if len(target.data) < hi:
        target.data = np.concatenate([target.data, np.full(hi - len(target.data), np.nan)])
    target.data[lo:hi] = new[lo:hi]
    target.text = {r: t for r, t in target.text.items() if not lo <= r < hi}


def recalc(sheet):
    """Recompute every column that has an F(x) formula, each after the columns it reads.

    A broken or circular formula leaves its column as it was and records the error on the
    column. Returns the names of the columns that failed.
    """
    live = [c for c in sheet.columns if c.formula.strip()]
    for c in sheet.columns:
        if not c.formula.strip():
            c.formula_error = ""
    deps = {}
    for c in live:  # a dry run records what each formula reads
        used = set()
        try:
            evaluate(sheet, c.formula, used=used)
        except Exception:
            pass  # reported by the real run below
        deps[c] = [d for d in live if d in used]
    order, state, cyclic = [], {}, {}

    def visit(c, path):
        if state.get(c) == "done":
            return
        if state.get(c) == "open":
            loop = path[path.index(c):] + [c]
            for d in loop:
                cyclic[d] = "circular reference: " + " -> ".join(x.name for x in loop)
            return
        state[c] = "open"
        for d in deps[c]:
            visit(d, path + [c])
        state[c] = "done"
        order.append(c)

    for c in live:
        visit(c, [])
    failed = []
    for c in order:
        try:
            if c in cyclic:
                raise ValueError(cyclic[c])
            c.data = evaluate(sheet, c.formula)
            c.text = {}
            c.formula_error = ""
        except Exception as ex:  # shown in the column header tooltip
            c.formula_error = str(ex)
            failed.append(c.name)
    return sorted(failed, key=[c.name for c in sheet.columns].index)


def column_stats(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    n = len(a)
    if not n:
        return {"N": 0}
    sd = float(np.std(a, ddof=1)) if n > 1 else float("nan")
    return {"N": n, "Mean": float(a.mean()), "SD": sd, "SE": sd / np.sqrt(n),
            "Median": float(np.median(a)), "Min": float(a.min()), "Max": float(a.max()), "Sum": float(a.sum())}
