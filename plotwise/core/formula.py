"""Column formulas: `Set Column Values` and the live F(x)= row.

Syntax: columns by bare name (A), col(A), col("A") or long name col("Voltage");
`i` is the 1-based row number, `n` the row count; numpy functions directly or as np.*.
"""
import numpy as np

_NP = ("sin cos tan arcsin arccos arctan sinh cosh tanh exp log log10 log2 sqrt abs "
       "floor ceil round sign pi e nan isnan where minimum maximum cumsum mean std "
       "min max sum median").split()
SAFE = {k: getattr(np, k) for k in _NP}
SAFE.update(np=np, ln=np.log, asin=np.arcsin, acos=np.arccos, atan=np.arctan, pow=np.power,
            diff=lambda a: np.concatenate([[np.nan], np.diff(a)]))


def evaluate(sheet, expr, n=None):
    """Evaluate a column formula on a sheet; returns a float array of length n."""
    n = n or max(sheet.nrows(), 1)

    def pad(a):
        out = np.full(n, np.nan)
        out[:min(n, len(a))] = a[:n]
        return out

    def col(c):
        return pad(np.asarray(c, float)) if isinstance(c, np.ndarray) else pad(sheet.col(c).data)

    ns = dict(SAFE, col=col, i=np.arange(1, n + 1, dtype=float), n=n)
    for c in sheet.columns:
        if c.name.isidentifier() and c.name not in ns:
            ns[c.name] = pad(c.data)
    # Formulas are the local user's own input: same trust as typing them into Python.
    with np.errstate(all="ignore"):
        r = eval(expr.replace("^", "**"), {"__builtins__": {}}, ns)
    return np.broadcast_to(np.asarray(r, dtype=float), (n,)).copy()


def set_column_values(book_or_sheet, target, expr, nrows=None):
    sheet = getattr(book_or_sheet, "sheet", book_or_sheet)
    target.values = evaluate(sheet, expr, nrows)


def recalc(sheet):
    """Recompute every column that has an F(x) formula, left to right.

    A broken formula leaves its column as it was and records the error on the column.
    Returns the names of the columns that failed.
    """
    failed = []
    for c in sheet.columns:
        if not c.formula.strip():
            c.formula_error = ""
            continue
        try:
            c.data = evaluate(sheet, c.formula)
            c.text = {}
            c.formula_error = ""
        except Exception as ex:  # shown in the column header tooltip
            c.formula_error = str(ex)
            failed.append(c.name)
    return failed


def column_stats(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    n = len(a)
    if not n:
        return {"N": 0}
    sd = float(np.std(a, ddof=1)) if n > 1 else float("nan")
    return {"N": n, "Mean": float(a.mean()), "SD": sd, "SE": sd / np.sqrt(n),
            "Median": float(np.median(a)), "Min": float(a.min()), "Max": float(a.max()), "Sum": float(a.sum())}
