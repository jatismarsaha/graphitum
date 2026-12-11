"""Batch processing: run one analysis on many files and collect one result row per file."""
import os

import numpy as np

from .. import core
from . import fitting, peaks, recipes

ANALYSES = ["Curve fit", "Peak count and positions", "Solar cell J-V", "Area under curve", "Maximum"]


def _xy(path, xcol, ycol):
    wb = core.import_file(path)
    cols = wb.columns
    if max(xcol, ycol) >= len(cols):
        raise ValueError(f"has only {len(cols)} column(s)")
    return cols[xcol].numeric(), cols[ycol].numeric(), cols[ycol].label()


def run(paths, analysis, fit_name="Gauss", xcol=0, ycol=1, fit_opts=None):
    """Returns (column names, rows). A file that fails gets its error in the 'Note' column,
    so one bad file never stops the batch; a fit that did not converge or has poorly determined
    parameters gets a warning there. fit_opts: extra arguments for fitting.fit (custom formula,
    parameter names, start values, fixed parameters, limits, polynomial order)."""
    rows, names = [], None
    for path in paths:
        row = {"File": os.path.basename(path)}
        note = ""
        try:
            x, y, _ = _xy(path, xcol, ycol)
            if analysis == "Curve fit":
                r = fitting.fit(fit_name, x, y, **(fit_opts or {}))
                for p, v, e in zip(r["params"], r["values"], r["errors"]):
                    row[p], row[f"{p} error"] = v, e
                row["R2"] = r["R2"]
                note = "warning: " + "; ".join(r["warnings"]) if r["warnings"] else ""
            elif analysis == "Peak count and positions":
                found = peaks.find_peaks(x, y)
                row["Peaks"] = float(len(found))
                for k, pk in enumerate(found[:5]):
                    row[f"Peak {k + 1} center"] = pk["center"]
                    row[f"Peak {k + 1} height"] = pk["height"]
            elif analysis == "Solar cell J-V":
                row.update(recipes.solar_cell_jv(x, y))
            elif analysis == "Area under curve":
                from .signal import integrate
                row["Area"] = integrate(x, y)[2]
            elif analysis == "Maximum":
                m = np.isfinite(x) & np.isfinite(y)
                i = int(np.argmax(np.where(m, y, -np.inf)))
                row["x at max"], row["Max"] = float(x[i]), float(y[i])
            else:
                raise ValueError(f"unknown analysis {analysis}")
            row["Note"] = note
        except Exception as ex:  # recorded, not raised
            row["Note"] = f"failed: {ex}"
        rows.append(row)
    names = ["File"] + sorted({k for r in rows for k in r} - {"File", "Note"},
                              key=lambda k: next(i for i, r in enumerate(rows) if k in r) * 1000
                              + list(next(r for r in rows if k in r)).index(k)) + ["Note"]
    return names, rows
