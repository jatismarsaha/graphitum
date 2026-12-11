"""Accuracy against NIST StRD certified values (https://www.itl.nist.gov/div898/strd/).
The .dat files are NIST's, unchanged (US government work, public domain)."""
import pathlib
import re

import numpy as np
import pytest

from graphitum.analysis import fitting

DATA = pathlib.Path(__file__).parent / "data" / "nist"


def load(name):
    """(x, y, certified values, certified std devs, start1, start2, certified RSS)."""
    lines = (DATA / f"{name}.dat").read_text().splitlines()
    num = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    first = next(i for i, ln in enumerate(lines) if ln.strip().startswith("Data:") and "y" in ln and "x" in ln)
    xy = np.array([[float(v) for v in ln.split()] for ln in lines[first + 1:] if ln.strip()])
    y, x = xy[:, 0], xy[:, 1]
    pars = [ln for ln in lines if re.match(r"\s*b\d+\s*=?\s+" + num, ln, re.I)]
    rows = [[float(v) for v in re.findall(num, re.sub(r"^\s*b\d+\s*=?", "", ln, flags=re.I))] for ln in pars]
    rss = next((float(re.findall(num, ln)[-1]) for ln in lines if ln.startswith("Residual Sum of Squares")),
               None) or next(float(ln.split()[2]) for ln in lines if re.match(r"Residual\s+\d+\s", ln))
    if len(rows[0]) == 4:  # nonlinear: start1, start2, value, sd
        s1, s2, val, sd = (np.array(c) for c in zip(*rows))
    else:  # linear: value, sd
        val, sd = (np.array(c) for c in zip(*rows))
        s1 = s2 = None
    return x, y, val, sd, s1, s2, rss


def digits(got, want):
    """Log relative error: number of matching significant digits (NIST's LRE)."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    rel = np.abs(got - want) / np.where(want == 0, 1, np.abs(want))
    return float(np.min(-np.log10(np.maximum(rel, 1e-16))))


@pytest.mark.parametrize("name,order,min_digits", [("Norris", 1, 8), ("Pontius", 2, 7)])
def test_linear_least_squares(name, order, min_digits):
    x, y, val, sd, _, _, rss = load(name)
    r = fitting.fit("Polynomial", x, y, order=order)
    assert digits(r["values"], val) >= min_digits
    assert digits(r["errors"], sd) >= 4
    assert digits(r["RSS"], rss) >= 5


MODELS = {"Misra1a": ("b1*(1-exp(-b2*x))", ["b1", "b2"]),
          "Thurber": ("(b1+b2*x+b3*x**2+b4*x**3)/(1+b5*x+b6*x**2+b7*x**3)",
                      ["b1", "b2", "b3", "b4", "b5", "b6", "b7"]),
          "MGH09": ("b1*(x**2+x*b2)/(x**2+x*b3+b4)", ["b1", "b2", "b3", "b4"])}


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("start", [1, 2])
def test_nonlinear_from_nist_starts(name, start):
    if (name, start) == ("MGH09", 1):
        pytest.xfail("known limit: plain Levenberg-Marquardt diverges from NIST start 1 on MGH09")
    x, y, val, sd, s1, s2, rss = load(name)
    expr, params = MODELS[name]
    r = fitting.fit("Custom", x, y, expr=expr, params=params, p0=s1 if start == 1 else s2)
    assert digits(r["values"], val) >= 4, (r["values"], val)
    assert digits(r["errors"], sd) >= 2
    assert digits(r["RSS"], rss) >= 5
