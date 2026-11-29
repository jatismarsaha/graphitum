"""Curve fitting: built-in models, polynomial, user formulas, fixed parameters,
limits, weights, fit ranges and confidence bands."""
import math

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

from .core import SAFE

_RT = np.sqrt(np.pi / 2)


def _linear(x, a, b): return a + b * x
def _gauss(x, y0, xc, w, A): return y0 + A / (w * _RT) * np.exp(-2 * ((x - xc) / w) ** 2)
def _gaussamp(x, y0, xc, w, A): return y0 + A * np.exp(-((x - xc) ** 2) / (2 * w ** 2))
def _lorentz(x, y0, xc, w, A): return y0 + 2 * A / np.pi * w / (4 * (x - xc) ** 2 + w ** 2)
def _expdec1(x, y0, A1, t1): return y0 + A1 * np.exp(-x / t1)
def _expdec2(x, y0, A1, t1, A2, t2): return y0 + A1 * np.exp(-x / t1) + A2 * np.exp(-x / t2)
def _expgrow1(x, y0, A1, t1): return y0 + A1 * np.exp(x / t1)
def _boltzmann(x, A1, A2, x0, dx): return A2 + (A1 - A2) / (1 + np.exp((x - x0) / dx))
def _logistic(x, A1, A2, x0, p): return A2 + (A1 - A2) / (1 + np.power(np.abs(x / x0), p))
def _sine(x, y0, A, xc, w): return y0 + A * np.sin(np.pi * (x - xc) / w)
def _allometric(x, a, b): return a * np.power(x, b)


def _voigt(x, y0, xc, A, wG, wL):
    return y0 + A * voigt_profile(x - xc, np.abs(wG) / (2 * np.sqrt(2 * np.log(2))), np.abs(wL) / 2)


def _hill(x, START, END, k, n):
    xn = np.power(np.abs(x), n)
    return START + (END - START) * xn / (np.power(np.abs(k), n) + xn)


def _lognormal(x, y0, A, xc, w):
    return y0 + A / (np.sqrt(2 * np.pi) * w * x) * np.exp(-(np.log(x / xc)) ** 2 / (2 * w ** 2))


# ---- starting values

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
    return [y0, xc, w, h * w * _RT]


def _g_gaussamp(x, y):
    y0, xc, h, fwhm = _peak(x, y)
    return [y0, xc, fwhm / 2.3548, h]


def _g_lorentz(x, y):
    y0, xc, h, fwhm = _peak(x, y)
    return [y0, xc, fwhm, h * np.pi * fwhm / 2]


def _g_voigt(x, y):
    y0, xc, h, fwhm = _peak(x, y)
    return [y0, xc, h * fwhm * 1.3, fwhm / 1.6376, fwhm / 1.6376]


def _g_exp1(x, y):
    t = float(np.ptp(x)) / 3 or 1.0
    o = np.argsort(x)
    y0 = float(y[o[-1]])
    return [y0, (float(y[o[0]]) - y0) * np.exp(float(x[o[0]]) / t), t]


def _g_exp2(x, y):
    y0, A, t = _g_exp1(x, y)
    return [y0, A / 2, t / 4, A / 2, t * 2]


def _g_grow(x, y):
    o = np.argsort(x)
    t = float(np.ptp(x)) / 3 or 1.0
    xf, xl = float(x[o[0]]), float(x[o[-1]])
    d = np.exp(xl / t) - np.exp(xf / t)
    A = (float(y[o[-1]]) - float(y[o[0]])) / d if d else 1.0
    return [float(y[o[0]]) - A * np.exp(xf / t), A, t]


def _g_boltz(x, y):
    o = np.argsort(x)
    return [float(y[o[0]]), float(y[o[-1]]), float(np.median(x)), float(np.ptp(x)) / 10 or 1.0]


def _g_logistic(x, y):
    o = np.argsort(x)
    pos = x[x > 0]
    return [float(y[o[0]]), float(y[o[-1]]), float(np.median(pos)) if len(pos) else 1.0, 1.0]


def _g_sine(x, y):
    o = np.argsort(x)
    xs, ys = x[o], y[o]
    amp = np.abs(np.fft.rfft(ys - ys.mean()))
    k = int(np.argmax(amp[1:]) + 1) if len(amp) > 1 else 1
    period = float(np.ptp(xs)) / k or 1.0
    return [float(ys.mean()), float(np.ptp(ys)) / 2, float(xs[0]), period / 2]


def _g_lognormal(x, y):
    y0, xc, h, _ = _peak(x, y)
    xc = xc if xc > 0 else 1.0
    return [y0, h * np.sqrt(2 * np.pi) * 0.5 * xc, xc, 0.5]


def _g_allo(x, y):
    m = (x > 0) & (y > 0)
    if m.sum() < 2:
        return [1.0, 1.0]
    b, la = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    return [float(np.exp(la)), float(b)]


FITS = {
    "Linear": (_linear, ["a", "b"], lambda x, y: np.polyfit(x, y, 1)[::-1], "y = a + b*x"),
    "Gauss": (_gauss, ["y0", "xc", "w", "A"], _g_gauss, "y = y0 + A/(w*sqrt(pi/2))*exp(-2*((x-xc)/w)^2)"),
    "GaussAmp": (_gaussamp, ["y0", "xc", "w", "A"], _g_gaussamp, "y = y0 + A*exp(-(x-xc)^2/(2*w^2))"),
    "Lorentz": (_lorentz, ["y0", "xc", "w", "A"], _g_lorentz, "y = y0 + (2A/pi)*w/(4(x-xc)^2 + w^2)"),
    "Voigt": (_voigt, ["y0", "xc", "A", "wG", "wL"], _g_voigt, "y = y0 + A*Voigt(x-xc; FWHM_G = wG, FWHM_L = wL)"),
    "ExpDecay1": (_expdec1, ["y0", "A1", "t1"], _g_exp1, "y = y0 + A1*exp(-x/t1)"),
    "ExpDecay2": (_expdec2, ["y0", "A1", "t1", "A2", "t2"], _g_exp2, "y = y0 + A1*exp(-x/t1) + A2*exp(-x/t2)"),
    "ExpGrow1": (_expgrow1, ["y0", "A1", "t1"], _g_grow, "y = y0 + A1*exp(x/t1)"),
    "Boltzmann": (_boltzmann, ["A1", "A2", "x0", "dx"], _g_boltz, "y = A2 + (A1-A2)/(1+exp((x-x0)/dx))"),
    "Logistic": (_logistic, ["A1", "A2", "x0", "p"], _g_logistic, "y = A2 + (A1-A2)/(1+(x/x0)^p)"),
    "Hill": (_hill, ["START", "END", "k", "n"], _g_logistic, "y = START + (END-START)*x^n/(k^n + x^n)"),
    "Sine": (_sine, ["y0", "A", "xc", "w"], _g_sine, "y = y0 + A*sin(pi*(x-xc)/w)"),
    "LogNormal": (_lognormal, ["y0", "A", "xc", "w"], _g_lognormal,
                  "y = y0 + A/(sqrt(2pi)*w*x)*exp(-ln(x/xc)^2/(2w^2))"),
    "Power": (_allometric, ["a", "b"], _g_allo, "y = a*x^b"),
}
FIT_NAMES = list(FITS) + ["Polynomial", "Custom"]


def custom_model(expr, params):
    """A fit function from a formula in x and the named parameters, e.g. `a*exp(-x/t)+c`."""
    params = [p.strip() for p in params if p.strip()]
    if not params:
        raise ValueError("list the parameter names, e.g. a, t, c")
    for p in params:
        if not p.isidentifier() or p == "x":
            raise ValueError(f"bad parameter name {p!r}")
    code = compile(expr.replace("^", "**"), "<fit function>", "eval")

    def f(x, *p):
        # The local user's own formula, same trust as typing it into Python.
        ns = dict(SAFE, x=x, **dict(zip(params, p)))
        return np.asarray(eval(code, {"__builtins__": {}}, ns), float) + 0 * x

    f(np.array([1.0, 2.0]), *np.ones(len(params)))  # fail early on a typo
    return f, params, lambda x, y: np.ones(len(params)), f"y = {expr}"


def model(name, order=2, expr=None, params=None):
    """(function, parameter names, starting-value guesser, formula text)."""
    if name == "Polynomial":
        def f(xx, *p):
            return np.polyval(p[::-1], xx)
        return (f, [f"B{k}" for k in range(order + 1)],
                lambda x, y: np.polyfit(x, y, order)[::-1] if len(x) > order else np.ones(order + 1),
                "y = " + " + ".join(f"B{k}*x^{k}" for k in range(order + 1)))
    if name == "Custom":
        return custom_model(expr or "", params or [])
    return FITS[name]


def initial_guess(name, x, y, order=2, expr=None, params=None):
    _, names, guess, _ = model(name, order, expr, params)
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    try:
        with np.errstate(all="ignore"):
            return names, [float(v) for v in guess(x[m], y[m])]
    except Exception:  # a bad guess is not fatal: the user can type starting values
        return names, [1.0] * len(names)


def fit(name, x, y, yerr=None, order=2, p0=None, fixed=None, bounds=None,
        expr=None, params=None, xrange=None):
    """Least-squares fit; weighted by 1/yerr^2 when yerr is given.

    fixed: {param: value} held constant; bounds: {param: (lo, hi)}, None = open;
    xrange: (lo, hi) fits only that part of the data. Returns a dict.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    s = None
    if yerr is not None:
        yerr = np.asarray(yerr, float)[:n]
        m &= np.isfinite(yerr) & (yerr > 0)
    if xrange is not None:
        lo, hi = sorted(xrange)
        m &= (x >= lo) & (x <= hi)
    x, y = x[m], y[m]
    if yerr is not None:
        s = yerr[m]
    f, names, guess, formula = model(name, order, expr, params)
    fixed = {k: float(v) for k, v in (fixed or {}).items() if k in names}
    free = [i for i, nm in enumerate(names) if nm not in fixed]
    k = len(free)
    if not k:
        raise ValueError("every parameter is fixed")
    if len(x) <= k:
        raise ValueError(f"{name} needs more than {k} valid points, got {len(x)}")
    with np.errstate(all="ignore"):
        full = np.array(p0 if p0 is not None else guess(x, y), float)
    for nm, v in fixed.items():
        full[names.index(nm)] = v
    lo = np.full(k, -np.inf)
    hi = np.full(k, np.inf)
    for j, i in enumerate(free):
        b = (bounds or {}).get(names[i])
        if b:
            lo[j] = -np.inf if b[0] is None else b[0]
            hi[j] = np.inf if b[1] is None else b[1]
    if np.any(lo >= hi):
        raise ValueError("a lower limit is not below its upper limit")
    start = full[free]
    bounded = bool(np.isfinite(lo).any() or np.isfinite(hi).any())
    if bounded:  # a start outside its limits is moved just inside
        span = np.where(np.isfinite(hi - lo), (hi - lo) * 1e-6, 1e-6)
        start = np.clip(start, lo + span, hi - span)

    def g(xx, *q):
        pp = full.copy()
        pp[free] = q
        return f(xx, *pp)

    with np.errstate(all="ignore"):
        q, cov = curve_fit(g, x, y, p0=start, sigma=s, absolute_sigma=s is not None,
                           bounds=(lo, hi) if bounded else (-np.inf, np.inf), maxfev=20000)
    p = full.copy()
    p[free] = q
    errors = np.zeros(len(names))
    errors[free] = np.sqrt(np.abs(np.diag(cov)))
    resid = y - f(x, *p)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    dof = len(x) - k
    r2 = 1 - ss_res / ss_tot if ss_tot else math.nan
    chi2 = float(np.sum((resid / s) ** 2)) if s is not None else ss_res

    def band(xx, level=0.95):
        """Half-width of the confidence band of the fitted curve (delta method)."""
        xx = np.asarray(xx, float)
        J = np.empty((len(xx), k))
        for j, i in enumerate(free):
            h = 1e-6 * max(abs(p[i]), 1e-3)
            up, dn = p.copy(), p.copy()
            up[i] += h
            dn[i] -= h
            J[:, j] = (f(xx, *up) - f(xx, *dn)) / (2 * h)
        var = np.einsum("ij,jk,ik->i", J, cov, J)
        return stats.t.ppf((1 + level) / 2, dof) * np.sqrt(np.abs(var))

    return {
        "name": name, "formula": formula, "params": names, "fixed": sorted(fixed),
        "values": [float(v) for v in p], "errors": [float(v) for v in errors],
        "N": len(x), "dof": dof, "R2": r2, "AdjR2": 1 - (1 - r2) * (len(x) - 1) / dof,
        "RedChi2": chi2 / dof, "RSS": ss_res,
        "func": lambda xx: f(np.asarray(xx, float), *p), "band": band,
        "xmin": float(x.min()), "xmax": float(x.max()),
    }


def fit_report(r, dataset=""):
    lines = [f"{r['name']} fit  {dataset}".rstrip(), f"  {r['formula']}"]
    for n, v, e in zip(r["params"], r["values"], r["errors"]):
        lines.append(f"  {n:>6} = {v:.6g}" + ("  (fixed)" if n in r.get("fixed", []) else f" ± {e:.3g}"))
    lines.append(f"  N = {r['N']}   R² = {r['R2']:.6f}   Adj. R² = {r['AdjR2']:.6f}   "
                 f"Reduced χ² = {r['RedChi2']:.4g}")
    return "\n".join(lines)
