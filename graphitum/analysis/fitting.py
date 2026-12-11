"""Curve fitting: built-in models, polynomial, user formulas, fixed parameters,
limits, weights, fit ranges and confidence bands."""
import keyword
import math
import time

import numpy as np
from scipy import stats
import lmfit
from scipy.special import voigt_profile

from ..core.formula import SAFE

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
from .fitlib import LIB as _LIB  # noqa: E402

for _name, (_cat, _f, _names, _g, _form, _ex, _xr) in _LIB.items():
    FITS.setdefault(_name, (_f, _names, _g, "y = " + _form))
CATEGORY = {n: (_LIB[n][0] if n in _LIB else "Other") for n in FITS}
FIT_NAMES = list(FITS) + ["Polynomial", "Custom"]


def custom_model(expr, params):
    """A fit function from a formula in x and the named parameters, e.g. `a*exp(-x/t)+c`."""
    params = [p.strip() for p in params if p.strip()]
    if not params:
        raise ValueError("list the parameter names, e.g. a, t, c")
    for p in params:
        if not p.isidentifier() or keyword.iskeyword(p) or p == "x":
            raise ValueError(f"bad parameter name {p!r}")
    code = compile(expr.replace("^", "**"), "<fit function>", "eval")

    def f(x, *p):
        # The local user's own formula, same trust as typing it into Python.
        ns = dict(SAFE, x=x, **dict(zip(params, p)))
        return np.asarray(eval(code, {"__builtins__": {}}, ns), float) + 0 * x

    f(np.array([1.0, 2.0]), *np.ones(len(params)))  # fail early on a typo
    return f, params, lambda x, y: multistart(f, len(params), x, y), f"y = {expr}"


def multistart(f, k, x, y, starts=60, budget=3.0, seed=0):
    """Starting values for a formula with no built-in guess: short least-squares runs from all-ones
    and from random starts spread over many orders of magnitude (scaled to the data), keeping the
    best. A fixed, seeded set of starts, so the same data always gives the same result; budget (s)
    only caps a formula so slow that the starts cannot all run."""
    from scipy.optimize import least_squares
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) > 300:  # a few hundred points are enough to find the right basin
        i = np.linspace(0, len(x) - 1, 300).astype(int)
        x, y = x[i], y[i]
    best, cost = np.ones(k), np.inf
    if len(x) < k:
        return best
    rng = np.random.default_rng(seed)
    scales = np.array([1.0, float(np.ptp(x)) or 1.0, float(np.max(np.abs(y))) or 1.0])
    end = time.perf_counter() + budget
    for n in range(starts):
        if n and time.perf_counter() > end:
            break
        p0 = np.ones(k) if n == 0 else (np.where(rng.random(k) < 0.85, 1, -1) * 10 ** rng.uniform(-1.5, 1.5, k)
                                         * scales[rng.integers(0, 3, k)])
        try:
            with np.errstate(all="ignore"):
                r = least_squares(lambda p: f(x, *p) - y, p0, method="lm", max_nfev=40 * (k + 1))
        except Exception:  # a start where the formula is not finite: try the next one
            continue
        if np.isfinite(r.cost) and r.cost < cost and np.all(np.isfinite(r.x)):
            best, cost = r.x, r.cost
    return best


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


def _lm_model(f, names):
    """An lmfit Model with explicit parameter names around f(x, *params)."""
    src = f"def _model(x, {', '.join(names)}):\n    return _f(x, {', '.join(names)})\n"
    ns = {"_f": f}
    exec(src, ns)  # names are checked identifiers (built-in tables or custom_model)
    return lmfit.Model(ns["_model"], independent_vars=["x"])


def param_stats(names, values, errors, fixed, dof, converged=True, message="", level=0.95):
    """Confidence intervals, t values, Prob>|t| and plain-language warnings for fitted parameters.
    A missing standard error stays NaN (never 0), and so do its interval, t and probability."""
    v, e = np.asarray(values, float), np.asarray(errors, float)
    free = np.array([nm not in fixed for nm in names], bool)
    tc = stats.t.ppf((1 + level) / 2, dof)
    with np.errstate(all="ignore"):
        tval = np.where(free & (e > 0), v / e, np.nan)
        prob = 2 * stats.t.sf(np.abs(tval), dof)
        lo, hi = np.where(free, v - tc * e, np.nan), np.where(free, v + tc * e, np.nan)
    warnings, notes = [], []
    if not converged:
        warnings.append(f"the fit did not converge ({message}); treat the values with care")
    missing = [nm for nm, f_, ee in zip(names, free, e) if f_ and not np.isfinite(ee)]
    if missing:
        warnings.append("no standard error for " + ", ".join(missing) + ": the covariance could not be "
                        "estimated (parameters may depend on each other, or the fit did not settle)")
    for nm, f_, vv, ee in zip(names, free, v, e):
        if not f_:
            notes.append("fixed")
        elif not np.isfinite(ee):
            notes.append("no standard error")
        elif ee > 10 * abs(vv):
            ratio = f"{ee / abs(vv):.0f} times" if vv else "larger than"
            warnings.append(f"{nm} is poorly determined: its standard error is {ratio} its value")
            notes.append("poorly determined")
        else:
            notes.append("")
    return {"ci_low": [float(a) for a in lo], "ci_high": [float(a) for a in hi], "tvalue": [float(a) for a in tval],
            "prob": [float(a) for a in prob], "notes": notes, "warnings": warnings, "level": level}


def fit(name, x, y, yerr=None, order=2, p0=None, fixed=None, bounds=None,
        expr=None, params=None, xrange=None, weighted=True, scale_errors=None):
    """Least-squares fit (lmfit, Levenberg-Marquardt); weighted by 1/yerr^2 when yerr is given.

    fixed: {param: value} held constant; bounds: {param: (lo, hi)}, None = open;
    xrange: (lo, hi) fits only that part of the data; weighted=False ignores yerr;
    scale_errors: scale parameter errors by sqrt(reduced chi^2) (None = only when unweighted).
    Returns a dict.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    m = np.isfinite(x) & np.isfinite(y)
    s = None
    if not weighted:
        yerr = None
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
        start = p0 if p0 is not None else guess(x, y)
        start = np.array(start if start is not None else np.ones(len(names)), float)
    if not np.all(np.isfinite(start)):
        start = np.where(np.isfinite(start), start, 1.0)
    lm = _lm_model(f, names)
    pars = lm.make_params()
    for i, nm in enumerate(names):
        lo, hi = (bounds or {}).get(nm) or (None, None)
        lo = -np.inf if lo is None else lo
        hi = np.inf if hi is None else hi
        if lo >= hi:
            raise ValueError(f"the lower limit of {nm} is not below its upper limit")
        v = fixed.get(nm, start[i])
        if nm not in fixed and not lo < v < hi:  # a start outside its limits is moved just inside
            span = (hi - lo) * 1e-6 if np.isfinite(hi - lo) else 1e-6
            v = min(max(v, lo + span), hi - span)
        pars[nm].set(value=v, vary=nm not in fixed, min=lo, max=hi)
    with np.errstate(all="ignore"):
        res = lm.fit(y, pars, x=x, weights=None if s is None else 1 / s,
                     scale_covar=(s is None) if scale_errors is None else bool(scale_errors),
                     nan_policy="raise", max_nfev=20000,
                     fit_kws={"ftol": 1e-14, "xtol": 1e-14})  # tight: NIST StRD needs it (tests/test_nist.py)
    p = np.array([res.params[nm].value for nm in names])
    # a missing standard error is unknown, not zero: NaN, shown blank and warned about
    errors = np.array([math.nan if res.params[nm].stderr is None else res.params[nm].stderr for nm in names], float)
    errors[[i for i, nm in enumerate(names) if nm in fixed]] = 0.0
    cov = res.covar if res.covar is not None else np.full((k, k), np.nan)
    resid = y - f(x, *p)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    dof = len(x) - k
    r2 = 1 - ss_res / ss_tot if ss_tot else math.nan
    chi2 = float(np.sum((resid / s) ** 2)) if s is not None else ss_res
    t = stats.t.ppf(0.975, dof)

    def _var(xx):
        xx = np.asarray(xx, float)
        J = np.empty((len(xx), k))
        for j, i in enumerate(free):
            h = 1e-6 * max(abs(p[i]), 1e-3)
            up, dn = p.copy(), p.copy()
            up[i] += h
            dn[i] -= h
            J[:, j] = (f(xx, *up) - f(xx, *dn)) / (2 * h)
        return np.abs(np.einsum("ij,jk,ik->i", J, cov, J))

    def band(xx, level=0.95):
        """Half-width of the confidence band of the fitted curve (delta method)."""
        return stats.t.ppf((1 + level) / 2, dof) * np.sqrt(_var(xx))

    def prediction(xx, level=0.95):
        """Half-width of the prediction band: where new measurements are expected."""
        return stats.t.ppf((1 + level) / 2, dof) * np.sqrt(_var(xx) + ss_res / dof)

    return {
        **param_stats(names, p, errors, fixed, dof, bool(res.success), str(res.message)),
        "name": name, "formula": formula, "params": names, "fixed": sorted(fixed),
        "values": [float(v) for v in p], "errors": [float(v) for v in errors],
        "N": len(x), "dof": dof, "R2": r2, "AdjR2": 1 - (1 - r2) * (len(x) - 1) / dof,
        "RedChi2": chi2 / dof, "RSS": ss_res, "AIC": float(res.aic), "BIC": float(res.bic),
        "converged": bool(res.success), "message": str(res.message),
        "x": x, "residuals": resid, "t": float(t),
        "func": lambda xx: f(np.asarray(xx, float), *p), "band": band, "prediction": prediction,
        "xmin": float(x.min()), "xmax": float(x.max()),
    }


def fit_report(r, dataset=""):
    lines = [f"{r['name']} fit  {dataset}".rstrip(), f"  {r['formula']}"]
    for n, v, e in zip(r["params"], r["values"], r["errors"]):
        lines.append(f"  {n:>6} = {v:.6g}" + ("  (fixed)" if n in r.get("fixed", []) else
                                              f" ± {e:.3g}" if math.isfinite(e) else "  (no standard error)"))
    lines.append(f"  N = {r['N']}   R² = {r['R2']:.6f}   Adj. R² = {r['AdjR2']:.6f}   "
                 f"Reduced χ² = {r['RedChi2']:.4g}")
    if "AIC" in r:
        lines.append(f"  AIC = {r['AIC']:.5g}   BIC = {r['BIC']:.5g}")
    for w in r.get("warnings", []) if "warnings" in r else (
            [] if r.get("converged", True) else [f"the fit did not converge ({r.get('message', '')})"]):
        lines.append(f"  ⚠ {w}")
    return "\n".join(lines)
